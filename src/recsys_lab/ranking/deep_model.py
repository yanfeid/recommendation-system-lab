"""DIN + SIM + DCNv2 + PLE + ESMM 的可运行多目标精排模型。

五个名字分别解决不同问题，而不是可以互相替换的“模型菜单”：

- DIN：针对当前候选，对近期行为序列做 target-aware attention；
- SIM：先从更长历史中检索最相关行为，再聚合，控制长序列计算量；
- DCNv2：显式学习 user/item/context 的高阶特征交叉；
- PLE：让多个任务同时拥有 shared experts 与 task-specific experts，减少负迁移；
- ESMM：在全曝光空间联合学习 CTR 与 click→conversion，令 pCTCVR=pCTR×pCVR。

本实现保持结构短小，方便逐行学习。生产版本可以扩大 embedding/专家数量、加入预训练文本和
图片向量、分布式 embedding table 与混合精度，但输入契约、输出任务和 loss 语义不能改变。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn

TASKS = ("ctr", "cvr", "margin", "risk")


@dataclass(frozen=True)
class DeepRankerConfig:
    """完整定义网络形状；保存 artifact 时必须原样记录。"""

    num_users: int
    num_items: int
    num_categories: int
    num_merchants: int
    dense_dim: int
    embedding_dim: int = 16
    hidden_dim: int = 64
    cross_layers: int = 2
    shared_experts: int = 2
    task_experts: int = 1
    sim_top_k: int = 10
    dropout: float = 0.1

    def to_dict(self) -> dict[str, Any]:
        """转为可写入 JSON 的普通字典。"""
        return asdict(self)


class DINAttention(nn.Module):
    """候选感知的近期兴趣聚合。

    对每个历史 item 构造 ``[q, h, q-h, q*h]``，再用小 MLP 预测注意力分数。这比对所有历史
    做固定平均更合理：用户看过很多类目，推荐相机时应该更关注电子产品历史，而非食品历史。
    """

    def __init__(self, embedding_dim: int) -> None:
        """建立局部激活 MLP；输入维度是四组 embedding 拼接。"""
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(embedding_dim * 4, embedding_dim * 2),
            nn.PReLU(),
            nn.Linear(embedding_dim * 2, 1),
        )

    def forward(
        self, query: torch.Tensor, history: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """返回与候选相关的加权历史向量。

        Args:
            query: ``[B, D]`` 候选 item embedding。
            history: ``[B, L, D]`` 历史 item embedding。
            mask: ``[B, L]``，True 表示真实行为，False 表示 padding。
        """
        expanded_query = query.unsqueeze(1).expand_as(history)
        interaction = torch.cat(
            [expanded_query, history, expanded_query - history, expanded_query * history], dim=-1
        )
        scores = self.scorer(interaction).squeeze(-1)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)

        # 对“历史全为空”的用户，直接 softmax 会在全极小值上产生无意义均匀权重。先 softmax，
        # 再乘 mask 并重新归一化，使空历史严格得到零向量。
        weights = torch.softmax(scores, dim=-1) * mask.to(scores.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return torch.sum(history * weights.unsqueeze(-1), dim=1)


class SIMEncoder(nn.Module):
    """对长历史执行候选相关检索，再使用 DIN-style attention 聚合。

    论文级 SIM 通常把检索阶段与精确搜索阶段工程化拆分。这里用 embedding 点积选 Top-K，
    直观展示“先缩短长序列再做复杂交互”的思想。``topk`` 的离散选择不参与梯度，这是正常的
    检索边界；被选中 item 的 embedding 与后续 attention 仍然可训练。
    """

    def __init__(self, embedding_dim: int, top_k: int) -> None:
        """保存检索预算，并复用 DIN attention 作为精细聚合层。"""
        super().__init__()
        if top_k <= 0:
            raise ValueError("SIM top_k must be positive")
        self.top_k = top_k
        self.attention = DINAttention(embedding_dim)

    def forward(
        self, query: torch.Tensor, long_history: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """从 ``[B,L,D]`` 长历史中检索最多 K 条，再返回候选相关兴趣。"""
        # 点积只用于粗检索。padding 设为最小值，确保真实历史存在时不会选到 padding。
        similarity = torch.sum(long_history * query.unsqueeze(1), dim=-1)
        similarity = similarity.masked_fill(~mask, torch.finfo(similarity.dtype).min)
        k = min(self.top_k, long_history.shape[1])
        _, indices = torch.topk(similarity, k=k, dim=1)

        gather_index = indices.unsqueeze(-1).expand(-1, -1, long_history.shape[-1])
        selected_history = torch.gather(long_history, dim=1, index=gather_index)
        selected_mask = torch.gather(mask, dim=1, index=indices)
        return self.attention(query, selected_history, selected_mask)


class CrossNetV2(nn.Module):
    """DCNv2 的 full-rank cross layers，用显式乘法建模高阶交叉。"""

    def __init__(self, input_dim: int, layers: int) -> None:
        """每层学习一个 ``D×D`` 变换；教学规模使用 full-rank 版本。"""
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(input_dim, input_dim) for _ in range(layers)])

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """迭代 ``x_{l+1}=x0*(W_l x_l+b_l)+x_l``。"""
        x0 = inputs
        crossed = inputs
        for layer in self.layers:
            crossed = x0 * layer(crossed) + crossed
        return crossed


class ExpertMLP(nn.Module):
    """PLE 中可被 gate 组合的一个专家网络。"""

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
        """用两层 MLP 保持专家容量适中，便于本地 CPU 训练。"""
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """返回专家表示 ``[B,H]``。"""
        return self.network(inputs)


class PLELayer(nn.Module):
    """单层 Progressive Layered Extraction。

    每个任务的 gate 可以从“共享专家 + 自己的任务专家”中选择，而不能访问其他任务的私有
    专家。这样 CTR 与 CVR 可共享通用购买兴趣，同时 risk 不会被高频点击梯度完全支配。
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        shared_experts: int,
        task_experts: int,
        dropout: float,
    ) -> None:
        """为四个任务建立共享/私有专家以及各自的 softmax gate。"""
        super().__init__()
        if shared_experts <= 0 or task_experts <= 0:
            raise ValueError("PLE needs at least one shared and one task expert")
        self.shared = nn.ModuleList(
            [ExpertMLP(input_dim, hidden_dim, dropout) for _ in range(shared_experts)]
        )
        self.task_specific = nn.ModuleDict(
            {
                task: nn.ModuleList(
                    [ExpertMLP(input_dim, hidden_dim, dropout) for _ in range(task_experts)]
                )
                for task in TASKS
            }
        )
        expert_count = shared_experts + task_experts
        self.gates = nn.ModuleDict({task: nn.Linear(input_dim, expert_count) for task in TASKS})

    def forward(self, inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        """返回每个任务经 gate 加权后的专家表示。"""
        shared_outputs = [expert(inputs) for expert in self.shared]
        outputs: dict[str, torch.Tensor] = {}
        for task in TASKS:
            task_outputs = [expert(inputs) for expert in self.task_specific[task]]
            # [B,E,H]：E 是共享专家与本任务专家总数。
            stacked = torch.stack([*shared_outputs, *task_outputs], dim=1)
            gate = torch.softmax(self.gates[task](inputs), dim=-1).unsqueeze(-1)
            outputs[task] = torch.sum(stacked * gate, dim=1)
        return outputs


class CommerceDeepRanker(nn.Module):
    """组合序列兴趣、显式交叉、多任务专家与 ESMM 漏斗的完整精排模型。"""

    def __init__(self, config: DeepRankerConfig) -> None:
        """按照配置构造共享 embedding、DIN/SIM、DCNv2、PLE 与任务 heads。"""
        super().__init__()
        self.config = config
        dim = config.embedding_dim

        # row 0 是 padding/OOV。padding_idx=0 会阻止 padding row 被梯度更新。
        self.user_embedding = nn.Embedding(config.num_users, dim, padding_idx=0)
        self.item_embedding = nn.Embedding(config.num_items, dim, padding_idx=0)
        self.category_embedding = nn.Embedding(config.num_categories, dim, padding_idx=0)
        self.merchant_embedding = nn.Embedding(config.num_merchants, dim, padding_idx=0)
        self.din = DINAttention(dim)
        self.sim = SIMEncoder(dim, config.sim_top_k)

        # user/item/category/merchant + DIN short interest + SIM long interest + dense features。
        self.base_dim = dim * 6 + config.dense_dim
        self.cross = CrossNetV2(self.base_dim, config.cross_layers)
        self.deep = nn.Sequential(
            nn.Linear(self.base_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU(),
        )
        combined_dim = self.base_dim + config.hidden_dim
        self.ple = PLELayer(
            input_dim=combined_dim,
            hidden_dim=config.hidden_dim,
            shared_experts=config.shared_experts,
            task_experts=config.task_experts,
            dropout=config.dropout,
        )
        self.heads = nn.ModuleDict({task: nn.Linear(config.hidden_dim, 1) for task in TASKS})

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """前向计算四任务输出，并按 ESMM 公式得到全空间转化概率。"""
        user = self.user_embedding(batch["user"])
        item = self.item_embedding(batch["item"])
        category = self.category_embedding(batch["category"])
        merchant = self.merchant_embedding(batch["merchant"])

        short_items = self.item_embedding(batch["short_history"])
        long_items = self.item_embedding(batch["long_history"])
        short_interest = self.din(item, short_items, batch["short_mask"])
        long_interest = self.sim(item, long_items, batch["long_mask"])

        base = torch.cat(
            [user, item, category, merchant, short_interest, long_interest, batch["dense"]], dim=-1
        )
        # DCNv2 与普通 deep network 并行：一个强调显式交叉，一个学习通用非线性表示。
        combined = torch.cat([self.cross(base), self.deep(base)], dim=-1)
        task_representations = self.ple(combined)

        ctr_logit = self.heads["ctr"](task_representations["ctr"]).squeeze(-1)
        cvr_logit = self.heads["cvr"](task_representations["cvr"]).squeeze(-1)
        margin_raw = self.heads["margin"](task_representations["margin"]).squeeze(-1)
        risk_logit = self.heads["risk"](task_representations["risk"]).squeeze(-1)
        p_ctr = torch.sigmoid(ctr_logit)
        p_cvr_given_click = torch.sigmoid(cvr_logit)

        return {
            "ctr_logit": ctr_logit,
            "cvr_logit": cvr_logit,
            "risk_logit": risk_logit,
            "p_ctr": p_ctr,
            "p_cvr_given_click": p_cvr_given_click,
            # ESMM 核心：转化是在曝光全空间发生“点击且购买”的联合概率。
            "p_ctcvr": p_ctr * p_cvr_given_click,
            # softplus 保证期望 margin 非负；训练时使用归一化后的 margin label。
            "expected_margin_normalized": torch.nn.functional.softplus(margin_raw),
            "p_risk": torch.sigmoid(risk_logit),
        }
