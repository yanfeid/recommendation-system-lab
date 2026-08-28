"""双塔训练中的关键数学步骤和本地精确向量检索。

这里只保留最小可读实现：用户塔与商品塔输出同维 embedding，点积作为相关性；批内其他
正例充当负例。15M 商品生产版需要真正的特征塔、hard negative、分布式训练和版本化 ANN。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def sampled_softmax_logq_correction(
    logits: np.ndarray, sampling_probability: np.ndarray
) -> np.ndarray:
    """执行 ``logit - log(Q(item))`` 负采样分布修正。

    热门采样能提供更有价值的负例，却会让热门商品被抽中的概率更高。不减去 logQ，模型
    会同时学习用户偏好和采样器偏好。概率下限只用于防止 ``log(0)``。
    """
    return logits - np.log(np.clip(sampling_probability, 1e-12, 1.0))


def in_batch_false_negative_mask(
    user_indices: np.ndarray, positive_item_indices: np.ndarray
) -> np.ndarray:
    """标记 batch 内不应该被当作负例的非对角位置。

    批内负例默认把第 i 行之外的所有商品都当作该用户的负例，但两种情况明显不成立：

    1. 同一用户在 batch 中出现多次，其他列可能也是他的已知正例；
    2. 多个用户的正例恰好是同一商品，对当前行来说相同商品当然不是负例。

    返回矩阵中的 ``True`` 表示训练前应把对应 logit 屏蔽。对角线永远是监督正例，不能屏蔽。
    这只是 batch 内可见的最小保护；生产训练还要查全量 user-positive 集合或使用去重 sampler。
    """
    users = np.asarray(user_indices)
    items = np.asarray(positive_item_indices)
    if users.shape != items.shape or users.ndim != 1:
        raise ValueError("user_indices and positive_item_indices must be same-length 1-D arrays")

    same_user = users[:, None] == users[None, :]
    same_item = items[:, None] == items[None, :]
    diagonal = np.eye(len(users), dtype=bool)
    return (same_user | same_item) & ~diagonal


@dataclass(frozen=True)
class CandidateScore:
    """ANN 对外输出：商品 ID 与相似度分数。"""

    item_id: str
    score: float


@dataclass
class BruteForceANN:
    """精确余弦检索基线；15M 商品时替换为 HNSW/Faiss。

    精确检索很慢，但它提供 ground truth。调 ``M/efConstruction/efSearch`` 时必须用它计算
    ANN Recall@K，否则只看延迟无法知道近似索引丢失了多少正确候选。
    """

    item_ids: Sequence[str]
    embeddings: np.ndarray

    def __post_init__(self) -> None:
        """预先 L2 归一化 item embedding，使点积等于余弦相似度。"""
        vectors = np.asarray(self.embeddings, dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        self.embeddings = vectors / np.clip(norms, 1e-12, None)

    def search(self, query: np.ndarray, top_k: int = 1000) -> list[CandidateScore]:
        """归一化 query，计算全部点积并返回有序 Top-K。"""
        vector = np.asarray(query, dtype=np.float32)
        vector = vector / max(float(np.linalg.norm(vector)), 1e-12)
        scores = self.embeddings @ vector
        k = min(top_k, len(scores))
        if k == 0:
            return []
        # argpartition 以 O(N) 找出无序 top-k，比完整排序更省；之后只排序这 k 个。
        indices = np.argpartition(-scores, k - 1)[:k]
        indices = indices[np.argsort(-scores[indices])]
        return [CandidateScore(str(self.item_ids[i]), float(scores[i])) for i in indices]


def build_torch_two_tower(
    num_users: int, num_items: int, embedding_dim: int = 64, temperature: float = 0.07
):
    """创建一个使用批内负例的最小 PyTorch 双塔。

    对 batch 中第 i 个用户，只有第 i 个商品是正例，其他商品都作为负例。因此数据加载器
    必须处理同商品重复、同用户多正例等 false negative；此函数用最小结构突出核心公式。
    """
    try:
        import torch
        from torch import nn
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Install the train extra: uv sync --extra train") from exc

    class TwoTower(nn.Module):
        """ID embedding 教学塔；真实塔应加入用户/商品/上下文特征。"""

        def __init__(self) -> None:
            """分别创建用户与商品 embedding 表，两侧维度必须一致。"""
            super().__init__()
            self.user = nn.Embedding(num_users, embedding_dim)
            self.item = nn.Embedding(num_items, embedding_dim)

            # 较小 temperature 会放大相似度差异，使 softmax 更关注 hard negatives。
            # 它必须记录在模型配置中，否则离线复现实验时 loss 尺度会改变。
            if temperature <= 0:
                raise ValueError("temperature must be positive")
            self.temperature = temperature

        def encode_users(self, user_ids):
            """输出 L2 归一化用户向量，供训练和在线 query tower 共用。"""
            return nn.functional.normalize(self.user(user_ids), dim=-1)

        def encode_items(self, item_ids):
            """输出 L2 归一化商品向量，离线写入 ANN 索引。"""
            return nn.functional.normalize(self.item(item_ids), dim=-1)

        def forward(self, user_ids, positive_item_ids, sampling_probability=None):
            """返回修正后的 batch×batch logits 和对角线监督标签。

            ``sampling_probability[j]`` 是第 j 列商品进入负例池的概率。传入时执行 logQ
            修正；不传入可作为 ablation baseline。false-negative mask 在两种模式下都会执行。
            """
            # 两侧都归一化，让训练分数与后续 cosine ANN 的度量保持一致。
            user_vectors = self.encode_users(user_ids)
            item_vectors = self.encode_items(positive_item_ids)
            logits = (user_vectors @ item_vectors.T) / self.temperature

            if sampling_probability is not None:
                # 每一列对应一个被采样商品，因此沿列广播减去 logQ(item_j)。
                safe_probability = torch.clamp(sampling_probability, min=1e-12, max=1.0)
                logits = logits - torch.log(safe_probability).unsqueeze(0)

            # 屏蔽 batch 中可直接识别的 false negatives。使用 dtype 最小有限值而不是
            # Python -inf，可减少某些混合精度 kernel 出现 NaN 的风险。
            same_user = user_ids[:, None] == user_ids[None, :]
            same_item = positive_item_ids[:, None] == positive_item_ids[None, :]
            diagonal = torch.eye(len(user_ids), dtype=torch.bool, device=user_ids.device)
            false_negatives = (same_user | same_item) & ~diagonal
            logits = logits.masked_fill(false_negatives, torch.finfo(logits.dtype).min)

            # 第 i 行的正确类别为第 i 列，即 batch 中与该用户配对的正商品。
            labels = torch.arange(len(user_ids), device=user_ids.device)
            return logits, labels

    return TwoTower()
