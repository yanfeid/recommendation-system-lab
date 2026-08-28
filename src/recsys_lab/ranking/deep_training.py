"""深度多目标精排的训练、预测和 artifact 发布。

训练 loss 与业务输出保持一一对应：CTR 用曝光空间标签；ESMM 的 CTCVR 也在全曝光空间训练；
margin 是连续回归；risk 使用稀有正例权重。每项 loss 都单独记录，避免总 loss 下降时某个低频
任务已经恶化却无人发现。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from recsys_lab.ranking.deep_model import CommerceDeepRanker, DeepRankerConfig
from recsys_lab.ranking.sequence_data import (
    EncodedRankingSplit,
    RankingSequenceData,
    RankingVocabularies,
)
from recsys_lab.retrieval.training import IdVocabulary


@dataclass(frozen=True)
class DeepTrainingConfig:
    """控制优化、样本规模和多任务权重的训练配置。"""

    epochs: int = 2
    batch_size: int = 512
    learning_rate: float = 0.001
    weight_decay: float = 1e-5
    ctr_weight: float = 1.0
    conversion_weight: float = 2.0
    margin_weight: float = 0.3
    risk_weight: float = 0.5
    seed: int = 42
    device: str = "cpu"


@dataclass
class TrainedDeepRanker:
    """模型、词表契约、margin 尺度和逐 epoch 训练记录。"""

    model: CommerceDeepRanker
    model_config: DeepRankerConfig
    training_config: DeepTrainingConfig
    data: RankingSequenceData
    margin_scale: float
    history: list[dict[str, float]]


@dataclass
class LoadedDeepRanker:
    """不携带训练数组的轻量推理对象，供联合回放和在线服务使用。"""

    model: CommerceDeepRanker
    vocabularies: RankingVocabularies
    dense_features: tuple[str, ...]
    margin_scale: float
    batch_size: int
    short_history_length: int
    long_history_length: int


class RankingTorchDataset(Dataset):
    """将 numpy split 转换为 PyTorch 可批量读取的只读 Dataset。"""

    def __init__(self, split: EncodedRankingSplit) -> None:
        """一次转换 tensor，避免每个 batch 反复从 numpy 复制。"""
        self.features = {key: torch.from_numpy(value) for key, value in split.features.items()}
        self.labels = {key: torch.from_numpy(value) for key, value in split.labels.items()}
        self.length = len(split)

    def __len__(self) -> int:
        """返回曝光样本数。"""
        return self.length

    def __getitem__(self, index: int) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """返回一条特征字典和标签字典，由 DataLoader 自动堆叠。"""
        return (
            {key: value[index] for key, value in self.features.items()},
            {key: value[index] for key, value in self.labels.items()},
        )


def create_model_config(
    data: RankingSequenceData,
    embedding_dim: int = 16,
    hidden_dim: int = 64,
    cross_layers: int = 2,
    shared_experts: int = 2,
    task_experts: int = 1,
    sim_top_k: int = 10,
    dropout: float = 0.1,
) -> DeepRankerConfig:
    """从数据词表推导 embedding table 大小，并补充网络超参数。"""
    vocabs = data.vocabularies
    return DeepRankerConfig(
        num_users=vocabs.users.size_with_oov,
        num_items=vocabs.items.size_with_oov,
        num_categories=vocabs.categories.size_with_oov,
        num_merchants=vocabs.merchants.size_with_oov,
        dense_dim=len(data.dense_features),
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        cross_layers=cross_layers,
        shared_experts=shared_experts,
        task_experts=task_experts,
        sim_top_k=sim_top_k,
        dropout=dropout,
    )


def train_deep_ranker(
    data: RankingSequenceData,
    model_config: DeepRankerConfig,
    training_config: DeepTrainingConfig,
) -> TrainedDeepRanker:
    """训练完整多任务 ranker，并记录总 loss 与每个 task loss。

    默认使用 CPU 以保证教学环境可复现。生产训练应启用 GPU/混合精度、分布式 embedding 与
    gradient clipping，并保持相同 loss 口径做回归测试。
    """
    torch.manual_seed(training_config.seed)
    np.random.seed(training_config.seed)
    device = torch.device(training_config.device)
    model = CommerceDeepRanker(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )

    train_margin = data.train.labels["margin"]
    # P95 比 max 稳健，至少为 1 避免全零切片除零；label clip 防止极少大额交易支配回归。
    margin_scale = max(float(np.quantile(train_margin, 0.95)), 1.0)
    risk_labels = data.train.labels["risk"]
    positives = max(float(risk_labels.sum()), 1.0)
    negatives = max(float(len(risk_labels) - risk_labels.sum()), 1.0)
    risk_positive_weight = min(negatives / positives, 100.0)

    generator = torch.Generator().manual_seed(training_config.seed)
    loader = DataLoader(
        RankingTorchDataset(data.train),
        batch_size=training_config.batch_size,
        shuffle=True,
        generator=generator,
    )
    history: list[dict[str, float]] = []

    for epoch in range(training_config.epochs):
        model.train()
        totals = {"total": 0.0, "ctr": 0.0, "conversion": 0.0, "margin": 0.0, "risk": 0.0}
        rows = 0
        for features, labels in loader:
            features = {key: value.to(device) for key, value in features.items()}
            labels = {key: value.to(device).float() for key, value in labels.items()}
            outputs = model(features)

            ctr_loss = nn.functional.binary_cross_entropy_with_logits(
                outputs["ctr_logit"], labels["click"]
            )
            # ESMM 的 pCTCVR 在全曝光样本上对 purchase label 训练，而不是只取 clicked 子集。
            conversion_loss = nn.functional.binary_cross_entropy(
                outputs["p_ctcvr"].clamp(1e-6, 1 - 1e-6), labels["conversion"]
            )
            normalized_margin = (labels["margin"] / margin_scale).clamp(0, 5)
            margin_loss = nn.functional.smooth_l1_loss(
                outputs["expected_margin_normalized"], normalized_margin
            )
            risk_loss = nn.functional.binary_cross_entropy_with_logits(
                outputs["risk_logit"],
                labels["risk"],
                pos_weight=torch.tensor(risk_positive_weight, device=device),
            )
            total_loss = (
                training_config.ctr_weight * ctr_loss
                + training_config.conversion_weight * conversion_loss
                + training_config.margin_weight * margin_loss
                + training_config.risk_weight * risk_loss
            )

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            # 多任务和稀有风险权重可能造成梯度尖峰；裁剪是稳定性保护，不是调指标技巧。
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            batch_rows = len(labels["click"])
            rows += batch_rows
            for name, loss in (
                ("total", total_loss),
                ("ctr", ctr_loss),
                ("conversion", conversion_loss),
                ("margin", margin_loss),
                ("risk", risk_loss),
            ):
                totals[name] += float(loss.detach()) * batch_rows

        history.append(
            {
                "epoch": float(epoch + 1),
                **{name: value / max(rows, 1) for name, value in totals.items()},
            }
        )

    return TrainedDeepRanker(
        model=model,
        model_config=model_config,
        training_config=training_config,
        data=data,
        margin_scale=margin_scale,
        history=history,
    )


def predict_deep_ranker(trained: TrainedDeepRanker, split: EncodedRankingSplit) -> pd.DataFrame:
    """批量预测并恢复美元 margin，返回与策略/校准层兼容的列名。"""
    return _predict_model(
        model=trained.model,
        split=split,
        batch_size=trained.training_config.batch_size,
        margin_scale=trained.margin_scale,
        device=torch.device(trained.training_config.device),
    )


def predict_loaded_deep_ranker(
    loaded: LoadedDeepRanker, split: EncodedRankingSplit, device: str = "cpu"
) -> pd.DataFrame:
    """使用已发布模型对召回候选打分。"""
    loaded.model.to(torch.device(device))
    return _predict_model(
        model=loaded.model,
        split=split,
        batch_size=loaded.batch_size,
        margin_scale=loaded.margin_scale,
        device=torch.device(device),
    )


def _predict_model(
    model: CommerceDeepRanker,
    split: EncodedRankingSplit,
    batch_size: int,
    margin_scale: float,
    device: torch.device,
) -> pd.DataFrame:
    """训练后和 artifact 加载后共用的预测核心，防止两条路径产生偏差。"""
    loader = DataLoader(
        RankingTorchDataset(split),
        batch_size=batch_size,
        shuffle=False,
    )
    collected: dict[str, list[np.ndarray]] = {
        "p_click": [],
        "p_cvr_given_click": [],
        "p_conversion": [],
        "expected_margin": [],
        "p_risk": [],
    }
    model.eval()
    with torch.no_grad():
        for features, _ in loader:
            features = {key: value.to(device) for key, value in features.items()}
            outputs = model(features)
            batch_values = {
                "p_click": outputs["p_ctr"],
                "p_cvr_given_click": outputs["p_cvr_given_click"],
                "p_conversion": outputs["p_ctcvr"],
                "expected_margin": outputs["expected_margin_normalized"] * margin_scale,
                "p_risk": outputs["p_risk"],
            }
            for name, tensor in batch_values.items():
                collected[name].append(tensor.cpu().numpy())
    return pd.DataFrame(
        {
            name: np.concatenate(chunks) if chunks else np.empty(0)
            for name, chunks in collected.items()
        }
    )


def load_deep_ranker_artifacts(artifact_dir: str | Path, device: str = "cpu") -> LoadedDeepRanker:
    """从可信发布目录重建模型、词表和序列特征协议。

    ``weights_only=True`` 限制 torch 只解析权重张量。上层仍应先核对 manifest SHA，且绝不能
    加载来源未知的 joblib/pickle artifact。
    """
    directory = Path(artifact_dir)
    with (directory / "metadata.json").open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    model = CommerceDeepRanker(DeepRankerConfig(**metadata["model_config"]))
    state = torch.load(directory / "ranker.pt", map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(torch.device(device)).eval()

    values = metadata["vocabularies"]
    vocabularies = RankingVocabularies(
        users=IdVocabulary(tuple(values["users"])),
        items=IdVocabulary(tuple(values["items"])),
        categories=IdVocabulary(tuple(values["categories"])),
        merchants=IdVocabulary(tuple(values["merchants"])),
    )
    return LoadedDeepRanker(
        model=model,
        vocabularies=vocabularies,
        dense_features=tuple(metadata["dense_features"]),
        margin_scale=float(metadata["margin_scale"]),
        batch_size=int(metadata["training_config"]["batch_size"]),
        short_history_length=int(metadata["short_history_length"]),
        long_history_length=int(metadata["long_history_length"]),
    )


def save_deep_ranker_artifacts(
    trained: TrainedDeepRanker,
    metrics: dict[str, Any],
    output_dir: str | Path,
    calibrator: Any | None = None,
) -> dict[str, Any]:
    """保存 ranker、校准器、四组词表、特征顺序、训练记录和内容指纹。"""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "ranker.pt"
    torch.save(trained.model.state_dict(), model_path)
    calibrator_path: Path | None = None
    if calibrator is not None:
        # joblib 只用于本地可信 artifact。不要加载来源未知的 pickle/joblib 文件。
        import joblib

        calibrator_path = output / "conversion_calibrator.joblib"
        joblib.dump(calibrator, calibrator_path)

    vocabs = trained.data.vocabularies
    metadata = {
        "model_config": trained.model_config.to_dict(),
        "training_config": asdict(trained.training_config),
        "margin_scale": trained.margin_scale,
        "dense_features": list(trained.data.dense_features),
        "short_history_length": int(trained.data.train.features["short_history"].shape[1]),
        "long_history_length": int(trained.data.train.features["long_history"].shape[1]),
        "vocabularies": {
            "users": list(vocabs.users.values),
            "items": list(vocabs.items.values),
            "categories": list(vocabs.categories.values),
            "merchants": list(vocabs.merchants.values),
        },
    }
    _write_json(output / "metadata.json", metadata)
    _write_json(output / "history.json", trained.history)
    _write_json(output / "metrics.json", metrics)
    manifest = {
        "model_sha256": _sha256(model_path),
        "metadata_sha256": _sha256(output / "metadata.json"),
        "train_rows": len(trained.data.train),
        "validation_rows": len(trained.data.validation),
        "metrics": metrics,
    }
    if calibrator_path is not None:
        manifest["calibrator_sha256"] = _sha256(calibrator_path)
    _write_json(output / "manifest.json", manifest)
    return manifest


def _sha256(path: Path) -> str:
    """以流式读取计算 artifact SHA-256。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    """使用固定 UTF-8/缩进写 JSON，方便人工审计与版本 diff。"""
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
