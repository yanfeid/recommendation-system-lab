"""DIN/SIM/DCNv2/PLE/ESMM 精排训练、校准和重排流水线。

该子流水线消费稳定的数据快照，与召回训练独立发布。总 DAG 会在二者都成功后执行联合回放，
但不会因为精排调一个 loss 权重就重新构建 15M 商品 ANN 索引。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, mean_absolute_error, roc_auc_score

from recsys_lab.config import load_config
from recsys_lab.data.generate import SyntheticCommerceGenerator
from recsys_lab.evaluation.metrics import expected_calibration_error, ndcg_at_k
from recsys_lab.features.build import TimeSplit, build_training_examples
from recsys_lab.ranking.calibration import GroupedIsotonicCalibrator
from recsys_lab.ranking.deep_training import (
    DeepTrainingConfig,
    create_model_config,
    predict_deep_ranker,
    save_deep_ranker_artifacts,
    train_deep_ranker,
)
from recsys_lab.ranking.multitask import composite_utility
from recsys_lab.ranking.rerank import RerankPolicy, constrained_rerank
from recsys_lab.ranking.sequence_data import build_ranking_sequence_data


def run_deep_ranking_pipeline(config_path: str, regenerate: bool = False) -> dict[str, Any]:
    """训练五算法组合精排模型，校准 pCTCVR，并保存重排样例与完整 artifact。"""
    config = load_config(config_path)
    data_dir = Path(config["output_dir"])
    if regenerate or not (data_dir / "manifest.json").exists():
        SyntheticCommerceGenerator(config).write(data_dir)

    # 精排的 PIT 样本需要实体表、曝光和最终支付结果；行为序列另从 impressions 的历史点击构造。
    tables = {
        name: pd.read_parquet(data_dir / f"{name}.parquet")
        for name in ("users", "merchants", "items", "impressions", "transactions")
    }
    training = config["training"]
    examples = build_training_examples(
        **tables,
        split=TimeSplit(
            train_end=pd.Timestamp(training["train_end"]),
            validation_end=pd.Timestamp(training["validation_end"]),
            label_maturity_days=int(training["label_maturity_days"]),
        ),
    )

    settings = config["deep_ranking"]
    sequence_data = build_ranking_sequence_data(
        examples=examples,
        impressions=tables["impressions"],
        users=tables["users"],
        items=tables["items"],
        merchants=tables["merchants"],
        short_history_length=int(settings["short_history_length"]),
        long_history_length=int(settings["long_history_length"]),
        max_train_rows=_optional_int(settings.get("max_train_rows")),
        max_validation_rows=_optional_int(settings.get("max_validation_rows")),
        seed=int(config["seed"]),
    )
    model_config = create_model_config(
        sequence_data,
        embedding_dim=int(settings["embedding_dim"]),
        hidden_dim=int(settings["hidden_dim"]),
        cross_layers=int(settings["cross_layers"]),
        shared_experts=int(settings["shared_experts"]),
        task_experts=int(settings["task_experts"]),
        sim_top_k=int(settings["sim_top_k"]),
        dropout=float(settings["dropout"]),
    )
    loss_weights = settings["loss_weights"]
    training_config = DeepTrainingConfig(
        epochs=int(settings["epochs"]),
        batch_size=int(settings["batch_size"]),
        learning_rate=float(settings["learning_rate"]),
        weight_decay=float(settings["weight_decay"]),
        ctr_weight=float(loss_weights["ctr"]),
        conversion_weight=float(loss_weights["conversion"]),
        margin_weight=float(loss_weights["margin"]),
        risk_weight=float(loss_weights["risk"]),
        seed=int(config["seed"]),
        device=str(settings.get("device", "cpu")),
    )
    trained = train_deep_ranker(sequence_data, model_config, training_config)
    predictions = predict_deep_ranker(trained, sequence_data.validation)
    labels = sequence_data.validation.labels
    metadata = sequence_data.validation.metadata

    metrics = _ranking_metrics(labels, predictions, metadata)
    # 按 event time 将 validation 再切成 calibrator-fit / calibration-evaluation 两半。
    # 如果在同一批数据上拟合并报告 ECE，isotonic 很容易得到虚假的接近 0 结果。
    calibration_fit, calibration_evaluation = _temporal_calibration_masks(metadata)
    calibrator = GroupedIsotonicCalibrator(
        min_group_size=int(settings["calibration_min_group_size"])
    ).fit(
        predictions.loc[calibration_fit, "p_conversion"].to_numpy(),
        labels["conversion"][calibration_fit],
        metadata.loc[calibration_fit, "surface"],
    )
    predictions["p_conversion_calibrated"] = calibrator.predict(
        predictions["p_conversion"].to_numpy(), metadata["surface"]
    )
    metrics["conversion"]["ece_after_calibration"] = expected_calibration_error(
        labels["conversion"][calibration_evaluation],
        predictions.loc[calibration_evaluation, "p_conversion_calibrated"].to_numpy(),
    )
    metrics["conversion"]["calibration_fit_rows"] = int(calibration_fit.sum())
    metrics["conversion"]["calibration_evaluation_rows"] = int(calibration_evaluation.sum())
    metrics["training_history"] = trained.history

    # 策略层消费校准概率。保留原始 p_conversion 便于审计，临时副本仅用于 utility 计算。
    policy_predictions = predictions.copy()
    policy_predictions["p_conversion"] = policy_predictions["p_conversion_calibrated"]
    predictions["utility"] = composite_utility(policy_predictions, config["ranking"]["weights"])
    scored = metadata.reset_index(drop=True).join(predictions)

    artifact_dir = Path(str(settings.get("artifact_dir", "artifacts/deep_ranking")))
    artifact_dir.mkdir(parents=True, exist_ok=True)
    _save_rerank_sample(scored, config, artifact_dir)
    scored.head(5_000).to_parquet(artifact_dir / "validation_predictions.parquet", index=False)
    manifest = save_deep_ranker_artifacts(trained, metrics, artifact_dir, calibrator=calibrator)
    # 独立可读的 pipeline summary 方便总 DAG 收集，而不用解析模型 metadata。
    with (artifact_dir / "pipeline_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    return manifest


def _ranking_metrics(
    labels: dict[str, np.ndarray], predictions: pd.DataFrame, metadata: pd.DataFrame
) -> dict[str, Any]:
    """同时计算分类、校准、回归与 request-level 排序指标。"""
    result: dict[str, Any] = {}
    for target, prediction_column in (
        ("click", "p_click"),
        ("conversion", "p_conversion"),
        ("risk", "p_risk"),
    ):
        target_labels = labels[target]
        scores = predictions[prediction_column].to_numpy()
        result[target] = {
            "positive_rate": float(target_labels.mean()),
            "auc": _safe_auc(target_labels, scores),
            "log_loss": float(log_loss(target_labels, np.clip(scores, 1e-6, 1 - 1e-6))),
            "ece": expected_calibration_error(target_labels, scores),
        }
    result["margin"] = {
        "mae": float(mean_absolute_error(labels["margin"], predictions["expected_margin"]))
    }
    result["ranking"] = {
        "conversion_ndcg_at_10": _mean_request_ndcg(
            metadata, labels["conversion"], predictions["p_conversion"].to_numpy(), 10
        )
    }
    result["rows"] = len(metadata)
    return result


def _mean_request_ndcg(
    metadata: pd.DataFrame, relevance: np.ndarray, scores: np.ndarray, k: int
) -> float:
    """先在每个 request 内按模型分数排序，再平均 NDCG，避免跨请求比较分数。"""
    frame = pd.DataFrame(
        {"request_id": metadata["request_id"], "relevance": relevance, "score": scores}
    )
    values = []
    for _, group in frame.groupby("request_id"):
        ranked = group.sort_values("score", ascending=False)["relevance"].tolist()
        values.append(ndcg_at_k(ranked, k))
    return float(np.mean(values)) if values else 0.0


def _save_rerank_sample(scored: pd.DataFrame, config: dict[str, Any], output: Path) -> None:
    """选择候选最多的 validation request，执行真实 slate 约束并保存。"""
    request_id = scored["request_id"].value_counts().index[0]
    candidates = scored[scored["request_id"] == request_id].copy()
    policy = config["ranking"]
    reranked = constrained_rerank(
        candidates,
        RerankPolicy(
            top_k=int(config["training"]["final_top_k"]),
            merchant_cap=int(policy["merchant_cap"]),
            category_cap=int(policy["category_cap"]),
            diversity_lambda=float(policy["diversity_lambda"]),
            exploration_slots=int(policy["exploration_slots"]),
            max_risk=float(policy.get("max_risk", 0.35)),
        ),
    )
    reranked.to_parquet(output / "reranked_sample.parquet", index=False)


def _safe_auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    """单类别 slice 没有定义 AUC，返回 None 保留其他指标。"""
    return float(roc_auc_score(labels, scores)) if np.unique(labels).size > 1 else None


def _temporal_calibration_masks(metadata: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """按时间排序将 validation 等分，前半拟合 calibrator、后半无偏评估。"""
    timestamps = pd.to_datetime(metadata["event_ts"], utc=True).astype("int64").to_numpy()
    order = np.argsort(timestamps, kind="stable")
    split = max(1, len(order) // 2)
    fit = np.zeros(len(order), dtype=bool)
    evaluation = np.zeros(len(order), dtype=bool)
    fit[order[:split]] = True
    evaluation[order[split:]] = True
    if not evaluation.any():
        # 极小测试数据只有一行时无法真正 holdout；回退同一行并由上层指标明确显示行数。
        evaluation = fit.copy()
    return fit, evaluation


def _optional_int(value: Any) -> int | None:
    """将 YAML 的整数或 null 转成明确类型。"""
    return int(value) if value is not None else None
