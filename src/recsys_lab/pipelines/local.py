"""把数据、样本、训练、评估、校准和重排串成一个本地闭环。

本文件的目的不是代替生产调度器，而是提供一条“从空目录到可检查 artifact”的黄金路径。
生产上可把每段拆为独立 Beam/Spark/训练/发布任务，但步骤顺序和输入输出契约应保持一致。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from recsys_lab.config import load_config
from recsys_lab.data.generate import SyntheticCommerceGenerator
from recsys_lab.evaluation.metrics import expected_calibration_error
from recsys_lab.features.build import TimeSplit, build_training_examples
from recsys_lab.ranking.calibration import GroupedIsotonicCalibrator
from recsys_lab.ranking.multitask import MultiObjectiveRanker, composite_utility
from recsys_lab.ranking.rerank import RerankPolicy, constrained_rerank


def run_local_pipeline(config_path: str, regenerate: bool = False) -> dict[str, Any]:
    """运行本地端到端 pipeline，并返回可序列化指标字典。"""
    # 1. 加载一次配置，后续所有组件共享它，避免参数在不同阶段发生漂移。
    config = load_config(config_path)
    data_dir = Path(config["output_dir"])
    # 2. 数据不存在或调用者要求时才重建，模型迭代期间固定数据版本。
    if regenerate or not (data_dir / "manifest.json").exists():
        SyntheticCommerceGenerator(config).write(data_dir)
    # 3. 显式列出输入表；不要用 glob 把未知临时表自动带入训练。
    tables = {
        name: pd.read_parquet(data_dir / f"{name}.parquet")
        for name in ("users", "merchants", "items", "impressions", "transactions")
    }
    # 4. 时间边界和成熟窗口是样本版本的一部分，不能只记录“训练日期”。
    split = TimeSplit(
        pd.Timestamp(config["training"]["train_end"]),
        pd.Timestamp(config["training"]["validation_end"]),
        int(config["training"]["label_maturity_days"]),
    )
    # 5. 构造曝光级样本，并丢弃目标结果尚未成熟的行。
    examples = build_training_examples(**tables, split=split)
    train = examples[(examples["split"] == "train") & examples["label_is_mature"]]
    validation = examples[(examples["split"] == "validation") & examples["label_is_mature"]]
    # 6. 用截断 IPS 权重缓解旧策略偏差；同时应保留无权重 baseline 做对照。
    ranker = MultiObjectiveRanker(seed=int(config["seed"])).fit(
        train, sample_weight=train["inverse_propensity_weight"]
    )
    # 7. 模型只产出各目标预测，业务权重在独立 policy 中组合。
    predictions = ranker.predict(validation)
    predictions["utility"] = composite_utility(predictions, config["ranking"]["weights"])
    metrics: dict[str, Any] = {"rows": {"train": len(train), "validation": len(validation)}}
    # 8. 同时报告区分能力、概率损失和校准，任何单一指标都不够。
    for target in ("click", "conversion", "risk"):
        labels = validation[f"label_{target}"].to_numpy()
        scores = predictions[f"p_{target}"].to_numpy()
        metrics[target] = {
            "positive_rate": float(labels.mean()) if len(labels) else 0.0,
            "auc": _safe_auc(labels, scores),
            "log_loss": _safe_log_loss(labels, scores),
            "ece": expected_calibration_error(labels, scores),
        }

    # 9. calibrator 只能在独立 validation 上拟合，不能拿训练集“校准自己”。
    if len(validation) and validation["label_conversion"].nunique() > 1:
        calibrator = GroupedIsotonicCalibrator(min_group_size=100).fit(
            predictions["p_conversion"].to_numpy(),
            validation["label_conversion"].to_numpy(),
            validation["surface"],
        )
        predictions["p_conversion_calibrated"] = calibrator.predict(
            predictions["p_conversion"].to_numpy(), validation["surface"]
        )

    # 10. 保存机器可读 artifact，使结果可被 CI 比较、被 notebook 展示。
    artifact_dir = Path("artifacts")
    artifact_dir.mkdir(exist_ok=True)
    sample = validation.reset_index(drop=True).join(predictions)
    if len(sample):
        # 抽一个真实 request 做 slate 级重排烟测，防止只验证逐行模型而漏掉策略错误。
        request_id = sample["request_id"].iloc[0]
        request_candidates = sample[sample["request_id"] == request_id].copy()
        policy_config = config["ranking"]
        reranked = constrained_rerank(
            request_candidates,
            RerankPolicy(
                top_k=int(config["training"]["final_top_k"]),
                merchant_cap=int(policy_config["merchant_cap"]),
                category_cap=int(policy_config["category_cap"]),
                diversity_lambda=float(policy_config["diversity_lambda"]),
                exploration_slots=int(policy_config["exploration_slots"]),
            ),
        )
        reranked.to_parquet(artifact_dir / "reranked_sample.parquet", index=False)
    with (artifact_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    return metrics


def _safe_auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    """单类别切片没有定义 AUC，返回 None 而不是让整条 pipeline 失败。"""
    return float(roc_auc_score(labels, scores)) if np.unique(labels).size > 1 else None


def _safe_log_loss(labels: np.ndarray, scores: np.ndarray) -> float | None:
    """裁剪 0/1 概率以避免 log(0)，空切片返回 None。"""
    return float(log_loss(labels, np.clip(scores, 1e-6, 1 - 1e-6))) if len(labels) else None
