"""双塔增量训练：增量窗口 + replay + warm start + 独立发布。

增量训练不是简单地“昨天模型再跑一遍今天数据”。这条教学流水线显式保护四个生产边界：

1. 用事件时间定义训练/评估语义，用 ingest watermark 决定本批数据是否已经可见；
2. 混入一段历史 replay，降低只追逐最新流量造成的灾难性遗忘；
3. 词表只追加并按业务 ID 拷贝旧 embedding，避免 row 静默错配；
4. 新版本写到独立目录并记录 parent SHA，验证后才能切换 serving alias。

这里采用 warm-start fine-tune，而不是精确 optimizer resume。这个区别会进入 manifest，面试或
设计评审时必须说清楚。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from recsys_lab.config import load_config
from recsys_lab.retrieval.hnsw import HNSWConfig
from recsys_lab.retrieval.training import (
    RetrievalExamples,
    RetrievalTrainingConfig,
    evaluate_retrieval,
    load_retrieval_artifacts,
    save_retrieval_artifacts,
    train_two_tower,
)


def build_incremental_examples(
    impressions: pd.DataFrame,
    previous_cutoff: pd.Timestamp,
    cutoff: pd.Timestamp,
    validation_end: pd.Timestamp,
    replay_days: int,
    positive_column: str = "was_clicked",
    logq_alpha: float = 0.75,
) -> tuple[RetrievalExamples, dict[str, int]]:
    """构造增量 + replay 训练集，并返回可审计的窗口行数。

    ``previous_cutoff..cutoff`` 是真正的新数据；``cutoff-replay_days..previous_cutoff`` 是
    防遗忘 replay。validation 永远在 cutoff 之后。这里按 user-item 去重，但保留最新一次
    event_ts，使同一个头部商品的重试/高频行为不会无限放大梯度。
    """
    if replay_days < 0:
        raise ValueError("replay_days must be non-negative")
    if positive_column not in impressions:
        raise ValueError(f"positive column does not exist: {positive_column}")
    if not 0 <= logq_alpha <= 1:
        raise ValueError("logq_alpha must be between 0 and 1")

    previous = _utc(previous_cutoff)
    current = _utc(cutoff)
    validation_boundary = _utc(validation_end)
    if not previous < current < validation_boundary:
        raise ValueError("expected previous_cutoff < cutoff < validation_end")

    frame = impressions.loc[
        impressions[positive_column].fillna(False), ["user_id", "item_id", "event_ts"]
    ].copy()
    frame["event_ts"] = pd.to_datetime(frame["event_ts"], utc=True)
    replay_start = current - pd.Timedelta(days=replay_days)
    replay = frame[(frame["event_ts"] >= replay_start) & (frame["event_ts"] < previous)]
    delta = frame[(frame["event_ts"] >= previous) & (frame["event_ts"] < current)]
    train = (
        pd.concat([replay, delta], ignore_index=True)
        .sort_values("event_ts")
        .drop_duplicates(["user_id", "item_id"], keep="last")
        .reset_index(drop=True)
    )
    validation = (
        frame[(frame["event_ts"] >= current) & (frame["event_ts"] < validation_boundary)]
        .sort_values("event_ts")
        .drop_duplicates(["user_id", "item_id"], keep="last")
        .reset_index(drop=True)
    )
    if delta.empty:
        raise ValueError("incremental window has no positive examples")
    counts = train["item_id"].value_counts().astype(float).pow(logq_alpha)
    probabilities = counts / counts.sum()
    return (
        RetrievalExamples(
            train=train,
            validation=validation,
            item_probability={str(key): float(value) for key, value in probabilities.items()},
        ),
        {
            "delta_pairs_before_dedup": len(delta),
            "replay_pairs_before_dedup": len(replay),
            "train_pairs_after_dedup": len(train),
            "validation_pairs": len(validation),
        },
    )


def run_incremental_retrieval_pipeline(config_path: str) -> dict[str, Any]:
    """从已发布全量模型 warm start，训练并发布一个有 lineage 的候选版本。"""
    config = load_config(config_path)
    settings = config["incremental_retrieval"]
    base_dir = Path(str(config["retrieval"]["artifact_dir"]))
    if not (base_dir / "manifest.json").exists():
        raise RuntimeError("missing base retrieval model; run `make retrieval` first")

    data_dir = Path(config["output_dir"])
    impressions = pd.read_parquet(data_dir / "impressions.parquet")
    users = pd.read_parquet(data_dir / "users.parquet", columns=["user_id"])
    items = pd.read_parquet(data_dir / "items.parquet", columns=["item_id"])
    base = load_retrieval_artifacts(base_dir)
    retrieval = config["retrieval"]
    training = config["training"]
    train_config = RetrievalTrainingConfig(
        embedding_dim=int(training["embedding_dim"]),
        epochs=int(settings["epochs"]),
        batch_size=int(retrieval["batch_size"]),
        learning_rate=float(settings["learning_rate"]),
        temperature=float(retrieval["temperature"]),
        logq_alpha=float(retrieval["logq_alpha"]),
        use_logq=bool(retrieval["use_logq"]),
        max_train_pairs=(
            int(settings["max_train_pairs"])
            if settings.get("max_train_pairs") is not None
            else None
        ),
        seed=int(config["seed"]),
    )
    examples, window_counts = build_incremental_examples(
        impressions,
        previous_cutoff=pd.Timestamp(training["train_end"]),
        cutoff=pd.Timestamp(settings["cutoff"]),
        validation_end=pd.Timestamp(settings["validation_end"]),
        replay_days=int(settings["replay_days"]),
        positive_column=str(retrieval["positive_column"]),
        logq_alpha=train_config.logq_alpha,
    )
    baseline_metrics = evaluate_retrieval(
        base,
        examples.validation,
        ks=tuple(int(value) for value in retrieval["evaluation_ks"]),
    )
    updated = train_two_tower(
        examples,
        all_user_ids=users["user_id"],
        all_item_ids=items["item_id"],
        config=train_config,
        initial=base,
    )
    updated_metrics = evaluate_retrieval(
        updated,
        examples.validation,
        ks=tuple(int(value) for value in retrieval["evaluation_ks"]),
    )
    metrics = {
        "window_counts": window_counts,
        "before_incremental": baseline_metrics,
        "after_incremental": updated_metrics,
        "training_history": updated.history,
    }
    with (base_dir / "manifest.json").open("r", encoding="utf-8") as handle:
        base_manifest = json.load(handle)
    hnsw = retrieval["hnsw"]
    lineage = {
        "training_mode": "warm_start_incremental",
        "resume_semantics": "weights_only_optimizer_reset",
        "parent_model_sha256": base_manifest["model_sha256"],
        "previous_cutoff": str(_utc(pd.Timestamp(training["train_end"]))),
        "source_watermark": str(_utc(pd.Timestamp(settings["cutoff"]))),
        "validation_end": str(_utc(pd.Timestamp(settings["validation_end"]))),
        "replay_days": int(settings["replay_days"]),
    }
    return save_retrieval_artifacts(
        updated,
        metrics,
        train_config,
        Path(str(settings["artifact_dir"])),
        hnsw_config=HNSWConfig(
            m=int(hnsw["m"]),
            ef_construction=int(hnsw["ef_construction"]),
            ef_search=int(hnsw["ef_search"]),
            random_seed=int(config["seed"]),
        ),
        hnsw_top_k=int(hnsw["benchmark_k"]),
        hnsw_query_count=int(hnsw["benchmark_queries"]),
        lineage=lineage,
    )


def _utc(value: pd.Timestamp) -> pd.Timestamp:
    parsed = pd.Timestamp(value)
    return parsed.tz_localize("UTC") if parsed.tzinfo is None else parsed.tz_convert("UTC")
