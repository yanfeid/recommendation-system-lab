"""可从 CLI 运行的双塔召回训练与发布流水线。

它与精排 ``local.py`` 分开，是因为召回和精排通常有不同的数据周期、资源和发布物：双塔
需要发布 query tower + item embedding + ANN index，而精排发布的是逐候选打分模型和校准器。
把两者强绑为一个作业会让任何一侧的小改动都触发整条链路重跑。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from recsys_lab.config import load_config
from recsys_lab.data.generate import SyntheticCommerceGenerator
from recsys_lab.retrieval.hnsw import HNSWConfig
from recsys_lab.retrieval.training import (
    RetrievalTrainingConfig,
    build_retrieval_examples,
    evaluate_retrieval,
    save_retrieval_artifacts,
    train_two_tower,
)


def run_retrieval_pipeline(config_path: str, regenerate: bool = False) -> dict[str, Any]:
    """训练双塔、做 exact Recall@K 评估并保存一组相互匹配的 artifacts。"""
    config = load_config(config_path)
    data_dir = Path(config["output_dir"])
    if regenerate or not (data_dir / "manifest.json").exists():
        SyntheticCommerceGenerator(config).write(data_dir)

    # 召回只需要曝光正反馈和完整实体 ID。避免加载 transactions/events 等无关宽表，
    # 生产上这会直接减少 warehouse scan 成本和训练启动时间。
    impressions = pd.read_parquet(data_dir / "impressions.parquet")
    users = pd.read_parquet(data_dir / "users.parquet", columns=["user_id"])
    items = pd.read_parquet(data_dir / "items.parquet", columns=["item_id"])

    retrieval_settings = config["retrieval"]
    training_settings = config["training"]
    train_config = RetrievalTrainingConfig(
        embedding_dim=int(training_settings["embedding_dim"]),
        epochs=int(retrieval_settings["epochs"]),
        batch_size=int(retrieval_settings["batch_size"]),
        learning_rate=float(retrieval_settings["learning_rate"]),
        temperature=float(retrieval_settings["temperature"]),
        logq_alpha=float(retrieval_settings["logq_alpha"]),
        use_logq=bool(retrieval_settings["use_logq"]),
        max_train_pairs=(
            int(retrieval_settings["max_train_pairs"])
            if retrieval_settings.get("max_train_pairs") is not None
            else None
        ),
        seed=int(config["seed"]),
    )

    # 样本切分与模型配置使用同一个 logq_alpha，确保 manifest 描述的就是实际采样分布。
    examples = build_retrieval_examples(
        impressions=impressions,
        train_end=pd.Timestamp(training_settings["train_end"]),
        validation_end=pd.Timestamp(training_settings["validation_end"]),
        positive_column=str(retrieval_settings["positive_column"]),
        logq_alpha=train_config.logq_alpha,
    )
    trained = train_two_tower(
        examples,
        all_user_ids=users["user_id"],
        all_item_ids=items["item_id"],
        config=train_config,
    )
    metrics = evaluate_retrieval(
        trained,
        examples.validation,
        ks=tuple(int(value) for value in retrieval_settings["evaluation_ks"]),
    )
    # 行数和 loss history 不是最终业务指标，但对诊断“样本骤减/训练未收敛”非常关键。
    metrics["pairs"] = {"train": len(examples.train), "validation": len(examples.validation)}
    metrics["training_history"] = trained.history

    artifact_dir = Path(str(retrieval_settings.get("artifact_dir", "artifacts/retrieval")))
    hnsw_settings = retrieval_settings.get("hnsw")
    hnsw_config = (
        HNSWConfig(
            m=int(hnsw_settings["m"]),
            ef_construction=int(hnsw_settings["ef_construction"]),
            ef_search=int(hnsw_settings["ef_search"]),
            random_seed=int(config["seed"]),
        )
        if hnsw_settings and hnsw_settings.get("enabled", True)
        else None
    )
    return save_retrieval_artifacts(
        trained,
        metrics,
        train_config,
        artifact_dir,
        hnsw_config=hnsw_config,
        hnsw_top_k=int(hnsw_settings.get("benchmark_k", 100)) if hnsw_settings else 100,
        hnsw_query_count=(
            int(hnsw_settings.get("benchmark_queries", 100)) if hnsw_settings else 100
        ),
    )
