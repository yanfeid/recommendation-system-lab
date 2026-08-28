"""双塔训练闭环测试：保护时间切分、logQ 口径、向量导出与 coverage。"""

import numpy as np
import pandas as pd

from recsys_lab.retrieval.training import (
    RetrievalTrainingConfig,
    build_retrieval_examples,
    evaluate_retrieval,
    export_embeddings,
    train_two_tower,
)


def retrieval_impressions() -> pd.DataFrame:
    """构造跨越 train/validation 边界的极小正反馈表。"""
    return pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u2", "u2", "u3", "u3"],
            "item_id": ["i1", "i2", "i2", "i3", "i3", "i4"],
            "event_ts": pd.to_datetime(
                [
                    "2026-01-01",
                    "2026-01-02",
                    "2026-01-03",
                    "2026-01-06",
                    "2026-01-07",
                    "2026-01-12",
                ],
                utc=True,
            ),
            "was_clicked": [True, True, True, True, True, True],
        }
    )


def test_examples_use_train_only_for_sampling_probability():
    """validation 商品不能进入训练 logQ 分布，防止评估信息泄漏。"""
    examples = build_retrieval_examples(
        retrieval_impressions(),
        train_end=pd.Timestamp("2026-01-05"),
        validation_end=pd.Timestamp("2026-01-10"),
        logq_alpha=0.75,
    )

    assert set(examples.train["item_id"]) == {"i1", "i2"}
    assert set(examples.validation["item_id"]) == {"i3"}
    assert "i3" not in examples.item_probability
    assert np.isclose(sum(examples.item_probability.values()), 1.0)


def test_train_export_and_evaluate_shapes():
    """一轮训练应产生有限 loss、单位范数向量以及显式 cold-user coverage。"""
    examples = build_retrieval_examples(
        retrieval_impressions(),
        train_end=pd.Timestamp("2026-01-05"),
        validation_end=pd.Timestamp("2026-01-10"),
    )
    trained = train_two_tower(
        examples,
        all_user_ids=["u1", "u2", "u3"],
        all_item_ids=["i1", "i2", "i3", "i4"],
        config=RetrievalTrainingConfig(
            embedding_dim=4,
            epochs=1,
            batch_size=3,
            learning_rate=0.01,
            max_train_pairs=None,
            seed=11,
        ),
    )
    user_vectors, item_vectors = export_embeddings(trained)
    metrics = evaluate_retrieval(trained, examples.validation, ks=(1, 3))

    assert user_vectors.shape == (3, 4)
    assert item_vectors.shape == (4, 4)
    assert np.allclose(np.linalg.norm(item_vectors, axis=1), 1.0, atol=1e-5)
    assert np.isfinite(trained.history[0]["loss"])
    # u3 在 validation 有行为但训练期没有正反馈，ID-only tower 无法可靠服务它。
    assert metrics["user_coverage"] == 0.5
