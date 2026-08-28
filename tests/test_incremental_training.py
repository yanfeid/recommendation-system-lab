"""增量训练测试：窗口隔离、replay 与稳定 embedding row。"""

import numpy as np
import pandas as pd

from recsys_lab.pipelines.incremental_retrieval import build_incremental_examples
from recsys_lab.retrieval.training import (
    RetrievalExamples,
    RetrievalTrainingConfig,
    train_two_tower,
)


def test_incremental_window_separates_delta_replay_and_validation():
    impressions = pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u2", "u2"],
            "item_id": ["old", "replay", "delta", "future"],
            "event_ts": pd.to_datetime(
                ["2026-01-01", "2026-01-08", "2026-01-11", "2026-01-16"], utc=True
            ),
            "was_clicked": [True, True, True, True],
        }
    )
    examples, counts = build_incremental_examples(
        impressions,
        previous_cutoff=pd.Timestamp("2026-01-10"),
        cutoff=pd.Timestamp("2026-01-15"),
        validation_end=pd.Timestamp("2026-01-20"),
        replay_days=7,
    )

    assert set(examples.train["item_id"]) == {"replay", "delta"}
    assert set(examples.validation["item_id"]) == {"future"}
    assert counts["delta_pairs_before_dedup"] == 1
    assert np.isclose(sum(examples.item_probability.values()), 1.0)


def test_warm_start_appends_vocab_and_preserves_old_rows_before_finetune():
    base_examples = RetrievalExamples(
        train=pd.DataFrame({"user_id": ["u1"], "item_id": ["i1"]}),
        validation=pd.DataFrame(),
        item_probability={"i1": 1.0},
    )
    base = train_two_tower(
        base_examples,
        all_user_ids=["u1"],
        all_item_ids=["i1"],
        config=RetrievalTrainingConfig(embedding_dim=4, epochs=0, seed=7),
    )
    old_user = base.model.user.weight.detach().clone()
    old_item = base.model.item.weight.detach().clone()
    delta_examples = RetrievalExamples(
        train=pd.DataFrame({"user_id": ["u2"], "item_id": ["i2"]}),
        validation=pd.DataFrame(),
        item_probability={"i2": 1.0},
    )
    updated = train_two_tower(
        delta_examples,
        all_user_ids=["u2", "u1"],
        all_item_ids=["i2", "i1"],
        config=RetrievalTrainingConfig(embedding_dim=4, epochs=0, seed=11),
        initial=base,
    )

    assert updated.user_vocab.values == ("u1", "u2")
    assert updated.item_vocab.values == ("i1", "i2")
    assert np.allclose(updated.model.user.weight[1].detach().numpy(), old_user[1].numpy())
    assert np.allclose(updated.model.item.weight[1].detach().numpy(), old_item[1].numpy())
    assert updated.trained_user_ids == {"u1", "u2"}
