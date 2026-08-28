"""序列样本测试：目标时刻及未来点击绝不能进入自己的历史。"""

import pandas as pd

from recsys_lab.ranking.sequence_data import build_ranking_sequence_data


def test_point_in_time_history_excludes_equal_timestamp_and_future():
    """Jan-2 目标只能看到 Jan-1；Jan-4 目标可以看到 Jan-1/Jan-2。"""
    impressions = pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u1"],
            "item_id": ["i1", "i2", "i3"],
            "event_ts": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-04"], utc=True),
            "was_clicked": [True, True, True],
        }
    )
    examples = pd.DataFrame(
        {
            "request_id": ["r1", "r2"],
            "user_id": ["u1", "u1"],
            "item_id": ["i2", "i3"],
            "merchant_id": ["m1", "m1"],
            "category": ["c1", "c1"],
            "surface": ["home", "home"],
            "is_cold_start": [False, False],
            "event_ts": pd.to_datetime(["2026-01-02", "2026-01-04"], utc=True),
            "split": ["train", "validation"],
            "label_is_mature": [True, True],
            "label_click": [1, 1],
            "label_conversion": [0, 0],
            "label_margin": [0.0, 0.0],
            "label_risk": [0, 0],
            "log_price": [1.0, 1.0],
            "quality_score": [0.8, 0.8],
            "log_popularity": [2.0, 2.0],
            "category_match": [1, 1],
            "price_affinity": [0.5, 0.5],
            "risk_score": [0.1, 0.1],
        }
    )
    users = pd.DataFrame({"user_id": ["u1"]})
    items = pd.DataFrame({"item_id": ["i1", "i2", "i3"], "category": ["c1"] * 3})
    merchants = pd.DataFrame({"merchant_id": ["m1"]})

    data = build_ranking_sequence_data(
        examples,
        impressions,
        users,
        items,
        merchants,
        short_history_length=3,
        long_history_length=3,
        max_train_rows=None,
        max_validation_rows=None,
    )
    item_lookup = data.vocabularies.items.mapping()

    assert data.train.features["short_history"][0].tolist() == [0, 0, item_lookup["i1"]]
    assert data.validation.features["short_history"][0].tolist() == [
        0,
        item_lookup["i1"],
        item_lookup["i2"],
    ]
