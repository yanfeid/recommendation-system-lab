"""数据生成器测试：保护可复现性、规模公式和最小契约。"""

import pandas as pd

from recsys_lab.data.contracts import validate_all
from recsys_lab.data.generate import SyntheticCommerceGenerator


def tiny_config():
    """使用很小的数据量，让单元测试快速且不依赖本地生成目录。"""
    return {
        "seed": 7,
        "scale": {
            "users": 30,
            "merchants": 8,
            "items": 100,
            "days": 5,
            "impressions": 60,
            "slate_size": 5,
        },
        "data": {
            "start_date": "2026-01-01",
            "markets": ["US", "GB"],
            "duplicate_rate": 0.02,
            "late_event_rate": 0.1,
            "missing_rate": 0.0,
            "bot_rate": 0.01,
            "refund_rate": 0.04,
            "chargeback_rate": 0.01,
            "cold_item_rate": 0.1,
        },
    }


def test_generator_is_deterministic_and_contract_valid():
    """同 seed 必须同结果，生成的每张正式表必须通过契约。"""
    # 两个全新 generator 从同一 seed 起步，应生成完全相同的用户表。
    first = SyntheticCommerceGenerator(tiny_config()).generate()
    second = SyntheticCommerceGenerator(tiny_config()).generate()
    pd.testing.assert_frame_equal(first["users"], second["users"])
    # 任一表有主键重复、必填空值或非法时间戳都会让测试失败。
    assert all(not errors for errors in validate_all(first).values())
    # 60 个 request × 5 个位置 = 300 条曝光，保护“一样本一位置”的粒度。
    assert len(first["impressions"]) == 300
    # 点击并非独立随机表，它应当出现在由曝光展开的事件漏斗里。
    assert {"impression", "click"}.issubset(set(first["events"]["event_type"]))
