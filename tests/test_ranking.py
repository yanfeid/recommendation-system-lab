"""重排测试：证明硬风险过滤和商家 cap 不会被高 utility 绕过。"""

import pandas as pd

from recsys_lab.ranking.rerank import RerankPolicy, constrained_rerank


def test_reranker_enforces_caps_and_filters_risk():
    """风险过高的 d 必须删除，同商家 m1 最多保留一个商品。"""
    frame = pd.DataFrame(
        {
            "item_id": ["a", "b", "c", "d"],
            "merchant_id": ["m1", "m1", "m2", "m3"],
            "category": ["x", "x", "y", "z"],
            "utility": [1.0, 0.9, 0.8, 2.0],
            "p_risk": [0.1, 0.1, 0.1, 0.9],
            "is_cold_start": [False, False, False, False],
        }
    )
    # d 的 utility 最高但风险 0.9；b 合规但与 a 同属 m1，二者只能选一个。
    result = constrained_rerank(
        frame, RerankPolicy(top_k=3, merchant_cap=1, max_risk=0.35, exploration_slots=0)
    )
    # 若未来重构先按 utility 截断再过滤，这两个断言会立即暴露策略回归。
    assert set(result["item_id"]) == {"a", "c"}
    assert result["merchant_id"].value_counts().max() == 1
