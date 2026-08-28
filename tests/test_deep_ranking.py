"""深度精排结构测试：保护 DIN/SIM 空历史、ESMM 公式和多任务输出范围。"""

import torch

from recsys_lab.ranking.deep_model import CommerceDeepRanker, DeepRankerConfig, DINAttention


def test_din_empty_history_returns_zero_without_nan():
    """新用户没有历史时，DIN 应输出零兴趣向量而不是 NaN 或随机均值。"""
    attention = DINAttention(embedding_dim=4)
    query = torch.randn(2, 4)
    history = torch.randn(2, 3, 4)
    mask = torch.zeros(2, 3, dtype=torch.bool)

    result = attention(query, history, mask)

    assert torch.isfinite(result).all()
    assert torch.equal(result, torch.zeros_like(result))


def test_full_ranker_outputs_esmm_probability_identity():
    """完整模型必须同时返回四目标，且 pCTCVR 严格等于 pCTR×pCVR。"""
    model = CommerceDeepRanker(
        DeepRankerConfig(
            num_users=5,
            num_items=8,
            num_categories=4,
            num_merchants=4,
            dense_dim=6,
            embedding_dim=4,
            hidden_dim=8,
            sim_top_k=2,
            dropout=0.0,
        )
    )
    batch = {
        "user": torch.tensor([1, 2]),
        "item": torch.tensor([3, 4]),
        "category": torch.tensor([1, 2]),
        "merchant": torch.tensor([1, 2]),
        "short_history": torch.tensor([[0, 1, 2], [0, 0, 0]]),
        "long_history": torch.tensor([[0, 1, 2, 3], [0, 0, 0, 0]]),
        "short_mask": torch.tensor([[False, True, True], [False, False, False]]),
        "long_mask": torch.tensor([[False, True, True, True], [False, False, False, False]]),
        "dense": torch.zeros(2, 6),
    }

    outputs = model(batch)

    assert torch.allclose(outputs["p_ctcvr"], outputs["p_ctr"] * outputs["p_cvr_given_click"])
    assert ((outputs["p_ctcvr"] >= 0) & (outputs["p_ctcvr"] <= 1)).all()
    assert (outputs["expected_margin_normalized"] >= 0).all()
