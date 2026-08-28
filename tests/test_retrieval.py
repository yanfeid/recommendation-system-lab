"""召回测试：保护多路去重、来源归因、余弦检索和 logQ 修正。"""

import numpy as np

from recsys_lab.retrieval.hnsw import HNSWConfig, benchmark_hnsw
from recsys_lab.retrieval.multichannel import Candidate, union_candidates
from recsys_lab.retrieval.two_tower import (
    BruteForceANN,
    in_batch_false_negative_mask,
    sampled_softmax_logq_correction,
)


def test_candidate_union_deduplicates_and_tracks_sources():
    """同一 item 被两路召回后只能留一行，但来源数必须保留为 2。"""
    result = union_candidates(
        {
            "tower": [Candidate("a", 0.9, "tower"), Candidate("b", 0.8, "tower")],
            "popular": [Candidate("a", 0.7, "popular")],
        },
        top_k=10,
    )
    assert result.iloc[0]["item_id"] == "a"
    assert result.iloc[0]["channel_count"] == 2


def test_ann_and_logq():
    """精确 ANN 应找最近向量；低采样概率 item 经 logQ 后分数应提高。"""
    # query 更接近 x 轴向量 a，所以 Top-1 必须是 a。
    index = BruteForceANN(["a", "b"], np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert index.search(np.array([0.9, 0.1]), 1)[0].item_id == "a"
    # -log(0.1) 为正，修正后分数大于原始 1.0。
    corrected = sampled_softmax_logq_correction(np.array([1.0]), np.array([0.1]))
    assert corrected[0] > 1.0


def test_false_negative_mask_protects_same_user_and_same_item():
    """同用户的另一正例、相同商品的另一列都不应被当成负例。"""
    mask = in_batch_false_negative_mask(
        user_indices=np.array([1, 1, 2]),
        positive_item_indices=np.array([10, 11, 10]),
    )

    # 0↔1 因同用户被 mask；0↔2 因同商品被 mask；对角线仍是监督正例。
    assert mask[0, 1] and mask[1, 0]
    assert mask[0, 2] and mask[2, 0]
    assert not np.diag(mask).any()


def test_hnsw_matches_exact_neighbors_on_tiny_index():
    """搜索宽度充分时，小索引的 HNSW Top-2 应与精确 cosine 完全一致。"""
    item_vectors = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [-1.0, 0.0]], dtype=np.float32)
    queries = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    _, metrics = benchmark_hnsw(
        item_ids=["a", "b", "c", "d"],
        item_embeddings=item_vectors,
        query_embeddings=queries,
        config=HNSWConfig(m=4, ef_construction=50, ef_search=50, random_seed=7),
        top_k=2,
    )

    assert metrics["index_recall_at_k"] == 1.0
    assert metrics["queries"] == 2
