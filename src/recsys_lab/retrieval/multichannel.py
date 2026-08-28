"""多路召回与候选合并。

双塔适合个性化主召回，但无法独自覆盖新品、热门兜底和短期共现意图。多路召回的价值在于
互补；每个候选必须保留来源，才能计算 incremental recall 并在线解释结果。
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Candidate:
    """单个召回通道返回的统一候选协议。"""

    item_id: str
    score: float
    channel: str


def popularity_candidates(
    items: pd.DataFrame, k: int, category: str | None = None
) -> list[Candidate]:
    """返回全局或品类热门候选，作为稳定、低延迟的兜底通道。

    除以通道最大热度只是本地示范的 0..1 归一化。生产中应该根据离线分位数或在线统计
    进行稳定归一化，避免一个爆款出现就改变所有候选的尺度。
    """
    pool = items if category is None else items[items["category"] == category]
    top = pool.nlargest(k, "popularity_prior")
    denom = max(float(top["popularity_prior"].max()), 1.0)
    return [
        Candidate(row.item_id, float(row.popularity_prior) / denom, "popular")
        for row in top.itertuples()
    ]


def content_candidates(
    items: pd.DataFrame, category: str, price_affinity: float, k: int
) -> list[Candidate]:
    """用类别、价格偏好和质量召回内容候选，帮助新品获得曝光。

    此处是可解释 baseline；后续可替换为标题/图片 embedding ANN，但保持 Candidate 接口不变。
    """
    pool = items[items["category"] == category].copy()
    if pool.empty:
        return []
    # 价格距离越大扣分越多，质量越高加分越多。
    price_norm = np.log1p(pool["price_usd"]) / np.log(2501)
    pool["score"] = 0.7 * pool["quality_score"] - 0.3 * (price_norm - price_affinity).abs()
    return [
        Candidate(row.item_id, float(row.score), "content")
        for row in pool.nlargest(k, "score").itertuples()
    ]


def cooccurrence_candidates(
    events: pd.DataFrame, seed_items: Iterable[str], k: int
) -> list[Candidate]:
    """从包含 seed item 的请求中寻找共同出现的商品。

    这是教学版 item-to-item。生产实现通常用 session 而非 request，增加时间衰减、行为权重、
    最小支持度和热门惩罚，并离线预计算邻接表。
    """
    seeds = set(seed_items)
    if not seeds:
        return []
    # 先找到出现过 seed 的上下文，再统计同上下文中的其他商品。
    sessions = events[events["item_id"].isin(seeds)]["request_id"].unique()
    candidates = events[events["request_id"].isin(sessions) & ~events["item_id"].isin(seeds)]
    counts = candidates.groupby("item_id").size().nlargest(k)
    denom = max(float(counts.max()) if len(counts) else 0.0, 1.0)
    return [
        Candidate(item_id, float(count) / denom, "cooccurrence")
        for item_id, count in counts.items()
    ]


def union_candidates(
    channels: Mapping[str, Iterable[Candidate]],
    channel_weights: dict[str, float] | None = None,
    top_k: int = 1000,
) -> pd.DataFrame:
    """对多路候选加权、去重，并保留完整来源。

    同一 item 被多路召回时，示例取最大分而不是求和，避免“通道数多”自动获得不受控优势；
    ``channel_count`` 仍可作为精排特征。生产中还应记录每路原始 rank、score 和版本。
    """
    channel_weights = channel_weights or {}
    rows = []
    # 先拉平成一行一个 channel-item，便于统一聚合。
    for name, candidates in channels.items():
        for candidate in candidates:
            rows.append(
                {
                    "item_id": candidate.item_id,
                    "weighted_score": candidate.score * channel_weights.get(name, 1.0),
                    "channel": name,
                }
            )
    if not rows:
        # 返回固定列的空表，调用方不需要为“所有通道为空”处理 schema 差异。
        return pd.DataFrame(columns=["item_id", "retrieval_score", "channels", "channel_count"])
    frame = pd.DataFrame(rows)
    return (
        frame.groupby("item_id", as_index=False)
        .agg(
            retrieval_score=("weighted_score", "max"),
            channels=("channel", lambda values: ",".join(sorted(set(values)))),
            channel_count=("channel", "nunique"),
        )
        .sort_values(["retrieval_score", "channel_count"], ascending=False)
        .head(top_k)
        .reset_index(drop=True)
    )
