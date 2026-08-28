"""推荐系统离线指标的最小、可读实现。

召回阶段关心“相关商品是否进入候选集”，精排阶段还关心“相关商品是否排在前面”，概率
任务则需要检查“预测值是否等于真实发生率”。三个问题不能只用一个 AUC 回答。
"""

from __future__ import annotations

import numpy as np


def recall_at_k(relevant: set[str], ranked: list[str], k: int) -> float:
    """计算相关集合中有多少比例被 Top-K 找回。

    没有相关 item 的请求返回 0；做全局报表时也应单独报告这类请求占比，避免口径歧义。
    """
    if not relevant:
        return 0.0
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def ndcg_at_k(relevance: list[float], k: int) -> float:
    """计算 NDCG@K：奖励高相关结果靠前，并用理想排序归一化到 0..1。"""
    values = np.asarray(relevance[:k], dtype=float)
    if not len(values):
        return 0.0
    # rank 从 1 开始，log2(rank + 1) 避免第一位除以 log2(1)=0。
    discounts = 1 / np.log2(np.arange(2, len(values) + 2))
    dcg = float(np.sum((np.power(2, values) - 1) * discounts))
    ideal = np.sort(values)[::-1]
    idcg = float(np.sum((np.power(2, ideal) - 1) * discounts))
    return dcg / idcg if idcg else 0.0


def expected_calibration_error(
    labels: np.ndarray, probabilities: np.ndarray, bins: int = 10
) -> float:
    """计算 Expected Calibration Error。

    先将预测概率分桶，再对每桶比较平均预测值与真实正例率，最后按桶样本占比加权。
    ECE 依赖分桶数，生产报告还应同时展示 reliability diagram 和 Brier score。
    """
    labels = np.asarray(labels, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    # 等宽分桶简单直观；极度稀疏任务也可对比等频分桶。
    edges = np.linspace(0, 1, bins + 1)
    bucket = np.clip(np.digitize(probabilities, edges[1:-1]), 0, bins - 1)
    error = 0.0
    for index in range(bins):
        mask = bucket == index
        if mask.any():
            error += mask.mean() * abs(labels[mask].mean() - probabilities[mask].mean())
    return float(error)
