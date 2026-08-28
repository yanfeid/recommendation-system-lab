"""执行模型之外的硬约束、多样性与探索策略。

精排分数只代表逐 item 效用，无法保证整个 slate 的商家集中度、类别覆盖、风险阈值或新品
探索。把这些规则放在独立重排层，才能审计每条规则、快速调参并在事故时单独回滚。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RerankPolicy:
    """一份可版本化、可写入曝光日志的 slate 策略。"""

    top_k: int = 20
    merchant_cap: int = 3
    category_cap: int = 6
    diversity_lambda: float = 0.2
    exploration_slots: int = 1
    max_risk: float = 0.35


def constrained_rerank(candidates: pd.DataFrame, policy: RerankPolicy) -> pd.DataFrame:
    """贪心选择满足 cap 的候选，并奖励品类新颖性和冷启动探索。

    贪心不是全局最优，但复杂度低、行为可解释，适合先建立正确的策略边界。候选规模为
    1000 时若约束更复杂，可升级成 beam search、整数规划或学习式 reranker。
    """
    # 在任何过滤前先检查 schema，避免缺列被误解释成“没有候选”。
    required = {"item_id", "merchant_id", "category", "utility", "p_risk"}
    missing = required - set(candidates.columns)
    if missing:
        raise ValueError(f"missing rerank columns: {sorted(missing)}")
    # 风险是硬约束：超阈值商品即使 utility 再高也不能进入后续竞争。
    pool = candidates[candidates["p_risk"] <= policy.max_risk].copy()
    pool = pool.drop_duplicates("item_id").reset_index(drop=True)
    merchant_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    selected: list[int] = []

    # 每轮选择当前最优的可行 item，直到填满或没有任何候选满足约束。
    while len(selected) < policy.top_k:
        best_index = None
        best_score = -np.inf
        for index, row in pool.iterrows():
            if index in selected:
                continue
            if merchant_counts[row["merchant_id"]] >= policy.merchant_cap:
                continue
            if category_counts[row["category"]] >= policy.category_cap:
                continue
            # 同品类出现越多，novelty bonus 越小，从而鼓励 slate 级覆盖。
            novelty = 1.0 / (1.0 + category_counts[row["category"]])
            score = float(row["utility"]) + policy.diversity_lambda * novelty
            if score > best_score:
                best_index, best_score = index, score
        if best_index is None:
            break
        selected.append(best_index)
        merchant_counts[pool.loc[best_index, "merchant_id"]] += 1
        category_counts[pool.loc[best_index, "category"]] += 1

    result = pool.loc[selected].copy()
    # 用固定槽位做可控探索，而不是给所有新品无上限加分。生产中要记录 exploration flag
    # 和选择 propensity，未来才能做无偏评估。
    if policy.exploration_slots and "is_cold_start" in pool.columns and len(result):
        unexplored = pool[pool["is_cold_start"] & ~pool.index.isin(selected)].nlargest(
            policy.exploration_slots, "utility"
        )
        slots = min(policy.exploration_slots, len(unexplored), len(result))
        if slots:
            result = pd.concat([result.iloc[:-slots], unexplored.iloc[:slots]], ignore_index=True)
    result.insert(0, "rank", np.arange(1, len(result) + 1))
    return result.reset_index(drop=True)
