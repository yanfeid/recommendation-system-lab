"""多目标精排 baseline 与可审计的业务效用函数。

推荐不是单一 CTR 问题：点击、购买、收益和风险的标签密度、时间尺度和业务方向都不同。
本模块先用每目标一个树模型验证数据闭环，再升级到 PLE/ESMM；不要在数据未验证前直接堆
复杂深度模型，否则很难区分“架构提升”和“样本泄漏”。
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

DEFAULT_FEATURES = [
    # item 特征
    "log_price",
    "quality_score",
    "log_popularity",
    # user-item 交叉与 user 特征
    "category_match",
    "price_affinity",
    "risk_score",
    # logging context：能提升拟合，但评估时必须检查模型是否过度依赖旧位置/策略。
    "position_discount",
    "propensity",
]


@dataclass
class MultiObjectiveRanker:
    """共享输入特征、分别拟合 CTR/CVR/risk/margin 的本地 baseline。

    它不是 PLE：PLE 会在神经网络中学习 shared/task-specific experts。这里保持同一特征协议
    和多 head 输出协议，让后续替换模型时不用改校准、效用和重排层。
    """

    features: list[str] = field(default_factory=lambda: list(DEFAULT_FEATURES))
    seed: int = 42
    models: dict[str, object] = field(default_factory=dict)
    constants: dict[str, float] = field(default_factory=dict)

    def fit(
        self, frame: pd.DataFrame, sample_weight: Iterable[float] | None = None
    ) -> MultiObjectiveRanker:
        """拟合三个分类目标和一个连续收益目标。

        Args:
            frame: 已完成 point-in-time join 的曝光级样本。
            sample_weight: 通常为截断后的 IPS 权重，用于缓解旧曝光策略偏差。
        """
        # 所有 head 使用完全相同的特征顺序；线上构造时必须复用这一协议。
        x = frame[self.features].fillna(0.0)
        weights = None if sample_weight is None else np.asarray(list(sample_weight), dtype=float)
        for target in ("click", "conversion", "risk"):
            y = frame[f"label_{target}"].to_numpy()
            # 小切片可能完全没有正例。模型会报错，所以退化为常数预测并显式记录。
            if np.unique(y).size < 2:
                self.constants[target] = float(y.mean()) if len(y) else 0.0
                continue
            # 树模型能快速发现数据流是否有效，且无需先做复杂类别 embedding。
            model = HistGradientBoostingClassifier(
                learning_rate=0.08, max_iter=80, max_leaf_nodes=31, random_state=self.seed
            )
            model.fit(x, y, sample_weight=weights)
            self.models[target] = model
        # margin 是连续值，不能误用分类器；负预测在 serving 前裁为 0。
        margin = frame["label_margin"].to_numpy(dtype=float)
        if len(margin) and np.std(margin) > 1e-9:
            model = HistGradientBoostingRegressor(
                learning_rate=0.08, max_iter=80, max_leaf_nodes=31, random_state=self.seed
            )
            model.fit(x, margin, sample_weight=weights)
            self.models["margin"] = model
        else:
            self.constants["margin"] = float(margin.mean()) if len(margin) else 0.0
        return self

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        """保持多目标输出 schema 稳定，即使某个 head 退化为常数。"""
        x = frame[self.features].fillna(0.0)
        result = pd.DataFrame(index=frame.index)
        for target in ("click", "conversion", "risk"):
            if target in self.models:
                result[f"p_{target}"] = self.models[target].predict_proba(x)[:, 1]
            else:
                result[f"p_{target}"] = self.constants.get(target, 0.0)
        if "margin" in self.models:
            result["expected_margin"] = np.clip(self.models["margin"].predict(x), 0, None)
        else:
            result["expected_margin"] = self.constants.get("margin", 0.0)
        return result


def composite_utility(predictions: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """把校准后的多目标预测组合成业务效用。

    权重属于策略配置而非模型参数，必须单独版本化并写入曝光日志。这样业务改变风险偏好时
    不必重训模型，也能离线重放“如果使用另一组权重会怎样”。
    """
    # 用稳健的 P95 把美元收益压到近似 0..1，避免其量纲直接淹没概率目标。
    margin_scale = max(float(predictions["expected_margin"].quantile(0.95)), 1e-6)
    return (
        weights.get("click", 0.0) * predictions["p_click"]
        + weights.get("conversion", 0.0) * predictions["p_conversion"]
        + weights.get("margin", 0.0) * (predictions["expected_margin"] / margin_scale).clip(0, 1)
        + weights.get("risk", 0.0) * predictions["p_risk"]
    )
