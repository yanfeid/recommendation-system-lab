"""把排序分数校准为可解释概率。

AUC 只关心相对顺序；pCVR=0.30 是否真的约等于 30% 需要独立校准。业务效用、收入预测和
风险阈值依赖绝对概率，因此 calibrator 必须和模型一样训练、评估、版本化并监控漂移。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression


@dataclass
class GroupedIsotonicCalibrator:
    """数据足够时按 surface 分组做 isotonic，否则回退全局模型。

    Isotonic 不假设固定函数形状，只约束单调，适合大样本；小组上容易过拟合，所以设置
    ``min_group_size``。真实上线还应检查每组正例数，而不只是总行数。
    """

    min_group_size: int = 500
    global_model: IsotonicRegression = field(
        default_factory=lambda: IsotonicRegression(out_of_bounds="clip")
    )
    group_models: dict[str, IsotonicRegression] = field(default_factory=dict)

    def fit(self, scores: np.ndarray, labels: np.ndarray, groups: pd.Series | None = None):
        """先拟合全局兜底，再为数据充分且有正负例的组拟合专属模型。"""
        scores = np.asarray(scores, dtype=float)
        labels = np.asarray(labels, dtype=float)
        # 全局模型保证未知/稀疏 group 在 serving 时仍有结果。
        self.global_model.fit(scores, labels)
        if groups is not None:
            group_values = pd.Series(groups).reset_index(drop=True)
            for group in group_values.dropna().unique():
                mask = group_values.to_numpy() == group
                if mask.sum() >= self.min_group_size and np.unique(labels[mask]).size > 1:
                    model = IsotonicRegression(out_of_bounds="clip")
                    model.fit(scores[mask], labels[mask])
                    self.group_models[str(group)] = model
        return self

    def predict(self, scores: np.ndarray, groups: pd.Series | None = None) -> np.ndarray:
        """先做全局预测，再用已知 group 的模型覆盖相应位置。"""
        scores = np.asarray(scores, dtype=float)
        calibrated = self.global_model.predict(scores)
        if groups is not None:
            group_values = pd.Series(groups).reset_index(drop=True)
            for group, model in self.group_models.items():
                mask = group_values.astype(str).to_numpy() == group
                # 在线一个 request 只属于一个 surface；其他已训练 group 的 mask 会为空。
                # sklearn 不接受空数组，所以只在当前 batch 真有该组时调用专属模型。
                if mask.any():
                    calibrated[mask] = model.predict(scores[mask])
        return calibrated
