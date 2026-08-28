"""校准器测试：在线单 surface batch 不应触发其他 group 的空数组错误。"""

import numpy as np
import pandas as pd

from recsys_lab.ranking.calibration import GroupedIsotonicCalibrator


def test_group_calibrator_skips_groups_absent_from_serving_batch():
    """训练含 home/search，预测只有 home 时仍应正常使用 home 模型。"""
    scores = np.linspace(0.01, 0.99, 20)
    labels = np.array([0] * 8 + [1] * 2 + [0] * 7 + [1] * 3)
    groups = pd.Series(["home"] * 10 + ["search"] * 10)
    calibrator = GroupedIsotonicCalibrator(min_group_size=5).fit(scores, labels, groups)

    result = calibrator.predict(np.array([0.2, 0.8]), pd.Series(["home", "home"]))

    assert result.shape == (2,)
    assert np.isfinite(result).all()
