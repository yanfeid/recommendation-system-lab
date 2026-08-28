"""读取实验配置。

配置放在 YAML 而不是写死在代码中，是为了让同一份实现可以切换本机小数据与 15M 商品
规模，并让每次实验的参数能够和模型版本一起归档。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """读取 YAML 配置并保留其层级结构。

    Args:
        path: 配置文件路径，例如 ``configs/local.yaml``。

    Notes:
        这里故意不静默补关键默认值。生产训练中，缺失参数应该尽早失败；后续可以用
        Pydantic 为字段增加类型、范围和跨字段约束。
    """
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)
