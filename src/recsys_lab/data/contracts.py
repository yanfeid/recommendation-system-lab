"""数据契约与最小质量检查。

推荐系统最危险的故障常常不是代码报错，而是上游表悄悄换字段或主键开始重复，模型仍能
训练却学习了错误分布。契约把每张表最不能被破坏的假设变成可执行检查。
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class TableContract:
    """一张表最基础的不可变约束。

    生产版本还应加入数据类型、数值范围、外键完整性和分布漂移；这里先保留能解释核心
    问题的最小集合。
    """

    primary_key: tuple[str, ...]
    required: tuple[str, ...]
    event_time: str | None = None


CONTRACTS: dict[str, TableContract] = {
    "users": TableContract(
        primary_key=("user_id",),
        required=("user_id", "market", "signup_ts", "preferred_category"),
    ),
    "merchants": TableContract(
        primary_key=("merchant_id",),
        required=("merchant_id", "market", "quality_score", "risk_band"),
    ),
    "items": TableContract(
        primary_key=("item_id",),
        required=("item_id", "merchant_id", "category", "price_usd", "available_from"),
    ),
    "impressions": TableContract(
        primary_key=("request_id", "position"),
        required=("request_id", "user_id", "item_id", "event_ts", "position", "propensity"),
        event_time="event_ts",
    ),
    "events": TableContract(
        primary_key=("event_id",),
        required=("event_id", "request_id", "user_id", "item_id", "event_type", "event_ts"),
        event_time="event_ts",
    ),
    "transactions": TableContract(
        primary_key=("transaction_id",),
        required=("transaction_id", "request_id", "user_id", "item_id", "authorized_ts"),
        event_time="authorized_ts",
    ),
}


def validate_table(name: str, frame: pd.DataFrame) -> list[str]:
    """检查单表并返回全部错误；空列表代表通过。

    不在第一处错误直接抛异常，是为了让一次运行暴露所有问题，减少反复修复和重跑。
    真正发布数据时，调用方应在返回列表非空时阻断发布。
    """
    contract = CONTRACTS[name]
    errors: list[str] = []

    # 缺少列时，后面的主键和空值检查无法安全执行，所以提前返回。
    missing = set(contract.required) - set(frame.columns)
    if missing:
        errors.append(f"missing columns: {sorted(missing)}")
        return errors
    # 业务主键不一定是单个数据库 ID；曝光的自然键是 request + position。
    duplicate_count = int(frame.duplicated(list(contract.primary_key)).sum())
    if duplicate_count:
        errors.append(f"duplicate primary keys: {duplicate_count}")
    # 只禁止 required 字段为空；商品标题等非关键字段允许保留脏数据供练习。
    null_counts = frame[list(contract.required)].isna().sum()
    bad_nulls = {key: int(value) for key, value in null_counts.items() if value}
    if bad_nulls:
        errors.append(f"null required values: {bad_nulls}")
    if contract.event_time:
        # utc=True 消除本地时区歧义，防止时间窗口比较时出现隐蔽穿越。
        parsed = pd.to_datetime(frame[contract.event_time], errors="coerce", utc=True)
        if parsed.isna().any():
            errors.append(
                f"invalid timestamps in {contract.event_time}: {int(parsed.isna().sum())}"
            )
    return errors


def validate_all(tables: dict[str, pd.DataFrame]) -> dict[str, list[str]]:
    """检查所有已经登记的数据表，忽略未登记的临时中间表。"""
    return {
        name: validate_table(name, frame) for name, frame in tables.items() if name in CONTRACTS
    }


def assert_columns(frame: pd.DataFrame, columns: Iterable[str]) -> None:
    """在算法入口快速验证输入列，提供比深层 ``KeyError`` 更清晰的错误。"""
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
