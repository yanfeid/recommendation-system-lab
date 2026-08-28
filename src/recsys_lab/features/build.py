"""构造 point-in-time 正确的训练样本与聚合特征。

核心原则：一条发生在时间 t 的样本，只能看到 t 之前已经可用的信息。随机切分、用最终
状态回填历史特征、按 ingest time 错切窗口，都会造成未来信息泄漏和虚假的离线提升。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TimeSplit:
    """按事件时间定义 train/validation/test 边界和标签等待期。"""

    train_end: pd.Timestamp
    validation_end: pd.Timestamp
    label_maturity_days: int = 3


def deduplicate_events(events: pd.DataFrame) -> pd.DataFrame:
    """用稳定业务键折叠传输重试，并保留最早到达的一条。

    不能只按 ``event_id`` 去重，因为重试会分配新 event_id；也不能只按 request/item 去重，
    因为同一商品可以先 impression、再 click、再 purchase。
    """
    keys = ["request_id", "user_id", "item_id", "event_type", "event_ts"]
    # 先按 ingest_ts 排序，keep=first 才有明确且可复现的语义。
    return events.sort_values("ingest_ts").drop_duplicates(keys, keep="first")


def build_training_examples(
    impressions: pd.DataFrame,
    items: pd.DataFrame,
    merchants: pd.DataFrame,
    users: pd.DataFrame,
    transactions: pd.DataFrame,
    split: TimeSplit,
) -> pd.DataFrame:
    """把每个曝光位置构造成一条精排样本。

    一条样本对应“当时系统有机会推荐的商品”，未曝光商品不能直接当作可靠负样本。实体表
    使用 many-to-one 校验连接，避免重复维表行把样本数量悄悄放大。
    """
    # copy 避免在调用者持有的原始曝光表上原地添加训练列。
    frame = impressions.copy()
    frame["event_ts"] = pd.to_datetime(frame["event_ts"], utc=True)
    train_end = _utc(split.train_end)
    validation_end = _utc(split.validation_end)
    maturity = pd.Timedelta(days=split.label_maturity_days)
    # 严格按 event_ts 切分，而不是随机切分同一用户跨时间的行为。
    frame["split"] = np.select(
        [frame["event_ts"] < train_end, frame["event_ts"] < validation_end],
        ["train", "validation"],
        default="test",
    )
    # extraction_time 模拟“在这个时刻跑数仓任务”；尚未走完观察窗口的标签不可用于训练。
    extraction_time = validation_end + maturity
    frame["label_is_mature"] = frame["event_ts"] + maturity <= extraction_time

    # 只选择明确允许的列，防止维表中新增的未来字段被自动带入训练样本。
    item_columns = [
        "item_id",
        "category",
        "price_usd",
        "quality_score",
        "popularity_prior",
        "available_from",
        "inventory",
        "is_cold_start",
    ]
    frame = frame.merge(items[item_columns], on="item_id", how="left", validate="many_to_one")
    frame = frame.merge(
        merchants[["merchant_id", "margin_rate", "risk_band"]],
        on="merchant_id",
        how="left",
        validate="many_to_one",
    )
    frame = frame.merge(
        users[
            ["user_id", "preferred_category", "price_affinity", "activity_segment", "risk_score"]
        ],
        on="user_id",
        how="left",
        validate="many_to_one",
    )
    # 交叉特征表达 user-item 关系；单看用户或单看商品都无法得到“是否匹配”。
    frame["category_match"] = (frame["category"] == frame["preferred_category"]).astype("int8")
    # log1p 压缩长尾价格/热度，同时能安全处理 0。
    frame["log_price"] = np.log1p(frame["price_usd"])
    frame["log_popularity"] = np.log1p(frame["popularity_prior"])
    frame["position_discount"] = 1 / np.log2(frame["position"] + 1)
    # IPS 尝试抵消旧策略曝光偏差。两次裁剪分别避免除零和极端方差；阈值必须作为实验参数记录。
    frame["inverse_propensity_weight"] = (1 / frame["propensity"].clip(lower=0.01)).clip(upper=20)
    frame["label_click"] = frame["was_clicked"].astype("int8")
    frame["label_conversion"] = frame["was_purchased"].astype("int8")

    # 支付表提供精排的收益和风险目标。生产中还需要按 as-of 时间重新计算 final_status。
    tx = transactions[["request_id", "item_id", "margin_usd", "final_status"]].copy()
    tx["label_risk"] = tx["final_status"].isin(["refunded", "chargeback"]).astype("int8")
    frame = frame.merge(tx, on=["request_id", "item_id"], how="left")
    frame["label_margin"] = frame["margin_usd"].fillna(0.0)
    frame["label_risk"] = frame["label_risk"].fillna(0).astype("int8")
    return frame


def temporal_user_features(events: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """只聚合 ``as_of`` 之前的事件，产生用户离线快照。

    使用严格小于而不是小于等于，避免同一时刻的目标事件进入自己的历史特征。先去重和
    过滤 bot，确保 transport retry 或异常流量不会放大计数。
    """
    as_of = _utc(as_of)
    clean = deduplicate_events(events)
    clean["event_ts"] = pd.to_datetime(clean["event_ts"], utc=True)
    clean = clean[(clean["event_ts"] < as_of) & (~clean["is_bot"].fillna(False))]
    # pivot 将事件长表变成模型可读取的 user-level 计数特征。
    piv = (
        clean.assign(value=1)
        .pivot_table(
            index="user_id", columns="event_type", values="value", aggfunc="sum", fill_value=0
        )
        .add_prefix("user_lifetime_")
        .reset_index()
    )
    # recency 往往比 lifetime count 更能表达短期活跃度。
    last = clean.groupby("user_id", as_index=False)["event_ts"].max()
    last["user_recency_hours"] = (as_of - last["event_ts"]).dt.total_seconds() / 3600
    return piv.merge(last[["user_id", "user_recency_hours"]], on="user_id", how="left")


def _utc(value: pd.Timestamp) -> pd.Timestamp:
    """把有/无时区的输入都规范为 UTC，避免 naive/aware datetime 比较报错。"""
    parsed = pd.Timestamp(value)
    return parsed.tz_localize("UTC") if parsed.tzinfo is None else parsed.tz_convert("UTC")
