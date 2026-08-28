"""可在本机 replay 的事件时间实时特征处理器。

生产版通常运行在 Flink/Beam/Kafka Streams，并把状态放在 RocksDB/远程 feature store。本模块
保留相同语义：按 ingest 顺序接收、按 event time 计算、business-key 去重、watermark 丢弃
过迟事件、过滤 bot、限制状态 TTL，并为在线请求生成多个时间窗的实时计数。

最容易踩的坑是把“消息到达顺序”当成“用户行为顺序”。网络重试和移动端离线都会让二者
不同；因此 state 内部按 event_ts 排序，watermark 只决定是否还允许修正结果。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, ClassVar

import pandas as pd


@dataclass(frozen=True)
class StreamingConfig:
    """决定正确性、状态大小和修正延迟的流式参数。"""

    allowed_lateness_minutes: int = 120
    state_ttl_hours: int = 24
    max_events_per_user: int = 500

    def __post_init__(self) -> None:
        if self.allowed_lateness_minutes < 0:
            raise ValueError("allowed_lateness_minutes must be non-negative")
        if self.state_ttl_hours <= 0 or self.max_events_per_user <= 0:
            raise ValueError("state limits must be positive")


@dataclass
class StreamStats:
    """一条 replay 的质量计数，不能只记录成功吞吐。"""

    received: int = 0
    accepted: int = 0
    duplicate: int = 0
    too_late: int = 0
    bot: int = 0


class RealTimeFeatureProcessor:
    """小型 keyed-state processor，用于验证实时特征语义和故障处理。"""

    REQUIRED: ClassVar[frozenset[str]] = frozenset(
        {
            "request_id",
            "user_id",
            "item_id",
            "event_type",
            "event_ts",
            "ingest_ts",
        }
    )

    def __init__(self, config: StreamingConfig | None = None) -> None:
        self.config = config or StreamingConfig()
        self.stats = StreamStats()
        self.max_event_time: pd.Timestamp | None = None
        # 去重状态也必须有 TTL；无界 set 在常驻流任务中最终一定 OOM。
        self._seen: dict[tuple[str, ...], pd.Timestamp] = {}
        self._state: dict[str, list[dict[str, Any]]] = {}

    @property
    def watermark(self) -> pd.Timestamp | None:
        """当前事件时间 watermark；更早的新事件不再回写在线状态。"""
        if self.max_event_time is None:
            return None
        return self.max_event_time - pd.Timedelta(minutes=self.config.allowed_lateness_minutes)

    def process(self, events: pd.DataFrame) -> StreamStats:
        """按 ingest_ts 接收一个 micro-batch，并更新 keyed state。

        返回累计 stats，便于跨 micro-batch 监控 duplicate/late 比率。业务去重键故意不使用
        event_id，因为 transport retry 会生成新 event_id。
        """
        missing = self.REQUIRED - set(events.columns)
        if missing:
            raise ValueError(f"missing streaming columns: {sorted(missing)}")
        frame = events.copy()
        frame["event_ts"] = pd.to_datetime(frame["event_ts"], utc=True, errors="raise")
        frame["ingest_ts"] = pd.to_datetime(frame["ingest_ts"], utc=True, errors="raise")
        frame = frame.sort_values(["ingest_ts", "event_ts"], kind="stable")
        for row in frame.to_dict(orient="records"):
            self.stats.received += 1
            if bool(row.get("is_bot", False)):
                self.stats.bot += 1
                continue

            key = self._business_key(row)
            if key in self._seen:
                self.stats.duplicate += 1
                continue

            event_time = _utc(row["event_ts"])
            self._seen[key] = event_time
            if self.max_event_time is None or event_time > self.max_event_time:
                self.max_event_time = event_time
            if self.watermark is not None and event_time < self.watermark:
                self.stats.too_late += 1
                continue

            user_id = str(row["user_id"])
            record = {
                "event_ts": event_time,
                "ingest_ts": _utc(row["ingest_ts"]),
                "event_type": str(row["event_type"]),
                "item_id": str(row["item_id"]),
                "category": None if pd.isna(row.get("category")) else str(row.get("category")),
            }
            history = self._state.setdefault(user_id, [])
            history.append(record)
            # 允许 tolerance 内乱序到达，但下游 session/last-item 语义必须按 event time。
            history.sort(key=lambda value: value["event_ts"])
            self._trim_history(history)
            self.stats.accepted += 1
        # 每个 micro-batch 清一次，而不是每条消息全表扫描；真实引擎由 state backend 的 TTL
        # timer 分摊清理成本。
        self._trim_seen()
        return self.stats

    def features_for(self, user_id: str, as_of: pd.Timestamp | str) -> dict[str, Any]:
        """生成请求时点可见的实时特征，严格排除未来事件。"""
        request_time = _utc(as_of)
        history = [
            event
            for event in self._state.get(str(user_id), [])
            if request_time - pd.Timedelta(hours=self.config.state_ttl_hours)
            < event["event_ts"]
            < request_time
        ]
        windows = {"5m": 5 * 60, "1h": 60 * 60, "24h": 24 * 60 * 60}
        output: dict[str, Any] = {"user_id": str(user_id), "feature_as_of": request_time}
        for suffix, seconds in windows.items():
            boundary = request_time - pd.Timedelta(seconds=seconds)
            for event_type in ("impression", "click", "add_to_cart", "purchase"):
                output[f"rt_{event_type}_{suffix}"] = sum(
                    event["event_type"] == event_type and event["event_ts"] >= boundary
                    for event in history
                )
        if history:
            latest = history[-1]
            output.update(
                {
                    "rt_last_item_id": latest["item_id"],
                    "rt_last_category": latest["category"],
                    "rt_seconds_since_last_event": (
                        request_time - latest["event_ts"]
                    ).total_seconds(),
                    "rt_state_events": len(history),
                }
            )
        else:
            output.update(
                {
                    "rt_last_item_id": None,
                    "rt_last_category": None,
                    "rt_seconds_since_last_event": None,
                    "rt_state_events": 0,
                }
            )
        return output

    def snapshot(self, as_of: pd.Timestamp | str) -> pd.DataFrame:
        """导出所有活跃用户特征，模拟 online store checkpoint/backfill 对账。"""
        rows = [self.features_for(user_id, as_of) for user_id in sorted(self._state)]
        return pd.DataFrame(rows)

    def manifest(self) -> dict[str, Any]:
        """输出 replay 质量、watermark 和状态大小。"""
        return {
            "config": asdict(self.config),
            "stats": asdict(self.stats),
            "max_event_time": str(self.max_event_time) if self.max_event_time is not None else None,
            "watermark": str(self.watermark) if self.watermark is not None else None,
            "active_users": len(self._state),
            "state_events": sum(len(history) for history in self._state.values()),
        }

    def _trim_history(self, history: list[dict[str, Any]]) -> None:
        """同时用 event-time TTL 和硬上限约束 keyed state 内存。"""
        if self.max_event_time is None:
            return
        boundary = self.max_event_time - pd.Timedelta(hours=self.config.state_ttl_hours)
        history[:] = [event for event in history if event["event_ts"] >= boundary]
        if len(history) > self.config.max_events_per_user:
            del history[: len(history) - self.config.max_events_per_user]

    def _trim_seen(self) -> None:
        """清理 dedup state；生产流引擎会用 keyed-state TTL 代替全表扫描。"""
        if self.max_event_time is None:
            return
        boundary = self.max_event_time - pd.Timedelta(hours=self.config.state_ttl_hours)
        self._seen = {
            key: event_time for key, event_time in self._seen.items() if event_time >= boundary
        }

    @staticmethod
    def _business_key(row: dict[str, Any]) -> tuple[str, ...]:
        return (
            str(row["request_id"]),
            str(row["user_id"]),
            str(row["item_id"]),
            str(row["event_type"]),
            str(_utc(row["event_ts"])),
        )


def _utc(value: Any) -> pd.Timestamp:
    parsed = pd.Timestamp(value)
    return parsed.tz_localize("UTC") if parsed.tzinfo is None else parsed.tz_convert("UTC")
