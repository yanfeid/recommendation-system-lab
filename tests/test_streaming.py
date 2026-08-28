"""实时信号测试：保护 watermark、业务去重、乱序和 PIT 语义。"""

import pandas as pd

from recsys_lab.streaming.features import RealTimeFeatureProcessor, StreamingConfig


def _events() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "event_id": "e1",
                "request_id": "r1",
                "user_id": "u1",
                "item_id": "i1",
                "event_type": "impression",
                "event_ts": "2026-01-01T10:00:00Z",
                "ingest_ts": "2026-01-01T10:00:01Z",
                "category": "home",
                "is_bot": False,
            },
            # 先到达的未来点击会推进 watermark。
            {
                "event_id": "e2",
                "request_id": "r2",
                "user_id": "u1",
                "item_id": "i2",
                "event_type": "click",
                "event_ts": "2026-01-01T10:10:00Z",
                "ingest_ts": "2026-01-01T10:10:01Z",
                "category": "sports",
                "is_bot": False,
            },
            # event time 更早但仍在 allowed lateness 内，应该接收并按 event time 重排。
            {
                "event_id": "e3",
                "request_id": "r3",
                "user_id": "u1",
                "item_id": "i3",
                "event_type": "add_to_cart",
                "event_ts": "2026-01-01T10:08:00Z",
                "ingest_ts": "2026-01-01T10:11:00Z",
                "category": "beauty",
                "is_bot": False,
            },
            # 新 event_id 的 transport retry 仍应被业务键识别为重复。
            {
                "event_id": "retry-e2",
                "request_id": "r2",
                "user_id": "u1",
                "item_id": "i2",
                "event_type": "click",
                "event_ts": "2026-01-01T10:10:00Z",
                "ingest_ts": "2026-01-01T10:12:00Z",
                "category": "sports",
                "is_bot": False,
            },
            {
                "event_id": "late",
                "request_id": "r4",
                "user_id": "u1",
                "item_id": "i4",
                "event_type": "purchase",
                "event_ts": "2026-01-01T09:00:00Z",
                "ingest_ts": "2026-01-01T10:13:00Z",
                "category": "home",
                "is_bot": False,
            },
            {
                "event_id": "bot",
                "request_id": "r5",
                "user_id": "u1",
                "item_id": "i5",
                "event_type": "click",
                "event_ts": "2026-01-01T10:11:00Z",
                "ingest_ts": "2026-01-01T10:14:00Z",
                "category": "toys",
                "is_bot": True,
            },
        ]
    )


def test_stream_processor_handles_duplicates_lateness_and_bots():
    processor = RealTimeFeatureProcessor(
        StreamingConfig(allowed_lateness_minutes=15, state_ttl_hours=24)
    )
    stats = processor.process(_events())
    features = processor.features_for("u1", "2026-01-01T10:12:00Z")

    assert stats.received == 6
    assert stats.accepted == 3
    assert stats.duplicate == 1
    assert stats.too_late == 1
    assert stats.bot == 1
    assert features["rt_click_5m"] == 1
    assert features["rt_add_to_cart_5m"] == 1
    assert features["rt_last_item_id"] == "i2"


def test_features_exclude_event_at_or_after_request_time():
    processor = RealTimeFeatureProcessor(StreamingConfig(allowed_lateness_minutes=120))
    processor.process(_events().iloc[:3])

    before_click = processor.features_for("u1", "2026-01-01T10:09:00Z")
    exactly_at_click = processor.features_for("u1", "2026-01-01T10:10:00Z")

    assert before_click["rt_add_to_cart_5m"] == 1
    assert before_click["rt_click_5m"] == 0
    assert exactly_at_click["rt_click_5m"] == 0
    assert exactly_at_click["rt_last_item_id"] == "i3"
