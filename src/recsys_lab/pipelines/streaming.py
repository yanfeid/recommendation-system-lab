"""用合成 append-only 事件流回放在线特征处理器。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from recsys_lab.config import load_config
from recsys_lab.streaming.features import RealTimeFeatureProcessor, StreamingConfig


def run_streaming_replay(config_path: str) -> dict[str, Any]:
    """按 ingest time replay，输出在线特征快照和质量 manifest。"""
    config = load_config(config_path)
    settings = config["streaming"]
    data_dir = Path(config["output_dir"])
    events = pd.read_parquet(data_dir / "events.parquet")
    items = pd.read_parquet(data_dir / "items.parquet", columns=["item_id", "category"])
    events = events.merge(items, on="item_id", how="left", validate="many_to_one")
    processor = RealTimeFeatureProcessor(
        StreamingConfig(
            allowed_lateness_minutes=int(settings["allowed_lateness_minutes"]),
            state_ttl_hours=int(settings["state_ttl_hours"]),
            max_events_per_user=int(settings["max_events_per_user"]),
        )
    )
    batch_size = int(settings["micro_batch_rows"])
    ordered = events.sort_values("ingest_ts", kind="stable").reset_index(drop=True)
    for start in range(0, len(ordered), batch_size):
        processor.process(ordered.iloc[start : start + batch_size])

    output = Path(str(settings["artifact_dir"]))
    output.mkdir(parents=True, exist_ok=True)
    as_of = pd.to_datetime(ordered["event_ts"], utc=True).max() + pd.Timedelta(microseconds=1)
    processor.snapshot(as_of).to_parquet(output / "online_features.parquet", index=False)
    manifest = processor.manifest()
    manifest.update(
        {
            "feature_as_of": str(as_of),
            "features_path": str(output / "online_features.parquet"),
            "semantics": "ingest-order replay; event-time features; strict history_ts < request_ts",
        }
    )
    with (output / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    return manifest
