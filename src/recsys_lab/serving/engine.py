"""加载已发布 artifact 的生产形态在线推荐引擎。

同一条代码同时服务 FastAPI 与离线 joint replay，避免两套候选 hydration/特征/打分逻辑产生
training-serving skew。实际 15M 系统会把 pandas、进程内 HNSW 和本地历史换成远程 ANN、
Feature Store 与流式 history service，但方法顺序、版本门禁和输出协议保持不变。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from recsys_lab.config import load_config
from recsys_lab.ranking.deep_training import (
    load_deep_ranker_artifacts,
    predict_loaded_deep_ranker,
)
from recsys_lab.ranking.multitask import composite_utility
from recsys_lab.ranking.rerank import RerankPolicy, constrained_rerank
from recsys_lab.ranking.sequence_data import encode_candidate_sequence_split
from recsys_lab.retrieval.hnsw import HNSWConfig, HNSWIndex
from recsys_lab.retrieval.multichannel import (
    Candidate,
    content_candidates,
    popularity_candidates,
    union_candidates,
)


@dataclass(frozen=True)
class RecommendationResult:
    """一次请求的完整可审计结果：精排候选与最终 slate。"""

    scored_candidates: pd.DataFrame
    recommendations: pd.DataFrame


class RecommendationEngine:
    """将 retrieval、ranker、calibrator 与 rerank policy 绑定为一个可服务版本。"""

    def __init__(self, config_path: str | Path = "configs/local.yaml") -> None:
        """一次加载全部只读 artifact；请求路径中不重复读磁盘或构建索引。"""
        self.config = load_config(config_path)
        data_dir = Path(self.config["output_dir"])
        retrieval_dir = Path(self.config["retrieval"]["artifact_dir"])
        ranking_dir = Path(self.config["deep_ranking"]["artifact_dir"])
        required = (
            data_dir / "users.parquet",
            data_dir / "items.parquet",
            data_dir / "impressions.parquet",
            retrieval_dir / "embeddings.npz",
            retrieval_dir / "hnsw.bin",
            ranking_dir / "ranker.pt",
            ranking_dir / "conversion_calibrator.joblib",
        )
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise RuntimeError(f"missing published artifacts; run `make full`: {missing}")

        self.users = pd.read_parquet(data_dir / "users.parquet")
        self.items = pd.read_parquet(data_dir / "items.parquet")
        self.impressions = pd.read_parquet(data_dir / "impressions.parquet")
        vectors = np.load(retrieval_dir / "embeddings.npz", allow_pickle=False)
        self.user_ids = vectors["user_ids"].astype(str)
        self.item_ids = vectors["item_ids"].astype(str)
        self.user_embeddings = vectors["user_embeddings"].astype(np.float32)
        self.item_embeddings = vectors["item_embeddings"].astype(np.float32)
        self.user_rows = {value: row for row, value in enumerate(self.user_ids)}

        hnsw_settings = self.config["retrieval"]["hnsw"]
        self.hnsw = HNSWIndex.load(
            retrieval_dir / "hnsw.bin",
            item_ids=self.item_ids,
            dimension=int(self.item_embeddings.shape[1]),
            config=HNSWConfig(
                m=int(hnsw_settings["m"]),
                ef_construction=int(hnsw_settings["ef_construction"]),
                ef_search=int(hnsw_settings["ef_search"]),
                random_seed=int(self.config["seed"]),
            ),
        )
        self.ranker = load_deep_ranker_artifacts(ranking_dir, device="cpu")
        # ID 顺序不一致意味着同一 embedding row 在两个模型中代表不同商品，必须拒绝启动。
        if tuple(self.item_ids) != self.ranker.vocabularies.items.values:
            raise RuntimeError("retrieval and ranking item vocabularies are not identical")
        # 只从本项目发布目录加载；外部 joblib/pickle 可能执行任意代码，不可接受。
        self.calibrator = joblib.load(ranking_dir / "conversion_calibrator.joblib")

    def score_request(
        self,
        user_id: str,
        surface: str = "home",
        limit: int = 20,
        request_time: pd.Timestamp | str | None = None,
        request_id: str = "online_request",
    ) -> RecommendationResult:
        """执行多路召回、hydrate、深度精排、校准和约束重排。"""
        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        event_time = (
            _utc(request_time)
            if request_time is not None
            else _utc(self.impressions["event_ts"].max())
        )
        user_rows = self.users[self.users["user_id"] == user_id]
        known_user = not user_rows.empty
        if known_user:
            user = user_rows.iloc[0]
            preferred_category = str(user["preferred_category"])
            price_affinity = float(user["price_affinity"])
            risk_score = float(user["risk_score"])
        else:
            # Cold user 没有可训练 ID/历史，使用中性默认特征和全局热门；不能返回空列表。
            preferred_category = None
            price_affinity = 0.45
            risk_score = 0.05

        settings = self.config["full_pipeline"]
        channels: dict[str, list[Candidate]] = {
            "popular": popularity_candidates(
                self.items,
                int(settings["popular_candidates"]),
                category=preferred_category,
            )
        }
        if preferred_category:
            channels["content"] = content_candidates(
                self.items,
                preferred_category,
                price_affinity,
                int(settings["content_candidates"]),
            )
        user_row = self.user_rows.get(user_id)
        if user_row is not None:
            channels["two_tower"] = [
                Candidate(candidate.item_id, candidate.score, "two_tower")
                for candidate in self.hnsw.search(
                    self.user_embeddings[user_row], int(settings["tower_candidates"])
                )
            ]

        candidates = union_candidates(
            channels,
            channel_weights={"two_tower": 1.0, "popular": 0.7, "content": 0.8},
            top_k=int(self.config["training"]["retrieval_top_k"]),
        )
        candidates = candidates.merge(self.items, on="item_id", how="left", validate="one_to_one")
        # 上架时间和库存是硬过滤，必须发生在昂贵的深度精排之前。
        candidates = candidates[
            (pd.to_datetime(candidates["available_from"], utc=True) <= event_time)
            & (candidates["inventory"] > 0)
        ].reset_index(drop=True)
        if candidates.empty:
            empty = pd.DataFrame()
            return RecommendationResult(empty, empty)

        candidates["request_id"] = request_id
        candidates["user_id"] = user_id
        candidates["event_ts"] = event_time
        candidates["surface"] = surface
        candidates["preferred_category"] = preferred_category
        candidates["price_affinity"] = price_affinity
        candidates["risk_score"] = risk_score
        candidates["category_match"] = (
            (candidates["category"] == preferred_category).astype("int8")
            if preferred_category
            else np.zeros(len(candidates), dtype=np.int8)
        )
        candidates["log_price"] = np.log1p(candidates["price_usd"])
        candidates["log_popularity"] = np.log1p(candidates["popularity_prior"])

        encoded = encode_candidate_sequence_split(
            candidates,
            self.impressions,
            self.ranker.vocabularies,
            self.ranker.short_history_length,
            self.ranker.long_history_length,
        )
        predictions = predict_loaded_deep_ranker(self.ranker, encoded)
        predictions["p_conversion_raw"] = predictions["p_conversion"]
        predictions["p_conversion"] = self.calibrator.predict(
            predictions["p_conversion"].to_numpy(), candidates["surface"]
        )
        predictions["utility"] = composite_utility(predictions, self.config["ranking"]["weights"])
        scored = candidates.join(predictions)

        policy = self.config["ranking"]
        ranked = constrained_rerank(
            scored,
            RerankPolicy(
                top_k=limit,
                merchant_cap=int(policy["merchant_cap"]),
                category_cap=int(policy["category_cap"]),
                diversity_lambda=float(policy["diversity_lambda"]),
                exploration_slots=min(int(policy["exploration_slots"]), limit),
                max_risk=float(policy["max_risk"]),
            ),
        )
        return RecommendationResult(scored, ranked)


def read_manifest(path: str | Path) -> dict[str, Any]:
    """读取 JSON manifest，供 readiness/运维接口展示当前版本。"""
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _utc(value: pd.Timestamp | str) -> pd.Timestamp:
    """将在线和 replay 时间统一为 UTC。"""
    parsed = pd.Timestamp(value)
    return parsed.tz_localize("UTC") if parsed.tzinfo is None else parsed.tz_convert("UTC")
