"""为 DIN/SIM 精排构造 point-in-time 行为序列与在线可用特征。

最关键的边界：目标曝光发生在时间 t，它的 short/long history 只能包含严格早于 t 的行为。
不能先按用户聚合“全量历史”再随机切样本，否则 validation 行会看到未来点击，序列模型会
获得非常夸张但完全不可上线的指标。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from recsys_lab.retrieval.training import IdVocabulary

# 这些字段在候选打分前就能获得，因此离线训练和在线 serving 都能构造。position、propensity
# 是旧排序策略执行后才知道的 logging 字段，放进新 ranker 会造成 training-serving skew。
ONLINE_DENSE_FEATURES = (
    "log_price",
    "quality_score",
    "log_popularity",
    "category_match",
    "price_affinity",
    "risk_score",
)


@dataclass(frozen=True)
class RankingVocabularies:
    """深度精排使用的四组稳定 ID vocabulary。"""

    users: IdVocabulary
    items: IdVocabulary
    categories: IdVocabulary
    merchants: IdVocabulary


@dataclass(frozen=True)
class EncodedRankingSplit:
    """一个 split 的 numpy 模型输入、监督标签和审计元数据。"""

    features: dict[str, np.ndarray]
    labels: dict[str, np.ndarray]
    metadata: pd.DataFrame

    def __len__(self) -> int:
        """返回曝光样本数。"""
        return len(self.metadata)


@dataclass(frozen=True)
class RankingSequenceData:
    """训练/验证张量、词表和 dense feature 顺序的完整数据契约。"""

    train: EncodedRankingSplit
    validation: EncodedRankingSplit
    vocabularies: RankingVocabularies
    dense_features: tuple[str, ...]


def build_ranking_sequence_data(
    examples: pd.DataFrame,
    impressions: pd.DataFrame,
    users: pd.DataFrame,
    items: pd.DataFrame,
    merchants: pd.DataFrame,
    short_history_length: int = 10,
    long_history_length: int = 50,
    max_train_rows: int | None = 40_000,
    max_validation_rows: int | None = 20_000,
    seed: int = 42,
) -> RankingSequenceData:
    """从曝光样本和点击日志构造可直接喂给深度 ranker 的数组。

    样本截取只用于控制本地教学耗时，发生在严格时间切分之后。生产训练应设为 ``None``，
    使用分布式 DataLoader；validation 也要固定版本，不能每次随机换一批评估用户。
    """
    if short_history_length <= 0 or long_history_length <= 0:
        raise ValueError("history lengths must be positive")
    if short_history_length > long_history_length:
        raise ValueError("short history cannot be longer than long history")

    # vocabulary 从完整实体表建立，而不是仅从训练样本建立。这样线上合法但训练未见的 ID
    # 仍有稳定 row；它们的 ID embedding 没有学到信息，应由内容特征或 fallback 负责。
    vocabularies = RankingVocabularies(
        users=IdVocabulary.from_values(users["user_id"]),
        items=IdVocabulary.from_values(items["item_id"]),
        categories=IdVocabulary.from_values(items["category"]),
        merchants=IdVocabulary.from_values(merchants["merchant_id"]),
    )

    eligible = examples[examples["label_is_mature"]].copy()
    train_frame = _deterministic_sample(
        eligible[eligible["split"] == "train"], max_train_rows, seed
    )
    validation_frame = _deterministic_sample(
        eligible[eligible["split"] == "validation"], max_validation_rows, seed + 1
    )
    if train_frame.empty or validation_frame.empty:
        raise ValueError("both train and validation ranking splits must be non-empty")

    # 历史只使用正向交互。可以扩展为 click/cart/purchase 多行为序列，并增加行为类型 embedding。
    history_lookup = _build_clicked_history(impressions, vocabularies.items)
    train = _encode_split(
        train_frame,
        history_lookup,
        vocabularies,
        short_history_length,
        long_history_length,
    )
    validation = _encode_split(
        validation_frame,
        history_lookup,
        vocabularies,
        short_history_length,
        long_history_length,
    )
    return RankingSequenceData(train, validation, vocabularies, ONLINE_DENSE_FEATURES)


def encode_candidate_sequence_split(
    candidates: pd.DataFrame,
    impressions: pd.DataFrame,
    vocabularies: RankingVocabularies,
    short_history_length: int,
    long_history_length: int,
) -> EncodedRankingSplit:
    """为召回候选构造与训练完全相同的在线特征和 PIT 历史。

    联合回放和 serving 必须调用这个共享函数，不能在 API 中手写另一套特征。候选没有监督
    标签，因此补零只为复用统一的 batch 协议；预测函数不会读取这些占位标签。
    """
    frame = candidates.copy()
    for column in ("label_click", "label_conversion", "label_margin", "label_risk"):
        if column not in frame:
            frame[column] = 0.0
    history_lookup = _build_clicked_history(impressions, vocabularies.items)
    return _encode_split(
        frame,
        history_lookup,
        vocabularies,
        short_history_length,
        long_history_length,
    )


def _deterministic_sample(frame: pd.DataFrame, maximum: int | None, seed: int) -> pd.DataFrame:
    """固定 seed 无放回抽样，并按原索引排序保持稳定的 batch 输入。"""
    if maximum is None or len(frame) <= maximum:
        return frame.sort_index().reset_index(drop=True)
    sampled = frame.sample(n=maximum, replace=False, random_state=seed)
    return sampled.sort_index().reset_index(drop=True)


def _build_clicked_history(
    impressions: pd.DataFrame, item_vocab: IdVocabulary
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """为每个用户保存排序后的点击时间戳和对应 item row。

    使用 int64 纳秒时间能让 ``np.searchsorted`` 快速找到 t 之前的历史边界，避免对每条样本
    重新过滤整张事件表。真实大规模实现会在 Beam/Spark 中按 user 分组并做 as-of join。
    """
    clicked = impressions.loc[
        impressions["was_clicked"].fillna(False), ["user_id", "item_id", "event_ts"]
    ].copy()
    clicked["event_ts"] = pd.to_datetime(clicked["event_ts"], utc=True)
    clicked = clicked.sort_values(["user_id", "event_ts"])
    clicked["item_index"] = item_vocab.encode(clicked["item_id"])

    lookup: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for user_id, group in clicked.groupby("user_id", sort=False):
        timestamps = group["event_ts"].astype("int64").to_numpy()
        item_indices = group["item_index"].to_numpy(dtype=np.int64)
        lookup[str(user_id)] = (timestamps, item_indices)
    return lookup


def _encode_split(
    frame: pd.DataFrame,
    history_lookup: dict[str, tuple[np.ndarray, np.ndarray]],
    vocabularies: RankingVocabularies,
    short_length: int,
    long_length: int,
) -> EncodedRankingSplit:
    """编码一个 split，并为每行执行严格 ``history_ts < target_ts`` 查找。"""
    size = len(frame)
    short_history = np.zeros((size, short_length), dtype=np.int64)
    long_history = np.zeros((size, long_length), dtype=np.int64)
    target_times = pd.to_datetime(frame["event_ts"], utc=True).astype("int64").to_numpy()

    for row, (user_id, target_time) in enumerate(
        zip(frame["user_id"].astype(str), target_times, strict=True)
    ):
        timestamps, item_indices = history_lookup.get(
            user_id, (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
        )
        # side="left" 排除时间恰好等于目标曝光的点击，防止同一 request 的 label 泄漏。
        boundary = int(np.searchsorted(timestamps, target_time, side="left"))
        prior = item_indices[:boundary]
        short = prior[-short_length:]
        long = prior[-long_length:]
        # 左侧 padding、右侧放最近历史，便于将来加入 position/recency embedding。
        if len(short):
            short_history[row, -len(short) :] = short
        if len(long):
            long_history[row, -len(long) :] = long

    dense = frame[list(ONLINE_DENSE_FEATURES)].fillna(0.0).to_numpy(dtype=np.float32)
    features = {
        "user": vocabularies.users.encode(frame["user_id"]),
        "item": vocabularies.items.encode(frame["item_id"]),
        "category": vocabularies.categories.encode(frame["category"]),
        "merchant": vocabularies.merchants.encode(frame["merchant_id"]),
        "short_history": short_history,
        "long_history": long_history,
        "short_mask": short_history != 0,
        "long_mask": long_history != 0,
        "dense": dense,
    }
    labels = {
        "click": frame["label_click"].to_numpy(dtype=np.float32),
        "conversion": frame["label_conversion"].to_numpy(dtype=np.float32),
        "margin": frame["label_margin"].to_numpy(dtype=np.float32),
        "risk": frame["label_risk"].to_numpy(dtype=np.float32),
    }
    metadata_columns = [
        "request_id",
        "user_id",
        "item_id",
        "merchant_id",
        "category",
        "surface",
        "is_cold_start",
        "event_ts",
    ]
    return EncodedRankingSplit(features, labels, frame[metadata_columns].reset_index(drop=True))
