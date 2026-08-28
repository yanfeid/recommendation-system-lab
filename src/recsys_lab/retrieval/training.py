"""双塔召回的样本构造、训练、导出和离线评估。

这个模块把完整 retrieval 生命周期做成一个可读 baseline：

1. 从曝光日志中选择正反馈，并严格按事件时间切 train/validation；
2. 建立稳定 ID vocabulary，把字符串 ID 映射成 embedding row；
3. 使用 in-batch negatives、false-negative mask 和可开关的 logQ 修正训练；
4. 导出全部 item embedding，并用精确检索评估 Recall@K；
5. 保存模型、词表、向量和 manifest，模拟一次可回滚的模型/索引发布。

ID-only tower 无法泛化到新用户和新商品，这是刻意保留的 baseline 限制。下一步应把类别、
价格、标题/图片 embedding、用户历史和上下文加入 tower，同时保持这里的评估协议不变。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from recsys_lab.evaluation.metrics import recall_at_k
from recsys_lab.retrieval.hnsw import HNSWConfig, benchmark_hnsw
from recsys_lab.retrieval.two_tower import BruteForceANN, build_torch_two_tower


@dataclass(frozen=True)
class IdVocabulary:
    """稳定地在外部字符串 ID 与 embedding row 之间转换。

    索引 0 保留给 OOV。即使本地训练从未遇到某个实体，线上也不能因为查不到 ID 而崩溃；
    生产中 OOV 通常由内容特征 tower 或分群默认向量处理，而不是依赖随机 ID embedding。
    """

    values: tuple[str, ...]

    @classmethod
    def from_values(cls, values: list[str] | np.ndarray | pd.Series) -> IdVocabulary:
        """去重并排序，保证相同实体集合总会得到相同 embedding row。"""
        normalized = sorted({str(value) for value in values})
        return cls(values=tuple(normalized))

    @property
    def size_with_oov(self) -> int:
        """返回 embedding table 所需行数：已知实体数再加一个 OOV row。"""
        return len(self.values) + 1

    def mapping(self) -> dict[str, int]:
        """构建字符串到整数的映射；已知 ID 从 1 开始。"""
        return {value: index + 1 for index, value in enumerate(self.values)}

    def extend(self, values: list[str] | np.ndarray | pd.Series) -> IdVocabulary:
        """只在末尾追加新 ID，绝不改变已经发布的 embedding row。

        全量训练可以按 ID 排序重新建表；增量训练不行。若把新旧 ID 一起重新排序，旧模型
        的第 42 行可能突然代表另一个商品，模型仍能加载却会静默返回错误结果。新 ID 先排序
        再追加，既保留旧 row，又让同一批增量数据可复现。
        """
        existing = set(self.values)
        additions = sorted({str(value) for value in values} - existing)
        return IdVocabulary(values=self.values + tuple(additions))

    def encode(self, values: list[str] | np.ndarray | pd.Series) -> np.ndarray:
        """把字符串 ID 编成 int64；未见 ID 安全回退到 0。"""
        lookup = self.mapping()
        return np.fromiter((lookup.get(str(value), 0) for value in values), dtype=np.int64)

    def decode(self, indices: np.ndarray) -> list[str | None]:
        """把 row 还原成字符串；0/OOV 与非法索引返回 None。"""
        result: list[str | None] = []
        for index in np.asarray(indices, dtype=np.int64):
            result.append(self.values[index - 1] if 1 <= index <= len(self.values) else None)
        return result


@dataclass(frozen=True)
class RetrievalExamples:
    """按时间切好的正反馈对，以及训练集中商品的采样概率。"""

    train: pd.DataFrame
    validation: pd.DataFrame
    item_probability: dict[str, float]


@dataclass(frozen=True)
class RetrievalTrainingConfig:
    """影响模型结果、必须随 artifact 保存的召回训练参数。"""

    embedding_dim: int = 32
    epochs: int = 3
    batch_size: int = 256
    learning_rate: float = 0.02
    temperature: float = 0.07
    logq_alpha: float = 0.75
    use_logq: bool = True
    max_train_pairs: int | None = 50_000
    seed: int = 42


@dataclass
class TrainedRetrievalModel:
    """训练结果及 serving/export 所需的配套 vocabulary。"""

    model: Any
    user_vocab: IdVocabulary
    item_vocab: IdVocabulary
    history: list[dict[str, float]]
    trained_user_ids: frozenset[str]
    trained_item_ids: frozenset[str]


def build_retrieval_examples(
    impressions: pd.DataFrame,
    train_end: pd.Timestamp,
    validation_end: pd.Timestamp,
    positive_column: str = "was_clicked",
    logq_alpha: float = 0.75,
) -> RetrievalExamples:
    """从曝光中构造时间切分后的正 ``(user, item)`` 对。

    ``positive_column`` 可以从 click 切到 purchase，但后者更稀疏且必须额外等待标签成熟。
    同一时间分区内对 user-item 去重，避免一次被重复记录的行为不成比例地支配训练。logQ
    分布只由训练正例估计，绝不能偷看 validation 的商品频率。
    """
    if positive_column not in impressions.columns:
        raise ValueError(f"positive column does not exist: {positive_column}")
    if not 0 <= logq_alpha <= 1:
        raise ValueError("logq_alpha must be between 0 and 1")

    frame = impressions.loc[
        impressions[positive_column].fillna(False), ["user_id", "item_id", "event_ts"]
    ].copy()
    frame["event_ts"] = pd.to_datetime(frame["event_ts"], utc=True)
    train_boundary = _as_utc(train_end)
    validation_boundary = _as_utc(validation_end)

    # 先按时间排序再去重，keep=last 表示使用分区中最近一次正反馈代表这对关系。
    train = (
        frame[frame["event_ts"] < train_boundary]
        .sort_values("event_ts")
        .drop_duplicates(["user_id", "item_id"], keep="last")
        .reset_index(drop=True)
    )
    validation = (
        frame[(frame["event_ts"] >= train_boundary) & (frame["event_ts"] < validation_boundary)]
        .sort_values("event_ts")
        .drop_duplicates(["user_id", "item_id"], keep="last")
        .reset_index(drop=True)
    )
    if train.empty:
        raise ValueError("no positive retrieval examples before train_end")

    # word2vec/sampled-softmax 常用 count^0.75：相比原始热度削弱头部，又比均匀采样更容易
    # 抽到有区分度的热门 hard negative。alpha=0 是均匀，alpha=1 是原始频率。
    counts = train["item_id"].value_counts().astype(float).pow(logq_alpha)
    probabilities = counts / counts.sum()
    return RetrievalExamples(
        train=train,
        validation=validation,
        item_probability={str(key): float(value) for key, value in probabilities.items()},
    )


def train_two_tower(
    examples: RetrievalExamples,
    all_user_ids: pd.Series | np.ndarray | list[str],
    all_item_ids: pd.Series | np.ndarray | list[str],
    config: RetrievalTrainingConfig,
    initial: TrainedRetrievalModel | None = None,
) -> TrainedRetrievalModel:
    """训练或 warm-start 双塔，并返回每 epoch 的平均 cross-entropy loss。

    训练 batch 是正例对。第 i 个用户与第 i 个商品构成监督正例，同 batch 其他商品充当负例。
    为了让截取 ``max_train_pairs`` 后仍可复现，抽样和每个 epoch 的 shuffle 都只使用固定 seed。

    ``initial`` 用于增量训练：词表只追加，旧 embedding 按业务 ID 拷贝到同一 row，新实体保留
    随机初始化。这里刻意不假装是 bit-for-bit resume——AdamW optimizer state 没有恢复，因此
    它是 warm-start fine-tune；生产若要求精确续训，必须同时版本化 optimizer、scheduler、
    scaler、RNG 和 dataloader offset。
    """
    try:
        import torch
        from torch import nn
    except ImportError as exc:  # pragma: no cover - 只在未安装 train extra 时发生
        raise RuntimeError("Install training dependencies with: uv sync --extra train") from exc

    torch.manual_seed(config.seed)
    np_rng = np.random.default_rng(config.seed)
    user_vocab = (
        initial.user_vocab.extend(all_user_ids)
        if initial is not None
        else IdVocabulary.from_values(all_user_ids)
    )
    item_vocab = (
        initial.item_vocab.extend(all_item_ids)
        if initial is not None
        else IdVocabulary.from_values(all_item_ids)
    )

    train_frame = examples.train
    if config.max_train_pairs is not None and len(train_frame) > config.max_train_pairs:
        # 无放回抽样保留正例分布，同时限制教学流水线在笔记本 CPU 上的运行时间。
        chosen = np_rng.choice(len(train_frame), size=config.max_train_pairs, replace=False)
        train_frame = train_frame.iloc[np.sort(chosen)].reset_index(drop=True)

    encoded_users = user_vocab.encode(train_frame["user_id"])
    encoded_items = item_vocab.encode(train_frame["item_id"])
    probability = np.fromiter(
        (examples.item_probability.get(str(item_id), 1e-12) for item_id in train_frame["item_id"]),
        dtype=np.float32,
    )

    model = build_torch_two_tower(
        user_vocab.size_with_oov,
        item_vocab.size_with_oov,
        embedding_dim=config.embedding_dim,
        temperature=config.temperature,
    )
    if initial is not None:
        _copy_warm_start_embeddings(initial, model, user_vocab, item_vocab)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    loss_fn = nn.CrossEntropyLoss()
    history: list[dict[str, float]] = []

    model.train()
    for epoch in range(config.epochs):
        # 每个 epoch 重新打散，防止固定 batch 边界让某些 item 永远互为负例。
        order = np_rng.permutation(len(train_frame))
        total_loss = 0.0
        total_rows = 0
        for start in range(0, len(order), config.batch_size):
            batch_rows = order[start : start + config.batch_size]
            user_tensor = torch.as_tensor(encoded_users[batch_rows], dtype=torch.long)
            item_tensor = torch.as_tensor(encoded_items[batch_rows], dtype=torch.long)
            q_tensor = (
                torch.as_tensor(probability[batch_rows], dtype=torch.float32)
                if config.use_logq
                else None
            )

            optimizer.zero_grad(set_to_none=True)
            logits, labels = model(user_tensor, item_tensor, sampling_probability=q_tensor)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()

            batch_size = len(batch_rows)
            total_loss += float(loss.detach()) * batch_size
            total_rows += batch_size
        history.append({"epoch": float(epoch + 1), "loss": total_loss / max(total_rows, 1)})

    return TrainedRetrievalModel(
        model=model,
        user_vocab=user_vocab,
        item_vocab=item_vocab,
        history=history,
        trained_user_ids=(
            initial.trained_user_ids | frozenset(train_frame["user_id"].astype(str))
            if initial is not None
            else frozenset(train_frame["user_id"].astype(str))
        ),
        trained_item_ids=(
            initial.trained_item_ids | frozenset(train_frame["item_id"].astype(str))
            if initial is not None
            else frozenset(train_frame["item_id"].astype(str))
        ),
    )


def _copy_warm_start_embeddings(
    initial: TrainedRetrievalModel,
    model: Any,
    user_vocab: IdVocabulary,
    item_vocab: IdVocabulary,
) -> None:
    """按业务 ID 拷贝旧 embedding，防止词表扩容时发生 row 错配。"""
    import torch

    old_dimension = int(initial.model.user.embedding_dim)
    new_dimension = int(model.user.embedding_dim)
    if old_dimension != new_dimension:
        raise ValueError(
            "incremental training cannot change embedding_dim; run a full retrain instead"
        )

    with torch.no_grad():
        # OOV row 也是 serving 协议的一部分，必须一起继承。
        model.user.weight[0].copy_(initial.model.user.weight[0])
        model.item.weight[0].copy_(initial.model.item.weight[0])
        new_users = user_vocab.mapping()
        for value, old_row in initial.user_vocab.mapping().items():
            model.user.weight[new_users[value]].copy_(initial.model.user.weight[old_row])
        new_items = item_vocab.mapping()
        for value, old_row in initial.item_vocab.mapping().items():
            model.item.weight[new_items[value]].copy_(initial.model.item.weight[old_row])


def export_embeddings(trained: TrainedRetrievalModel) -> tuple[np.ndarray, np.ndarray]:
    """导出全部已知用户和商品向量，不导出 row 0 的 OOV 向量。

    Item tower 在离线批量运行后进入 ANN；user tower 通常在线按请求运行。这里两边都导出，
    是为了本地评估和检查 embedding 是否包含 NaN/零向量。
    """
    import torch

    trained.model.eval()
    with torch.no_grad():
        user_rows = torch.arange(1, trained.user_vocab.size_with_oov, dtype=torch.long)
        item_rows = torch.arange(1, trained.item_vocab.size_with_oov, dtype=torch.long)
        user_embeddings = trained.model.encode_users(user_rows).cpu().numpy().astype(np.float32)
        item_embeddings = trained.model.encode_items(item_rows).cpu().numpy().astype(np.float32)
    return user_embeddings, item_embeddings


def evaluate_retrieval(
    trained: TrainedRetrievalModel,
    validation: pd.DataFrame,
    ks: tuple[int, ...] = (10, 50, 100),
) -> dict[str, Any]:
    """用精确向量检索计算用户级 Recall@K 和评估覆盖率。

    只评估 vocabulary 中已知且 validation 有正例的用户。``user_coverage`` 必须与 Recall
    一起报告，否则通过丢弃所有冷用户就能让 Recall 看起来更高。ANN 上线后，还要额外比较
    ANN 结果相对这个精确 ground truth 的 index recall。
    """
    if not ks or any(k <= 0 for k in ks):
        raise ValueError("ks must contain positive integers")

    user_embeddings, item_embeddings = export_embeddings(trained)
    index = BruteForceANN(trained.item_vocab.values, item_embeddings)
    user_lookup = {value: row for row, value in enumerate(trained.user_vocab.values)}
    relevant_by_user = validation.groupby("user_id")["item_id"].agg(lambda values: set(values))

    recalls = {k: [] for k in ks}
    evaluated_users = 0
    max_k = min(max(ks), len(trained.item_vocab.values))
    for user_id, relevant in relevant_by_user.items():
        user_row = user_lookup.get(str(user_id))
        # ID-only tower 对“存在于用户表、但训练期没有正反馈”的用户仍是随机向量。将其计入
        # Recall 会把随机结果伪装成模型能力，所以这里不评估，并通过 coverage 暴露缺口。
        if user_row is None or str(user_id) not in trained.trained_user_ids:
            continue
        ranked = [candidate.item_id for candidate in index.search(user_embeddings[user_row], max_k)]
        for k in ks:
            recalls[k].append(recall_at_k(set(relevant), ranked, k))
        evaluated_users += 1

    total_users = len(relevant_by_user)
    return {
        "validation_users": total_users,
        "evaluated_users": evaluated_users,
        "user_coverage": evaluated_users / total_users if total_users else 0.0,
        "recall": {
            f"recall_at_{k}": float(np.mean(values)) if values else 0.0
            for k, values in recalls.items()
        },
    }


def save_retrieval_artifacts(
    trained: TrainedRetrievalModel,
    metrics: dict[str, Any],
    config: RetrievalTrainingConfig,
    output_dir: str | Path,
    hnsw_config: HNSWConfig | None = None,
    hnsw_top_k: int = 100,
    hnsw_query_count: int = 100,
    lineage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """原子发布前的本地模拟：保存模型、词表、向量、指标和内容指纹。

    生产系统不应把 15M ID 词表写成 JSON；可换成 versioned key-value/table。这里优先可读性。
    manifest 中的 SHA-256 用来阻止“model.pt 与 item_embeddings 来自不同训练”的混搭事故。
    """
    import torch

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    user_embeddings, item_embeddings = export_embeddings(trained)
    # copy 避免本函数给调用者持有的 metrics 字典偷偷添加 HNSW 字段。
    published_metrics = dict(metrics)

    model_path = output / "model.pt"
    vector_path = output / "embeddings.npz"
    torch.save(trained.model.state_dict(), model_path)
    np.savez_compressed(
        vector_path,
        user_embeddings=user_embeddings,
        item_embeddings=item_embeddings,
        user_ids=np.asarray(trained.user_vocab.values, dtype=str),
        item_ids=np.asarray(trained.item_vocab.values, dtype=str),
    )

    index_path: Path | None = None
    if hnsw_config is not None:
        # 只抽固定前 N 个 query 做 index benchmark，使同一模型的索引实验可重复比较。
        # 这测的是 ANN 对 exact Top-K 的保真度，不会替代上面的业务 Recall@K。
        query_count = min(hnsw_query_count, len(user_embeddings))
        hnsw, hnsw_metrics = benchmark_hnsw(
            item_ids=trained.item_vocab.values,
            item_embeddings=item_embeddings,
            query_embeddings=user_embeddings[:query_count],
            config=hnsw_config,
            top_k=hnsw_top_k,
        )
        index_path = output / "hnsw.bin"
        hnsw.save(index_path)
        published_metrics["hnsw"] = hnsw_metrics

    _write_json(output / "user_vocab.json", list(trained.user_vocab.values))
    _write_json(output / "item_vocab.json", list(trained.item_vocab.values))
    _write_json(
        output / "trained_entities.json",
        {
            "user_ids": sorted(trained.trained_user_ids),
            "item_ids": sorted(trained.trained_item_ids),
        },
    )
    _write_json(output / "history.json", trained.history)
    _write_json(output / "metrics.json", published_metrics)

    manifest = {
        "training_config": asdict(config),
        "users": len(trained.user_vocab.values),
        "items": len(trained.item_vocab.values),
        "trained_users": len(trained.trained_user_ids),
        "trained_items": len(trained.trained_item_ids),
        "model_sha256": _sha256(model_path),
        "embeddings_sha256": _sha256(vector_path),
        "metrics": published_metrics,
    }
    if lineage is not None:
        manifest["lineage"] = lineage
    if hnsw_config is not None and index_path is not None:
        manifest["hnsw_config"] = asdict(hnsw_config)
        manifest["hnsw_sha256"] = _sha256(index_path)
    _write_json(output / "manifest.json", manifest)
    return manifest


def load_retrieval_artifacts(output_dir: str | Path) -> TrainedRetrievalModel:
    """加载可继续增量训练的双塔、稳定词表和已训练实体集合。

    只接受本项目自己发布目录中的 state dict；不要加载来源不可信的 PyTorch/pickle 文件。
    旧版 artifact 若没有 ``trained_entities.json``，保守地把全部词表标成已训练，仅用于兼容
    本地演示；生产 registry 应把缺失训练 lineage 直接作为发布失败。
    """
    import torch

    output = Path(output_dir)
    with (output / "manifest.json").open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    with (output / "user_vocab.json").open("r", encoding="utf-8") as handle:
        user_vocab = IdVocabulary(tuple(json.load(handle)))
    with (output / "item_vocab.json").open("r", encoding="utf-8") as handle:
        item_vocab = IdVocabulary(tuple(json.load(handle)))
    training_config = RetrievalTrainingConfig(**manifest["training_config"])
    model = build_torch_two_tower(
        user_vocab.size_with_oov,
        item_vocab.size_with_oov,
        embedding_dim=training_config.embedding_dim,
        temperature=training_config.temperature,
    )
    # weights_only 避免反序列化任意 Python 对象；本项目保存的本来就是纯 state dict。
    state = torch.load(output / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)

    entity_path = output / "trained_entities.json"
    if entity_path.exists():
        with entity_path.open("r", encoding="utf-8") as handle:
            trained_entities = json.load(handle)
        trained_users = frozenset(str(value) for value in trained_entities["user_ids"])
        trained_items = frozenset(str(value) for value in trained_entities["item_ids"])
    else:  # pragma: no cover - 仅兼容本修改之前产生的本地 artifact
        trained_users = frozenset(user_vocab.values)
        trained_items = frozenset(item_vocab.values)

    history_path = output / "history.json"
    with history_path.open("r", encoding="utf-8") as handle:
        history = json.load(handle)
    return TrainedRetrievalModel(
        model=model,
        user_vocab=user_vocab,
        item_vocab=item_vocab,
        history=history,
        trained_user_ids=trained_users,
        trained_item_ids=trained_items,
    )


def _as_utc(value: pd.Timestamp) -> pd.Timestamp:
    """规范时间边界，确保与带 UTC 的曝光时间可以安全比较。"""
    parsed = pd.Timestamp(value)
    return parsed.tz_localize("UTC") if parsed.tzinfo is None else parsed.tz_convert("UTC")


def _sha256(path: Path) -> str:
    """流式计算大 artifact 指纹，避免一次把整个模型文件读入内存。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    """统一 JSON 写出格式，让 artifact 易于人工 diff。"""
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
