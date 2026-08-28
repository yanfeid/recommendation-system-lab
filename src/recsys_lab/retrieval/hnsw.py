"""HNSW 近似最近邻索引、持久化和相对精确检索的质量评估。

HNSW 用多层小世界图缩小搜索范围。三个最重要参数分别控制：

- ``m``：每个节点的图连接数；更大通常 recall 更高，但内存和构建时间更高；
- ``ef_construction``：建图时搜索宽度；只影响构建质量与构建成本；
- ``ef_search``：查询时搜索宽度；越大越接近精确结果，但在线延迟越高。

调参必须同时测 index recall、p95/p99 latency、内存与构建时间。只看业务 Recall@K 无法区分
损失来自双塔模型还是 ANN 近似误差，所以这里单独与 ``BruteForceANN`` 对照。
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from recsys_lab.retrieval.two_tower import BruteForceANN, CandidateScore


@dataclass(frozen=True)
class HNSWConfig:
    """必须和索引版本一起保存的 HNSW 构建/查询参数。"""

    m: int = 16
    ef_construction: int = 200
    ef_search: int = 100
    random_seed: int = 42


class HNSWIndex:
    """用业务 item ID 包装 hnswlib 的整数 label 接口。"""

    def __init__(self, item_ids: Sequence[str], embeddings: np.ndarray, config: HNSWConfig) -> None:
        """归一化向量并一次性建图。

        hnswlib 内部只保存整数 label，所以外部 ``item_ids`` 顺序是索引协议的一部分。加载
        索引时必须使用同版本映射；混用映射会返回合法但完全错误的商品，是高风险静默故障。
        """
        try:
            import hnswlib
        except ImportError as exc:  # pragma: no cover - 仅未安装 ann extra 时发生
            raise RuntimeError("Install ANN dependencies with: uv sync --extra ann") from exc

        vectors = _normalize(embeddings)
        if len(item_ids) != len(vectors):
            raise ValueError("item_ids and embeddings must have the same length")
        if not len(vectors):
            raise ValueError("cannot build HNSW from an empty embedding matrix")

        self.item_ids = tuple(str(value) for value in item_ids)
        self.config = config
        self.dimension = int(vectors.shape[1])
        self._index = hnswlib.Index(space="cosine", dim=self.dimension)
        self._index.init_index(
            max_elements=len(vectors),
            ef_construction=config.ef_construction,
            M=config.m,
            random_seed=config.random_seed,
        )
        # label 使用 0..N-1，正好对应 item_ids/embedding matrix 的行号。
        self._index.add_items(vectors, np.arange(len(vectors), dtype=np.int64))
        self._index.set_ef(config.ef_search)

    def search(self, query: np.ndarray, top_k: int = 1000) -> list[CandidateScore]:
        """查询 ANN，并把 cosine distance 转换回越大越好的 similarity。"""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        k = min(top_k, len(self.item_ids))
        # ef_search 至少应不小于 k，否则图搜索没有足够候选池来返回高质量 Top-K。
        self._index.set_ef(max(self.config.ef_search, k))
        labels, distances = self._index.knn_query(_normalize(np.asarray(query)[None, :]), k=k)
        return [
            CandidateScore(self.item_ids[int(label)], float(1.0 - distance))
            for label, distance in zip(labels[0], distances[0], strict=True)
        ]

    @classmethod
    def load(
        cls,
        path: str | Path,
        item_ids: Sequence[str],
        dimension: int,
        config: HNSWConfig,
    ) -> HNSWIndex:
        """加载已发布图，并重新绑定同版本 item ID 映射。

        hnswlib 文件不保存业务字符串 ID。调用方必须先用 manifest SHA 验证 index 与
        ``embeddings.npz`` 属于同一发布；仅仅维度和行数相同无法发现顺序错配。
        """
        try:
            import hnswlib
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Install ANN dependencies with: uv sync --extra ann") from exc

        instance = cls.__new__(cls)
        instance.item_ids = tuple(str(value) for value in item_ids)
        instance.config = config
        instance.dimension = int(dimension)
        instance._index = hnswlib.Index(space="cosine", dim=dimension)
        instance._index.load_index(str(path), max_elements=len(item_ids))
        instance._index.set_ef(config.ef_search)
        return instance

    def save(self, path: str | Path) -> None:
        """保存图结构；item ID 映射由同目录 artifact manifest/embedding 文件管理。"""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        self._index.save_index(str(destination))


def benchmark_hnsw(
    item_ids: Sequence[str],
    item_embeddings: np.ndarray,
    query_embeddings: np.ndarray,
    config: HNSWConfig,
    top_k: int = 100,
) -> tuple[HNSWIndex, dict[str, Any]]:
    """比较 HNSW 与精确 cosine Top-K，返回 index recall 和查询延迟。

    ``index_recall_at_k`` 的分母是精确 Top-K 数量，不是业务正例数量。它只回答“ANN 保留了
    多少双塔本来能找到的候选”，不能替代业务 retrieval Recall@K。
    """
    exact = BruteForceANN(item_ids, item_embeddings)
    started = time.perf_counter()
    ann = HNSWIndex(item_ids, item_embeddings, config)
    build_seconds = time.perf_counter() - started

    overlaps: list[float] = []
    latencies_ms: list[float] = []
    k = min(top_k, len(item_ids))
    for query in np.asarray(query_embeddings, dtype=np.float32):
        expected = {candidate.item_id for candidate in exact.search(query, k)}
        query_started = time.perf_counter()
        actual = {candidate.item_id for candidate in ann.search(query, k)}
        latencies_ms.append((time.perf_counter() - query_started) * 1000)
        overlaps.append(len(expected & actual) / max(len(expected), 1))

    metrics = {
        "index_recall_at_k": float(np.mean(overlaps)) if overlaps else 0.0,
        "k": k,
        "queries": len(overlaps),
        "build_seconds": build_seconds,
        "latency_ms_p50": float(np.quantile(latencies_ms, 0.50)) if latencies_ms else 0.0,
        "latency_ms_p95": float(np.quantile(latencies_ms, 0.95)) if latencies_ms else 0.0,
        "latency_ms_p99": float(np.quantile(latencies_ms, 0.99)) if latencies_ms else 0.0,
    }
    return ann, metrics


def _normalize(vectors: np.ndarray) -> np.ndarray:
    """统一转成二维 float32 单位向量，匹配双塔训练和 cosine index 的度量。"""
    values = np.asarray(vectors, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("vectors must be a 2-D matrix")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.clip(norms, 1e-12, None)
