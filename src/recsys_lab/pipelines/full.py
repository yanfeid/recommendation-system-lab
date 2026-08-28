"""完整推荐系统总 DAG：数据 → 召回 → 精排 → 校准 → 重排 → 联合回放。

总 DAG 只负责编排和版本门禁，不复制子流水线内部算法。生产上它对应 Airflow/Argo/Dagster
一类 orchestrator：召回与精排可以独立重跑，只有全部 artifact 通过 SHA/词表兼容检查后，
才生成一份可以进入 shadow/canary 的联合发布候选。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from recsys_lab.config import load_config
from recsys_lab.data.generate import SyntheticCommerceGenerator
from recsys_lab.pipelines.deep_ranking import run_deep_ranking_pipeline
from recsys_lab.pipelines.retrieval import run_retrieval_pipeline
from recsys_lab.serving.engine import RecommendationEngine


def run_full_pipeline(config_path: str, regenerate: bool = False) -> dict[str, Any]:
    """运行所有子流水线，并对一个历史请求做端到端联合 replay。"""
    config = load_config(config_path)
    data_dir = Path(config["output_dir"])
    if regenerate or not (data_dir / "manifest.json").exists():
        SyntheticCommerceGenerator(config).write(data_dir)

    # 子任务保持独立 artifact；总 DAG 收集它们的 manifest，而不是把模型对象跨任务传递。
    retrieval_manifest = run_retrieval_pipeline(config_path, regenerate=False)
    ranking_manifest = run_deep_ranking_pipeline(config_path, regenerate=False)
    _verify_published_artifacts(config, retrieval_manifest, ranking_manifest)
    replay = run_joint_replay(config_path, config, data_dir)

    output = Path(str(config["full_pipeline"].get("artifact_dir", "artifacts/full")))
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "status": "passed",
        "data_manifest": str(data_dir / "manifest.json"),
        "retrieval_manifest": retrieval_manifest,
        "ranking_manifest": ranking_manifest,
        "joint_replay": replay,
    }
    with (output / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    return summary


def run_joint_replay(config_path: str, config: dict[str, Any], data_dir: Path) -> dict[str, Any]:
    """用在线引擎在真实历史时点 replay，确保离线回放和 FastAPI 走同一路径。"""
    settings = config["full_pipeline"]
    output = Path(str(settings.get("artifact_dir", "artifacts/full")))
    output.mkdir(parents=True, exist_ok=True)

    impressions = pd.read_parquet(data_dir / "impressions.parquet")
    request = _choose_replay_request(impressions, config)
    engine = RecommendationEngine(config_path)
    result = engine.score_request(
        user_id=str(request["user_id"]),
        surface=str(request["surface"]),
        limit=int(config["training"]["final_top_k"]),
        request_time=pd.Timestamp(request["event_ts"]),
        request_id=f"replay_{request['request_id']}",
    )
    result.scored_candidates.to_parquet(output / "replay_scored_candidates.parquet", index=False)
    result.recommendations.to_parquet(output / "replay_recommendations.parquet", index=False)
    return {
        "request_id": str(request["request_id"]),
        "user_id": str(request["user_id"]),
        "retrieved": len(result.scored_candidates),
        "recommended": len(result.recommendations),
        "channels": result.scored_candidates["channels"].value_counts().to_dict(),
        "recommendations_path": str(output / "replay_recommendations.parquet"),
    }


def _choose_replay_request(impressions: pd.DataFrame, config: dict[str, Any]) -> pd.Series:
    """从 validation 时间窗选择稳定的第一个历史请求作为在线 replay 时点。"""
    timestamps = pd.to_datetime(impressions["event_ts"], utc=True)
    start = pd.Timestamp(config["training"]["train_end"], tz="UTC")
    end = pd.Timestamp(config["training"]["validation_end"], tz="UTC")
    eligible = impressions[(timestamps >= start) & (timestamps < end)].sort_values(
        ["event_ts", "request_id", "position"]
    )
    if eligible.empty:
        raise RuntimeError("no validation request available for joint replay")
    return eligible.iloc[0]


def _verify_published_artifacts(
    config: dict[str, Any], retrieval_manifest: dict[str, Any], ranking_manifest: dict[str, Any]
) -> None:
    """在联合加载前验证关键文件 SHA，模拟 model/index/calibrator 发布门禁。"""
    retrieval_dir = Path(config["retrieval"]["artifact_dir"])
    ranking_dir = Path(config["deep_ranking"]["artifact_dir"])
    checks = (
        (retrieval_dir / "model.pt", retrieval_manifest["model_sha256"]),
        (retrieval_dir / "embeddings.npz", retrieval_manifest["embeddings_sha256"]),
        (retrieval_dir / "hnsw.bin", retrieval_manifest["hnsw_sha256"]),
        (ranking_dir / "ranker.pt", ranking_manifest["model_sha256"]),
        (ranking_dir / "metadata.json", ranking_manifest["metadata_sha256"]),
        (
            ranking_dir / "conversion_calibrator.joblib",
            ranking_manifest["calibrator_sha256"],
        ),
    )
    for path, expected in checks:
        actual = _sha256(path)
        if actual != expected:
            raise RuntimeError(f"artifact checksum mismatch: {path}")


def _sha256(path: Path) -> str:
    """流式计算发布物指纹。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
