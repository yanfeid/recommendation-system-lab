"""加载正式 artifact 的在线推荐 API。

请求路径为：用户/历史特征 → 双塔 HNSW + 热门 + 内容 → DIN/SIM/DCNv2/PLE/ESMM →
校准 → 约束重排 → reason code。进程启动后的首次请求加载一组相互兼容的只读 artifact。
"""

from __future__ import annotations

import os
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from recsys_lab.serving.engine import RecommendationEngine

app = FastAPI(title="Recommendation System Lab", version="0.1.0")


class RecommendationRequest(BaseModel):
    """在线请求契约；Pydantic 会在进入业务代码前校验 limit 范围。"""

    user_id: str
    surface: str = "home"
    limit: int = Field(default=20, ge=1, le=100)


class Recommendation(BaseModel):
    """对外返回的最小结果；reason 保留召回来源以支持解释和调试。"""

    item_id: str
    merchant_id: str
    category: str
    score: float
    reason: str


@lru_cache(maxsize=1)
def load_engine() -> RecommendationEngine:
    """加载并缓存完整在线引擎。

    生产中应在新实例 readiness 前完成加载，再通过流量切换发布；不能在同一实例上原地覆盖
    模型文件。环境变量只选择一份完整配置，不能分别指定互不匹配的模型和索引。
    """
    return RecommendationEngine(os.getenv("RECSYS_CONFIG", "configs/local.yaml"))


@app.get("/health")
def health() -> dict[str, str]:
    """进程存活检查；生产还需要单独的 readiness 检查依赖是否已加载。"""
    return {"status": "ok"}


@app.get("/ready")
def ready() -> dict[str, str]:
    """确认模型、HNSW、词表和校准器均能加载后才报告 ready。"""
    try:
        load_engine()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"status": "ready"}


@app.post("/v1/recommendations", response_model=list[Recommendation])
def recommend(request: RecommendationRequest) -> list[Recommendation]:
    """执行一次完整的在线推荐请求。"""
    try:
        result = load_engine().score_request(
            user_id=request.user_id,
            surface=request.surface,
            limit=request.limit,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return [
        Recommendation(
            item_id=row.item_id,
            merchant_id=row.merchant_id,
            category=row.category,
            score=round(float(row.utility), 6),
            reason=row.channels,
        )
        for row in result.recommendations.itertuples()
    ]
