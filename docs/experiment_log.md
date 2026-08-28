# 可复现实验日志

实验日期：2026-08-27。配置：`configs/local.yaml`，seed `20260825`。以下数字是本机 5K 商品、
1K 用户的语义验证，不代表 15M 生产容量或云端 SLO；大规模结论必须在目标硬件和真实请求形状
下重新压测。

## 全量双塔基线

```bash
make retrieval
```

| 指标 | 结果 |
|---|---:|
| train / validation positive pairs | 53,653 / 12,422 |
| Recall@10 / @50 / @100 | 0.00908 / 0.04094 / 0.07551 |
| user coverage | 1.000 |
| HNSW index Recall@100 vs exact | 0.9509 |
| HNSW local p99（100 queries） | 0.156 ms |

## 增量 warm start

```bash
make incremental
```

窗口：base cutoff `2026-01-15`，增量 watermark `2026-01-18`，validation end
`2026-01-21`，7 天 replay；只恢复 model weights，optimizer reset。

| 指标 | 增量前 | 增量后 | 相对变化 |
|---|---:|---:|---:|
| Recall@10 | 0.01001 | 0.01139 | +13.8% |
| Recall@50 | 0.04659 | 0.05075 | +8.9% |
| Recall@100 | 0.08035 | 0.08699 | +8.3% |
| user coverage | 1.000 | 1.000 | 0 |

训练输入包含 12,540 条 delta、16,069 条 replay，user-item 去重后 28,067 条。候选 artifact
记录父模型 SHA；该实验只能说明实现和评估协议可运行，不能据此假设线上业务指标必然提升。

## 实时事件回放

```bash
make streaming
```

| 指标 | 结果 | 占接收事件 |
|---|---:|---:|
| received | 381,172 | 100% |
| accepted | 371,627 | 97.50% |
| business-key duplicate | 1,983 | 0.52% |
| beyond watermark | 5,579 | 1.46% |
| bot filtered | 1,983 | 0.52% |
| active users / retained state events | 1,000 / 33,051 | — |

watermark 为最大 event time 减 120 分钟。下一轮实验应扫描 1/15/30/60/120/240 分钟，比较
late rate、feature freshness、状态大小和下游 score/rank diff，再选择业务可接受的正确性–延迟
折中。

## 复现门禁

```bash
uv run ruff check src tests
uv run pytest -q
# 当前：16 passed
```

每次改数据 seed、时间窗口、采样器、模型或 ANN 参数，都新增一节而不是覆盖旧结论，并保存
artifact manifest 的 SHA。没有 config、数据快照和 parent lineage 的数字不进入对比表。
