# Production gates

1. **Contracts** — schema, key uniqueness, null rates, event-time bounds, referential integrity.
2. **Sample audit** — label definitions, maturity window, point-in-time joins, retry and bot filtering.
3. **Offline retrieval** — Recall@100/500/1000 by market, user activity, cold start, and tail bucket.
4. **Offline ranking** — AUC/log loss/NDCG plus calibration; slice every metric rather than trusting the global number.
5. **Counterfactual sanity** — IPS/SNIPS with clipped weights; document logging propensities and support violations.
6. **Replay** — replay real request shapes against a frozen feature snapshot and catalog version.
7. **Shadow** — compare latency, errors, feature freshness, candidate counts, and rank correlation without user impact.
8. **Interleaving or A/B** — use interleaving for fast ranker preference checks; use randomized A/B for business outcomes.
9. **Ramp** — 1% → 5% → 25% → 50% → 100%, with automatic rollback on guardrails.

## Incremental-training gates

1. Parent model SHA、data snapshot、previous cutoff、source watermark 和 replay window 必须完整。
2. Delta 行数、迟到率、新实体率或 schema drift 超阈值时转全量训练，不能勉强发布空/坏批次。
3. 明确标记 weights-only warm start 或 exact resume；后者必须恢复 optimizer/scheduler/RNG/offset。
4. 比较全局与 cold/tail/market/surface Recall、embedding drift、Top-K churn 和 user coverage。
5. 新索引 shadow load 后再原子切 alias；保留 parent model/index 直到回滚窗口结束。

## Streaming-feature gates

1. 监控 source lag、watermark lag、duplicate/late/bot rate、hot key、state bytes 和 checkpoint time。
2. event-time 特征必须满足 `history_ts < request_ts`，offline replay 与 online output 做 parity diff。
3. history state 和 dedup state 都设置 TTL/硬上限；超过 watermark 的事件进入 side output/backfill。
4. Feature Store 调用有 deadline、离线快照/default fallback，并记录 feature freshness 与 reason code。
5. Kafka offset、state checkpoint 与 sink upsert 共同定义处理保证；不要只宣称“Kafka exactly-once”。

Guardrails should include p95/p99 latency, empty-result rate, merchant/category concentration, refund/chargeback rate, user complaints, revenue, and long-term retention. Define the minimum detectable effect before choosing sample size; do not stop an experiment when the chart first looks favorable.
