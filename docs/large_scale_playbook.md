# 大规模推荐系统作战手册

这份文档回答三个问题：什么才算“大规模”经验、这个仓库能提供哪些可验证证据、面试和设计
评审时必须讲清哪些坑。结论先说：大规模不是模型层数更多，而是**数据、训练、索引、实时状态、
发布和回滚都能在规模增长后保持正确**。

> 诚实边界：本仓库是 production-shaped lab，不是假装已经承载过真实 15M 商品流量。可以说
> “我按 15M 容量约束实现并验证了关键语义”，不能把本地 replay 说成真实生产履历。真正的
> 经验来自运行压测、制造故障、保存指标和解释取舍。

## 一张图记住三条时间尺度

| 链路 | 更新频率 | 处理内容 | 延迟预算 | 主要失败模式 | 本仓库证据 |
|---|---|---|---|---|---|
| 离线全量 | 每周/每天 | 全历史样本、全量参数、全量 item embedding/index | 小时级 | PIT 泄漏、标签未成熟、分区倾斜、全量发布失败 | `features/build.py`、`pipelines/retrieval.py` |
| 增量训练 | 小时/每天 | watermark 后新样本 + replay、warm-start 模型、delta/full index | 分钟到小时 | 灾难性遗忘、词表 row 错位、optimizer 伪恢复、迟到数据漏训 | `pipelines/incremental_retrieval.py` |
| 实时信号 | 秒/分钟 | 最近点击/加购/购买、session 意图、库存/风险变化 | 毫秒到秒 | 乱序、重复、过迟事件、状态 OOM、热点 key、离在线不一致 | `streaming/features.py` |

三条链路不是互相替代：全量训练恢复长期分布和纠错，增量训练缩短模型新鲜度，实时信号处理
“模型还没来得及学”的当前意图。实时特征服务挂掉时应回退到离线快照/默认值，而不是让整个
推荐请求失败。

## 容量先算清，再谈算法

`scale_15m.yaml` 的目标是 15M 商品、5M 用户、90 天 1B 请求级合成语义。至少会算：

```text
raw item vector bytes = item_count × embedding_dim × dtype_bytes
15,000,000 × 128 × 2(FP16) = 3.84 GB

request candidate scoring = request_QPS × retrieved_candidates
daily stream events = request_per_day × slate_size × (1 + click/cart/purchase expansion)
online state = active_users × avg_events_per_user × bytes_per_event × replica_count
```

3.84 GB 不是 ANN 机器规格。还要加 HNSW 邻接表、层级信息、ID mapping、allocator 碎片、
服务进程、双副本和扩容余量。参数 `M` 增加通常会同时增加 recall、构建时间和内存；
`efSearch` 增加通常提高 recall、也提高查询延迟。必须画 recall–latency–memory Pareto，不能只
报一个 Recall@1000。

建议在真实压测报告中至少留这些数字：

- 数据：日事件数、迟到 p50/p95/p99、重复率、最大分区/平均分区、label maturity；
- 训练：样本数、吞吐、GPU 利用率、embedding 通信占比、checkpoint 大小/恢复时间；
- 召回：业务 Recall@K、ANN index recall、coverage、每路 incremental recall、空结果率；
- 在线：候选数各分位、特征 freshness、cache hit、p50/p95/p99、timeout/error rate；
- 发布：artifact 大小、构建/加载/切 alias 时间、shadow diff、回滚耗时。

## 离线全量训练必须掌握

1. **三种时间**：`event_ts` 决定样本语义，`ingest_ts` 决定数据何时可见，label outcome time
   决定何时成熟。不能互换。
2. **Point-in-time join**：目标时刻 `t` 只能读取 `< t` 的历史版本；最终维表状态不能回填历史。
3. **切分**：按事件时间 train/validation/test，按用户随机切分仍可能让未来行为泄漏。
4. **采样**：未曝光商品不是可靠负例；in-batch negative 有 false negative；非均匀采样要记录
   `Q(item)` 并做 logQ correction/ablation。
5. **分布式瓶颈**：大 embedding table 的 sharding、all-to-all、热点 ID、数据倾斜和 checkpoint
   往往比 MLP 计算更难。
6. **发布物绑定**：query tower、item tower、vocab、preprocessing、index 和 calibrator 必须共享
   一份 version/manifest；“模型加载成功”不代表语义匹配。

全量训练仍要保留，即使已有增量训练：它会吸收迟到修正、重新平衡 replay 分布、清理 optimizer
历史偏差，并为增量链路提供新的可信 base。

## 增量训练不是 `load_state_dict` 就结束

本仓库的 `train-incremental-retrieval` 做的是 weights-only warm start：

```bash
make retrieval
make incremental
cat artifacts/retrieval_incremental/manifest.json
```

manifest 必须能回答：父模型 SHA 是什么、上次 cutoff 和本次 watermark 是什么、delta/replay
各多少样本、词表如何扩、optimizer 是否恢复、验证窗在哪里、何时应该回退全量训练。

生产设计中至少做这些 gate：

- delta 太小、数据延迟异常或契约失败：不训练，不发布；
- 新实体率/新 market/schema 变化过大：转全量训练；
- replay 占比和年龄分布异常：阻断，防止近期热点吞掉长期偏好；
- global Recall 提升但 tail/cold/market/surface 退化：阻断；
- embedding norm、相邻版本 cosine、Top-K churn 异常：阻断；
- 只新增 HNSW 不删除：下架/缺货/合规商品仍会泄漏，必须 tombstone 或周期 full rebuild；
- 新版本先 shadow/canary，保留父版本和旧索引，alias 原子切换。

若要声称“精确续训”，还要恢复 optimizer moments、LR scheduler、AMP scaler、RNG、dataloader
offset 和数据快照版本。少一个都只能称 warm start。

## 实时信号必须掌握

运行本地事件流 replay：

```bash
make streaming
cat artifacts/streaming/manifest.json
```

处理顺序是：按 `ingest_ts` 收消息 → business key 去重 → 更新 event-time watermark → 过迟事件
进入 side output/回填 → keyed state 按 `event_ts` 排序 → TTL 清理 → 请求时严格读取 `< request_ts`
的特征。

生产中还要回答：

- **Exactly-once 到底是哪一段？** Kafka offset、state checkpoint 和 online-store sink 要共同定义；
  end-to-end 做不到时，用幂等 upsert + version/event-time compare。
- **迟到数据怎么办？** tolerance 内更新；超过 watermark 进 side output，离线回填并监控 late rate。
- **热点 key 怎么办？** 大 V 用户/爆款会造成单 key 状态和单分区倾斜，可拆 session、局部聚合、
  heavy-hitter 隔离或降级。
- **状态多大？** history 必须有 TTL 和每用户硬上限；dedup state 同样需要 TTL。
- **在线 store 挂了？** 设置 deadline，返回离线快照/默认值并记录 freshness、fallback reason。
- **新鲜是否等于正确？** 5 秒特征若混入未来、重试或 bot，比 1 小时正确快照更差。

## 最值得亲手制造的 12 个事故

| 实验 | 故意破坏 | 观察 | 修复/门禁 |
|---|---|---|---|
| 时间泄漏 | 随机切 train/test | AUC/Recall 虚高 | event-time split + PIT test |
| 标签未成熟 | 把近期退款当 settled | risk head 偏乐观 | outcome time + maturity window |
| 重复埋点 | 只按 event_id 去重 | CTR/count 膨胀 | business key + dedup TTL |
| 乱序 | 按 ingest 顺序写 last-item | session 意图跳回旧商品 | state 按 event time 排序 |
| watermark 太小 | 设成 1 分钟 | late rate、特征缺失上升 | 基于迟到分布定 tolerance |
| 无界状态 | 去掉 TTL/hard cap | 长跑内存持续上涨 | keyed-state TTL + 监控 |
| logQ 关闭 | `use_logq=false` | 头部集中度变化 | 记录 Q、做 ablation/slice |
| false negative | 关闭 mask | 同用户正例互相排斥 | batch/global positive mask |
| 增量无 replay | 只训当天热点 | 长期/长尾 recall 下降 | 分层 replay + full refresh |
| vocab 重排 | 对新旧 ID 重新排序 | 合法 ID 返回错误向量 | append-only vocab + SHA |
| 索引只增不删 | 留下下架商品 | policy filter 压力/泄漏 | tombstone + full rebuild |
| 离在线默认值不同 | null fill 改一侧 | shadow score diff | feature parity contract |

每次实验保存：改动、seed/config、before/after 指标、根因、修复、预警指标和回滚方式。这些记录
才会把“看过概念”变成可以追问的工程经验。

## 面试表达模板

用固定顺序讲，避免只堆名词：

1. **规模和 SLO**：商品/用户/事件/候选量，延迟和 freshness 目标；
2. **正确性约束**：三种时间、样本粒度、版本绑定；
3. **选择**：为什么全量 + 增量 + 实时三条链路并存；
4. **踩坑**：一个具体症状、根因、如何复现；
5. **度量**：业务 Recall 与 index recall 分开，global 与 slice 同时看；
6. **上线/回滚**：shadow、canary、alias、父版本和自动 guardrail；
7. **边界**：本地验证了什么，换成 Spark/Flink/Faiss 后哪些接口不变、哪些还需压测。

一句可诚实使用的项目描述：

> 设计并实现了 production-shaped marketplace 推荐实验：按 15M 商品容量规划，将离线全量双塔、
> replay-based 增量 warm start、event-time 实时特征、多路召回、HNSW、五结构多目标精排、校准和
> 约束重排串成可回放链路；用 manifest/SHA 保护模型–词表–索引版本，并通过迟到、重试、词表错位、
> 灾难性遗忘等故障注入验证发布和回滚边界。
