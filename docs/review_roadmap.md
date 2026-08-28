# 30 次复习路线：从会运行到能扛追问

不要从头到尾反复“看代码”。每次 60–90 分钟固定四步：读一个边界 → 跑一个命令 → 改坏并
观察 → 合上资料口述。每次在自己的学习日志写 5 行：输入粒度、时间语义、核心指标、一个坑、
回滚方式。

## 第 1 周：数据正确性

| 次数 | 学习与动手 | 过关口述 |
|---:|---|---|
| 1 | 读 `data/contracts.py`、`docs/data_dictionary.md`；`make data` | 每张表一行是什么、自然键是什么？ |
| 2 | 读生成器中偏置曝光、迟到、retry；统计长尾/重复/迟到率 | 为什么合成数据不是均匀随机数？ |
| 3 | 读 `features/build.py`；跑 `tests/test_data.py` | event、ingest、outcome time 有何区别？ |
| 4 | 把时间切分临时改成随机切分，记录指标差异后恢复 | 为什么离线提升可能是泄漏？ |
| 5 | 画出一条曝光到退款的时间线，解释 label maturity | 为什么近期样本不能直接标安全？ |

周末闭卷：10 分钟画出源表 → PIT 样本 → 发布 manifest；任何箭头都要说出 key 和 timestamp。

## 第 2 周：召回与 15M ANN

| 次数 | 学习与动手 | 过关口述 |
|---:|---|---|
| 6 | 读 `retrieval/multichannel.py`；跑 `test_retrieval.py` | 双塔/热门/内容/共现各补什么缺口？ |
| 7 | 读 `two_tower.py`，手算 3×3 in-batch logits/mask | false negative 从哪来？ |
| 8 | 读 `training.py`；分别开关 logQ 跑小实验 | 热门采样和 logQ 各解决什么？ |
| 9 | 读 `hnsw.py`；改变 `ef_search` 比较 recall/latency | model recall 与 index recall 为什么分开？ |
| 10 | 手算 15M×128 FP16，并列出 HNSW 额外内存 | 为什么 3.84 GB 不能当机器规格？ |

周末闭卷：从请求开始，在 5 分钟内讲完 1000 候选如何产生、去重、预算、评估和降级。

## 第 3 周：精排、校准和约束

| 次数 | 学习与动手 | 过关口述 |
|---:|---|---|
| 11 | 读 DIN/SIM 和 sequence data；跑对应测试 | 短期 attention 与长期检索有何不同？ |
| 12 | 读 DCNv2/PLE，画 shared/task expert 数据流 | 显式交叉和任务专家分别解决什么？ |
| 13 | 读 ESMM loss；从曝光空间解释 pCTCVR | CVR 为什么不能只在购买样本训练？ |
| 14 | 读 calibration；比较 raw/calibrated ECE/Brier | 0.3 什么时候能解释成 30%？ |
| 15 | 去掉 merchant/category cap 后对比集中度，再恢复 | 硬约束为什么不塞进不可审计总分？ |

周末闭卷：给出 CTR 上升但退款也上升的诊断树，不能只回答“调 loss weight”。

## 第 4 周：增量训练

| 次数 | 学习与动手 | 过关口述 |
|---:|---|---|
| 16 | `make retrieval && make incremental`，对比两个 manifest | parent/cutoff/watermark/replay 是什么？ |
| 17 | 读 `build_incremental_examples`，画 delta/replay/validation | 为什么三个窗口不能重叠？ |
| 18 | 读 stable vocab 扩容和 embedding copy | 重新排序词表为何是静默灾难？ |
| 19 | 把 replay_days 设为 0 对比 tail/长期指标，再恢复 | 灾难性遗忘如何发现和缓解？ |
| 20 | 列出 optimizer 精确 resume 所需全部状态 | warm start 和 resume 的边界是什么？ |

周末闭卷：设计“小时增量 + 周全量”的发布 DAG，包含空批、迟到、schema change 和 rollback。

## 第 5 周：实时信号

| 次数 | 学习与动手 | 过关口述 |
|---:|---|---|
| 21 | `make streaming`；查看 late/duplicate/bot/state 指标 | 为什么按 ingest 收、按 event time 算？ |
| 22 | 读 `streaming/features.py`；跑 `test_streaming.py` | watermark 是什么，过迟事件去哪？ |
| 23 | 将 lateness 从 120 改为 1 分钟对比 late rate | tolerance 如何从数据而不是拍脑袋定？ |
| 24 | 解释 state TTL、dedup TTL、max events/user | 为什么实时任务长跑后会 OOM？ |
| 25 | 设计 feature-store timeout/fallback 和 freshness 日志 | 实时 store 挂了为什么不应拖垮推荐？ |

周末闭卷：白板讲 exactly-once 的边界；必须涉及 source offset、checkpoint、sink 幂等和回放。

## 第 6 周：上线、事故与系统设计

| 次数 | 学习与动手 | 过关口述 |
|---:|---|---|
| 26 | 读 `pipelines/full.py`、`serving/engine.py` | 哪些 artifact 必须原子绑定？ |
| 27 | 改坏一个 SHA/词表顺序，确认 readiness 阻断 | 为什么 shape 相同仍可能语义错误？ |
| 28 | 读 production checklist，设计 shadow/canary/ramp | 每阶段看什么 guardrail，如何回滚？ |
| 29 | 完成作战手册中的任意 3 个故障实验并保存报告 | 症状、根因、修复、告警分别是什么？ |
| 30 | 45 分钟完整系统设计 + 15 分钟反问复盘 | 能否量化容量、取舍、边界和下一步？ |

## 记忆节奏

每个主题在第一次完成后的第 1、3、7、14 天各做一次无资料复述。复述失败时不要重读全文，
只回到对应测试和 manifest：先用输入/输出恢复结构，再补公式。建议维护一页“错题本”，只写
曾经答错的追问。

最终验收不是“我看完了”，而是拥有这些可展示产物：

1. 一份全量 vs 增量 before/after 指标和 lineage manifest；
2. 一份 watermark 参数实验（late rate、freshness、状态量）；
3. 一份 HNSW recall–latency–memory 扫描；
4. 三份故障复盘（时间泄漏、vocab 错位、实时乱序优先）；
5. 一段 10 分钟架构讲解和一段 45 分钟系统设计录音。
