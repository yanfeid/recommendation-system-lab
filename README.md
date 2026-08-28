# Recommendation System Lab

一套可以在本机跑通、又按 15M 商品生产规模来思考的完整推荐系统实验仓库：多路召回（双塔为主）→ 1000 候选 → 多目标精排 → 校准 → 约束重排 → 在线服务 → 实验与灰度。

重点不是堆模型名，而是把大规模系统最容易出事故的三条链路都做成可执行证据：**离线全量
训练、带 replay/lineage 的增量 warm start、带 watermark/state TTL 的实时信号**。完整的容量、
踩坑和面试表达见 [`docs/large_scale_playbook.md`](docs/large_scale_playbook.md)，逐次复习计划见
[`docs/review_roadmap.md`](docs/review_roadmap.md)。
本次可复现的 before/after 数字保存在
[`docs/experiment_log.md`](docs/experiment_log.md)，避免只展示一次性终端输出。

> 数据全部由代码合成，只模仿通用 marketplace + payment funnel 的统计特征与工程难点，不包含、推断或复刻 PayPal 的内部字段、数据或实现。仓库与 PayPal 无隶属关系。

## 你最终要跑通的系统

```mermaid
flowchart LR
  subgraph Sources[数据源]
    Catalog[商品/库存/商家]
    Client[曝光/点击/加购]
    Payment[授权/捕获/退款/拒付]
  end

  subgraph Offline[离线训练与发布]
    Lake[(事件湖<br/>event_ts + ingest_ts)]
    QA[契约与质量门禁]
    Samples[Point-in-time 样本<br/>时间切分 + label maturity]
    FS[(Feature Store<br/>offline snapshot)]
    TT[双塔训练<br/>in-batch negatives + sampled softmax/logQ]
    ItemEmb[15M Item Embeddings]
    HNSW[(ANN / HNSW<br/>版本化蓝绿索引)]
    Rank[DIN + SIM + DCNv2 + PLE + ESMM<br/>CTR/CVR/Margin/Risk]
    Cal[分 surface/market 校准]
    Registry[(Model Registry)]
  end

  Catalog --> Lake
  Client --> Lake
  Payment --> Lake
  Lake --> QA --> Samples
  Samples --> FS
  FS --> TT --> ItemEmb --> HNSW
  FS --> Rank --> Cal --> Registry

  subgraph Online[在线请求链路]
    Req[Recommendation Request]
    OFS[(Online Features)]
    Multi[多路召回<br/>Two-tower / 热门 / 内容 / 共现]
    Union[去重 + 配额 + 归一化<br/>Top 1000]
    Fine[精排<br/>四目标预测]
    Policy[校准 + Utility Policy]
    ReRank[重排<br/>风险/库存/商家上限/多样性/探索]
    Resp[Top 20 + reason codes]
    Log[完整曝光日志<br/>模型/特征/索引/策略版本]
  end

  Req --> OFS --> Multi
  HNSW --> Multi
  Multi --> Union --> Fine
  Registry --> Fine
  Fine --> Policy --> ReRank --> Resp --> Log
  Log --> Lake
```

关键边界：模型给出预测，策略层决定业务效用，重排层执行硬约束。不要把风险阈值、商家上限或探索配额偷偷学进一个不可审计的总分里。

## 5 分钟跑起来

依赖：Python 3.10+、[`uv`](https://docs.astral.sh/uv/)。

```bash
git clone https://github.com/yanfeid/recommendation-system-lab.git
cd recommendation-system-lab
uv sync --extra all

# 一条命令运行数据、召回、HNSW、五算法精排、校准、重排和联合在线回放
uv run recsys-lab run-all --config configs/local.yaml

# 测试
uv run pytest -q

# 大规模必修：全量 base → 增量 warm start → 实时事件回放
make retrieval
make incremental
make streaming

# 在线服务
uv run uvicorn recsys_lab.serving.app:app --reload --port 8080
```

### VS Code 解释器

请直接用 VS Code 打开 `recommendation-system-lab` 目录。仓库内的 `.vscode/settings.json` 会把
Python 解释器设为 `.venv/bin/python`，并启用 pytest。若状态栏仍显示系统 Python，运行
`Python: Select Interpreter`，选择 `recommendation-system-lab/.venv/bin/python`。

不要用 `/Library/Developer/CommandLineTools/usr/bin/python3 tests/test_*.py`：它是没有项目依赖
的系统 Python，而且测试文件应交给 pytest 收集。正确命令是：

```bash
cd recommendation-system-lab
uv sync --extra all       # 首次安装或依赖变化后运行
uv run pytest -q          # 全部测试
uv run pytest -q tests/test_retrieval.py  # 单个测试文件
```

本项目使用标准 `pyproject.toml` 声明直接依赖、`uv.lock` 锁定完整传递依赖，不另外手写一份
容易漂移的 `requirements.txt`。若某个部署平台强制要求 requirements 文件，应从 lock 导出，
而不是人工维护第二份依赖清单。

请求一个已知用户：

```bash
curl -s http://localhost:8080/v1/recommendations \
  -H 'content-type: application/json' \
  -d '{"user_id":"usr_000000","surface":"home","limit":20}'
```

输出位置：

- `data/generated/*.parquet`：实体和事实表（被 Git 忽略，可重复生成）
- `data/generated/manifest.json`：行数、路径、契约检查结果
- `artifacts/metrics.json`：CTR/CVR/risk 的 AUC、log loss、ECE
- `artifacts/reranked_sample.parquet`：一个请求的重排结果
- `artifacts/retrieval/model.pt`：query/item tower 参数
- `artifacts/retrieval/embeddings.npz`：带 ID 的用户/商品归一化向量
- `artifacts/retrieval/hnsw.bin`：用同一批 item embedding 构建的 HNSW 图索引
- `artifacts/retrieval/manifest.json`：训练参数、Recall@K、coverage 和 artifact SHA-256
- `artifacts/deep_ranking/ranker.pt`：DIN/SIM/DCNv2/PLE/ESMM 模型
- `artifacts/deep_ranking/conversion_calibrator.joblib`：分 surface isotonic 校准器
- `artifacts/deep_ranking/manifest.json`：多目标指标与模型/校准器版本
- `artifacts/full/replay_scored_candidates.parquet`：多路召回后的 1000→精排候选
- `artifacts/full/replay_recommendations.parquet`：经过校准和约束重排的最终 Top 20

## 仓库地图

```text
configs/
  local.yaml               # laptop profile
  scale_15m.yaml           # 15M 容量/集群 profile，不能直接在笔记本运行
docs/
  data_dictionary.md       # 字段、自然键与故意注入的坑
  production_checklist.md  # 上线九关、guardrails、MDE
  large_scale_playbook.md  # 全量/增量/实时、容量、12 个故障实验
  review_roadmap.md        # 30 次递进复习与闭卷验收
  experiment_log.md        # 固定 seed 的全量/增量/实时 before-after 证据
notebooks/
  01_end_to_end_walkthrough.ipynb  # 中文逐步教学：数据到重排
src/recsys_lab/
  data/                    # 数据契约与有偏合成器
  features/                # 去重、时间切分、PIT 特征、label maturity、IPS
  retrieval/               # popular/content/co-occurrence、union、双塔与 ANN
  streaming/               # event-time watermark、去重、TTL、实时窗口特征
  ranking/                 # PIT 序列、五算法深度精排、校准、约束重排
  evaluation/              # Recall/NDCG/ECE
  pipelines/retrieval.py   # 双塔训练、embedding、HNSW
  pipelines/incremental_retrieval.py # replay + warm start + lineage
  pipelines/streaming.py   # 按 ingest 顺序回放 append-only 事件流
  pipelines/deep_ranking.py # 深度精排、校准、重排
  pipelines/full.py        # 总 DAG、SHA 门禁、联合 replay
  serving/engine.py        # 离线 replay 与 API 共用的完整在线引擎
  serving/app.py           # FastAPI 协议层
tests/                     # 数据、召回、logQ、ANN、重排单测
```

## 建议学习方式

这个仓库按“可运行教材”维护：源码中的注释说明实现选择、失败模式和生产替换边界；notebook
负责把这些模块按顺序串起来，但不会复制另一份业务实现。

```bash
# 安装 notebook 环境并启动
uv sync --extra all
uv run jupyter lab notebooks/01_end_to_end_walkthrough.ipynb

# 也可以无界面执行整本 notebook，验证所有单元仍能顺序运行
uv run jupyter nbconvert \
  --to notebook --execute notebooks/01_end_to_end_walkthrough.ipynb \
  --output /tmp/recsys-lab-walkthrough.ipynb
```

## 唯一推荐学习顺序

不要从 `run-all` 或深度网络内部开始读。按下面顺序学习，每一阶段先运行测试，再进入下一层：

| 顺序 | 学习目标 | 先读代码 | 运行命令 | 必须能回答的问题 |
|---:|---|---|---|---|
| 1 | 数据粒度与契约 | `data/contracts.py` → `data/generate.py` | `make data` | 每张表一行是什么？自然键是什么？ |
| 2 | 样本与时间正确性 | `features/build.py` → `ranking/sequence_data.py` | `pytest tests/test_data.py tests/test_sequence_data.py` | 为什么只能用 `history_ts < target_ts`？ |
| 3 | 多路召回 | `retrieval/multichannel.py` | `pytest tests/test_retrieval.py` | 每路解决什么覆盖缺口？Union 如何去重？ |
| 4 | 双塔训练 | `retrieval/two_tower.py` → `retrieval/training.py` | `make retrieval` | in-batch negative、false negative、logQ 分别是什么？ |
| 5 | ANN | `retrieval/hnsw.py` | `make retrieval` | 模型 Recall 与 index recall 为什么必须分开？ |
| 6 | DIN / SIM | `ranking/deep_model.py` 的 `DINAttention`、`SIMEncoder` | `pytest tests/test_deep_ranking.py` | 短历史 attention 与长历史检索有什么区别？ |
| 7 | DCNv2 / PLE | 同文件的 `CrossNetV2`、`PLELayer` | `make deep-ranking` | 显式交叉和任务专家分别解决什么？ |
| 8 | ESMM 与多目标 loss | `deep_model.py` → `deep_training.py` | `make deep-ranking` | 为什么 pCTCVR 在全曝光空间训练？ |
| 9 | 校准与策略 | `calibration.py` → `multitask.py` → `rerank.py` | `pytest tests/test_calibration.py tests/test_ranking.py` | 0.3 何时才能解释成 30%？硬约束为何不进模型？ |
| 10 | 总 DAG 与在线 | `pipelines/full.py` → `serving/engine.py` → `serving/app.py` | `make full`，然后 `make serve` | model/index/vocab/calibrator 如何保证同版本？ |
| 11 | 增量训练 | `pipelines/incremental_retrieval.py` → `training.py` 的 stable vocab | `make incremental` | warm start 与精确 resume 有何不同？为何需要 replay？ |
| 12 | 实时信号 | `streaming/features.py` → `pipelines/streaming.py` | `make streaming` | ingest/event time、watermark、TTL、幂等分别解决什么？ |

Notebook 是辅助入口，不是唯一事实来源。逐格运行你自己的
[`notebooks/01_end_to_end_walkthrough.ipynb`](notebooks/01_end_to_end_walkthrough.ipynb)，然后按表格
跳进正式模块。总 DAG 的子命令也可以单独运行：

```bash
uv run recsys-lab generate --config configs/local.yaml
uv run recsys-lab train-retrieval --config configs/local.yaml
uv run recsys-lab train-deep-ranker --config configs/local.yaml
uv run recsys-lab run-all --config configs/local.yaml
```

注释遵循三层结构：模块 docstring 解释“这个模块为什么存在”，函数 docstring 解释输入输出与
边界，行内注释只解释不明显的决策和坑。不会给 `i += 1` 这类显然语句写同义注释，因为那会
淹没真正重要的信息。

## Mock 数据不是“均匀随机数”

生成器先产生 latent user preference、商家质量/风险、商品价格/质量/长尾热度，再用一个**有偏的旧策略**决定曝光，用位置、偏好匹配、价格亲和度和质量决定点击/加购/购买。因此你会真的遇到：

- logging policy 的曝光偏差和 position bias；
- Zipf 热度与严重长尾；
- 冷启动商品在观察窗口中途上架；
- `event_ts` 与 `ingest_ts` 不同，且有迟到事件；
- transport retry、bot、同 request 重复 item；
- authorization 之后几天到几周才发生 refund/chargeback；
- 极度稀疏的 CVR/risk label；
- propensity 与 IPS 权重截断。

主要表为 `users`、`merchants`、`items`、`impressions`、`events`、`transactions`。完整定义见 [`docs/data_dictionary.md`](docs/data_dictionary.md)。固定 seed 后数据完全可复现。

## 15M 商品如何落地

`configs/scale_15m.yaml` 是容量规划契约，不是让 pandas 生成十亿曝光的命令。真正放大时保持表和样本语义不变，替换执行层：

| 本地实现 | 15M 生产替换 | 不变的接口/检查 |
|---|---|---|
| pandas + Parquet | Spark/Beam + object storage/warehouse | 自然键、event time、PIT join、manifest |
| `BruteForceANN` | Faiss/HNSW/vector service，分片并蓝绿发布 | cosine embedding、top K、index version |
| 本地 PyTorch DIN/SIM/DCNv2/PLE/ESMM | GPU 分布式训练 + sharded embedding | 四个 calibrated outputs |
| process cache | Redis/managed online feature store | feature name、freshness、default、version |
| FastAPI 单进程 | stateless service + autoscaling + circuit breaker | request/response、reason code、version log |

一个粗略内存下界：15M × 128-d × FP16 ≈ **3.84 GB 原始向量**。HNSW 的图、ID 映射、allocator 和副本会显著增加内存，实际容量要用目标 `M`、分片数、复制因子和峰值余量压测，不能只拿 3.84 GB 做机器规格。索引发布使用：离线构建 → recall/延迟验收 → shadow load → 原子切 alias → 保留上一版回滚。

## 召回：为什么不是只有双塔

建议的 1000 候选预算起点：

| 通道 | 预算 | 作用 |
|---|---:|---|
| 双塔 ANN | 700 | 主个性化通道 |
| 行为共现 / item-to-item | 150 | 捕获短期和局部意图 |
| 内容相似 | 80 | 新品与低交互商品 |
| 分 market/category 热门 | 50 | 稳定兜底 |
| 探索池 | 20 | 获取新策略支持集 |

Union 时保留 `channels`、各通道原始 rank/score、索引版本；先做通道内标准化，再去重和预算裁剪。离线除了 Recall@1000，还要看每通道 incremental recall、候选重合率、空结果率、tail/cold recall 与 latency。

双塔训练从简单路径开始：正例用成熟 purchase，也可将 click/cart/purchase 做加权多行为；负例组合 in-batch、曝光未点、hard negatives、按热度采样。只要负采样分布不是均匀的，就记录采样概率并做 logQ correction；同一用户/重复正例造成的 false negative 要 mask。线上 query tower 与离线 item tower 的 preprocessing 和模型版本必须成对发布。

### 当前双塔训练命令具体做了什么

`train-retrieval` 已经不是只定义网络结构的占位代码，它会顺序执行：

1. 按 `event_ts` 将正反馈切为 train/validation；
2. 只用 train 统计 `count(item)^alpha` 采样概率，避免 validation 泄漏；
3. 建立稳定 user/item vocabulary，并保留 row 0 作为 OOV；
4. 用 batch 对角线作为正例、其他列作为 in-batch negatives；
5. mask 同用户的其他正例和相同 item，减少 false negative；
6. 可开关执行 `logit - log(Q(item))`，便于做 ablation；
7. 导出全部 item embedding，用 brute-force cosine 作为 ANN ground truth；
8. 构建 HNSW 并单独报告相对 exact Top-K 的 index recall 与 p50/p95/p99 延迟；
9. 报告业务 Recall@K 和 user coverage，并用 SHA-256 绑定 model、embeddings 与 index。

当前还是 ID-only tower，所以训练期无行为用户和全新商品无法泛化。代码不会把这些随机
embedding 的结果伪装成有效召回，而是把它们排除出 Recall 并降低 `user_coverage`。下一步
加入 user/item/context feature tower 后，应同时观察 Recall 和 coverage 是否提升。

### 增量训练具体做了什么

`train-incremental-retrieval` 从已发布全量模型开始，使用 `previous_cutoff..source_watermark`
的新样本和一段历史 replay 做 weights-only warm start。旧 vocabulary row 永不重排；新 ID 只在
末尾追加，旧 embedding 按业务 ID 拷贝。候选版本写入独立目录，manifest 保存父模型 SHA、
窗口、replay 量和 `optimizer_reset` 语义，验证后才允许切 serving alias。

这不是精确续训：没有恢复 optimizer moments、scheduler、AMP scaler、RNG 和 dataloader
offset。若生产要求 bit-for-bit resume，这些状态必须与数据快照一起 checkpoint。即使有增量链路，
仍需要周期全量训练吸收迟到修正、重置长期偏差和重建 ANN tombstone。

### 实时信号具体做了什么

`replay-stream` 按 `ingest_ts` 接收 append-only 事件，按 business key 去 transport retry，按
`event_ts` 更新用户 state；watermark 之前的过迟事件计入 side-output 指标，允许窗口内乱序，
同时对 history 和 dedup state 设置 TTL/硬上限。请求特征严格过滤 `history_ts < request_ts`，
导出 5 分钟/1 小时/24 小时点击、加购、购买计数以及最近意图和 freshness。

生产版将本地 keyed state 换成 Flink/Beam state backend，将快照换成 online feature store，但
事件时间、幂等、watermark、TTL、fallback 和 parity 这些接口契约不变。

## 精排、校准与重排

`train-deep-ranker` 已把五个结构组合在同一个可运行模型中：

- DIN：对最近点击做候选相关 attention；
- SIM：从更长历史按候选相似度取 Top-K，再做精细 attention；
- DCNv2：与 deep MLP 并行学习显式高阶交叉；
- PLE：每个目标拥有 shared experts 和 task-specific experts；
- ESMM：在 impression 全空间联合学习 `pCTR`、`pCVR_given_click` 和 `pCTCVR`。

精排输出的 `p_conversion=0.3` 只有校准后才可解释成近似 30%。仓库在 validation 上做 isotonic，并支持 surface 分组和 global fallback。生产需要按 market/surface/device/price bucket 评估 reliability diagram、ECE/Brier，并单独版本化 calibrator。

最终 utility 是显式策略：

```text
utility = w_ctr·pCTR + w_cvr·pCVR + w_margin·normalized_margin - w_risk·pRisk
```

之后重排执行库存/合规/风险硬过滤、商家和品类上限、多样性以及可控探索。权重、阈值、cap 和探索槽都要进入曝光日志，支持重放。

## 从 00 到 09 的开发顺序

| 幕 | 这套仓库里要完成的实验 | 过关条件 |
| 00 起点 | 写清 15M、1000 候选、p99 latency、目标/约束 | 容量表和 SLO 可计算 |
| 01 数据 | 生成 → 合同检查 → 延迟/重试/bot 审计 | key/null/freshness/RI 告警 |
| 02 样本 | impression 样本、成熟窗口、event-time split | 无随机切分、无未来泄漏 |
| 03 特征 | 用户/商品/交叉/上下文，离在线同定义 | PIT join + online/offline parity |
| 04 双塔 | baseline → hard negative → logQ → false-negative mask | 分 slice Recall@1000 提升 |
| 05 ANN | exact 对照 HNSW，扫 `M/efConstruction/efSearch` | recall-latency-memory Pareto |
| 06 精排 | baseline → DCNv2 → DIN/SIM → PLE/ESMM | 多目标与 guardrail 同时达标 |
| 07 重排 | hard filter、cap、MMR/多样性、探索 | 约束零违规且效用可接受 |
| 08 校准 | global → group → drift monitoring | ECE/Brier 与 reliability 稳定 |
| 09 上线 | replay → shadow → interleaving/A-B → ramp | SLO、MDE、回滚演练通过 |

## 最值得主动踩的坑

1. 用随机 train/test split，观察离线指标虚高，再改成严格时间切分。
2. 故意让 refund/chargeback label 未成熟，量化 risk head 的 label flip。
3. 删除 logQ correction，看双塔是否更偏热门。
4. 不记 propensity，再尝试评估新策略，体会 support violation 为什么无法“统计修复”。
5. 离线 item embedding 用新模型、线上 query tower 留旧模型，验证版本门禁。
6. 让在线默认值和离线 null fill 不同，做 feature parity diff。
7. 只优化 global AUC，再看 cold start、长尾、market、surface 的退化。
8. 直接按未校准的 CVR 算 GMV，再比较校准后的金额偏差。
9. 去掉 merchant cap 与多样性，观察头部集中和重复体验。
10. 让 ANN 增量更新只加不删，检查下架/无库存商品泄漏。
11. 对新旧 ID 重新排序再 warm start，观察 embedding row 静默错位；然后恢复 append-only vocab。
12. 把 watermark 从 120 分钟降到 1 分钟，量化 late rate 与实时特征缺失的变化。

生产上线 checklist 在 [`docs/production_checklist.md`](docs/production_checklist.md)。

## 当前边界与下一轮扩展

本仓库已经完成单机端到端闭环，但它不是可以直接承载 15M 商品真实流量的平台。生产化仍需按顺序增加：

1. Beam/Spark 的 PIT join 与分区回填；
2. 双塔 user/item feature tower、hard-negative miner 与分布式负例池；
3. SIM 外部长期行为检索服务、文本/图片 embedding 和 sharded feature embedding；
4. model/index/feature 三版本 registry、蓝绿发布与自动回滚；
5. Kafka replay、shadow diff、Prometheus dashboard 与容量压测；
6. A/B assignment、曝光归因、MDE/power calculator 和自动 ramp controller。

安全提示：如果以后接真实企业数据，只提交 schema、合成 fixture 和匿名聚合指标；不要把内部表名、字段样例、凭证、日志或用户/商家标识复制进这个仓库。
