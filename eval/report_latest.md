# 校园失物招领 Agent — 四组消融评测报告

- 生成时间：2026-12-22T10:15:58Z
- 数据集：280 个物品 / 70 条 Query
- 模型配置：embedder=`FastEmbedEmbedding(Qwen/Qwen3-Embedding-0.6B-Q)` / reranker=`LocalLexicalReranker` / text_llm=`glm-5.3`
- Query 类型：exact 21 / synonym 28 / missing 14 / no_match 7
- FPR 判定阈值：0.5
- FPR 判定定义：A/B 组用 top1 候选的向量余弦相似度（1-distance）≥0.5 判定 no_match query 是否 flagged（B 的 top1 若仅来自 FTS 则无该分数、不计入）；C/D 组用 top1 rerank 分数≥0.5 判定；无可用分数的 query 不计入 FPR；组内没有可判定样本时 fpr=null，不伪报 1.0
- 免责声明：**合成+手写混合，仅组间对比，不代表线上真实召回率**

## 四组消融指标

| 组 | Hit@1 | Recall@5 | MRR | FPR | P50 (ms) | P95 (ms) | n | errors |
|---|---|---|---|---|---|---|---|---|
| A | 0.889 | 0.881 | 0.920 | 1.000 | 544.272 | 567.937 | 70 | 0 |
| B | 0.905 | 0.901 | 0.931 | 1.000 | 545.892 | 572.019 | 70 | 0 |
| C | 0.889 | 0.933 | 0.926 | 0.000 | 551.177 | 568.621 | 70 | 0 |
| D | 0.889 | 0.933 | 0.926 | 0.000 | 856.499 | 1351.726 | 70 | 0 |

> Hit@1 / Recall@5 / MRR 仅在有 `expected_item_ids` 的 Query 上计算；FPR 仅在 `no_match` Query 上计算，且只有 top1 判定分数 ≥ 阈值才 flagged；组内没有可判定样本时 FPR 记为 `null`（而非 1.000）。

## Bootstrap 95% CI（1000 次重采样）

| 组 | Hit@1 | Recall@5 | MRR | FPR |
|---|---|---|---|---|
| A | [0.810, 0.952] | [0.810, 0.940] | [0.858, 0.971] | [1.000, 1.000] |
| B | [0.825, 0.968] | [0.837, 0.952] | [0.873, 0.978] | [1.000, 1.000] |
| C | [0.794, 0.952] | [0.885, 0.972] | [0.866, 0.971] | [0.000, 0.000] |
| D | [0.794, 0.952] | [0.881, 0.972] | [0.867, 0.971] | [0.000, 0.000] |

### 管线行为记录

| 组 | vector_calls | keyword_calls | rrf_calls | rerank_calls | rewrite_calls |
|---|---|---|---|---|---|
| A | 70 | 0 | 0 | 0 | 0 |
| B | 70 | 70 | 70 | 0 | 0 |
| C | 70 | 70 | 70 | 70 | 0 |
| D | 105 | 105 | 105 | 105 | 35 |

- 改写方法：`attrs+synonyms`；具体改写后的 query 见 `report.json` 的 `groups.<组>.trace.rewrites`。

### 四组定义

- **A**：仅向量召回：vector top20 → top5
- **B**：向量+关键词 RRF：vector top20 + keyword top20 → RRF top15 → top5
- **C**：B + 重排：RRF top15 → rerank top5（reranker 为空/失败回退 B top5）
- **D**：C + 条件改写：C top score < 0.55 时用 attrs+校园同义词扩展改写并重跑 B/C 一次

## 抽取质量（rule vs llm）

- llm_mode：`llm`
- 抽样规模：35 / 280 条物品（按索引均匀分层抽样，覆盖全部品类；rule 与 llm 在同一子集上对比）

| 方法 | completeness | overall |
|---|---|---|
| rule | 0.637 | 0.563 |
| llm | 0.698 | 0.718 |

| 字段 | rule accuracy | llm accuracy |
|---|---|---|
| category | 0.886 | 0.943 |
| brand | 0.743 | 0.914 |
| model | 0.457 | 0.457 |
| color | 0.914 | 1.000 |
| distinctive_features | 0.000 | 0.743 |
| location_norm | 0.943 | 0.971 |
| time_hint | 0.000 | 0.000 |

## Judge 对齐

- 校准数据源：人工校准金标（judge_calibration.json）
- 样本数 n：15
- Spearman ρ：-0.097
- trusted（ρ ≥ 0.6）：False
- 评分方式：LLM judge（仅公开 query + 公开属性）

## 成本

- embedding_per_item：0.0
- query_per_call：0.0
- method：`not instrumented`
- 说明：本次配置了真实 Key，但 token/计费未埋点，成本按 0 记录（诚实标注为未测量）。

## 运行错误

- 无
