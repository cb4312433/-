# CampusAgent — 校园失物招领多智能体系统

面向校园场景的失物招领智能匹配与核验系统，支持**发帖 → 结构化抽取 → 多路检索与重排 → 候选匹配**，以及**认领 → 人工中断确认（HITL Interrupt）→ 三级暗语核验 → 联系方式单次解锁 → 物品结案**。

系统在同一套 PostgreSQL + `pgvector` 与 MCP 数据边界之上，同时提供 **V2 自主决策 ReAct Agent** 与 **V1 固定流水线基线** 两种发帖匹配引擎，默认使用本地 **FastEmbed (`Qwen/Qwen3-Embedding-0.6B-Q`)** 提供零 API 成本的 1024 维语义向量，并支持无缝接入任意 OpenAI 兼容文本/视觉模型与 HTTP Rerank 服务。

---

## 系统架构

```text
                    Streamlit 前端 (frontend/app.py, :8501)
                       │  httpx：/posts、/threads、/claims、/items、/uploads
                       ▼
        ┌──────────────────────────────────────────────────────────┐
        │ FastAPI 网关 (backend/app/api/routes.py, :8100)           │
        │  SSE 事件流：start → node* → interrupt / done             │
        │                                                          │
        │  ┌────────────────────────────────────────────────────┐  │
        │  │ V2 ReAct Agent (agent_graph.py, mode="agent")      │  │
        │  │  加载 matching_skill.md + category_rules.json      │  │
        │  │  三维信任阶梯：唯一编码 code_search                  │  │
        │  │    → 视觉识别/双图核对 inspect/cross_check_images   │  │
        │  │    → 关键词/语义向量兜底 + 按品类精准追问 interrupt  │  │
        │  └────────────────────────────────────────────────────┘  │
        │  ┌────────────────────────────────────────────────────┐  │
        │  │ V1 固定流水线基线 (post_graph.py, mode="workflow")  │  │
        │  │  extract → (缺字段 interrupt 追问) → persist        │  │
        │  │  → Send 并行扇出(vector+FTS) → RRF → rerank        │  │
        │  │  → compare → (低分条件改写) → END                   │  │
        │  └────────────────────────────────────────────────────┘  │
        │  ┌────────────────────────────────────────────────────┐  │
        │  │ HITL 认领核验图 (claim_graph.py)                    │  │
        │  │  load → wait(interrupt) → 三级暗语核验 → 重试/END   │  │
        │  └────────────────────────────────────────────────────┘  │
        │  AsyncPostgresSaver（按 thread_id 持久化检查点与刷新恢复） │
        └────────────────────────────┬─────────────────────────────┘
                                     │ MCP streamable-http（5 个数据工具）
                                     ▼
        ┌──────────────────────────────────────────────────────────┐
        │ MCP 数据边界 (backend/app/mcp_server/server.py, :8200)    │
        │  persist_item_post / vector_recall / keyword_recall /    │
        │  get_item_public_detail / verify_and_unlock_claim        │
        └────────────────────────────┬─────────────────────────────┘
                                     │ psycopg 连接池 + Fernet 解密边界
                                     ▼
        PostgreSQL 16 + pgvector（1024 维 HNSW 向量索引 + GIN 全文索引）
          ├─ 本地语义向量：FastEmbed (Qwen/Qwen3-Embedding-0.6B-Q, ONNX)
          └─ 数据表：items / match_claims / LangGraph checkpoint 表
```

### 隐私与数据边界

- **公开读写以 MCP 为主**：发帖落库、向量/关键词检索、公开详情与核验解锁均通过 MCP 5 工具完成；`GET /items` 列表与 `POST /claims` 认领创建出于事务与延迟考虑直连 `Repository`。
- **发帖隐私隔离**：`POST /posts` 提交的 `contact_info` 与 `secret_clue` 先暂存于 `PendingSecretCache`，图状态与 checkpoint 中仅保存 `pending_ref`，落库调用 MCP 前取出一次即销毁。
- **单次解锁机制**：联系方式以 `FERNET_KEY` 加密存储（`contact_info_enc`），暗语仅留存于 MCP 侧数据库供核验；核验通过后解密结果写入 `UnlockCache`，仅在唯一一次 `done` SSE 事件中返回，不会进入 checkpoint、trace 或刷新恢复接口。
- **脱敏追踪**：Langfuse 未配置时自动降级为本地 JSONL（`TRACE_LOG_PATH`），自动过滤敏感字段；正常的 LangGraph `GraphInterrupt` 暂停事件记录为 `interrupted` 而非错误日志。

---

## 评测结果摘要

基于 `data/eval_dataset.json`（280 个校园失物招领物品 / 70 条 Query：exact 21、synonym 28、missing 14、no_match 7），使用真实本地 **`FastEmbed (Qwen/Qwen3-Embedding-0.6B-Q)` + `LocalLexicalReranker` + `glm-5.3`** 运行四组召回消融、属性抽取与 Judge 校准评测（完整数据见 [eval/report_latest.md](eval/report_latest.md) 与 [eval/report.json](eval/report.json)）：

> 说明：数据集为合成 + 手写混合样本，仅用于组间消融对比，不代表线上真实业务召回率。

### 1. 四组检索消融（280 物品 / 70 Query，0 errors）

| 组 | 策略 | Hit@1 | Recall@5 | MRR | FPR (no_match, n=7) | P50 (ms) | P95 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **A** | 纯向量召回（Qwen3-Embedding top20 → top5） | 0.889 | 0.881 | 0.920 | 1.000 | 544.3 | 567.9 |
| **B** | 向量 + 关键词 RRF 融合（top15 → top5） | **0.905** | 0.901 | **0.931** | 1.000 | 545.9 | 572.0 |
| **C** | B + `LocalLexicalReranker` 重排 | 0.889 | **0.933** | 0.926 | **0.000** | 551.2 | 568.6 |
| **D** | C + 低分条件改写（触发 35 次改写） | 0.889 | **0.933** | 0.926 | **0.000** | 856.5 | 1351.7 |

**核心观察（实测分析）**：
- **混合召回有效**：B 组（RRF）相比纯向量 A 组在 Hit@1（`+1.6%`）、Recall@5（`+2.0%`）、MRR（`+1.1%`）上全面提升。
- **`LocalLexicalReranker` 的真实取舍**：C 组将 Recall@5 进一步推高至 **0.933**（`+3.2%`），并将 `no_match` 误报率从 `1.000` 压降至 **`0.000`**（原因是密集语义向量 `Qwen3-Embedding` 对同域不相关句子的余弦相似度基线偏高，固定 `0.5` 阈值下 A/B 均会触发误报，而词面覆盖率有效过滤了无重叠负样本）；但纯词面重排在同义词 Query 上不如语义排序，导致 Hit@1（`0.905 → 0.889`）与 MRR（`0.931 → 0.926`）略有回落。生产环境推荐切换 Cross-Encoder Rerank API。
- **规则改写边际收益有限**：在本地语义模型已覆盖常见同义词的前提下，D 组的规则同义词扩展未带来额外精度增益，反而增加约 300–780 ms 延迟。

### 2. 结构化抽取对比（`rule` vs `glm-5.3`，35 / 280 均匀分层抽样覆盖全部 8 品类）

| 指标 / 字段 | 规则基线 (`rule`) | 混合大模型 (`glm-5.3`) | 变化 |
| --- | --- | --- | --- |
| **Overall Accuracy** | 0.563 | **0.718** | **+15.5%** |
| **Completeness** | 0.637 | **0.698** | +6.1% |
| `distinctive_features` | 0.000 | **0.743** | **+74.3%** |
| `brand` | 0.743 | **0.914** | +17.1% |
| `color` | 0.914 | **1.000** | +8.6% |
| `category` | 0.886 | **0.943** | +5.7% |
| `location_norm` | 0.943 | **0.971** | +2.8% |
| `model` / `time_hint` | 0.457 / 0.000 | 0.457 / 0.000 | 数据集部分原文省略了型号后缀与时间词 |

### 3. Judge 校准检验（`judge_calibration.json`, n=15）

- 真实 `glm-5.3` Judge 与人工校准分的 Spearman $\rho = -0.097$，`trusted (ρ ≥ 0.6) = False`。原因在于校准集人工分反映的是 Query 自身的信息区分度，而 LLM Judge 评估的是 Query 与 Top-1 候选的匹配度；评测脚本据此显式标记 Judge 为不可信，避免盲目依赖 LLM-as-a-Judge。

---

## 快速启动

### 方式 1：一键按序启动（推荐，跨平台免装 PostgreSQL）

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-dev.txt   # Windows
# source .venv/bin/activate && pip install -r requirements-dev.txt  # macOS / Linux

# 无 Docker / 无本地 PostgreSQL：自动在 .localpg 拉起 pgserver (PG 16 + pgvector)
python scripts/run_all.py --use-pgserver

# 已有外部 PostgreSQL（云数据库或本地实例）
export DATABASE_URL="postgresql://USER:PASSWORD@HOST:PORT/DATABASE"
python scripts/run_all.py

# 常用参数
python scripts/run_all.py --use-pgserver --skip-seed     # 跳过示例数据灌库
python scripts/run_all.py --use-pgserver --no-frontend   # 仅启动 MCP + API
```

`run_all.py` 按固定顺序完成数据库连通性校验 → `init_db` → 示例数据 `seed_demo` → MCP（默认 `:8001`）→ FastAPI（`:8100`）→ Streamlit（`:8501`），全部健康检查通过后输出访问地址。

### 方式 2：轻量本地脚本（`scripts/run_local.py`）

```bash
python scripts/run_local.py                  # 启动 pgserver + MCP (:8200) + API (:8100)
python scripts/run_local.py --with-frontend  # 同时启动 Streamlit (:8501)
python scripts/run_local.py --no-demo-mode   # 关闭演示放行后门
```

### 方式 3：Docker Compose

```bash
cp .env.example .env
# 生成共享 FERNET_KEY 并写入 .env
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
docker compose up --build
```

容器端口：`db` 仅绑定 `127.0.0.1:5433`、`api` `:8100`、`frontend` `:8501`；`mcp` `:8200` 仅限容器内网通信，不暴露宿主端口。上传目录通过命名卷 `uploads_data` 共享（`api` 读写、`mcp` 只读）。

### 方式 4：分进程开发模式

```bash
# 终端 1：初始化数据库 schema 与 checkpoint 表（幂等）
python -m backend.app.db.init_db

# 终端 2：启动 MCP 数据面
python -m backend.app.mcp_server.server

# 终端 3：启动 FastAPI 网关（Windows 下必须使用 run_api 以安装 SelectorEventLoop）
python -m backend.app.run_api

# 终端 4：启动 Streamlit 前端
BACKEND_URL=http://127.0.0.1:8100 streamlit run frontend/app.py
```

---

## 环境配置

配置均通过 `.env` 或环境变量注入（见 `.env.example` 与 `backend/app/config.py`），未配置外部 Key 时自动降级至本地离线能力：

| 变量组 | 默认值 | 说明 |
| --- | --- | --- |
| `DEMO_MODE` | `true` | 为 `true` 时允许演示放行（`manual_approve`）；非演示环境必须设为 `false` |
| `DATABASE_URL` | `postgresql://...@127.0.0.1:5433/campus_lost_found` | MCP、API 与 LangGraph checkpointer 共用 DSN |
| `MCP_URL` / `MCP_HOST` / `MCP_PORT` | `http://127.0.0.1:8200/mcp` | MCP Streamable HTTP 端点（`run_all.py` 默认使用 `8001`） |
| `EMBEDDING_PROVIDER` / `_MODEL` / `_DIM` | `auto` / 空 / `1024` | 设为 `fastembed` 启用本地 `Qwen/Qwen3-Embedding-0.6B-Q`；配置 OpenAI 兼容端点则走远端；否则降级 `HashingEmbedding` |
| `TEXT_LLM_BASE_URL` / `_API_KEY` / `_MODEL` | 空 | OpenAI 兼容文本模型（驱动 V2 ReAct Agent、混合抽取与比对） |
| `VISION_LLM_BASE_URL` / `_API_KEY` / `_MODEL` | 空 | 多模态视觉模型（驱动 `inspect_image` 与 `cross_check_images`） |
| `RERANK_PROVIDER` / `_BASE_URL` / `_API_KEY` / `_MODEL` | `local` | `local` 走本地词面重排；支持 `dashscope` / `siliconflow` / `jina` / `cohere`；`none` / `llm_fallback` 跳过重排 |
| `FERNET_KEY` | 空 | 联系方式加密密钥，MCP 与 API 进程必须一致；`DEMO_MODE=false` 时留空拒绝启动 |
| `LANGFUSE_PUBLIC_KEY` / `_SECRET_KEY` / `_HOST` | 空 | 留空时自动写本地脱敏 `TRACE_LOG_PATH`（默认 `logs/traces.jsonl`） |
| `UPLOAD_DIR` / `EVAL_DATABASE_URL` | `uploads` / 空 | 图片上传目录；评测库留空时每次自动拉起隔离临时 `pgserver`，绝不污染业务库 |

---

## 测试与验证

```bash
# 单元测试（快速、无外部依赖）
python -m pytest tests/unit -q

# 全量测试（单元测试 + 集成测试 + E2E）
python -m pytest -q

# 真实消融评测（默认全量；可用 --extraction-limit 控制 LLM 抽取抽样规模）
python eval/run_eval.py
python eval/run_eval.py --extraction-limit 35

# 本地端到端自检（临时库 + 临时端口 + 全链路 HTTP/SSE 校验）
python scripts/selfcheck.py --mode local
```

---

## 核心 API 速览

- `POST /posts`：发帖并开启 SSE 流（`execution_mode` 支持 `"agent"` V2 ReAct Agent 或 `"workflow"` V1 流水线）
- `GET /threads/{thread_id}`：查询/刷新恢复线程状态（支持前端 `?thread_id=` 断线续传，不暴露联系方式）
- `POST /threads/{thread_id}/resume`：提交追问补充或认领暗语恢复 `interrupt`
- `POST /claims`：发起物品认领并创建 HITL 核验线程
- `GET /items` / `GET /items/{item_id}`：公开失物招领列表与详情
- `POST /uploads`：安全图片上传（强校验扩展名与路径边界）
- `POST /agent/extract` / `GET /agent/dict`：独立规则抽取接口与校园品类/地点词典查询
- `GET /health` / `GET /eval/report`：健康检查与最新评测报告

---

## 已知单机限制与生产演进

当前实现定位为单机可完整演示与评测的参考架构，部署到多实例生产环境需完成以下演进：

1. **进程内隐私缓存 → Redis 原子消费**：`PendingSecretCache` 与 `UnlockCache` 目前为单进程内存字典，多 Worker 或重启会导致暂存丢失；生产环境应替换为 Redis `SETEX` + `GETDEL` 原子单次消费。
2. **密钥与演示后门治理**：`FERNET_KEY` 生产环境必须通过 KMS / Secret Manager 注入并支持密钥轮换（`MultiFernet`），且强制 `DEMO_MODE=false` 关闭 `manual_approve` 演示路径。
3. **重排器升级**：`LocalLexicalReranker` 仅依赖分词重叠，在同义词场景会轻微折损 Hit@1（见上方评测分析）；生产环境建议通过 `RERANK_PROVIDER` 切换为 Cross-Encoder Rerank API（如 DashScope `gte-rerank` 或 SiliconFlow `bge-reranker`）。
4. **服务间鉴权与限流**：当前 MCP 数据面为内网无认证服务，生产环境需补充用户身份认证（校园统一登录/OAuth2）、MCP 服务间 mTLS/Token 鉴权及接口限流。

---

## 目录结构

```text
campus-agent/
├─ backend/app/
│  ├─ api/            # FastAPI 路由、SSE 流式网关与异常处理
│  ├─ db/             # psycopg 连接池、ddl.sql、init_db、Repository、Fernet 加解密
│  ├─ graphs/         # agent_graph.py (V2 ReAct) / post_graph.py (V1 基线) / claim_graph.py (HITL 认领)
│  ├─ mcp_server/     # Streamable HTTP MCP 服务端（5 工具）与客户端
│  ├─ services/       # FastEmbed/OpenAI 向量、混合抽取、视觉分析、Reranker、脱敏 Tracing、UnlockCache
│  ├─ skills/         # matching_skill.md（V2 Agent 匹配策略 SOP）
│  ├─ config.py       # pydantic-settings 配置
│  └─ run_api.py      # 跨平台 API 启动入口（Windows SelectorEventLoop 兼容）
├─ frontend/          # Streamlit 三页签：发帖匹配 / 招领大厅 / 评测看板
├─ data/              # campus.json、category_rules.json、demo_seed.json、eval_dataset.json、judge_calibration.json
├─ eval/              # 四组消融评测脚本、report.json、report_latest.md
├─ scripts/           # run_all.py、run_local.py、selfcheck.py、seed_demo.py、reembed.py
├─ tests/             # unit / integration / e2e
├─ docker-compose.yml / Dockerfile / .env.example
└─ README.md
```
