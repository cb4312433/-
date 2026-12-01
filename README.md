# 校园失物招领 Agent · M0→M5

一个可本地离线演示的校园失物招领系统：**发帖 → 结构化抽取 → 混合召回 → 重排/改写 → 候选匹配**，
以及**认领 → 人工确认（HITL interrupt）→ 三级暗语核验 → 联系方式解锁 → 物品 resolved**。
公开读写以 MCP 数据面为主；`GET /items` 列表与 `POST /claims` 的认领落库直接调用 Repository（事务/延迟需要），并未全部绕 MCP。联系方式仅以 Fernet 密文存储，暗语以明文留在 MCP 侧数据库供核验；二者都不会进入 LangGraph checkpoint、trace 或 SSE 公共事件。

> 本仓库的 Docker 路径只在本机开发沙箱中做了**静态 compose 校验**（无 Docker/WSL/管理员权限，
> `scripts/selfcheck.py --mode docker --dry-run` 输出 `SKIP: docker not installed`）。
> 真实端到端验证使用 **无 Docker 的 `scripts/selfcheck.py --mode local`**，不是 Docker 启动。

## 架构

```text
                    Streamlit (frontend/app.py, :8501)
                        │  httpx：/posts、/threads、/claims、/items
                        ▼
        ┌──────────────────────────────────────────────┐
        │ FastAPI 网关 backend/app/api/routes.py :8100 │
        │  SSE：start → node* → interrupt / done        │
        │  ┌────────────────────────────┐              │
        │  │ Graph A：发帖匹配           │              │
        │  │ extract → (追问 interrupt)  │              │
        │  │ → persist → Send 扇出        │              │
        │  │ → RRF → rerank → compare    │              │
        │  │ → (低分) rewrite → END      │              │
        │  └────────────────────────────┘              │
        │  ┌────────────────────────────┐              │
        │  │ Graph B：认领核验           │              │
        │  │ load → wait(interrupt)      │              │
        │  │ → verify(三级) → 重试/END   │              │
        │  └────────────────────────────┘              │
        │  AsyncPostgresSaver（thread checkpoint 恢复）│
        └──────────────┬───────────────────────────────┘
                       │ MCP streamable-http（5 个工具）
                       ▼
        ┌──────────────────────────────────────────────┐
        │ MCP server backend/app/mcp_server/server.py  │
        │  :8200/mcp                                   │
        │  persist_item_post / vector_recall /         │
        │  keyword_recall / get_item_public_detail /   │
        │  verify_and_unlock_claim                     │
        └──────────────┬───────────────────────────────┘
                       │ psycopg 连接池（Fernet 解密只在此边界内）
                       ▼
        PostgreSQL 16 + pgvector（Docker: db:5432 / 本机: 127.0.0.1:5433）
        items / match_claims / LangGraph checkpoint 表
```

**隐私边界**

- `POST /posts` 的 `contact_info` / `secret_clue` 先进入进程内 `PendingSecretCache`，图状态里只有 `pending_ref`；
  `persist_item` 调 MCP 前才取出一次。
- 认领核验通过后，MCP/repository 解密出的联系方式写入 `UnlockCache`，只在唯一一个 `done` 事件中输出；
  checkpoint 里只有 `contact_unlocked=True`。
- MCP 工具只返回公开投影；异常只按异常类名映射安全文案，不回显 provider 文本。
- 埋点日志（Langfuse 未配置时写本地 JSONL）不记录联系方式/暗语。

## M0 → M5 对照

| 阶段 | 交付内容 | 主要位置 |
| --- | --- | --- |
| M0 | 规则抽取基线：`POST /agent/extract`、`GET /agent/dict`（不依赖 M1-M5 lifespan） | `backend/app/services/extractor.py`、`backend/app/api/routes.py` |
| M1 | 数据库与契约：PostgreSQL + pgvector、`items`/`match_claims`、状态机、60 条 demo seed | `backend/app/db/`、`data/demo_seed.json`、`scripts/seed_demo.py` |
| M2 | 混合抽取（规则 → TEXT_LLM → VISION_LLM 可降级）+ 缺字段 interrupt 追问 | `backend/app/services/extractor.py`、`backend/app/graphs/post_graph.py` |
| M3 | Graph A：向量 + FTS 并行召回、RRF、Rerank、LLM/启发式比对、低分查询改写 | `backend/app/graphs/post_graph.py`、`backend/app/services/` |
| M4 | streamable-http MCP 五工具 + Fernet + 三级核验 + 乐观锁 409 + Graph B HITL | `backend/app/mcp_server/`、`backend/app/db/repository.py`、`backend/app/graphs/claim_graph.py` |
| M5 | SSE 网关、Streamlit 三页签、Langfuse 降级、评测四组消融、Docker/无 Docker 交付与 selfcheck | `backend/app/api/`、`frontend/`、`eval/`、`docker-compose.yml`、`scripts/` |

## 四种启动方式

### 1) 一键按序启动（`scripts/run_all.py`，跨平台推荐）

`run_all.py` **不假设本机 5432**：`DATABASE_URL` 可以是云数据库、远端 PostgreSQL
或本机 pgserver，主机/端口/库名全部来自 DSN。

```bash
# 已有 PostgreSQL（云数据库/远端/本机均可）
export DATABASE_URL="postgresql://USER:PASSWORD@HOST:PORT/DATABASE"
python scripts/run_all.py

# Windows PowerShell
$env:DATABASE_URL="postgresql://USER:PASSWORD@HOST:PORT/DATABASE"; python scripts/run_all.py

# 无 Docker 且本机没有 PostgreSQL：自动在 .localpg 启动 pgserver
python scripts/run_all.py --use-pgserver

# 常用选项
python scripts/run_all.py --skip-seed        # 跳过 demo seed
python scripts/run_all.py --no-frontend      # 只启动 MCP + API
python scripts/run_all.py --mcp-port 8001 --api-port 8100
```

固定启动顺序（全部通过探测后才打印 URL）：

1. 校验数据库连通性 → `init_db`（schema、pgvector 索引、LangGraph checkpoint 表）；
2. 空库时 `seed_demo`（已有 demo 数据则跳过）；
3. MCP `127.0.0.1:8001`（启动后 TCP 探测，最多约 20s）；
4. FastAPI `127.0.0.1:8100`（轮询 `GET /health`，要求 `status=ok` 且 `mcp=connected`）；
5. Streamlit `127.0.0.1:8501`（`BACKEND_URL=http://127.0.0.1:8100`）。

脚本为所有子进程注入同一个 `FERNET_KEY`：未配置且 `DEMO_MODE=true` 时使用代码内置的公开演示密钥并打印告警（**不会修改 `.env`**）；`DEMO_MODE=false` 时未配置会直接失败。生产/多主机部署仍应显式设置 `FERNET_KEY`。
PID 与日志写入 `.tmp/run_all/`；任一子进程提前退出会打印该进程日志尾部并停止其余进程，
Ctrl+C 会终止所有子进程，`--use-pgserver` 时同时关闭本机 PostgreSQL。

> 注意端口差异：`run_all.py` 默认 MCP **8001**；`run_local.py` 与
> `.env.example` 的独立启动默认 MCP **8200**。两者都不发布 Docker 端口。

### 2) Docker Compose（有 Docker 时）

```bash
cp .env.example .env
# FERNET_KEY 必填共享值；可用下面的命令生成后写入 .env
python -c "from cryptography.fernet import Fernet;print(Fernet.generate_key().decode())"
docker compose up --build
```

服务与端口：`db` `127.0.0.1:5433`（容器内 5432，仅绑定回环，供 seed/selfcheck）、`api` 8100、`frontend` 8501；
`mcp` 的 8200 **不发布宿主端口**，只在 compose 网络内由 API 访问。
`mcp`/`api`/`frontend` 通过 `env_file: .env` 读取配置；`DATABASE_URL`、`MCP_URL` 等由 compose 指向容器网络。
上传目录使用命名卷 `uploads_data`：`api` 读写、`mcp` **只读**挂载，因此带图发帖的 `image_path`
在 MCP 持久化边界可见（不再依赖宿主 `./uploads` 的权限/属主）。

> **安全警告**：`DEMO_MODE=true` 的 `manual_approve` 是**仅限本机演示**的后门；MCP 工具是无认证的数据面，
> 必须保持内网（compose 已移除此端口映射，切勿手工加回）。面向真实用户/生产部署时必须增加认证、授权、
> 限流并关闭演示后门（`DEMO_MODE=false`），且不要使用 compose 里的固定 demo 凭据。

常用命令：

```bash
docker compose ps
docker compose logs -f api
docker compose down -v   # 连同数据库 volume 一起清理
```

### 3) 无 Docker（Windows/macOS/Linux 均可，推荐先跑这个）

不需要安装 PostgreSQL：`pgserver` 0.1.4 会在 `.localpg/pgdata` 启动 PostgreSQL 16.2 + pgvector。

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-dev.txt   # Windows
# source .venv/bin/activate && pip install -r requirements-dev.txt  # POSIX

python scripts/run_local.py                 # 只启动 MCP + API
python scripts/run_local.py --with-frontend # 再启动 Streamlit :8501
python scripts/run_local.py --no-demo-mode  # 关闭演示后门（manual_approve 失效）
```

脚本会：启动/复用 `.localpg/pgdata` → 创建 `campus_local`（若不存在）→ 装 schema → 空库时 seed demo →
生成/复用共享 `FERNET_KEY`（DEMO_MODE=true 时可用内置演示密钥）→ 启动 `python -m backend.app.mcp_server.server` 与 `python -m backend.app.run_api`
→ 等健康检查。Ctrl+C 会终止子进程并关闭本机 PostgreSQL。

### 4) 开发模式（两个进程分别启动）

需要先准备可用的 PostgreSQL + pgvector 与 `DATABASE_URL`（也可用 `scripts/run_local.py` 起数据库后用它的 DSN）。

```bash
# 终端 A（数据面）
python -m backend.app.mcp_server.server

# 终端 B（网关；Windows 必须用它，原因见“常见问题”）
python -m backend.app.run_api

# 终端 C（可选前端）
BACKEND_URL=http://127.0.0.1:8100 streamlit run frontend/app.py
```

## 数据库初始化（`init_db`）

schema（`items` / `match_claims` / HNSW / GIN）与 LangGraph checkpoint 表可以单独初始化；
命令是**幂等**的，可在首次启动前或每次部署时执行：

```bash
python -m backend.app.db.init_db
python -m backend.app.db.init_db --database-url "postgresql://USER:PASSWORD@HOST:PORT/DATABASE"
```

成功时输出一行 JSON 摘要（数据库密码已脱敏）：

```json
{"claims_table": true, "checkpoint_tables": ["checkpoint_blobs", "checkpoint_migrations", "checkpoint_writes", "checkpoints"], "database_url": "postgresql://...:***@...", "items_table": true}
```

数据库不可达时以非零状态退出并给出可执行提示（检查 `DATABASE_URL` 主机/端口/凭据/网络；
云数据库可能需要 VPN 或 IP allowlist）。第一次运行会创建 `vector` 扩展，数据库用户需要
相应权限（pgserver 与官方 pgvector 镜像已自带）。

## Streamlit 刷新恢复（`?thread_id=`）

发帖/认领开始或进入 `interrupt` 时，当前线程 `thread_id` 会同步到浏览器 URL
`?thread_id=...`；刷新页面后前端在渲染三页签之前调用 `GET /threads/{thread_id}`：

- 发帖线程 `interrupted`：恢复追问表单与问题，可直接继续回答；
- 发帖线程 `completed`：恢复“已完成”状态（GET 不返回候选列表，候选需重新发帖查看）；
- 认领线程：恢复核验表单/状态，但**不会**恢复或展示联系方式（联系方式只在单次
  `done` 事件中解锁）；
- 后端错误用 `st.error` 安全提示；`session_state["_restored_thread"]` 防止重复请求/无限重跑；
- 提交新帖或流失败时会清除 `?thread_id=`，避免刷新后恢复到过期线程。

## Key 配置

配置全部来自 `.env` / 环境变量（`backend/app/config.py`）；外部 Key 全空时自动走 DEMO_MODE 本地实现。

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `DEMO_MODE` | `true` | true 才允许 `manual_approve` 演示放行；false 时无暗语认领返回 422、手动放行 403 |
| `DATABASE_URL` | `postgresql://campus:campus@127.0.0.1:5433/campus_lost_found` | 同一 DSN 给 MCP、API 与 checkpointer |
| `MCP_URL` | `http://127.0.0.1:8200/mcp` | API 调 MCP 的地址；Docker 内为 `http://mcp:8200/mcp` |
| `MCP_HOST` / `MCP_PORT` | `127.0.0.1` / `8200` | MCP 监听；Docker 中 `0.0.0.0` |
| `TEXT_LLM_BASE_URL` / `_API_KEY` / `_MODEL` | 空 | OpenAI 兼容文本模型；三项齐全才启用，否则规则降级 |
| `VISION_LLM_BASE_URL` / `_API_KEY` / `_MODEL` | 空 | 多模态视觉模型；留空时图片只上传不识别 |
| `EMBEDDING_BASE_URL` / `_API_KEY` / `_MODEL` / `_DIM` | 空 / `1024` | 向量模型；pgvector 列宽固定 1024 |
| `RERANK_PROVIDER` / `_BASE_URL` / `_API_KEY` / `_MODEL` | `local` | `local` 本地重排；`llm_fallback`/`none` 跳过；http 厂商三项齐全才启用 |
| `LANGFUSE_PUBLIC_KEY` / `_SECRET_KEY` / `_HOST` | 空 / cloud | 两项 Key 齐全才外发；否则写本地 `TRACE_LOG_PATH` |
| `FERNET_KEY` | 空 | 只加密联系方式（`contact_info_enc`）；**暗语 `secret_clue` 是 MCP 侧明文，不加密**；MCP 与 API 两个进程必须相同。`DEMO_MODE=true` 且留空时使用代码内置的公开演示密钥并打印告警；`DEMO_MODE=false` 时留空会**启动失败**（生产/多主机必须显式设置；`run_all.py`/`run_local.py` 会为子进程注入同一个共享值） |
| `API_HOST` / `API_PORT` | `127.0.0.1` / `8100` | `run_api` 监听；Docker 中 `0.0.0.0` |
| `UPLOAD_DIR` | `uploads` | 图片上传目录（只允许 `uploads/<32hex>.<png/jpg/jpeg/webp/gif>`） |
| `TRACE_LOG_PATH` | `logs/traces.jsonl` | 无 Langfuse 时的本地 trace |
| `EVAL_DATABASE_URL` | 空 | 评测库；**留空/不传 `--db-url` 时启动一次性隔离库**（不会复用 `DATABASE_URL`）。若显式设置，必须是空库或只含 `dataset_tag='eval'` 的库；demo `DATABASE_URL` 在连接/写 schema 前拒绝，其他含非 eval 业务行的库在 **seed 前**拒绝（schema DDL 可能已执行），且**从不 truncate 业务表** |

`FERNET_KEY` 生成：

```bash
python -c "from cryptography.fernet import Fernet;print(Fernet.generate_key().decode())"
```

## 测试 / 评测 / 自检

```bash
# 全部测试（真实 pgserver + MCP + ASGI E2E）
python -m pytest -q

# 单测/集成/端到端分层
python -m pytest tests/unit -q
python -m pytest tests/integration -q
python -m pytest tests/e2e -q

# 数据库初始化 / 一键启动参数
python -m backend.app.db.init_db
python scripts/run_all.py --help

# 打包契约（compose / .env / requirements / README / dry-run）
python -m pytest tests/integration/test_packaging.py -q

# 四组召回消融评测（输出 eval/report.json / eval/report_latest.md）
python eval/run_eval.py

# 真实本地自检（临时库 + 临时端口 + 完整 HTTP E2E；不依赖 Docker）
python scripts/selfcheck.py --mode local

# Docker 静态校验（无 Docker 时输出 SKIP，不启动任何服务）
python scripts/selfcheck.py --mode docker --dry-run

# 有 Docker 时的真实 compose E2E（会 up/down -v）
python scripts/selfcheck.py --mode docker

# 前端
streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
```

## API 示例

发帖（SSE 流；缺颜色会先 `interrupt` 追问）：

```bash
curl -N -X POST http://127.0.0.1:8100/posts \
  -H "Content-Type: application/json" \
  -d '{"post_type":"lost","raw_text":"我的保温杯落在教学楼B栋了，杯盖上有个小挂件","contact_info":"微信: demo_owner","demo_user_id":"student_a"}'
```

拿到 `interrupt.question` 后：

```bash
curl -N -X POST http://127.0.0.1:8100/threads/post:student_a:abcd1234/resume \
  -H "Content-Type: application/json" -d '{"answer":"蓝色"}'
```

刷新恢复（前端断线重连用同一线程）：

```bash
curl http://127.0.0.1:8100/threads/post:student_a:abcd1234
```

认领招领帖（返回待核验问题）：

```bash
curl -X POST http://127.0.0.1:8100/claims \
  -H "Content-Type: application/json" \
  -d '{"target_item_id":"<found item uuid>","claimant_demo_id":"student_a"}'
```

健康检查与公开物品：

```bash
curl http://127.0.0.1:8100/health
curl "http://127.0.0.1:8100/items?post_type=found&status=open&limit=50"
```

## 常见问题

**Windows 上 `python -m backend.app.run_api` 是唯一推荐启动方式。**
`python -m uvicorn backend.app.main:app` 会先创建默认 ProactorEventLoop，再导入 app，已来不及安装
selector policy；psycopg 异步连接在 Proactor 上会失败。`run_api` 在创建 loop 前安装 policy，并在
`asyncio.run` 内启动 uvicorn。

**pgvector 扩展不存在 / `type "vector" does not exist`**
本机无 Docker 路径由 pgserver 自带 PostgreSQL 16.2 + pgvector；Docker 使用 `pgvector/pgvector:pg16`。
若接外部 PostgreSQL，需自行 `CREATE EXTENSION vector;` 并保证数据库用户有权限。

**端口被占用**
无 Docker 本机默认 8100（API）、8200（MCP）、8501（Streamlit）；Docker 仅发布 `127.0.0.1:5433`（db）、8100、8501，MCP 8200 仅容器网络内。冲突时：
`python scripts/run_local.py --api-port 8101 --mcp-port 8201`（前端记得同步 `BACKEND_URL`）；
selfcheck 本地模式会自动选 18100/18200 附近的空闲端口。

**认领正确答案也报 `InvalidToken` / 解密失败**
多个进程的 `FERNET_KEY` 不一致。MCP 写入的密文只能由同一 Key 解密；Docker 下 `.env` 的
`FERNET_KEY` 必须非空（compose 用 `${FERNET_KEY:?set FERNET_KEY}` 强制检查），本机
`run_local.py` 会让 MCP/API 共用同一个 Key。

**`DEMO_MODE` 不是生产开关**
`DEMO_MODE=true` 提供 `manual_approve` 演示后门，非演示部署请设为 false，并配置真实 Key 与独立数据库。
评测/自检只使用合成 demo 数据，不代表线上准确率。

**Docker 未安装**
完全可以使用无 Docker 路径：`python scripts/run_local.py`；
Docker 模式在无 Docker 时会明确输出 `SKIP: docker not installed` 并返回 0。

## 目录结构

```text
campus-agent/
├─ backend/app/
│  ├─ api/            # FastAPI 路由 + SSE
│  ├─ db/             # Database/pool、init_db、ddl.sql、Repository、Fernet
│  ├─ graphs/         # Graph A（发帖匹配）/ Graph B（认领核验）/ state
│  ├─ mcp_server/     # streamable-http MCP server + client
│  ├─ services/       # 抽取/向量/LLM/重排/分词/追踪/UnlockCache
│  ├─ config.py       # pydantic-settings
│  ├─ main.py         # ASGI app 工厂与 M0 兼容入口
│  └─ run_api.py      # 跨平台启动器（Windows 必需）
├─ frontend/          # Streamlit 三页签：发帖匹配 / 招领大厅 / 评测看板
├─ data/              # campus.json、demo_seed.json、eval_dataset.json
├─ eval/              # 四组消融评测 + report.json
├─ scripts/           # run_all.py、run_local.py、selfcheck.py、seed_demo.py、reembed.py
├─ tests/             # unit / integration / e2e
├─ docker-compose.yml
├─ Dockerfile
├─ .env.example
├─ requirements.txt / requirements-dev.txt
└─ README.md
```
