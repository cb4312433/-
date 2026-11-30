# 校园失物招领 Agent · M1–M5 完整实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 `E:\all work\campus-agent` 的 M0 规则抽取基线上，一次性完整交付 M1–M5：LangGraph 双图 + AsyncPostgresSaver + interrupt/resume、Send 并行混合召回 + RRF + Rerank + Query 改写、TEXT/VISION 分离的多模态抽取、streamable-http MCP + Fernet + 三级核验 + 乐观锁、FastAPI SSE + Streamlit 三页签、Langfuse 降级、60 条 demo + 280 条评测物品/70 条 Query + 四组消融，并提供 Docker 与无 Docker 两种自检方式。

**Architecture:** 单 Agent、双生命周期图。Graph A 负责“抽取 → 追问 → 立即落库 → 并行向量/关键词召回 → RRF → Rerank → 批量比对 → 低置信度改写重试”；Graph B 负责“读取公开核验题 → interrupt 等待作答 → MCP 三级可复现核验 → 解锁联系方式/回退 open”。所有数据原语经独立 `streamable-http` MCP Server 暴露；FastAPI 只编排图与 SSE，Streamlit 只消费 REST/SSE。

**Tech Stack:** Python 3.12、FastAPI 0.165、LangGraph 1.2.24、langgraph-checkpoint-postgres 3.2.1、psycopg 3.3.9、PostgreSQL 16 + pgvector 0.6.2、jieba 0.42、MCP Python SDK 2.3.0、Streamlit 1.67、Langfuse 5.2、pytest 9.2。无 Key 时全部走确定性本地实现；有 Key 时走 OpenAI 兼容接口。

**Spec:** `C:\Users\4312433\.gemini\antigravity\scratch\campus-lost-found-agent\docs\superpowers\specs\2026-11-29-campus-lost-found-agent-design.md`

## Global Constraints

- Python **3.12**；所有 I/O 路径 async；Windows 上必须在创建事件循环前调用 `install_selector_event_loop_policy()`，否则 psycopg async 报 `ProactorEventLoop`；所有入口（API、MCP、脚本、pytest）都要装。
- 数据库：PostgreSQL **16 + pgvector**；`embedding vector(1024)` 固定；`CREATE INDEX ... USING hnsw (embedding vector_cosine_ops)`；`search_tsv` 必须是 `GENERATED ALWAYS AS (to_tsvector('simple', coalesce(search_tokens,'')) ) STORED`；检索只用 `plainto_tsquery('simple', ...)`。
- LangGraph：严格使用 `AsyncPostgresSaver`（连接池必须 `autocommit=True`）；两张图共用 saver、不同 `thread_id`：`post:{demo_user_id}:{uuid4().hex[:8]}` / `claim:{claim_id}`。
- 安全边界：`secret_clue`、`contact_info` 明文、`contact_info_enc` 绝不进入 LLM prompt、LangGraph state/checkpointer、Trace、SSE 公开事件；解密后的联系方式只放进程内 `UnlockCache`，state 只记 `contact_unlocked`。`verification_question` 只能由 MCP 根据非空 `secret_clue` 生成；为空时 `has_secret_clue=false` 且 **不得** 从公开描述伪造题目。
- `manual_approve` 仅在 `DEMO_MODE=true` 且 Graph B 中生效；否则返回 403，且不得写 `manual_demo`。
- 无 Key 零网络：`TEXT_LLM_API_KEY`/`VISION_LLM_API_KEY`/`EMBEDDING_API_KEY`/`RERANK_API_KEY` 未配置时自动使用确定性本地实现（哈希 embedding、规则/启发式抽取、本地 lexical rerank、JSONL tracing）；测试不得发真实网络请求。
- Demo 与 Eval 严格隔离：`demo_seed.json` 只能进 demo 库；`eval_dataset.json` 只能进独立 eval 库（独立 database，不共享 items）。
- 数据规模固定：`demo_seed.json` **60** 条；`eval_dataset.json` **280** 条物品 + **70** 条 Query（21 exact / 28 synonym / 14 missing / 7 no_match），其中手写锚点 Query 至少 **14** 条（20%）。
- 版本锁定为已安装版本（见 Tech Stack）；不得擅自升级到未验证的大版本。
- 所有公开 API 错误必须是结构化 JSON，且不能泄漏内部 SQL/密钥/答案。

## Review Focus

| # | 最可能伤到用户的输入/条件 | 期望行为 | 归属任务 |
|---|---|---|---|
| 1 | 用户在 `interrupt` 追问时刷新页面 / SSE 断开 | `GET /threads/{id}` 返回 `interrupted` + 原问题；随后 resume 从断点继续，不丢帖 | Task 6/8 |
| 2 | 两人同时认领同一 `found` 帖 | 只有一人 `UPDATE ... WHERE status='open'` 成功；另一人 409；核验通过后其余 claim 变 rejected | Task 3/7/8 |
| 3 | `found` 帖未填 `secret_clue` | 不生成核验题、不伪造题目；认领只显示“未设暗语，需人工确认”；demo 下可 manual_approve，非 demo 403 | Task 3/7 |
| 4 | 公开详情/SSE/Trace/checkpoint 中出现暗语或联系方式 | 全部脱敏；MCP 之外拿不到 `secret_clue`；联系方式只在核验通过后由 UnlockCache 返回 | Task 3/5/6/7/8 |
| 5 | FTS 遇到空 token、英文大小写、标点、emoji、emoji+中文混排 | 不抛 `tsquery` 语法错；返回空列表或正常结果；另一路检索照常工作 | Task 1/3/6 |
| 6 | 外部 Rerank 超时/未配置、向量或 FTS 单路失败、无匹配 | 单路 fail-soft，RRF/比对继续；`llm_fallback` 不重复花两遍钱；最终返回“暂无匹配”而非 500 | Task 2/6 |

---

### Task 1: 基础契约、配置、分词、加密与数据库骨架

**Files:**
- Create: `backend/app/config.py`
- Create: `backend/app/loop.py`
- Create: `backend/app/services/tokenizer.py`
- Create: `backend/app/db/__init__.py`, `backend/app/db/crypto.py`, `backend/app/db/database.py`, `backend/app/db/ddl.sql`
- Modify: `backend/app/schemas.py`
- Create: `pytest.ini`, `tests/__init__.py`, `tests/conftest.py`
- Test: `tests/unit/test_config.py`, `tests/unit/test_tokenizer.py`, `tests/unit/test_crypto.py`, `tests/integration/test_database.py`

**Interfaces:**
- Consumes: M0 `ItemAttributes` 字段名与 `backend/app/services/extractor.py`。
- Produces:
  - `Settings` (`pydantic_settings.BaseSettings`) 字段：`demo_mode: bool=True`、`database_url: str`、`mcp_url: str`、`mcp_host: str`、`mcp_port: int`、`text_llm_base_url/api_key/model`、`vision_llm_base_url/api_key/model`、`embedding_base_url/api_key/model`、`embedding_dim: int=1024`、`rerank_provider: str="local"`、`rerank_base_url/api_key/model`、`langfuse_public_key/secret_key/host`、`fernet_key: str=""`、`upload_dir: str="uploads"`、`trace_log_path: str="logs/traces.jsonl"`、`eval_database_url: str=""`；属性 `text_llm_enabled`、`vision_llm_enabled`、`embedding_enabled`、`rerank_uses_llm_fallback`。`get_settings()` 返回缓存实例。
  - `install_selector_event_loop_policy() -> None`；`selector_loop_factory(use_subprocess: bool=False) -> Callable[[], asyncio.AbstractEventLoop]`。
  - `normalize_text(text: str) -> str`、`tokenize(text: str) -> list[str]`、`tokens_str(text: str) -> str`、`sanitize_fts_tokens(tokens: list[str]) -> str`、`token_coverage(answer_tokens: list[str], clue_tokens: list[str]) -> float`、`rrf_fuse(ranked_lists: list[list[str]], *, k: int=60, top_n: int=15) -> list[tuple[str, float]]`。
  - `FernetCipher.from_settings(settings: Settings) -> FernetCipher`；`encrypt(plaintext) -> str`；`decrypt(token) -> str`。
  - `Database(url: str)`，`await open()`、`await close()`、`@asynccontextmanager connection()`（autocommit 连接）、`await ensure_schema()`。
  - `schemas.py` 中的枚举：`PostType(lost/found)`、`ItemStatus(open/pending_claim/resolved)`、`ClaimStatus(pending/passed/rejected)`、`VerificationMethod(exact/keyword/llm/manual_demo)`；模型 `PostCreate`、`ClaimCreate`、`ResumeRequest`、`PublicItem`、`MatchResult`、`ThreadState`、`ExtractResult`（`warnings: list[str]=[]`）。M0 的 `POST /agent/extract` 继续可用。

- [ ] **Step 1: 写失败测试**：`test_config.py` 断言无 Key 时 `text_llm_enabled is False`、`demo_mode` 默认 True、`database_url` 从 `DATABASE_URL` 读取；`test_tokenizer.py` 断言 `tokenize("我的AirPods Pro 掉在教学楼B栋-3楼")` 含 `airpods`（不被切碎）、`pro`、`教学楼b栋`、`3楼`，大小写统一，标点/emoji 被剔除，空串返回 `[]`；断言 `rrf_fuse([["a","b"],["b","c"]])` 首位是 `b` 且分高于 `a`；`test_crypto.py` 断言同一 cipher 往返得到原文、不同 key 解不开。
- [ ] **Step 2: 运行并确认失败**：`.venv/Scripts/python.exe -m pytest tests/unit/test_config.py tests/unit/test_tokenizer.py tests/unit/test_crypto.py -q` → FAIL（模块不存在）。
- [ ] **Step 3: 实现最小代码**。`ddl.sql` 建枚举、`items`、`match_claims`、HNSW/GIN 索引；`Database.ensure_schema()` 读取 `ddl.sql` 执行。`tokenizer` 先注册 `BUILTIN_ALIASES`（至少 `AirPods`、`iPad`、`MacBook`、`教学楼A/B/C栋`、`图文信息中心`、`一教/二教/三教`）再合并 `data/campus.json` 的 `aliases.brands`/`aliases.locations`（Task 4 再扩充数据文件），缺失时用空 dict。`rrf_fuse` 用 `1/(60+rank)` 累加并降序。`FernetCipher` 无 Key 时生成并持久化 `.fernet.key`（0600），写 warning 但不失败。
- [ ] **Step 4: 写 `tests/conftest.py`**：`install_selector_event_loop_policy()` 在文件顶部调用；session 级 `pg_server` fixture 用 `pgserver.get_server(tmp_path/"pgdata", cleanup_mode=None)`；创建临时 database，返回 `postgresql://.../<db>`；`database` fixture `Database(url)` + `ensure_schema()`；session 末关闭。`pytest.ini` 设 `asyncio_mode=auto`、`asyncio_default_fixture_loop_scope=session`。
- [ ] **Step 5: 运行数据库测试**：`test_database.py` 断言 `ensure_schema` 幂等、`SELECT extversion FROM pg_extension WHERE extname='vector'` 非空、`search_tsv` 对 `search_tokens='airpods 教学'` 命中 `plainto_tsquery('simple','airpods')`。命令：`.venv/Scripts/python.exe -m pytest tests/integration/test_database.py -q` → PASS。
- [ ] **Step 6: 跑全套并提交**：`git add ... && git commit -m "feat(m1): contracts, tokenizer, crypto, pgvector schema"`。

---

### Task 2: 模型适配层（Embedding / TEXT_LLM / VISION_LLM / Rerank / Langfuse）与多模态抽取

**Files:**
- Create: `backend/app/services/embeddings.py`, `llm_client.py`, `vision.py`, `reranker.py`, `tracing.py`
- Modify: `backend/app/services/extractor.py`（保留 `extract(text)` 兼容 M0）
- Test: `tests/unit/test_embeddings.py`, `test_llm_client.py`, `test_extractor_llm.py`, `test_reranker.py`, `test_tracing.py`

**Interfaces:**
- Consumes: Task 1 `Settings`、`ItemAttributes`、`ExtractResult`、`tokenize`。
- Produces:
  - `class EmbeddingProvider(Protocol)`: `dimension: int`; `async embed(texts: list[str]) -> list[list[float]]`; `async embed_one(text: str) -> list[float]`。
  - `HashingEmbedding(dimension=1024)` 确定性字符 n-gram 哈希、L2 归一化；`OpenAIEmbedding(settings)` 调 `{base}/embeddings`；`build_embedder(settings) -> EmbeddingProvider`。
  - `class LLMClient`: `async chat_json(*, system: str, user: str, images: list[str] | None = None) -> dict`；`async chat_text(*, system, user) -> str`；`build_text_llm(settings) -> LLMClient | None`；`build_vision_llm(settings) -> LLMClient | None`。请求 `POST {base}/chat/completions`，Bearer Key，2 次重试，超时后抛 `LLMError`；图片用 `data:{mime};base64,...`。
  - `class Extractor`: `async extract(*, raw_text: str, image_path: str | None = None, existing: ItemAttributes | None = None) -> ExtractResult`；`build_extractor(settings, text_llm, vision_llm) -> Extractor`。`method` 取值 `rule` / `llm` / `llm_fallback` / `llm_vision`；失败必须降级并写 `warnings`，不得静默。
  - `backend/app/services/vision.py`：`encode_image_data_uri(path: str | Path) -> str`；`class VisionAnalyzer`: `async extract_features(image_path: str) -> dict`、`async cross_check(query_image: str, candidate_image: str) -> dict`（返回 `{"same_item": bool, "confidence": float, "reason": str}`）；`build_vision_analyzer(vision_llm) -> VisionAnalyzer | None`。无 vision 客户端返回 None。
  - `class Reranker`: `async rerank(*, query: str, documents: list[str], top_n: int=5) -> list[dict]`（每项 `{"index": int, "score": float}`）；`build_reranker(settings) -> Reranker | None`。provider：`local` 默认、`dashscope`、`siliconflow`、`jina`、`cohere`、`llm_fallback`（返回 None）、`none`（返回 None）。
  - `class Tracer`: `span(name: str, *, metadata: dict | None = None)` 异步上下文管理器；`event(name: str, payload: dict)`；`build_tracer(settings) -> Tracer`。无 Langfuse Key 写 JSONL；任何 tracing 异常不得中断主流程；`safe_payload` 删除 `secret_clue`/`contact_info`/`contact_info_enc`/`api_key`。
- [ ] **Step 1: 写失败测试**：哈希 embedding 维度 1024、同文确定、相近文本余弦 > 无关文本；MockTransport 断言 embeddings 请求体/headers 且返回维度校验；LLM JSON 解析剥离 ```json 代码围栏并重试一次；extractor 在 LLM 返回合法 JSON 时合并字段、在返回非法 JSON 时降级 `llm_fallback`；有图但无 vision Key 时 `warnings` 含 `vision_skipped_no_key`；reranker HTTP 解析 `results[].index/relevance_score` 且超时返回空；tracer 无 Key 写 JSONL 且不含 `secret_clue` 值。
- [ ] **Step 2: 运行确认失败**（模块缺失）。
- [ ] **Step 3: 实现**。Prompt 中只放校园词典、原始描述、公开属性；严禁把 `secret_clue` 或联系方式注入任何 prompt。`Extractor` 先规则、再 LLM（有 Key）、再 vision；合并规则：LLM 非空字段覆盖规则，vision 只补 `distinctive_features`/`color`/`category`，并用 `missing_fields` 重算 `category/color/location_norm`。
- [ ] **Step 4: 运行测试至 PASS**；再跑 `tests/unit` 全绿。
- [ ] **Step 5: 提交** `feat(m1-m2): model adapters, multimodal extraction, rerank, tracing fallback`。

---

### Task 3: 数据面 Repository（落库、pgvector/FTS 召回、乐观锁认领、三级核验、加密）

**Files:**
- Create: `backend/app/db/repository.py`
- Test: `tests/integration/test_repository.py`, `tests/unit/test_verification_levels.py`

**Interfaces:**
- Consumes: Task 1 `Database`/`FernetCipher`/`tokenize`/DDL；Task 2 `EmbeddingProvider`。
- Produces:
  - `class ClaimConflict(Exception)`, `class ClaimNotFound(Exception)`, `class DemoGuardError(Exception)`。
  - `Repository(db, cipher, embedder, llm: LLMClient | None = None)`（`llm` 仅用于三级核验的边界兜底；**只向 LLM 发送 claimant 答案，绝不发送 `secret_clue`**）：
    - `persist_item_post(*, post_type: str, raw_text: str, attrs: dict, contact_info: str, secret_clue: str | None = None, image_path: str | None = None, owner_demo_id: str = "demo", item_id: str | None = None, dataset_tag: str = "live") -> dict` → `{"item_id","verification_question","has_secret_clue","search_summary"}`
    - `vector_recall(*, target_post_type: str, query_vector: list[float], exclude_id: str | None = None, top_k: int = 20) -> list[dict]` → `{"id","distance","summary","attrs","image_path"}`
    - `keyword_recall(*, target_post_type: str, tokens_str: str, exclude_id: str | None = None, top_k: int = 20) -> list[dict]`
    - `get_item_public_detail(item_id: str) -> dict | None`（含 `has_secret_clue`、`verification_question`；不含 `secret_clue`/`contact_info_enc`）
    - `list_public_items(*, post_type: str | None = None, status: str | None = None, limit: int = 50) -> list[dict]`
    - `create_claim(*, target_item_id: str, claimant_demo_id: str, source_item_id: str | None = None, match_score: float | None = None, match_reason: str | None = None) -> dict` → `{"claim_id","thread_id","target_item_id"}`
    - `verify_and_unlock_claim(*, claim_id: str, claimant_answer: str, manual_approve: bool = False, demo_mode: bool = True) -> dict` → `{"passed","verification_status","verification_method","retry_count","contact_info","reason","has_secret_clue","verification_question"}`
    - `get_claim(claim_id: str) -> dict | None`
    - `async reembed_all() -> int`（用当前 embedder 重算全部 `embedding`）
  - 题目生成规则 `build_verification_question(secret_clue: str | None) -> str | None`：非空时按关键词模板生成（图案/贴纸、划痕/磕碰、颜色标记、挂件/装饰、其他→通用“只有失主知道的隐藏特征”），且题目不得包含暗语原文；空值返回 `None`。
- [ ] **Step 1: 写失败测试**：插入 found 帖后 `contact_info_enc` 非明文、`get_item_public_detail` 不含 `secret_clue`/`contact_info_enc`；有暗语生成题目且题目不包含暗语中任一 token；无暗语 `verification_question is None`；`vector_recall` 按余弦距离返回且排除自身与 opposite type；`keyword_recall` 对中文/英文混合命中、空 tokens 返回 `[]`；两个并发 `create_claim` 只有一个成功、另一个 `ClaimConflict`；exact/keyword/llm/manual 四种 method；答错两次后 claim rejected 且 item 回 open；通过后 contact 正确解密、target/source resolved、其他 pending claims rejected；非 demo 的 `manual_approve` 抛 `DemoGuardError`。
- [ ] **Step 2: 运行确认失败**。
- [ ] **Step 3: 实现**。`persist_item_post` 事务内插入；`search_summary = f"{category} {brand} {model} {color} {distinctive_features} {location_norm} {raw_text}"`（去 None 与多余空白）；`search_tokens = tokens_str(...)`；embedding 在事务外计算；`verification_question` 仅 found + 非空暗语。
- [ ] **Step 4: 核验实现**：`normalize_text` 精确比较；`token_coverage` ≥ 0.60 记 `keyword`；覆盖率在 `[0.25,0.60)` 且 TEXT_LLM 可用时，**只把 claimant 答案**交给 LLM 做规范化/同义扩展（prompt 不得包含 `secret_clue`），再把扩展后的 tokens 与 clue 本地计算覆盖率；≥0.60 记 `llm`，否则 rejected。测试用 recording fake LLM 断言 prompt 不含 clue。所有状态更新必须在 `async with conn.transaction()` + `SELECT ... FOR UPDATE` 中；通过时 `target_item` 与 `source_item`（非空）置 `resolved`，同 target 的其他 pending claim 置 `rejected`；失败 `retry_count+1`，>=2 时 claim rejected 且 target 从 `pending_claim` 回 `open`（`WHERE status='pending_claim'`）。
- [ ] **Step 5: 测试全绿并提交** `feat(m1-m3): repository, mixed recall, optimistic lock, 3-level verification`。

---

### Task 4: 数据资产（别名、60 条 demo、280 物品 + 70 Query、种子/重嵌入脚本）

**Files:**
- Modify: `data/campus.json`（保留 regions/categories，新增 `aliases` 与 `stopwords`）
- Create: `data/demo_seed.json`, `data/eval_dataset.json`, `data/judge_alignment.json`
- Create: `scripts/synth_eval_data.py`, `scripts/seed_demo.py`, `scripts/reembed.py`
- Test: `tests/unit/test_datasets.py`, `tests/integration/test_seed_demo.py`

**Interfaces:**
- Consumes: Task 3 `Repository.persist_item_post`/`reembed_all`；Task 1 tokenizer。
- Produces:
  - `data/campus.json` 新增：`"aliases": {"brands": {...}, "locations": {...}, "categories": {...}}`，至少 `一教/二教/三教 → 教学楼A/B/C栋`、`图书馆 → 图文信息中心`、`果子耳机/苹果耳机 → AirPods`、`小电驴 → 电动车`、`AirPods/iPad/MacBook` 不切碎；`"stopwords": [...]`。
  - `load_demo_seed(path=Path("data/demo_seed.json")) -> list[dict]`；每项字段 `id`(uuid5)、`owner_demo_id`、`post_type`、`raw_text`、`contact_info`、`secret_clue`(found 可选)、`image_path`、`structured_attrs`。
  - `build_eval_dataset(seed: int = 42) -> dict`：`{"meta": {...}, "items": [...280...], "queries": [...70...]}`；item 字段 `id`、`raw_text`、`post_type`、`structured_attrs`、`image_path`；query 字段 `query_id`、`query`、`query_type`(exact/synonym/missing/no_match)、`expected_item_ids`、`handwritten: bool`。
  - `async seed_demo(repo: Repository, path=...) -> int` 幂等：按 `item_id` 先查存在则跳过，否则 `persist_item_post(..., item_id=...)`。
  - `synth_eval_data.main()` 可复现写出两个 JSON；`reembed.main()` 调 `reembed_all()`。
  - `judge_alignment.json`：15 条 `{"query_id","human_score":1..5}`。
- [ ] **Step 1: 写失败测试**：`len(demo_seed)==60` 且 found/lost 各 30；`len(eval["items"])==280`、`len(eval["queries"])==70`；类型计数严格 `21/28/14/7`；`handwritten` 计数 ≥14 且占 queries 20%；demo raw_text 与 eval items/query 文本集合无交集（normalized hash 不重叠）；每类 query 的 `expected_item_ids` 均存在；no_match 的 `expected_item_ids==[]`。
- [ ] **Step 2: 运行确认失败**（数据文件缺失）。
- [ ] **Step 3: 实现生成器**：物品与 Query 分两轮模板生成（物品客观、Query 口语/俗称/缺信息）；Query 生成走独立 `QUERY_TEMPLATES`，synonym 用 campus aliases；手写锚点 `ANCHOR_QUERIES` 至少 14 条；负样本 7 条来自不存在物品描述。`meta` 声明“合成+手写混合，仅组间对比，不代表线上绝对召回率”。
- [ ] **Step 4: seed 脚本**：无重复插入；`seed_demo` 在集成测试中跑两次，第二次返回 0 新增；断言 `items` 行数 60。
- [ ] **Step 5: 全绿并提交** `feat(m1): campus aliases, 60 demo seeds, 280/70 eval dataset, seed/reembed scripts`。

---

### Task 5: MCP Server（streamable-http）与 MCP Client

**Files:**
- Create: `backend/app/mcp_server/__init__.py`, `server.py`, `client.py`
- Test: `tests/integration/test_mcp.py`

**Interfaces:**
- Consumes: Task 3 `Repository` 全部原语；Task 1 `Settings`、`Database`。
- Produces:
  - `create_mcp_server(repo: Repository, settings: Settings) -> MCPServer`（来自 `mcp.server.mcpserver`），工具名固定为 `persist_item_post`、`vector_recall`、`keyword_recall`、`get_item_public_detail`、`verify_and_unlock_claim`；每个工具返回 `json.dumps(result, ensure_ascii=False)`。
  - `mcp_main() -> None`：装 selector loop、打开 DB、`ensure_schema`、构造 cipher/embedder/repo、`mcp.run(transport="streamable-http", host=settings.mcp_host, port=settings.mcp_port)`。
  - `class MCPClient`: `async connect(retries=20, delay=0.5)`、`async call_tool(name: str, arguments: dict) -> dict | list`、`async close()`。内部用 `streamable_http_client(settings.mcp_url)` + `ClientSession`；连接必须由**单一 owner task** 持有（所有 AnyIO cancel scope 的 enter/exit 在同一 task），请求任务通过队列投递调用；传输层失败仅重连一次，`MCPToolError` 不得重试；结果解析 `content[0].text` JSON，`is_error` 抛 `MCPToolError`。
- [ ] **Step 1: 写失败测试**：在 pytest 事件循环中启动 `mcp.run_streamable_http_async(host="127.0.0.1", port=8123, streamable_http_path="/mcp")` 为 task；等待端口；`MCPClient` 连接；`list_tools` 恰好 5 个；调用 `persist_item_post` 后 `get_item_public_detail` 返回无 secret/contact；`vector_recall`/`keyword_recall` 返回列表；`verify_and_unlock_claim` 首次错误答案返回 `pending`/`retry_count=1`（设计 §5.2 允许重答一次），第二次错误才 `rejected`；正确答案 `passed` 且带明文 contact；`manual_approve=True` 在 `demo_mode=False` 时抛错。测试还要覆盖：连接在 task A、调用在 task B、关闭在 task C（模拟 FastAPI lifespan/请求任务分离），不得因 AnyIO cancel scope 跨任务而报错或泄漏 session。
- [ ] **Step 2: 运行确认失败**。
- [ ] **Step 3: 实现**。`create_mcp_server` 只做参数校验 + 调 repo；工具入参用显式类型注解，禁止返回 ORM 对象。Server 不得记录 secret/contact 到日志；异常转 `is_error` 文本但不含敏感值。
- [ ] **Step 4: 全绿并提交** `feat(m4): standalone streamable-http MCP server and client`。

---

### Task 6: Graph A（发帖匹配图：interrupt、立即落库、Send 扇出、RRF、Rerank、比对、改写）

**Files:**
- Create: `backend/app/graphs/__init__.py`, `graphs/state.py`, `graphs/post_graph.py`
- Create: `backend/app/services/unlock_cache.py`（供后续 Graph B 复用；本任务只建类）
- Test: `tests/unit/test_post_graph.py`, `tests/integration/test_graph_a_checkpoint.py`

**Interfaces:**
- Consumes: Task 3 repo/MCP 工具、Task 2 providers、Task 1 `Settings`。
- Produces:
  - `PostState` TypedDict 字段：`raw_text, image_path, post_type, owner_demo_id, pending_ref, extracted_attrs, missing_fields, clarification_count, clarification_answer, pending_question, current_item_id, query_vector, active_query, vector_results, keyword_results, fused_candidates, rerank_candidates, matches, top_score, retrieval_attempts, rewritten_query, warnings, current_node`。**不得含 `contact_info`、`secret_clue` 或其密文**；API 在启动图前把二者放入进程内 `PendingSecretCache`，state 只带随机 `pending_ref`，`persist_item` 从缓存取一次即删。
  - `PendingSecretCache(ttl_seconds=600)`：`put(ref, contact_info, secret_clue)`、`pop(ref) -> tuple[str, str | None] | None`、`clear()`；与 UnlockCache 同文件实现，线程安全。
  - `GraphDeps(extractor, mcp, embedder, reranker, llm, vision, tracer, settings, pending_secrets)`；`mcp` 为 `Protocol.call_tool(name, args) -> dict`；`extractor` 为 Task 2 `Extractor`；`vision` 为 `VisionAnalyzer | None`。
  - `build_post_graph(deps: GraphDeps, checkpointer) -> CompiledStateGraph`；节点名固定：`extract_attributes`、`ask_clarification`、`persist_item`、`vector_search`、`keyword_search`、`rrf_fuse`、`rerank`、`llm_compare`、`rewrite_query`。
  - 路由：`extract_attributes` 缺关键字段且 `clarification_count==0` → `ask_clarification`；否则 `persist_item`。`persist_item` → 返回 `[Send("vector_search", ...), Send("keyword_search", ...)]`。`llm_compare` 在 `top_score < 0.55` 且 `retrieval_attempts < 1` → `rewrite_query`（后者的条件边再次扇出），否则 END。
- [ ] **Step 1: 写失败测试**：用 fake MCP 记录调用；初始缺 `color` 时 `ainvoke` 返回 `__interrupt__`，`state.next==("ask_clarification",)`；`Command(resume="黑色")` 后继续到结束且 `clarification_count==1`；`persist_item` 发生在检索之前（fake 调用顺序断言）；`Send` 两路都被调用；一路抛异常时 `warnings` 有记录且 `rrf_fuse` 仍用另一路；RRF Top-15 正确；`llm_fallback` 时 `rerank` 不调外部且 top5 直通；低分触发一次 `rewrite_query` 且第二次扇出使用 `rewritten_query`；无匹配返回空 `matches` 不抛错。
- [ ] **Step 2: 运行确认失败**。
- [ ] **Step 3: 实现**。`extract_attributes` 调 `Extractor`，合并上一轮 `clarification_answer`（把回答拼到 raw_text 后重新抽取）；`ask_clarification` 用 `interrupt({"question","node","allowed_actions":["resume"],"missing_fields"})`；`persist_item` 先从 `PendingSecretCache.pop(pending_ref)` 取联系方式/暗语（取不到则 raise `PendingPostExpired`，API 转明确 SSE error，建议用户重发），算 embedding，再调 `mcp.call_tool("persist_item_post", ...)`，并传 `item_id=uuid5(NAMESPACE_URL, pending_ref)` 以支持 MCP 传输重试幂等；落库失败直接 raise（API 转 SSE error）。检索 `target_post_type` 取 opposite（lost→found，found→lost）。落库后 state 不保留任何明文/密文敏感值。
- [ ] **Step 4: AsyncPostgresSaver 集成测试**：真实 pgserver + 真实 `AsyncPostgresSaver`（autocommit pool）；中断后 `aget_state` 可取回 `pending_question`；新进程式重建 graph 后 `Command(resume=...)` 仍可恢复（证明 checkpoint 持久化）。测试后清理 thread。
- [ ] **Step 5: 全绿并提交** `feat(m2): Graph A with HITL interrupt, Send fan-out, RRF, rerank, rewrite`。

---

### Task 7: Graph B（认领核验图：HITL、三级判定、重试回退、UnlockCache）

**Files:**
- Create: `backend/app/graphs/claim_graph.py`
- Modify: `backend/app/mcp_server/client.py`（新增 `call_tool(..., retry_transport: bool = True)`；Graph B 核验必须传 False）
- Test: `tests/unit/test_claim_graph.py`, `tests/integration/test_graph_b.py`

**Interfaces:**
- Consumes: Task 3 `Repository`/MCP 工具、Task 6 `GraphDeps`、`UnlockCache`。
- Produces:
  - `ClaimState` TypedDict：`claim_id, target_item_id, claimant_demo_id, has_secret_clue, verification_question, item_summary, pending_question, answer, manual_approve, verification_status, verification_method, retry_count, contact_unlocked, warnings: Annotated[list[str], operator.add], current_node`。**不得含 contact 明文**。
  - `build_claim_graph(deps, checkpointer, *, unlock_cache: UnlockCache) -> CompiledStateGraph`；节点 `load_claim_context`、`wait_claim_confirmation`、`verify_claim`。
  - `UnlockCache(ttl_seconds=120)`：`put(claim_id, contact)`、`pop(claim_id) -> str | None`、`clear()`；线程安全（`threading.Lock`）。
  - 路由：passed→END；pending 且 `retry_count < 2`→`wait_claim_confirmation`；rejected→END；无暗语且 `manual_approve=False`→**重新 interrupt 等待人工放行，不调用 MCP、不消耗 retry**（`allowed_actions` 仅 demo 模式含 resume；非 demo 由 API 在 claim 创建时拒绝）；无暗语且 manual→pass（`manual_demo`）。
- [ ] **Step 1: 写失败测试**：`load_claim_context` 只拿到公开字段；`has_secret_clue=False` 时 question 为“该帖未设置核验暗语……”，且 **不包含** 公开描述生成的题目；有暗语时 question 等于 MCP 返回；错误答案首次 resume 后再次 `interrupt` 且 `retry_count==1`；第二次错误后 END 且 item open；正确答案 END、`contact_unlocked=True`、`UnlockCache.pop` 拿到明文；checkpoint `aget_state` 的 values 中无明文 contact / secret_clue；`manual_approve=True` 在 demo 模式 passed+`manual_demo`，非 demo 抛 403 语义错误；无暗语 + 普通答案 → 再次 interrupt 且 MCP 零调用；无暗语 + manual → passed。
- [ ] **Step 2: 运行确认失败**。
- [ ] **Step 3: 实现**。`wait_claim_confirmation` 用 `interrupt(payload)`，resume 值可 str 或 dict；`verify_claim` 调 `mcp.call_tool("verify_and_unlock_claim", ..., retry_transport=False)`（核验有副作用，禁止传输层自动重试），通过时 `cache.put`，state 只记 `contact_unlocked`；不得把 tool 返回的 contact 直接并入 state。`load_claim_context` 对 MCP not-found 错误给出明确 `ClaimNotFound` 语义。
- [ ] **Step 4: 真实 DB + AsyncPostgresSaver 测试**；断言 `SELECT` checkpoint 表 JSON 中不含明文 contact/secret 值（用 `grep` SQL 参数化查询）；用 repo-backed fake MCP 验证真实状态转移（claim/item status）。
- [ ] **Step 5: 全绿并提交** `feat(m3): Graph B HITL verification, retry/open rollback, unlock cache`。

---

### Task 8: FastAPI 异步网关（SSE、GET /threads、claims、items、uploads）

**Files:**
- Modify: `backend/app/main.py`（替换 M0 入口，保留 `/agent/extract` 与 `/agent/dict`）
- Create: `backend/app/api/__init__.py`, `api/sse.py`, `api/routes.py`
- Create: `backend/app/run_api.py`
- Test: `tests/integration/test_api.py`, `tests/e2e/test_full_flow.py`

**Interfaces:**
- Consumes: Task 5 `MCPClient`、Task 6/7 graphs、Task 3 repo、Task 1 `Database`/`AsyncPostgresSaver`。
- Produces: `create_app(settings: Settings | None = None, *, mcp_client=None, database=None) -> FastAPI`；`run_api() -> None`（装 selector loop 后 `uvicorn.Server.serve`，端口 8100）。
- 端点：
  - `GET /health` → `{"status":"ok","demo_mode":...,"text_llm":"mock|real","vision_llm":"mock|disabled|real","mcp":"connected"}`
  - `POST /uploads` multipart `file` → `{"image_path": "uploads/<uuid>.<ext>"}`
  - `POST /posts` JSON `PostCreate` → `text/event-stream`，首个 `event: start` 带 `thread_id`；每个节点 `event: node`；中断 `event: interrupt` 带 `thread_id/node/question/allowed_actions`；完成 `event: done` 带 `item_id/matches`；异常 `event: error`。事件 `data` 为 JSON，绝不包含 secret/contact。
  - `POST /claims` JSON `ClaimCreate` → JSON `{"claim_id","thread_id","status","has_secret_clue","verification_question","allowed_actions"}`；冲突 409、目标不存在 404、非 found 400。
  - `GET /threads/{thread_id}` → `ThreadState`：`status`（interrupted/running/completed）、`node`、`question`、`allowed_actions`、`claim_id?`、`has_secret_clue?`；未知 thread 404。
  - `POST /threads/{thread_id}/resume` JSON `ResumeRequest` → SSE；post 图 resume 值为 `answer`；claim 图为 `{"answer":..., "manual_approve":...}`；非 interrupted 409；`manual_approve` 且 `demo_mode=False` → 403。
  - `GET /items`（`post_type`/`status`/`limit`）→ `list[PublicItem]`；`GET /items/{id}` → 公开详情（经 MCP）；不存在 404。
  - `GET /eval/report` → 读 `eval/report.json`，不存在 404。
- [ ] **Step 1: 写失败测试**：`httpx.AsyncClient(transport=ASGITransport(app))` + 手动 `app.router.lifespan_context(app)`；MCP 真实 server task + pgserver；POST /posts 初始缺字段 → 收集 SSE 到 `interrupt`；`GET /threads` 返回同问题；resume 后 `done`；断言 `done` 中有匹配且顺序非空；`/items` 不含 secret/contact；两个并发 `/claims` 一个 200 一个 409；`GET /threads` 未知 404；`manual_approve` 非 demo 403；无暗语帖非 demo `/claims` 422；claim resume `done` 带解密 contact；`aget_state` 的 values 中无 contact/secret 明文。
- [ ] **Step 2: 运行确认失败**。
- [ ] **Step 3: 实现**。`lifespan`：装 policy（模块顶部）、`Database.open/ensure_schema`、`AsyncConnectionPool` 传入 `AsyncPostgresSaver`（`autocommit=True`）、`await saver.setup()`、`MCPClient.connect`、构造 cipher/embedder/text_llm/repo、`build_post_graph`/`build_claim_graph(..., unlock_cache=...)`、`PendingSecretCache`/`UnlockCache`；关闭时逆序。`POST /posts` 先写 `PendingSecretCache(thread_id, contact_info, secret_clue)`（lost 帖丢弃 secret_clue），再把 `pending_ref=thread_id` 放进初始 state（**绝不把明文放进 state/SSE**）。`POST /claims` 先经 MCP 读公开详情；非 found→400；非 demo 且 `has_secret_clue=False`→422（避免永久 pending）；然后 repo.create_claim + Graph B ainvoke。SSE 用 `StreamingResponse` 手写 `format_sse`，`Cache-Control: no-cache`、`X-Accel-Buffering: no`；每个 `astream(stream_mode="updates")` 块映射节点名；`__interrupt__` 读 `pending_question` 或 Interrupt.value；完成事件：post 带 `item_id/matches`，claim 仅当 `contact_unlocked` 时从 `UnlockCache.pop(claim_id)` 取 contact 并放入 `done`（SSE 之外不得出现）。
- [ ] **Step 4: thread 状态恢复**：`GET /threads` 用 `graph.aget_state(config)`；`status = interrupted if snapshot.interrupts else completed if not snapshot.next else running`；`node = snapshot.next[0] if snapshot.interrupts else values.current_node`；`question = values.pending_question`；claim 额外从 `values` 读 `has_secret_clue`；`allowed_actions` interrupted 时 `["resume"]`（claim 且 demo 再加 `"manual_approve"`）。错误映射：`ClaimConflict` 409、`ClaimNotFound` 404、`ManualApprovalForbidden` 403、`PendingPostExpired` 410、未知 thread 404。
- [ ] **Step 5: 全绿并提交** `feat(m2-m4): FastAPI SSE gateway, thread recovery, claims, uploads`。

---

### Task 9: Streamlit 三页签演示台

**Files:**
- Create: `frontend/__init__.py`, `frontend/api_client.py`, `frontend/app.py`
- Test: `tests/unit/test_frontend_client.py`, `tests/unit/test_frontend_app.py`

**Interfaces:**
- Consumes: Task 8 REST/SSE contracts。
- Produces:
  - `BackendClient(base_url="http://127.0.0.1:8100")`：`post_stream(payload: dict) -> Iterator[SSEEvent]`、`resume_stream(thread_id, answer, manual_approve=False) -> Iterator[SSEEvent]`、`claim(payload)->dict`、`thread(thread_id)->dict`、`items(...)->list[dict]`；SSE 解析只处理 `event:`/`data:` 行，忽略注释/心跳。
  - `frontend/app.py` 可 `streamlit run frontend/app.py`：侧边栏身份切换（`student_a/b/c`，提示“模拟身份，仅 DEMO_MODE”）、后端 URL、DEMO_MODE 标识；三个 `st.tabs` 标签必须包含“发帖匹配”“招领大厅”“评测看板”。
  - 发帖页：表单（post_type、raw_text、contact_info、secret_clue 仅 found、图片上传）；提交后逐步展示 SSE 节点；interrupt 时显示问题+输入框+“提交答案”；done 显示匹配卡片（分数/理由/属性）。
  - 大厅页：列表 open 的 found 帖；点击认领 → 显示核验题或“未设暗语”；作答/resume；通过显示联系方式；409 明示“已被他人抢先”。
  - 评测页：读 `GET /eval/report`，展示 4 组消融指标、P50/P95、Hit@1/Recall@5/MRR/FPR、bootstrap CI；文件不存在时显示运行命令。
- [ ] **Step 1: 写失败测试**：`parse_sse_lines` 对多行 `data:` 拼接、空 data、未知 event 的容错；`test_frontend_app` 用 `streamlit.testing.v1.AppTest.from_file("frontend/app.py")`（注入 `DEMO_MODE`、不点提交）断言 3 个标签存在、无异常。
- [ ] **Step 2: 运行确认失败**。
- [ ] **Step 3: 实现**；所有 API 失败用 `st.error` 显示，不抛出堆栈；图片上传先 `/uploads` 再带 `image_path`。
- [ ] **Step 4: 用 `AppTest` 跑通；启动 `streamlit run frontend/app.py --server.headless true` 做 smoke（Task 11 selfcheck 也会做）。
- [ ] **Step 5: 提交** `feat(m4): Streamlit three-tab demo console`。

---

### Task 10: Eval 四组消融 + 指标 + 报告 + Judge 对齐

**Files:**
- Create: `eval/__init__.py`, `eval/metrics.py`, `eval/run_eval.py`
- Test: `tests/unit/test_eval_metrics.py`, `tests/integration/test_eval_smoke.py`

**Interfaces:**
- Consumes: Task 3 repo、Task 2 embedder/reranker/extractor、Task 4 `eval_dataset.json`、独立 eval database。
- Produces:
  - `hit_at_k(expected: list[str], ranked: list[str], k: int) -> float`；`recall_at_k(...)`；`mrr(expected, ranked) -> float`；`false_positive_rate(negative_flagged: int, negative_total: int) -> float`。
  - `bootstrap_ci(values: list[float], n: int=1000, seed: int=0) -> tuple[float, float]`（2.5/97.5 百分位）。
  - `spearman(pairs: list[tuple[float,float]]) -> float`（无 scipy，纯 Python 秩相关）。
  - `async run_eval(*, dataset_path, out_path, db_url=None, limit=None, groups=("A","B","C","D"), settings=None) -> dict`；CLI `python eval/run_eval.py --dataset data/eval_dataset.json --out eval/report.json`。
  - report schema：`{"meta":{generated_at,dataset_size,query_count,group_defs,disclaimer}, "extraction":{"rule":{...},"llm":{...}}, "groups": {"A":{"hit@1","recall@5","mrr","fpr","ci95","latency_ms":{"p50","p95"}}, ...}, "judge_alignment":{"n":15,"spearman":...,"trusted":bool}, "cost":{"embedding_per_item","query_per_call"}, "errors":[]}`。
- [ ] **Step 1: 写失败测试**：已知排名的 hit/recall/MRR 手算值；bootstrap 对常量序列返回同值；Spearman 完美正相关=1、逆序=-1；`run_eval` 小样本（`limit=2`）返回 A/B/C/D 四组且 A 只走 vector、B 有 fts、C 有 rerank、D 有 rewrite 的 `trace` 字段。
- [ ] **Step 2: 运行确认失败**。
- [ ] **Step 3: 实现**。无 `db_url` 时自动启动临时 pgserver + 独立 database，建 schema、用 `persist_item_post` 灌 280 条 eval items（`owner_demo_id="eval"`），绝不 touch demo DB；查询按四组跑，记录每阶段 latency；Query Rewrite 用 attrs+同义词重写一次；无匹配 query 计入 FPR。
- [ ] **Step 4: 跑全量并生成 `eval/report.json` 与 `eval/report_latest.md`；断言 4 组均存在、query_count=70、CI 非空；报告明写“合成+手写混合，仅组间对比”。
- [ ] **Step 5: 提交** `feat(m5): 4-group ablation eval, bootstrap CI, judge alignment, report`。

---

### Task 11: 交付物与自检（Docker、.env、README、无 Docker 本地启动、selfcheck）

**Files:**
- Create: `docker-compose.yml`, `Dockerfile`, `.env.example`, `README.md`
- Create: `scripts/run_local.py`, `scripts/selfcheck.py`, `scripts/start_streamlit.py`（可选）
- Create/Modify: `requirements.txt`, `requirements-dev.txt`, `pytest.ini`
- Test: `tests/integration/test_packaging.py`

**Interfaces:**
- Consumes: 全部前序模块。
- Produces:
  - `docker-compose.yml`：`db`（`pgvector/pgvector:pg16`，端口 5433，healthcheck `pg_isready`，volume）；`mcp`（build，`python -m backend.app.mcp_server.server`，port 8200，depends_on db healthy）；`api`（build，`python -m backend.app.run_api`，port 8100，depends_on mcp/db）；`frontend`（build，`streamlit run frontend/app.py --server.address 0.0.0.0 --server.port 8501`，port 8501）。所有服务用同一 `.env`（`env_file: .env`），`DATABASE_URL` 指向 `db`。
  - `.env.example`：TEXT/VISION/EMBEDDING/RERANK/LANGFUSE/DEMO_MODE/FERNET_KEY/DATABASE_URL/MCP_URL 全部带注释与安全说明；不含真实 Key。
  - `scripts/run_local.py`：无 Docker 路径；启动 pgserver（临时或 `.localpg`），创建 DB，装 schema，起 MCP 子进程与 API 子进程，打印 `http://127.0.0.1:8100` 和 `streamlit run frontend/app.py`；Ctrl+C 清理。
  - `scripts/selfcheck.py`：`--mode local` 启动上述栈并跑 HTTP E2E（健康、发帖→追问→GET thread→resume→done、claim 错→对→contact、并发 409）；`--mode docker` 执行 `docker compose up -d --build`、等待健康、跑同一 E2E、`docker compose down -v`；不可用 Docker 时打印明确 `SKIP` 与原因。
  - `README.md`：架构图（文字）、M0→M5 对照、三种启动方式、Key 配置、测试/评测命令、常见错误（Windows Proactor、pgvector、端口）。
- [ ] **Step 1: 写失败测试**：`yaml.safe_load(docker-compose.yml)` 服务齐全、`db` 镜像含 `pgvector`、`api`/`mcp` command 正确；`.env.example` 必需键齐全且无 `sk-`；`requirements.txt` 每行是 `name==version`；README 含 `docker compose up`、`pytest`、`eval/run_eval.py`、`streamlit run`。
- [ ] **Step 2: 实现 compose/Dockerfile/env/README/脚本**；`requirements.txt` 锁定已安装版本，`requirements-dev.txt` 加 pytest/pytest-asyncio/pgserver/pyyaml。
- [ ] **Step 3: 跑 `python scripts/selfcheck.py --mode local`**，全部步骤 PASS；输出 health JSON、thread 恢复、claim 409、contact 解锁四段证据。
- [ ] **Step 4: 静态验证 Docker**：`python scripts/selfcheck.py --mode docker --dry-run` 只校验 compose YAML/命令并输出 `SKIP: docker not installed`（本机无 Docker/WSL，见最终报告）。
- [ ] **Step 5: 提交** `feat(m5): docker-compose, env template, README, local selfcheck`。

---

## Self-Review

- **Spec coverage:** 设计文档 §5.1 双图/AsyncPostgresSaver/Send/RRF/Rerank/改写 → Task 6/7/8；§5.2 中文检索防坑 → Task 1/3；§6 表结构与状态转移 → Task 1/3；§7.1 节点契约与降级 → Task 2/6/7；§7.2 MCP 五工具 → Task 5；§8 目录与 M0→M5 → Task 1-11；§9 评测与风险 → Task 2/10/11。M2-pre（MemorySaver 最小实验）由 Task 6 的单元测试覆盖（MemorySaver + 同构最小图），生产用 AsyncPostgresSaver。
- **Type consistency:** `persist_item_post`、`vector_recall`、`keyword_recall`、`get_item_public_detail`、`verify_and_unlock_claim` 在 Task 3/5/6/7 中签名一致；`GraphDeps` 字段固定；`ThreadState` 字段在 Task 8/9 一致；`UnlockCache` 只在 Graph B 写、API 读。
- **Review focus tests:** 每行都有归属任务的具体测试：刷新恢复（Task 6/8）、并发 409（Task 3/7/8）、空暗语（Task 3/7）、敏感泄漏（Task 3/5/6/7/8）、FTS 边界（Task 1/3/6）、降级（Task 2/6）。
- **Proportion:** 计划按模块/契约拆 11 个任务；未逐行抄写实现代码，只固定签名、测试断言与关键算法值。
