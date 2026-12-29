"""Streamlit 三页签演示台（Task 9：发帖匹配 / 招领大厅 / 评测看板）。

设计要点：

- 首屏不自动请求后端（AppTest 用不可达 ``BACKEND_URL`` 验证）：客户端只在
  表单提交、按钮点击时才惰性构造，构造本身不发请求。
- 任何后端异常都用 ``st.error`` 转成观众可读的中文提示，绝不抛出堆栈。
- 与 Task 8 的 REST/SSE 契约严格对齐：图片先 ``/uploads``、SSE 逐节点展示、
  interrupt 才显示追问/核验表单、claim 的 409/404/422/403 都有专门文案。
"""
from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import streamlit as st

# ``streamlit run frontend/app.py`` only puts the script's own directory on
# sys.path, so make the package importable when launched from the repo root.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from backend.app.services.image_paths import validate_image_path  # noqa: E402
from frontend.api_client import (  # noqa: E402 - sys.path setup must run first
    BackendClient,
    BackendError,
    SSEEvent,
)

DEMO_USER_IDS = ("student_a", "student_b", "student_c")
DEFAULT_BACKEND_URL = "http://127.0.0.1:8100"
POST_TYPE_LABELS = {"lost": "丢失（lost）", "found": "招领（found）"}
EXECUTION_MODE_LABELS = {
    "agent": "自主 Agent 模式（Skill 规则 + 工具自主选择）",
    "workflow": "固定流水线模式（Workflow 对照）",
}
UPLOAD_EXTENSIONS = ["png", "jpg", "jpeg", "webp", "gif"]
POST_THREAD_PREFIX = "post:"
AGENT_THREAD_PREFIX = "agent:"
CLAIM_THREAD_PREFIX = "claim:"
_CONTENT_TYPES = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
    "gif": "image/gif",
}
_ATTR_LABELS = {
    "category": "品类",
    "brand": "品牌",
    "model": "型号",
    "color": "颜色",
    "distinctive_features": "独特特征",
    "location_norm": "地点",
    "time_hint": "时间",
}
_CLAIM_HTTP_MESSAGES = {
    409: "已被他人抢先认领。",
    404: "目标物品不存在或已被删除。",
    403: "该操作仅在 DEMO_MODE 演示模式下可用。",
    422: "该招领帖未设暗语；非 DEMO_MODE 演示模式无法认领。",
}

st.set_page_config(page_title="校园失物招领 Agent", layout="wide")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on", "demo"}


def _env_text(name: str, default: str) -> str:
    raw = os.getenv(name)
    return raw.strip() if raw is not None and raw.strip() else default


def _get_client(base_url: str) -> BackendClient:
    """Lazily build/cached one client per backend URL; no request is made here."""
    cached = st.session_state.get("_backend_client")
    if isinstance(cached, BackendClient) and cached.base_url == base_url:
        return cached
    if isinstance(cached, BackendClient):
        cached.close()
    client = BackendClient(base_url)
    st.session_state["_backend_client"] = client
    return client


def _show_request_error(exc: Exception, backend_url: str) -> None:
    """Translate any failure into a safe message (never a traceback)."""
    if isinstance(exc, BackendError):
        st.error(f"请求失败（HTTP {exc.status_code}）：{exc.detail}")
    else:
        st.error(
            f"后端未启动或无法连接（{type(exc).__name__}）。"
            f"请确认 {backend_url} 已运行：`python -m backend.app.run_api`。"
        )


def _show_claim_error(exc: Exception, backend_url: str) -> None:
    if isinstance(exc, BackendError):
        message = _CLAIM_HTTP_MESSAGES.get(exc.status_code)
        if message is None:
            st.error(f"认领失败（HTTP {exc.status_code}）：{exc.detail}")
        else:
            st.error(message)
    else:
        _show_request_error(exc, backend_url)


# ---------------------------------------------------------------------------
# Refresh recovery (?thread_id=...) helpers
# ---------------------------------------------------------------------------


def _query_param_text(name: str) -> str | None:
    """Read one query parameter as a non-empty string (last value wins)."""
    value = st.query_params.get(name)
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _sync_thread_query_param(thread_id: str | None) -> None:
    """Mirror the active thread into ``?thread_id=`` without rerun loops.

    Streamlit treats an unchanged ``st.query_params`` write as a no-op but a
    repeated write in a rerun-driven render can still cause needless churn; only
    touch the mapping when the desired value actually differs.
    """
    current = _query_param_text("thread_id")
    desired = str(thread_id).strip() if thread_id else ""

    if desired:
        if current != desired:
            st.query_params["thread_id"] = desired
        return

    if "thread_id" in st.query_params:
        try:
            del st.query_params["thread_id"]
        except KeyError:
            pass


def _thread_owned_by_session(thread_id: str) -> bool:
    """True when the current session already owns this thread.

    A successful submit/resume writes the thread id into session state *and*
    ``?thread_id=``; without this check the next rerun would re-fetch the thread
    and overwrite live local state (for example the freshly rendered matches).
    """
    if st.session_state.get("post_thread_id") == thread_id:
        return True
    ctx = st.session_state.get("claim_ctx")
    if isinstance(ctx, dict):
        result = ctx.get("result")
        if isinstance(result, dict):
            return str(result.get("thread_id") or "") == thread_id
    return False


def _restore_post_thread(
    thread_id: str, *, status: str, question: str | None
) -> None:
    st.session_state["post_thread_id"] = thread_id
    st.session_state["post_nodes"] = []
    st.session_state["post_matches"] = None
    if status == "interrupted":
        st.session_state["post_question"] = (
            str(question) if question else "请补充必要信息后继续匹配。"
        )
        st.caption(f"已从页面链接恢复线程 {thread_id}（等待补充信息）。")
    elif status == "completed":
        st.session_state["post_question"] = None
        st.info(
            f"已从页面链接恢复线程 {thread_id}：该帖子此前已完成匹配。"
            "GET 线程接口不返回候选列表；如需查看候选，请重新发帖。"
        )
    else:
        st.session_state["post_question"] = None
        st.info(f"已从页面链接恢复线程 {thread_id}（状态：{status or 'running'}）。")


def _restore_claim_thread(thread_id: str, state: dict[str, Any]) -> None:
    previous = st.session_state.get("claim_ctx")
    item: dict[str, Any] = {}
    attempt = 0
    nodes: list[str] = []
    if isinstance(previous, dict):
        if isinstance(previous.get("item"), dict):
            item = previous["item"]
        try:
            attempt = int(previous.get("attempt") or 0)
        except (TypeError, ValueError):
            attempt = 0
        if isinstance(previous.get("nodes"), list):
            nodes = previous["nodes"]

    claim_id = state.get("claim_id")
    if claim_id is None and thread_id.startswith(CLAIM_THREAD_PREFIX):
        claim_id = thread_id[len(CLAIM_THREAD_PREFIX) :]
    status = str(state.get("status") or "running")
    st.session_state["claim_ctx"] = {
        "item": item,
        "result": {
            "thread_id": thread_id,
            "claim_id": str(claim_id) if claim_id else "",
            "status": status,
            "verification_question": state.get("question"),
            "has_secret_clue": state.get("has_secret_clue"),
        },
        # contact_info is deliberately never restored: it is unavailable from
        # GET /threads and must not be exposed outside the single unlock event.
        "contact_info": None,
        "attempt": attempt,
        "nodes": nodes,
    }
    if status == "interrupted":
        st.caption(f"已从页面链接恢复认领线程 {thread_id}（等待核验）。")
    else:
        st.info(f"已从页面链接恢复认领线程 {thread_id}（状态：{status}）。")


def _restore_thread_from_query(client: BackendClient, backend_url: str) -> bool:
    """Recover the thread named by ``?thread_id=`` exactly once per session.

    Returns ``True`` when a backend thread was restored.  Backend errors are
    rendered with :func:`_show_request_error` and marked as handled, so a
    permanently failing URL cannot trigger an infinite rerun loop.
    """
    thread_id = _query_param_text("thread_id")
    if not thread_id:
        return False
    if st.session_state.get("_restored_thread") == thread_id:
        return False
    if _thread_owned_by_session(thread_id):
        st.session_state["_restored_thread"] = thread_id
        return False

    # Mark before the request: a failed recovery should not be retried on every
    # widget rerun.  A manual refresh can try again because that is a new session.
    st.session_state["_restored_thread"] = thread_id
    try:
        state = client.thread(thread_id)
    except Exception as exc:  # noqa: BLE001 - demo must never expose a traceback
        _show_request_error(exc, backend_url)
        st.caption(f"未能恢复线程 {thread_id}；可重新发帖或重新发起认领。")
        return False

    if not isinstance(state, dict):
        st.error(f"线程 {thread_id} 的恢复响应格式不正确（应为 JSON object）。")
        return False

    status = str(state.get("status") or "").strip()
    question = state.get("question")
    if thread_id.startswith((POST_THREAD_PREFIX, AGENT_THREAD_PREFIX)):
        _restore_post_thread(
            thread_id,
            status=status,
            question=str(question) if question else None,
        )
    elif thread_id.startswith(CLAIM_THREAD_PREFIX):
        _restore_claim_thread(thread_id, state)
    else:
        st.info(f"已从页面链接恢复线程 {thread_id}（状态：{status or 'unknown'}）。")
    return True


def _format_attrs(attrs: Any) -> str:
    if not isinstance(attrs, dict):
        return str(attrs)
    parts: list[str] = []
    for key, value in attrs.items():
        if value is None or value == "":
            continue
        label = _ATTR_LABELS.get(str(key), str(key))
        parts.append(f"{label}={value}")
    return "；".join(parts) if parts else "—"


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _load_category_rules() -> dict[str, dict[str, Any]]:
    """Read local category guidance rules without making any network request."""
    rules_path = _PROJECT_ROOT / "data" / "category_rules.json"
    try:
        payload = json.loads(rules_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return {}
    categories = payload.get("categories") if isinstance(payload, dict) else None
    return categories if isinstance(categories, dict) else {}


def _safe_local_image(image_path: Any) -> Path | None:
    """Resolve only trusted upload/demo images for safe Streamlit rendering."""
    if not isinstance(image_path, str) or not image_path.strip():
        return None
    upload_dir = _env_text("UPLOAD_DIR", "uploads")
    raw_dir = Path(upload_dir)
    resolved_upload = raw_dir if raw_dir.is_absolute() else (_PROJECT_ROOT / raw_dir)
    resolved = validate_image_path(image_path, resolved_upload)
    if resolved is not None:
        return resolved
    return validate_image_path(image_path, upload_dir)


def _content_type_for(uploaded: Any) -> str:
    declared = getattr(uploaded, "type", None)
    if isinstance(declared, str) and declared.strip():
        return declared.strip()
    suffix = Path(str(getattr(uploaded, "name", ""))).suffix.lower().lstrip(".")
    return _CONTENT_TYPES.get(suffix, "application/octet-stream")


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------


def _render_sidebar() -> tuple[str, str, bool]:
    demo_mode = _env_flag("DEMO_MODE", True)
    backend_default = _env_text("BACKEND_URL", DEFAULT_BACKEND_URL)
    with st.sidebar:
        st.title("校园失物招领 Agent")
        st.caption("M1–M5 演示台 · Streamlit")
        demo_user_id = st.selectbox(
            "演示身份（demo_user_id）",
            options=list(DEMO_USER_IDS),
            index=0,
            key="demo_user_id",
        )
        backend_url = st.text_input(
            "后端地址（BACKEND_URL）",
            value=backend_default,
            key="backend_url_input",
        ).strip() or backend_default
        st.caption(f"DEMO_MODE = {'true' if demo_mode else 'false'}")
        if demo_mode:
            st.warning("模拟身份，仅 DEMO_MODE\n\n请勿填写真实手机号、微信等个人信息。")
        else:
            st.error("DEMO_MODE 已关闭：模拟身份与手动核验按钮不可用。")
        st.caption("后端启动：`python -m backend.app.run_api`")
    return demo_user_id, backend_url, demo_mode


# ---------------------------------------------------------------------------
# Post tab: form -> uploads -> POST /posts SSE -> interrupt/resume -> matches
# ---------------------------------------------------------------------------


def _render_post_tab(backend_url: str) -> None:
    st.subheader("发帖匹配")
    st.caption(
        "描述丢失或捡到的物品，Agent 会抽取属性、追问缺失字段，"
        "并在落库后立即给出候选匹配。"
    )
    # Widgets inside st.form do not rerun until submit, so the found-only clue
    # field has to be driven by a selector outside the form.
    post_type = st.radio(
        "帖子类型（post_type）",
        options=list(POST_TYPE_LABELS),
        format_func=lambda value: POST_TYPE_LABELS[value],
        horizontal=True,
        key="post_type_input",
    )
    execution_mode = st.radio(
        "执行模式（execution_mode）",
        options=list(EXECUTION_MODE_LABELS),
        format_func=lambda value: EXECUTION_MODE_LABELS[value],
        horizontal=True,
        key="execution_mode_input",
    )
    category_rules = _load_category_rules()
    category_options = ["自动识别（提交后由 Agent 归类）"] + list(category_rules.keys())
    selected_cat = st.selectbox(
        "物品分类填写引导（可选，帮助提高匹配信任度）",
        options=category_options,
        index=0,
        key="category_guidance_select",
    )
    if selected_cat in category_rules:
        rule = category_rules[selected_cat]
        guidance = str(rule.get("form_guidance") or "").strip()
        ladder = " ｜ ".join(str(x) for x in (rule.get("trust_ladder") or []))
        if guidance:
            st.info(f"**{selected_cat}填写建议**：{guidance}" + (f"\n\n**匹配信任度阶梯**：{ladder}" if ladder else ""))
    elif post_type == "found":
        st.caption("招领提示：如有设备序列号、卡号尾号或隐藏记号，建议填入下方「核验暗语」防冒领。")
    with st.form("post_form"):
        raw_text = st.text_area(
            "物品描述（raw_text）",
            placeholder="例：昨天下午在图书馆三楼丢了一副黑色索尼耳机，耳机盒上有蓝色贴纸",
            height=100,
        )
        contact_info = st.text_input(
            "联系方式（contact_info）",
            placeholder="例：demo_student_a@example.com",
            help="仅用于认领通过后解锁，不会进入匹配状态或 SSE 事件。",
        )
        secret_clue = ""
        if post_type == "found":
            secret_clue = st.text_input(
                "核验暗语（secret_clue，可选）",
                help="仅招领帖显示；用于后续认领核验，绝不会出现在公开字段中。",
            )
        uploaded = st.file_uploader(
            "物品图片（可选）", type=UPLOAD_EXTENSIONS
        )
        submitted = st.form_submit_button("提交并发帖匹配")

    if submitted:
        _handle_post_submit(
            backend_url=backend_url,
            post_type=post_type,
            execution_mode=execution_mode,
            raw_text=raw_text,
            contact_info=contact_info,
            secret_clue=secret_clue,
            uploaded=uploaded,
        )
    _render_post_outcome(backend_url)


def _handle_post_submit(
    *,
    backend_url: str,
    post_type: str,
    execution_mode: str = "agent",
    raw_text: str,
    contact_info: str,
    secret_clue: str,
    uploaded: Any,
) -> None:
    st.session_state["_restored_thread"] = None
    _sync_thread_query_param(None)
    st.session_state["post_matches"] = None
    st.session_state["post_question"] = None
    st.session_state["post_thread_id"] = None
    st.session_state["post_nodes"] = []
    st.session_state["post_agent_steps"] = None
    if not raw_text.strip():
        st.error("请填写物品描述（raw_text）。")
        return
    if not contact_info.strip():
        st.error("请填写联系方式（contact_info）。")
        return

    try:
        client = _get_client(backend_url)
        image_path = None
        if uploaded is not None:
            image_path = client.upload_image(
                uploaded.name,
                uploaded.getvalue(),
                _content_type_for(uploaded),
            )
        payload: dict[str, Any] = {
            "post_type": post_type,
            "execution_mode": execution_mode,
            "raw_text": raw_text.strip(),
            "contact_info": contact_info.strip(),
            "demo_user_id": st.session_state.get("demo_user_id") or "demo",
        }
        if image_path is not None:
            payload["image_path"] = image_path
        if post_type == "found" and secret_clue.strip():
            payload["secret_clue"] = secret_clue.strip()
        _consume_post_stream(client.post_stream(payload), client)
    except Exception as exc:  # noqa: BLE001 - demo must never expose a traceback
        _sync_thread_query_param(None)
        _show_request_error(exc, backend_url)


def _consume_post_stream(
    events: Iterable[SSEEvent], client: BackendClient
) -> None:
    """Render nodes live, then persist interrupt/done state for later reruns."""
    nodes = st.session_state.get("post_nodes")
    if not isinstance(nodes, list):
        nodes = []
        st.session_state["post_nodes"] = nodes
    terminal: SSEEvent | None = None
    status = st.status("Agent 正在处理…", expanded=True)
    try:
        with status:
            for event in events:
                if event.event == "start":
                    thread_id = event.data.get("thread_id")
                    if thread_id:
                        st.session_state["post_thread_id"] = str(thread_id)
                        _sync_thread_query_param(str(thread_id))
                    st.caption(f"线程：`{thread_id or '—'}`")
                elif event.event == "node":
                    node = str(event.data.get("node") or "unknown")
                    nodes.append(node)
                    st.caption(f"▸ {node}")
                elif event.event in {"interrupt", "done", "error"}:
                    terminal = event
    except Exception:
        status.update(label="请求失败", state="error", expanded=True)
        raise

    if terminal is None:
        status.update(label="未收到终止事件", state="error", expanded=True)
        st.error("后端流已结束，但没有返回 interrupt/done/error，请重试。")
        _sync_thread_query_param(None)
        return

    if terminal.event == "interrupt":
        data = terminal.data
        thread_id = data.get("thread_id") or st.session_state.get("post_thread_id")
        question = data.get("question") or "请补充必要信息后继续匹配。"
        st.session_state["post_thread_id"] = thread_id
        st.session_state["post_question"] = str(question)
        st.session_state["post_matches"] = None
        if thread_id:
            _sync_thread_query_param(str(thread_id))
        status.update(label="等待补充信息", state="complete", expanded=True)
    elif terminal.event == "done":
        data = terminal.data
        thread_id = data.get("thread_id") or st.session_state.get("post_thread_id")
        raw_matches = data.get("matches")
        matches = raw_matches if isinstance(raw_matches, list) else []
        st.session_state["post_thread_id"] = thread_id
        st.session_state["post_question"] = None
        st.session_state["post_matches"] = _enrich_matches(matches, client)
        raw_steps = data.get("agent_steps")
        st.session_state["post_agent_steps"] = (
            raw_steps if isinstance(raw_steps, list) else None
        )
        if thread_id:
            _sync_thread_query_param(str(thread_id))
        status.update(
            label=f"匹配完成 · {len(matches)} 条候选",
            state="complete",
            expanded=False,
        )
    else:  # error event: backend already redacted the message
        data = terminal.data
        message = data.get("message") or data.get("code") or "Agent 处理失败。"
        st.session_state["post_question"] = None
        st.session_state["post_matches"] = None
        st.session_state["_restored_thread"] = None
        _sync_thread_query_param(None)
        status.update(label="处理失败", state="error", expanded=True)
        st.error(f"Agent 处理失败：{message}")


def _enrich_matches(
    matches: list[Any], client: BackendClient
) -> list[dict[str, Any]]:
    """Attach public structured attributes for each matched item when possible."""
    enriched: list[dict[str, Any]] = []
    for raw in matches:
        if not isinstance(raw, dict):
            continue
        match = dict(raw)
        attrs = match.get("structured_attrs")
        item_id = match.get("item_id")
        if isinstance(attrs, dict):
            pass
        elif item_id:
            try:
                detail = client.get_item(str(item_id))
            except Exception:  # noqa: BLE001 - public detail is best-effort
                detail = None
            if isinstance(detail, dict) and isinstance(
                detail.get("structured_attrs"), dict
            ):
                match["structured_attrs"] = detail["structured_attrs"]
            if isinstance(detail, dict) and detail.get("raw_text"):
                match.setdefault("raw_text", detail["raw_text"])
            if isinstance(detail, dict) and detail.get("image_path"):
                match.setdefault("image_path", detail["image_path"])
        enriched.append(match)
    return enriched


def _render_match_cards(matches: list[dict], nodes: list[str]) -> None:
    if not matches:
        st.info("没有找到候选匹配；可以补充更具体的特征后重新发帖。")
    else:
        scores = [s for s in (_as_float(m.get("score")) for m in matches) if s is not None]
        top_score = max(scores) if scores else None
        if top_score is not None and top_score < 0.25:
            st.warning(
                f"未找到高度匹配的招领物品（最高匹配度 {top_score:.3f} < 0.25）。"
                "以下仅为相近参考，建议确认招领大厅是否有同类物品，或在 .env 中接入真实大模型 API 后再试。"
            )
        else:
            st.success(f"匹配完成：共 {len(matches)} 条候选。")
        for index, match in enumerate(matches, start=1):
            with st.container(border=True):
                score_column, body_column = st.columns([1, 4])
                with score_column:
                    score = _as_float(match.get("score"))
                    st.metric(
                        f"候选 {index}",
                        f"{score:.3f}" if score is not None else "—",
                    )
                    st.progress(max(0.0, min(1.0, score or 0.0)))
                with body_column:
                    item_id = match.get("item_id") or "—"
                    st.markdown(f"**物品 `{item_id}`**")
                    if match.get("raw_text"):
                        st.caption(f"描述：{match['raw_text']}")
                    reason = match.get("reason")
                    st.caption(f"匹配理由：{reason}" if reason else "匹配理由：—")
                    attrs = match.get("structured_attrs")
                    st.caption(
                        "公开属性：" + _format_attrs(attrs)
                        if isinstance(attrs, dict) and attrs
                        else "公开属性：未获取到公开详情"
                    )
                    thumb = _safe_local_image(match.get("image_path"))
                    if thumb is not None:
                        st.image(str(thumb), width=180)
    agent_steps = st.session_state.get("post_agent_steps")
    if isinstance(agent_steps, list) and agent_steps:
        with st.expander("Agent 自主决策与工具调用轨迹（Skill + ReAct）", expanded=True):
            for entry in agent_steps:
                if not isinstance(entry, dict):
                    continue
                step_no = entry.get("step", "—")
                summary = entry.get("summary") or ""
                args = entry.get("args")
                if isinstance(args, dict) and args:
                    st.caption(f"第 {step_no} 步：{summary} · 参数 `{args}`")
                else:
                    st.caption(f"第 {step_no} 步：{summary}")
    if nodes:
        with st.expander("查看 Agent 节点轨迹"):
            st.write(" → ".join(str(node) for node in nodes))


def _render_post_outcome(backend_url: str) -> None:
    question = st.session_state.get("post_question")
    matches = st.session_state.get("post_matches")
    if question:
        st.warning("Agent 需要你先补充信息，然后继续匹配。")
        st.info(str(question))
        answer = st.text_input("补充答案", key="post_answer_input")
        if st.button("提交答案", key="post_resume_button"):
            if not answer.strip():
                st.warning("请输入补充答案。")
            else:
                try:
                    client = _get_client(backend_url)
                    _consume_post_stream(
                        client.resume_stream(
                            str(st.session_state.get("post_thread_id") or ""),
                            answer.strip(),
                        ),
                        client,
                    )
                except Exception as exc:  # noqa: BLE001
                    _sync_thread_query_param(None)
                    _show_request_error(exc, backend_url)
                if st.session_state.get("post_matches") is not None:
                    _render_match_cards(
                        st.session_state["post_matches"],
                        st.session_state.get("post_nodes") or [],
                    )
        return
    if matches is not None:
        _render_match_cards(matches, st.session_state.get("post_nodes") or [])


# ---------------------------------------------------------------------------
# Lobby tab: GET /items -> POST /claims -> interrupt/resume -> contact unlock
# ---------------------------------------------------------------------------


_ALL_CATEGORIES_LABEL = "全部品类"


def _reset_lobby_filters() -> None:
    st.session_state["lobby_search_query"] = ""
    st.session_state["lobby_search_category"] = _ALL_CATEGORIES_LABEL


def _render_lobby_tab(backend_url: str, demo_user_id: str, demo_mode: bool) -> None:
    st.subheader("招领大厅")
    st.caption(
        "列出所有 open 状态的招领（found）帖，可直接翻阅，也可按关键词和品类搜索；"
        "认领时需要回答核验暗语，DEMO_MODE 下可勾选手动通过。"
    )
    col_q, col_cat, col_btn = st.columns([3, 1.5, 1.4], vertical_alignment="bottom")
    category_options = [_ALL_CATEGORIES_LABEL] + list(_load_category_rules().keys())
    with col_q:
        query_text = st.text_input(
            "关键词搜索（可选，留空即看全部）",
            placeholder="输入物品名、颜色、品牌、地点等（空格分隔多词，如：蓝色 图书馆）",
            key="lobby_search_query",
        ).strip()
    with col_cat:
        selected_category = st.selectbox(
            "按品类筛选",
            options=category_options,
            key="lobby_search_category",
        )
    with col_btn:
        clicked = st.button("加载 / 刷新招领列表", key="lobby_load_button")

    category_filter = (
        None if selected_category == _ALL_CATEGORIES_LABEL else selected_category
    )
    has_filter = bool(query_text) or category_filter is not None
    if has_filter:
        st.button(
            "清空筛选 · 查看全部",
            key="lobby_reset_button",
            on_click=_reset_lobby_filters,
        )

    current_filter = (query_text or None, category_filter)
    already_loaded = st.session_state.get("lobby_items") is not None
    filter_changed = (
        st.session_state.get("lobby_filter") != current_filter
        and (already_loaded or has_filter)
    )

    if clicked or filter_changed:
        st.session_state["lobby_filter"] = current_filter
        try:
            client = _get_client(backend_url)
            st.session_state["lobby_items"] = client.items(
                post_type="found",
                status="open",
                q=query_text or None,
                category=category_filter,
            )
        except Exception as exc:  # noqa: BLE001
            _show_request_error(exc, backend_url)

    items = st.session_state.get("lobby_items")
    if items is None:
        st.info(
            "点击“加载 / 刷新招领列表”翻阅全部公开招领帖，或直接在上方输入关键词搜索（首屏不自动请求后端）。"
        )
        return

    active_filters: list[str] = []
    if query_text:
        active_filters.append(f"关键词「{query_text}」")
    if category_filter:
        active_filters.append(f"品类「{category_filter}」")

    if not isinstance(items, list) or not items:
        if active_filters:
            st.info(
                f"没有找到符合 {' · '.join(active_filters)} 的 open 招领帖，"
                "可以缩短关键词或切换“全部品类”重试。"
            )
        else:
            st.info("当前没有 open 状态的招领帖。")
        return

    summary = f"共 {len(items)} 条 open 招领帖"
    if active_filters:
        summary = f"筛选：{' · '.join(active_filters)} ｜ {summary}"
    st.caption(summary)
    for item in items:
        if isinstance(item, dict):
            _render_lobby_card(item, backend_url, demo_user_id, demo_mode)
    if st.session_state.get("claim_ctx"):
        _render_claim_panel(backend_url, demo_mode)


def _render_lobby_card(
    item: dict[str, Any], backend_url: str, demo_user_id: str, demo_mode: bool
) -> None:
    with st.container(border=True):
        thumb = _safe_local_image(item.get("image_path"))
        if thumb is not None:
            img_col, text_col = st.columns([1, 4])
            with img_col:
                st.image(str(thumb), width=160)
            target_container = text_col
        else:
            target_container = st.container()
        with target_container:
            st.markdown(f"**{item.get('raw_text') or '（无描述）'}**")
            attrs = item.get("structured_attrs")
            if isinstance(attrs, dict) and attrs:
                st.caption("公开属性：" + _format_attrs(attrs))
            question = item.get("verification_question")
            if question:
                st.caption(f"公开核验题：{question}")
            elif demo_mode:
                st.caption("公开核验题：未设暗语（DEMO_MODE 下可手动通过）")
            else:
                st.caption("公开核验题：未设暗语（非 DEMO_MODE 下不可认领）")
            has_clue = bool(item.get("has_secret_clue"))
            st.caption(
                f"状态：{item.get('status') or 'open'} · "
                f"{'设有暗语' if has_clue else '未设暗语'}"
            )
            if st.button("我要认领", key=f"claim_button_{item.get('id', 'unknown')}"):
                _start_claim(item, backend_url, demo_user_id)


def _start_claim(
    item: dict[str, Any], backend_url: str, demo_user_id: str
) -> None:
    target = item.get("id")
    if not target:
        st.error("该物品缺少 id，无法认领。")
        return
    try:
        client = _get_client(backend_url)
        result = client.claim(
            {"target_item_id": str(target), "claimant_demo_id": demo_user_id}
        )
    except BackendError as exc:
        _show_claim_error(exc, backend_url)
    except Exception as exc:  # noqa: BLE001
        _show_request_error(exc, backend_url)
    else:
        st.session_state["claim_ctx"] = {
            "item": item,
            "result": result,
            "contact_info": None,
            "attempt": 0,
            "nodes": [],
        }
        thread_id = result.get("thread_id") if isinstance(result, dict) else None
        if thread_id:
            _sync_thread_query_param(str(thread_id))


def _render_claim_panel(backend_url: str, demo_mode: bool) -> None:
    ctx = st.session_state.get("claim_ctx")
    if not isinstance(ctx, dict):
        return
    item = ctx.get("item") if isinstance(ctx.get("item"), dict) else {}
    with st.container(border=True):
        st.subheader("认领处理")
        st.caption(f"目标物品：{item.get('raw_text') or item.get('id') or '—'}")
        _render_claim_body(backend_url, demo_mode, ctx)


def _render_claim_body(
    backend_url: str, demo_mode: bool, ctx: dict[str, Any]
) -> None:
    contact = ctx.get("contact_info")
    if isinstance(contact, str) and contact.strip():
        st.success("认领通过，联系方式已解锁：")
        st.text(contact)
        return

    result = ctx.get("result") if isinstance(ctx.get("result"), dict) else {}
    status = result.get("status")
    if status == "interrupted":
        question = result.get("verification_question")
        if question:
            st.info(f"核验问题：{question}")
        else:
            st.warning(
                "该招领帖未设暗语；DEMO_MODE 下可勾选“手动通过”由演示管理员放行。"
            )
            if result.get("has_secret_clue") is False:
                st.caption("后端标记 has_secret_clue=false。")
        attempt = int(ctx.get("attempt") or 0)
        answer = st.text_input("你的答案", key=f"claim_answer_{attempt}")
        manual = st.checkbox(
            "演示手动通过（manual_approve，仅 DEMO_MODE）",
            value=False,
            disabled=not demo_mode,
            key=f"claim_manual_{attempt}",
        )
        if st.button("提交核验", key=f"claim_submit_{attempt}"):
            if not manual and not answer.strip():
                st.warning("请填写答案（或勾选演示手动通过）。")
            else:
                thread_id = str(result.get("thread_id") or "")
                stream_failed = False
                try:
                    client = _get_client(backend_url)
                    _consume_claim_stream(
                        client.resume_stream(
                            thread_id,
                            answer.strip(),
                            manual_approve=manual,
                        ),
                        ctx,
                    )
                except Exception as exc:  # noqa: BLE001
                    stream_failed = True
                    _show_claim_error(exc, backend_url)
                if stream_failed:
                    return
                if isinstance(ctx.get("contact_info"), str):
                    st.success("认领通过，联系方式已解锁：")
                    st.text(ctx["contact_info"])
                elif (ctx.get("result") or {}).get("status") == "interrupted":
                    ctx["attempt"] = attempt + 1
                    st.warning("核验未通过，请再试一次。")
                    _render_claim_body(backend_url, demo_mode, ctx)
                else:
                    _render_claim_result(ctx)
        return
    _render_claim_result(ctx)


def _consume_claim_stream(events: Iterable[SSEEvent], ctx: dict[str, Any]) -> None:
    nodes = ctx.get("nodes")
    if not isinstance(nodes, list):
        nodes = []
        ctx["nodes"] = nodes
    terminal: SSEEvent | None = None
    status = st.status("认领核验中…", expanded=True)
    try:
        with status:
            for event in events:
                if event.event == "node":
                    node = str(event.data.get("node") or "unknown")
                    nodes.append(node)
                    st.caption(f"▸ {node}")
                elif event.event in {"interrupt", "done", "error"}:
                    terminal = event
    except Exception:
        status.update(label="请求失败", state="error", expanded=True)
        raise

    if terminal is None:
        status.update(label="未收到终止事件", state="error", expanded=True)
        st.error("后端流已结束，但没有返回 interrupt/done/error，请重试。")
        return

    if terminal.event == "interrupt":
        data = terminal.data
        previous = ctx.get("result") if isinstance(ctx.get("result"), dict) else {}
        updated = dict(previous)
        updated["thread_id"] = data.get("thread_id") or previous.get("thread_id")
        updated["status"] = "interrupted"
        updated["verification_question"] = data.get("question")
        updated["has_secret_clue"] = data.get(
            "has_secret_clue", previous.get("has_secret_clue")
        )
        ctx["result"] = updated
        ctx["contact_info"] = None
        if updated.get("thread_id"):
            _sync_thread_query_param(str(updated["thread_id"]))
        status.update(label="需要再次核验", state="complete", expanded=False)
    elif terminal.event == "done":
        data = terminal.data
        previous = ctx.get("result") if isinstance(ctx.get("result"), dict) else {}
        updated = dict(previous)
        updated["thread_id"] = data.get("thread_id") or previous.get("thread_id")
        updated["status"] = data.get("status") or "completed"
        if data.get("claim_id"):
            updated["claim_id"] = data["claim_id"]
        updated["verification_question"] = None
        ctx["result"] = updated
        contact = data.get("contact_info")
        if isinstance(contact, str) and contact.strip():
            ctx["contact_info"] = contact.strip()
        if updated.get("thread_id"):
            _sync_thread_query_param(str(updated["thread_id"]))
        status.update(label="认领流程结束", state="complete", expanded=False)
    else:
        data = terminal.data
        message = data.get("message") or data.get("code") or "认领处理失败。"
        previous = ctx.get("result") if isinstance(ctx.get("result"), dict) else {}
        updated = dict(previous)
        updated["status"] = "error"
        updated["verification_question"] = None
        ctx["result"] = updated
        status.update(label="认领失败", state="error", expanded=True)
        st.error(f"认领失败：{message}")


def _render_claim_result(ctx: dict[str, Any]) -> None:
    result = ctx.get("result") if isinstance(ctx.get("result"), dict) else {}
    status = str(result.get("status") or "")
    if status == "passed":
        st.warning("核验通过，但联系方式未能解锁（可能已过期）；请刷新大厅后重试。")
    elif status == "rejected":
        st.error("两次核验均未通过，认领已关闭；该物品已重新开放，可稍后再试。")
    elif status == "running":
        st.info("认领流程仍在运行，请稍后刷新。")
    elif status == "interrupted":
        st.info("认领仍在等待核验。")
    else:
        st.info(f"认领流程已结束：{status or 'completed'}。")


# ---------------------------------------------------------------------------
# Eval tab: GET /eval/report -> 4-group ablation table + chart + CI + sections
# ---------------------------------------------------------------------------


def _render_eval_tab(backend_url: str) -> None:
    st.subheader("评测看板")
    st.caption(
        "四组消融（A/B/C/D）与 Hit@1 / Recall@5 / MRR / FPR、"
        "P50/P95 延迟和 bootstrap 置信区间。"
    )
    if st.button("加载评测报告", key="eval_load_button"):
        try:
            client = _get_client(backend_url)
            st.session_state["eval_report"] = client.eval_report()
            st.session_state["eval_loaded"] = True
        except Exception as exc:  # noqa: BLE001
            st.session_state["eval_loaded"] = False
            _show_request_error(exc, backend_url)

    if not st.session_state.get("eval_loaded"):
        st.info("点击“加载评测报告”读取 `eval/report.json`（首屏不自动请求后端）。")
        return
    report = st.session_state.get("eval_report")
    if report is None:
        st.warning("尚未生成评测报告。请在项目根目录运行：")
        st.code("python eval/run_eval.py", language="bash")
        return
    if not isinstance(report, dict):
        st.error("评测报告格式不正确（应为 JSON object）。")
        return
    _render_eval_report(report)


def _metric_value(group: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in group:
            return group[key]
    return None


def _format_number(value: Any) -> str:
    number = _as_float(value)
    return f"{number:.3f}" if number is not None else "—"


def _format_ci(value: Any) -> str:
    if isinstance(value, dict):
        low = value.get("lower", value.get("low", value.get("lo")))
        high = value.get("upper", value.get("high", value.get("hi")))
        if low is not None and high is not None:
            return f"[{_format_number(low)}, {_format_number(high)}]"
        estimate = value.get("estimate")
        if estimate is not None:  # tolerated report variant
            return _format_number(estimate)
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        return f"[{_format_number(value[0])}, {_format_number(value[1])}]"
    if value is not None:
        return str(value)
    return "—"


def _flatten_metrics(value: Any, prefix: str = "") -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if isinstance(value, dict):
        for key, item in value.items():
            label = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(item, dict):
                rows.extend(_flatten_metrics(item, label))
            elif isinstance(item, (list, tuple)):
                rows.append({"指标": label, "值": _format_ci(item)})
            else:
                rows.append({"指标": label, "值": item})
    else:
        rows.append({"指标": prefix or "值", "值": value})
    return rows


def _render_eval_report(report: dict[str, Any]) -> None:
    import pandas as pd

    meta = report.get("meta") if isinstance(report.get("meta"), dict) else {}
    if meta:
        metric_columns = st.columns(3)
        metric_columns[0].metric("数据集物品", meta.get("dataset_size", "—"))
        metric_columns[1].metric("评测 Query", meta.get("query_count", "—"))
        metric_columns[2].metric("生成时间", str(meta.get("generated_at") or "—"))
        if meta.get("disclaimer"):
            st.caption(str(meta["disclaimer"]))

    groups = report.get("groups")
    if isinstance(groups, dict) and groups:
        st.markdown("#### 四组消融指标")
        group_names = sorted(str(name) for name in groups)
        rows: list[dict[str, Any]] = []
        chart_rows: list[dict[str, Any]] = []
        for name in group_names:
            group = groups.get(name)
            group = group if isinstance(group, dict) else {}
            latency = (
                group.get("latency_ms")
                if isinstance(group.get("latency_ms"), dict)
                else {}
            )
            hit_at_1 = _metric_value(group, "hit@1", "hit_at_1", "Hit@1")
            recall_at_5 = _metric_value(
                group, "recall@5", "recall_at_5", "Recall@5"
            )
            mrr = _metric_value(group, "mrr", "MRR")
            fpr = _metric_value(group, "fpr", "FPR")
            rows.append(
                {
                    "组": name,
                    "Hit@1": hit_at_1,
                    "Recall@5": recall_at_5,
                    "MRR": mrr,
                    "FPR": fpr,
                    "P50 (ms)": latency.get("p50"),
                    "P95 (ms)": latency.get("p95"),
                    "Bootstrap CI95": _format_ci(group.get("ci95")),
                }
            )
            chart_rows.append(
                {
                    "组": name,
                    "Hit@1": hit_at_1,
                    "Recall@5": recall_at_5,
                    "MRR": mrr,
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True)

        chart_frame = pd.DataFrame(chart_rows).set_index("组")
        for column in chart_frame.columns:
            chart_frame[column] = pd.to_numeric(
                chart_frame[column], errors="coerce"
            )
        if chart_frame.notna().any().any():
            st.bar_chart(chart_frame)
            st.caption("柱状图：Hit@1 / Recall@5 / MRR（按消融组）")

        ci_text = "；".join(
            f"{row['组']} {row['Bootstrap CI95']}" for row in rows
        )
        st.caption(f"Bootstrap 95% CI：{ci_text}")
        group_defs = meta.get("group_defs") if isinstance(meta, dict) else None
        if group_defs:
            with st.expander("四组消融定义"):
                st.json(group_defs)
    else:
        st.warning("报告缺少 groups 段，无法展示四组消融指标。")

    extraction = report.get("extraction")
    if extraction:
        st.markdown("#### 抽取质量（rule vs llm）")
        st.dataframe(
            pd.DataFrame(_flatten_metrics(extraction)),
            hide_index=True,
        )

    judge = report.get("judge_alignment")
    if judge:
        st.markdown("#### Judge 对齐")
        if isinstance(judge, dict):
            judge_columns = st.columns(3)
            judge_columns[0].metric("样本数", judge.get("n", "—"))
            judge_columns[1].metric(
                "Spearman ρ", _format_number(judge.get("spearman"))
            )
            trusted = judge.get("trusted")
            judge_columns[2].metric(
                "Judge 可信", "是" if trusted else "否" if trusted is False else "—"
            )
        st.json(judge)

    errors = report.get("errors")
    if isinstance(errors, list) and errors:
        with st.expander("运行告警与错误"):
            st.json(errors)


def main() -> None:
    demo_user_id, backend_url, demo_mode = _render_sidebar()
    # Refresh recovery must run before tabs: the post tab reads the restored
    # session_state question, and the lobby tab reads the restored claim_ctx.
    if _query_param_text("thread_id"):
        _restore_thread_from_query(_get_client(backend_url), backend_url)
    tabs = st.tabs(
        ["📝 发帖匹配", "🔎 招领大厅", "📊 评测看板"],
        key="active_tab",
        on_change="rerun",
    )
    with tabs[0]:
        _render_post_tab(backend_url)
    with tabs[1]:
        _render_lobby_tab(backend_url, demo_user_id, demo_mode)
    with tabs[2]:
        _render_eval_tab(backend_url)


main()
