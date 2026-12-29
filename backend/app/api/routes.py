"""FastAPI asynchronous gateway: SSE posting/resume, threads, claims, items.

M0's ``/agent/extract`` and ``/agent/dict`` stay exactly rule-based and keep
working without the M1-M5 lifespan (``TestClient(app)`` without a context
manager must still serve them).  Everything else is composed inside
``create_app``'s lifespan:

    Database (injectable) -> AsyncPostgresSaver pool -> MCPClient
        -> cipher/embedder/LLMs/extractor/reranker/tracer
        -> Repository + PendingSecretCache/UnlockCache -> Graph A/Graph B

Privacy boundary (design §5.1 / §7.1):

- Post contact/clue live only in :class:`PendingSecretCache`; the graph state
  carries the random ``pending_ref`` (= thread id) and nothing private.
- The claim contact lives only in :class:`UnlockCache` between Graph B and the
  single SSE ``done`` event.  Every other payload is built from public fields.
- Exception *messages* are never forwarded over SSE (only the class name and a
  fixed safe message), so provider text can never echo a secret.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import APIRouter, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.types import Command
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, Field

from ..config import Settings, get_settings
from ..db.crypto import FernetCipher
from ..db.database import Database
from ..db.repository import ClaimConflict, ClaimNotFound, Repository
from ..graphs.agent_graph import build_agent_post_graph
from ..graphs.claim_graph import ManualApprovalForbidden, build_claim_graph
from ..graphs.post_graph import build_post_graph
from ..graphs.state import GraphDeps
from ..mcp_server.client import MCPClient, MCPToolError
from ..schemas import (
    ClaimCreate,
    ExtractResult,
    ItemStatus,
    PostCreate,
    PostType,
    PublicItem,
    ResumeRequest,
    ThreadState,
)
from ..services.embeddings import build_embedder
from ..services.extractor import build_extractor, extract, load_campus
from ..services.image_paths import upload_prefix, validate_uploaded_image_path
from ..services.llm_client import build_text_llm, build_vision_llm
from ..services.reranker import build_reranker
from ..services.tracing import build_tracer
from ..services.unlock_cache import PendingPostExpired, PendingSecretCache, UnlockCache
from ..services.vision import build_vision_analyzer
from .sse import format_sse, safe_error_payload, sse_response

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # design: uploads are capped at 10 MB
# Small envelope for multipart boundaries/headers when checking Content-Length.
_MULTIPART_OVERHEAD_BYTES = 64 * 1024
_ALLOWED_EXTENSIONS: dict[str, str] = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
    "gif": "image/gif",
}
_CONTENT_TYPE_TO_EXTENSION: dict[str, str] = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/webp": "webp",
    "image/gif": "gif",
}

POST_THREAD_PREFIX = "post:"
AGENT_THREAD_PREFIX = "agent:"
CLAIM_THREAD_PREFIX = "claim:"

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
EVAL_REPORT_PATH = _PROJECT_ROOT / "eval" / "report.json"


# ---------------------------------------------------------------------------
# Runtime composition (lifespan-managed; nothing secret is stored in settings)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class GatewayState:
    """Everything the request handlers may use.  Built once per lifespan."""

    settings: Settings
    database: Database
    repo: Repository
    mcp: Any
    post_graph: Any
    claim_graph: Any
    pending_secrets: PendingSecretCache
    unlock_cache: UnlockCache
    agent_graph: Any = None


def _gateway(request: Request) -> GatewayState:
    gateway = getattr(request.app.state, "gateway", None)
    if gateway is None:
        raise HTTPException(status_code=503, detail="gateway is still starting")
    return gateway


def _require_thread_graph(
    gateway: GatewayState, thread_id: str
) -> tuple[Any, str]:
    """Resolve the graph that owns ``thread_id`` from its documented prefix."""
    if thread_id.startswith(POST_THREAD_PREFIX):
        return gateway.post_graph, "post"
    if thread_id.startswith(AGENT_THREAD_PREFIX):
        if gateway.agent_graph is None:
            raise HTTPException(
                status_code=503, detail="autonomous agent graph is unavailable"
            )
        return gateway.agent_graph, "post"
    if thread_id.startswith(CLAIM_THREAD_PREFIX):
        return gateway.claim_graph, "claim"
    raise HTTPException(status_code=404, detail=f"unknown thread: {thread_id}")


def _thread_config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


def _require_uuid_arg(value: str, field_name: str) -> None:
    """Reject non-UUID client input with 422 instead of a repository ValueError."""
    try:
        uuid.UUID(str(value))
    except (ValueError, TypeError, AttributeError) as exc:
        raise HTTPException(
            status_code=422, detail=f"{field_name} must be a UUID string"
        ) from exc


def _thread_status(snapshot: Any) -> str:
    """``interrupted`` -> ``completed`` -> ``running`` (design §7.1)."""
    if snapshot.interrupts:
        return "interrupted"
    if not snapshot.next:
        return "completed"
    return "running"


def _allowed_actions(kind: str, snapshot: Any, settings: Settings) -> list[str]:
    if not snapshot.interrupts:
        return []
    actions = ["resume"]
    if kind == "claim" and settings.demo_mode:
        actions.append("manual_approve")
    return actions


def _snapshot_unknown(snapshot: Any) -> bool:
    """A thread never checkpointed returns empty values/next/interrupts."""
    return not snapshot.values and not snapshot.next and not snapshot.interrupts


def _thread_node(snapshot: Any) -> str | None:
    if snapshot.interrupts:
        return str(snapshot.next[0]) if snapshot.next else None
    node = snapshot.values.get("current_node") if snapshot.values else None
    return str(node) if node else None


def _public_matches(raw: Any) -> list[dict[str, Any]]:
    """Project Graph A matches onto the three public fields only."""
    matches: list[dict[str, Any]] = []
    for candidate in raw or []:
        if not isinstance(candidate, dict) or not candidate.get("item_id"):
            continue
        try:
            score = float(candidate.get("score") or 0.0)
        except (TypeError, ValueError):
            score = 0.0
        reason = candidate.get("reason")
        matches.append(
            {
                "item_id": str(candidate["item_id"]),
                "score": score,
                "reason": reason if isinstance(reason, str) else None,
            }
        )
    return matches


def _interrupt_event(
    kind: str, thread_id: str, snapshot: Any, settings: Settings
) -> dict[str, Any]:
    """Build the public ``interrupt`` payload from the pause checkpoint."""
    interrupts = list(snapshot.interrupts or ())
    value = interrupts[0].value if interrupts else None
    payload = value if isinstance(value, dict) else {}
    question = payload.get("question") or (
        snapshot.values.get("pending_question") if snapshot.values else None
    )
    node = payload.get("node") or _thread_node(snapshot)
    allowed = payload.get("allowed_actions")
    actions = (
        [str(action) for action in allowed]
        if isinstance(allowed, list) and allowed
        else ["resume"]
    )
    if kind == "claim" and settings.demo_mode and "manual_approve" not in actions:
        actions.append("manual_approve")
    return {
        "thread_id": thread_id,
        "node": node,
        "question": question,
        "allowed_actions": actions,
    }


def _done_event(
    gateway: GatewayState, kind: str, thread_id: str, values: dict[str, Any]
) -> dict[str, Any]:
    """Build the terminal ``done`` payload; contact only for unlocked claims."""
    if kind == "claim":
        payload: dict[str, Any] = {
            "thread_id": thread_id,
            "status": values.get("verification_status") or "completed",
            "claim_id": values.get("claim_id"),
        }
        claim_id = str(values.get("claim_id") or "")
        if values.get("contact_unlocked") is True and claim_id:
            contact = gateway.unlock_cache.pop(claim_id)
            if contact is not None:
                payload["contact_info"] = contact
        return payload

    done: dict[str, Any] = {
        "thread_id": thread_id,
        "status": "completed",
        "item_id": values.get("current_item_id"),
        "matches": _public_matches(values.get("matches")),
    }
    agent_steps = values.get("agent_steps")
    if isinstance(agent_steps, list) and agent_steps:
        done["agent_steps"] = list(agent_steps)
    return done


async def _stream_graph_events(
    gateway: GatewayState,
    *,
    kind: str,
    thread_id: str,
    graph: Any,
    graph_input: Any,
) -> AsyncIterator[str]:
    """Stream ``start`` -> ``node``* -> ``interrupt``/``done`` (or ``error``)."""
    yield format_sse("start", {"thread_id": thread_id})
    config = _thread_config(thread_id)
    stream: Any = None
    try:
        stream = graph.astream(graph_input, config, stream_mode="updates")
        async for chunk in stream:
            if not isinstance(chunk, dict):
                continue
            for name in chunk:
                if name != "__interrupt__":
                    yield format_sse(
                        "node", {"thread_id": thread_id, "node": str(name)}
                    )
        snapshot = await graph.aget_state(config)
        if snapshot.interrupts:
            yield format_sse(
                "interrupt",
                _interrupt_event(kind, thread_id, snapshot, gateway.settings),
            )
            return
        values = dict(snapshot.values or {})
        yield format_sse("done", _done_event(gateway, kind, thread_id, values))
    except Exception as exc:  # noqa: BLE001 - SSE must never leak provider text
        logger.warning(
            "SSE stream failed for thread %s (%s)", thread_id, type(exc).__name__
        )
        yield format_sse("error", safe_error_payload(exc))
    finally:
        # Close the graph stream on every exit path (normal end, graph error or
        # client disconnect), so the checkpointer/session context never leaks.
        if stream is not None:
            aclose = getattr(stream, "aclose", None)
            if aclose is not None:
                with contextlib.suppress(Exception):
                    await aclose()


async def _fetch_public_item(gateway: GatewayState, item_id: str) -> dict[str, Any] | None:
    """Public detail through the MCP data plane.

    Only a tool-level "item not found" result is a 404 miss.  Transport,
    session, protocol and unexpected failures surface as 503 so a data-plane
    outage is never misreported as a missing item.
    """
    try:
        detail = await gateway.mcp.call_tool(
            "get_item_public_detail", {"item_id": item_id}
        )
    except MCPToolError as exc:
        if "not found" in f"{exc.message} {exc}".lower():
            return None
        logger.warning(
            "MCP public detail tool error (%s); reporting 503", type(exc).__name__
        )
        raise HTTPException(
            status_code=503, detail="item data plane is unavailable"
        ) from exc
    except Exception as exc:  # noqa: BLE001 - client/session/protocol failure
        logger.warning(
            "MCP public detail call failed (%s); reporting 503", type(exc).__name__
        )
        raise HTTPException(
            status_code=503, detail="item data plane is unavailable"
        ) from exc
    if not isinstance(detail, dict) or not detail.get("id"):
        return None
    return detail


# ---------------------------------------------------------------------------
# M0 router: unchanged rule-only extractor (kept for backward compatibility)
# ---------------------------------------------------------------------------

m0_router = APIRouter()


class ExtractIn(BaseModel):
    text: str = Field(min_length=3, max_length=500, description="用户的口语化描述")


@m0_router.get("/")
def root() -> dict[str, str]:
    return {"service": "campus-lost-found-agent", "stage": "M0", "version": "0.1.0"}


@m0_router.post("/agent/extract", response_model=ExtractResult, summary="抽取结构化属性")
def agent_extract(payload: ExtractIn) -> ExtractResult:
    return extract(payload.text)


@m0_router.get("/agent/dict", summary="看看词典里有哪些地点/品类")
def agent_dict() -> dict[str, Any]:
    campus = load_campus()
    return {
        "categories": campus.get("categories", []),
        "region_count": len(campus.get("regions", [])),
        "sample_regions": [r["name"] for r in campus.get("regions", [])][:8],
    }


# ---------------------------------------------------------------------------
# M1-M5 router
# ---------------------------------------------------------------------------

router = APIRouter()


@router.get("/health")
async def health(request: Request) -> dict[str, Any]:
    """Liveness + which providers are real; deliberately contains no secrets."""
    settings: Settings = request.app.state.settings
    mcp = getattr(request.app.state, "mcp", None)
    return {
        "status": "ok",
        "demo_mode": bool(settings.demo_mode),
        "text_llm": "real" if settings.text_llm_enabled else "mock",
        "vision_llm": "real" if settings.vision_llm_enabled else "disabled",
        "mcp": "connected" if getattr(mcp, "connected", False) else "disconnected",
    }


def _content_length(request: Request) -> int | None:
    """Parse a non-negative ``Content-Length`` header, ignoring malformed values."""
    raw = request.headers.get("content-length")
    if raw is None or not raw.strip():
        return None
    try:
        value = int(raw.strip())
    except ValueError:
        return None
    return value if value >= 0 else None


def _upload_extension(file: UploadFile) -> str | None:
    """Trust only a known filename suffix or a known image content type."""
    suffix = Path(file.filename or "").suffix.lower().lstrip(".")
    if suffix in _ALLOWED_EXTENSIONS:
        return f".{suffix}"
    content_type = (file.content_type or "").split(";")[0].strip().lower()
    mapped = _CONTENT_TYPE_TO_EXTENSION.get(content_type)
    return f".{mapped}" if mapped else None


def _validated_image_path(settings: Settings, image_path: str | None) -> str | None:
    """Accept only a file this API's ``/uploads`` endpoint could have produced.

    ``image_path`` is client-controlled and later read by the vision adapter,
    so anything that is not ``<upload_dir>/<32-hex>.<allowed-ext>`` and present
    on disk is rejected with 422.  This blocks traversal, absolute paths and
    references to arbitrary files outside the upload directory.
    """
    if image_path is None:
        return None
    validated = validate_uploaded_image_path(image_path, settings.upload_dir)
    if validated is None:
        raise HTTPException(
            status_code=422,
            detail="image_path must reference an uploaded image under the upload directory",
        )
    return f"{upload_prefix(settings.upload_dir)}/{validated.name}"


@router.post("/uploads")
async def uploads(request: Request, file: UploadFile = File(...)) -> dict[str, str]:
    """Save one image under ``settings.upload_dir`` and return its relative path."""
    settings: Settings = request.app.state.settings
    extension = _upload_extension(file)
    if extension is None:
        raise HTTPException(
            status_code=415, detail="unsupported image type (png/jpg/jpeg/webp/gif)"
        )
    # Reject oversize uploads from metadata (UploadFile.size / Content-Length)
    # before pulling the body into memory.  The bounded read below is the
    # fallback for clients that omit or lie about the length.
    declared_size = getattr(file, "size", None)
    if isinstance(declared_size, int) and declared_size > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"image exceeds the {MAX_UPLOAD_BYTES} byte upload limit",
        )
    content_length = _content_length(request)
    if (
        content_length is not None
        and content_length > MAX_UPLOAD_BYTES + _MULTIPART_OVERHEAD_BYTES
    ):
        raise HTTPException(
            status_code=413,
            detail=f"image exceeds the {MAX_UPLOAD_BYTES} byte upload limit",
        )
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"image exceeds the {MAX_UPLOAD_BYTES} byte upload limit",
        )

    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{uuid.uuid4().hex}{extension}"
    destination = upload_dir / filename
    await asyncio.to_thread(destination.write_bytes, data)

    return {"image_path": f"{upload_prefix(settings.upload_dir)}/{filename}"}


@router.post("/posts")
async def create_post(request: Request, payload: PostCreate) -> StreamingResponse:
    """Stream Graph A; the staged contact/clue never enters state or SSE."""
    gateway = _gateway(request)
    # Validate before staging any secret: an invalid path must not create a
    # pending-secret entry, and the vision adapter only ever reads uploads/.
    image_path = _validated_image_path(gateway.settings, payload.image_path)
    use_agent = payload.execution_mode == "agent" and gateway.agent_graph is not None
    prefix = AGENT_THREAD_PREFIX if use_agent else POST_THREAD_PREFIX
    thread_id = f"{prefix}{payload.demo_user_id}:{uuid.uuid4().hex[:8]}"
    # A lost post has no verification clue by design: discard any client value.
    secret_clue = payload.secret_clue if payload.post_type is PostType.found else None
    gateway.pending_secrets.put(thread_id, payload.contact_info, secret_clue)
    initial_state = {
        "raw_text": payload.raw_text,
        "image_path": image_path,
        "post_type": payload.post_type.value,
        "owner_demo_id": payload.demo_user_id,
        "pending_ref": thread_id,
    }
    target_graph = gateway.agent_graph if use_agent else gateway.post_graph
    return sse_response(
        _stream_graph_events(
            gateway,
            kind="post",
            thread_id=thread_id,
            graph=target_graph,
            graph_input=initial_state,
        )
    )


@router.post("/claims")
async def create_claim(request: Request, payload: ClaimCreate) -> dict[str, Any]:
    """Read public detail -> lifecycle guard *before* mutating -> run Graph B."""
    gateway = _gateway(request)
    if payload.source_item_id is not None:
        _require_uuid_arg(payload.source_item_id, "source_item_id")
    detail = await _fetch_public_item(gateway, payload.target_item_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="target item not found")
    if str(detail.get("post_type")) != "found":
        raise HTTPException(
            status_code=400, detail="claims are only allowed for found posts"
        )
    if not gateway.settings.demo_mode and not bool(detail.get("has_secret_clue")):
        # Fail *before* create_claim: a clue-less claim could never auto-pass and
        # would otherwise sit in pending_claim forever.
        raise HTTPException(
            status_code=422,
            detail="this post has no verification clue; claims require demo mode",
        )

    claim = await gateway.repo.create_claim(
        target_item_id=payload.target_item_id,
        claimant_demo_id=payload.claimant_demo_id,
        source_item_id=payload.source_item_id,
        match_score=payload.match_score,
        match_reason=payload.match_reason,
    )
    config = _thread_config(claim["thread_id"])
    try:
        await gateway.claim_graph.ainvoke(
            {
                "claim_id": claim["claim_id"],
                "target_item_id": claim["target_item_id"],
                "claimant_demo_id": payload.claimant_demo_id,
            },
            config,
        )
    except Exception as exc:  # noqa: BLE001 - compensate, then return safe JSON
        logger.warning(
            "claim graph start failed for %s (%s)",
            claim["claim_id"],
            type(exc).__name__,
        )
        compensated = False
        try:
            compensated = await gateway.repo.abort_claim_start(claim["claim_id"])
        except Exception as abort_exc:  # noqa: BLE001 - never mask the 500
            logger.warning(
                "claim compensation failed for %s (%s)",
                claim["claim_id"],
                type(abort_exc).__name__,
            )
        return JSONResponse(
            status_code=500,
            content={
                "detail": "claim graph failed to start; claim was rolled back",
                "claim_id": claim["claim_id"],
                "status": "rejected" if compensated else "unknown",
            },
        )
    snapshot = await gateway.claim_graph.aget_state(config)
    values = dict(snapshot.values or {})
    if "has_secret_clue" in values:
        has_secret_clue = bool(values.get("has_secret_clue"))
    else:  # defensive: the pause checkpoint should always carry the flag
        has_secret_clue = bool(detail.get("has_secret_clue"))
    return {
        "claim_id": claim["claim_id"],
        "thread_id": claim["thread_id"],
        "status": _thread_status(snapshot),
        "has_secret_clue": has_secret_clue,
        "verification_question": values.get("verification_question"),
        "allowed_actions": _allowed_actions("claim", snapshot, gateway.settings),
    }


@router.get("/threads/{thread_id}", response_model=ThreadState)
async def get_thread(request: Request, thread_id: str) -> ThreadState:
    """Refresh-safe recovery of an interrupted/running/completed thread."""
    gateway = _gateway(request)
    graph, kind = _require_thread_graph(gateway, thread_id)
    snapshot = await graph.aget_state(_thread_config(thread_id))
    if _snapshot_unknown(snapshot):
        raise HTTPException(status_code=404, detail=f"unknown thread: {thread_id}")

    values = dict(snapshot.values or {})
    state = ThreadState(
        status=_thread_status(snapshot),
        node=_thread_node(snapshot),
        question=values.get("pending_question"),
        allowed_actions=_allowed_actions(kind, snapshot, gateway.settings),
    )
    if kind == "claim":
        claim_id = values.get("claim_id") or thread_id[len(CLAIM_THREAD_PREFIX) :]
        state.claim_id = str(claim_id)
        if "has_secret_clue" in values:
            state.has_secret_clue = bool(values.get("has_secret_clue"))
    return state


@router.post("/threads/{thread_id}/resume")
async def resume_thread(
    request: Request, thread_id: str, payload: ResumeRequest
) -> StreamingResponse:
    """Resume one interrupted thread; never runs a graph for a bad request."""
    gateway = _gateway(request)
    graph, kind = _require_thread_graph(gateway, thread_id)
    config = _thread_config(thread_id)
    snapshot = await graph.aget_state(config)
    if _snapshot_unknown(snapshot):
        raise HTTPException(status_code=404, detail=f"unknown thread: {thread_id}")
    if not snapshot.interrupts:
        raise HTTPException(status_code=409, detail="thread is not interrupted")

    if (
        kind == "post"
        and not snapshot.values.get("current_item_id")
        and not gateway.pending_secrets.has(thread_id)
    ):
        # The staged contact/clue is gone (TTL expired or already consumed).
        # Raising inside the graph would only produce an HTTP 200 SSE error
        # after the stream started, so fail up front with the documented 410.
        raise PendingPostExpired(
            "pending post secrets are no longer available; please repost"
        )

    if kind == "claim" and payload.manual_approve and not gateway.settings.demo_mode:
        raise HTTPException(
            status_code=403, detail="manual_approve requires DEMO_MODE=true"
        )
    if kind == "post" and not payload.answer.strip():
        raise HTTPException(status_code=422, detail="answer must not be empty")

    if kind == "claim":
        resume_value: Any = {
            "answer": payload.answer,
            "manual_approve": bool(payload.manual_approve),
        }
    else:
        resume_value = payload.answer
    return sse_response(
        _stream_graph_events(
            gateway,
            kind=kind,
            thread_id=thread_id,
            graph=graph,
            graph_input=Command(resume=resume_value),
        )
    )


@router.get("/items", response_model=list[PublicItem])
async def list_items(
    request: Request,
    post_type: PostType | None = None,
    status: ItemStatus | None = None,
    q: str | None = Query(default=None, max_length=200),
    category: str | None = Query(default=None, max_length=64),
    limit: int = Query(default=50, ge=1, le=200),
) -> list[dict[str, Any]]:
    """Public item listing; ``secret_clue``/``contact_info`` never selected."""
    gateway = _gateway(request)
    return await gateway.repo.list_public_items(
        post_type=post_type.value if post_type is not None else None,
        status=status.value if status is not None else None,
        q=q.strip() or None if q is not None else None,
        category=category.strip() or None if category is not None else None,
        limit=limit,
    )


@router.get("/items/{item_id}", response_model=PublicItem)
async def get_item(request: Request, item_id: str) -> dict[str, Any]:
    """Public detail through the MCP data plane (never a secret field)."""
    gateway = _gateway(request)
    detail = await _fetch_public_item(gateway, item_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="item not found")
    return detail


@router.get("/eval/report")
async def eval_report() -> JSONResponse:
    """Serve the Task 10 evaluation report from the project root."""
    path = EVAL_REPORT_PATH
    if not path.is_file():
        raise HTTPException(status_code=404, detail="eval report not found")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raise HTTPException(status_code=500, detail="eval report is unreadable")
    return JSONResponse(payload)


# ---------------------------------------------------------------------------
# App factory + lifespan
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Compose the real data/graph stack and tear it down in reverse order."""
    settings: Settings = app.state.settings
    injected_database: Database | None = app.state.injected_database
    injected_mcp: Any = app.state.injected_mcp

    own_database = injected_database is None
    database = (
        Database(settings.database_url) if own_database else injected_database
    )
    # The checkpointer must follow the injected database (tests compose against
    # an isolated pgserver whose URL may differ from settings.database_url).
    checkpointer_url = database.url if database is not None else settings.database_url
    checkpointer_pool = AsyncConnectionPool(
        checkpointer_url,
        min_size=1,
        max_size=4,
        kwargs={"autocommit": True},
        open=False,
    )
    mcp = injected_mcp
    own_mcp = mcp is None
    pool_opened = False
    try:
        if own_database and database is not None:
            # Inside try/finally: a failed open/ensure_schema must still reach
            # the close branch instead of leaking a half-open pool.
            await database.open()
            await database.ensure_schema()
        await checkpointer_pool.open(wait=True, timeout=30)
        pool_opened = True
        checkpointer = AsyncPostgresSaver(checkpointer_pool)
        await checkpointer.setup()

        cipher = FernetCipher.from_settings(settings)
        embedder = build_embedder(settings)
        text_llm = build_text_llm(settings)
        vision_llm = build_vision_llm(settings)
        vision = build_vision_analyzer(vision_llm)
        reranker = build_reranker(settings)
        extractor = build_extractor(settings, text_llm, vision_llm)
        tracer = build_tracer(settings)
        repo = Repository(database, cipher, embedder, text_llm)

        if own_mcp:
            mcp = MCPClient(settings.mcp_url)
            await mcp.connect()

        pending_secrets = PendingSecretCache()
        unlock_cache = UnlockCache()
        deps = GraphDeps(
            extractor=extractor,
            mcp=mcp,
            embedder=embedder,
            reranker=reranker,
            llm=text_llm,
            vision=vision,
            tracer=tracer,
            settings=settings,
            pending_secrets=pending_secrets,
        )
        post_graph = build_post_graph(deps, checkpointer)
        agent_graph = build_agent_post_graph(deps, checkpointer)
        claim_graph = build_claim_graph(
            deps, checkpointer, unlock_cache=unlock_cache
        )

        gateway = GatewayState(
            settings=settings,
            database=database,
            repo=repo,
            mcp=mcp,
            post_graph=post_graph,
            agent_graph=agent_graph,
            claim_graph=claim_graph,
            pending_secrets=pending_secrets,
            unlock_cache=unlock_cache,
        )
        app.state.gateway = gateway
        app.state.database = database
        app.state.repo = repo
        app.state.mcp = mcp
        app.state.cipher = cipher
        app.state.embedder = embedder
        app.state.extractor = extractor
        app.state.checkpointer_pool = checkpointer_pool
        app.state.checkpointer = checkpointer
        app.state.post_graph = post_graph
        app.state.claim_graph = claim_graph
        app.state.pending_secrets = pending_secrets
        app.state.unlock_cache = unlock_cache

        yield
    finally:
        app.state.gateway = None
        if own_mcp and mcp is not None:
            try:
                await mcp.close()
            except Exception as exc:  # noqa: BLE001 - teardown must not mask
                logger.warning("MCP client close failed (%s)", type(exc).__name__)
        if pool_opened:
            try:
                await checkpointer_pool.close()
            except Exception as exc:  # noqa: BLE001 - teardown must not mask
                logger.warning(
                    "checkpointer pool close failed (%s)", type(exc).__name__
                )
        if own_database and database is not None:
            await database.close()


def _register_exception_handlers(application: FastAPI) -> None:
    """Map domain exceptions to the documented HTTP statuses."""

    @application.exception_handler(Exception)
    async def _unhandled_error(_request: Request, exc: Exception) -> JSONResponse:
        # Generic JSON 500: never echo exception text/internals to the client.
        logger.warning("unhandled API error (%s)", type(exc).__name__)
        return JSONResponse(status_code=500, content={"detail": "internal error"})

    @application.exception_handler(ClaimConflict)
    async def _claim_conflict(_request: Request, exc: ClaimConflict) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @application.exception_handler(ClaimNotFound)
    async def _claim_not_found(_request: Request, exc: ClaimNotFound) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @application.exception_handler(ManualApprovalForbidden)
    async def _manual_forbidden(
        _request: Request, exc: ManualApprovalForbidden
    ) -> JSONResponse:
        return JSONResponse(status_code=403, content={"detail": str(exc)})

    @application.exception_handler(PendingPostExpired)
    async def _post_expired(
        _request: Request, exc: PendingPostExpired
    ) -> JSONResponse:
        return JSONResponse(status_code=410, content={"detail": str(exc)})


def create_app(
    settings: Settings | None = None,
    *,
    database: Database | None = None,
    mcp_client: Any = None,
) -> FastAPI:
    """Build the gateway application (module-level ``app`` uses this factory).

    ``database`` / ``mcp_client`` are injection seams for tests and embedding.
    When injected they are *owned by the caller*: the lifespan neither opens nor
    closes them.  The LangGraph checkpointer owns its own autocommit pool against
    the injected database URL (falling back to ``settings.database_url`` only
    when the app creates its own database).
    """
    resolved = settings if settings is not None else get_settings()
    application = FastAPI(
        title="校园失物招领 Agent",
        description="M1-M5：发帖匹配 / 认领核验 / SSE 异步网关",
        version="0.5.0",
        lifespan=lifespan,
    )
    application.state.settings = resolved
    application.state.injected_database = database
    application.state.injected_mcp = mcp_client
    application.state.mcp = mcp_client

    _register_exception_handlers(application)
    application.include_router(m0_router)
    application.include_router(router)
    return application


__all__ = [
    "CLAIM_THREAD_PREFIX",
    "EVAL_REPORT_PATH",
    "GatewayState",
    "MAX_UPLOAD_BYTES",
    "POST_THREAD_PREFIX",
    "create_app",
    "lifespan",
    "router",
]
