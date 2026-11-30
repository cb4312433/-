"""Graph B: 认领核验图 (HITL interrupt → MCP 三级核验 → 解锁/回退).

Flow (design §5.2 sequence diagram / §6.2 state machine / §7.1 node contract)::

    START → load_claim_context → wait_claim_confirmation → verify_claim
                                          ↑                       │
                                          └──(wrong answer, retry < 2)
                                          └──(no clue, manual required)

Privacy boundary:

- ``ClaimState`` only carries the *public* item projection (description,
  structured attributes, ``has_secret_clue`` flag), the public
  ``verification_question`` and the claimant's answer.
- The plaintext contact returned by ``verify_and_unlock_claim`` is written to
  :class:`UnlockCache` and never merged into state, a checkpoint, a trace or a
  prompt; state only records ``contact_unlocked=True``.
- ``secret_clue`` is never read by this graph: level-based comparison stays
  inside the MCP server/repository.

Side-effect policy: claim verification mutates the claim/item rows, so the MCP
call disables the client's transport-level reconnect-and-replay
(``retry_transport=False``).  A transport error is propagated to the API instead
of silently verifying twice.

Route contract:

- ``passed`` / ``rejected`` → END.
- ``pending`` with ``retry_count < 2`` → re-interrupt.
- no secret clue and no manual approval → re-interrupt, **without** calling the
  verification tool and **without** consuming a retry.
"""
from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt

from ..db.repository import ClaimNotFound
from ..mcp_server.client import MCPToolError
from ..services.unlock_cache import UnlockCache
from .state import GraphDeps

NO_SECRET_CLUE_MESSAGE = (
    "该帖未设置核验暗语，无法通过答题自动放行。请联系拾主人工确认。"
)
INCORRECT_ANSWER_MESSAGE = "答案不正确，请再试一次。"
_MAX_CLAIM_RETRIES = 2

_ATTR_SUMMARY_FIELDS = (
    "category",
    "brand",
    "model",
    "color",
    "distinctive_features",
    "location_norm",
    "time_hint",
)


class ManualApprovalForbidden(Exception):
    """``manual_approve`` was requested while ``DEMO_MODE`` is disabled.

    The API maps this to HTTP 403; it is raised *before* any side-effecting MCP
    verification call so a non-demo deployment can never record
    ``manual_demo``.
    """


class ClaimState(TypedDict, total=False):
    """Graph B state.  Public/checkpoint-safe values only (design §5.2)."""

    # -- request input -----------------------------------------------------
    claim_id: str
    target_item_id: str
    claimant_demo_id: str

    # -- public claim context (never the clue/contact themselves) ----------
    has_secret_clue: bool
    verification_question: str | None
    item_summary: str

    # -- HITL answer / verification ---------------------------------------
    pending_question: str | None
    answer: str
    manual_approve: bool
    verification_status: str | None
    verification_method: str | None
    retry_count: int
    contact_unlocked: bool

    # -- observability -----------------------------------------------------
    warnings: Annotated[list[str], operator.add]
    current_node: str | None


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def _public_item_summary(detail: Any) -> str:
    """Join public structured attributes and the public description.

    Only the seven public ``ItemAttributes`` fields and ``raw_text`` are read;
    the payload may not leak ``secret_clue``/``contact_info`` even if a
    misbehaving server returned them.
    """
    parts: list[str] = []
    attrs = detail.get("structured_attrs") if isinstance(detail, dict) else None
    if isinstance(attrs, dict):
        for field in _ATTR_SUMMARY_FIELDS:
            value = attrs.get(field)
            if isinstance(value, str) and value.strip():
                parts.append(value.strip())
    raw_text = detail.get("raw_text") if isinstance(detail, dict) else None
    if isinstance(raw_text, str) and raw_text.strip():
        parts.append(raw_text.strip())
    return " ".join(" ".join(parts).split())


def _parse_resume_value(value: Any) -> tuple[str, bool, bool]:
    """Return ``(answer, manual_approve, recognized)`` from ``Command(resume=...)``.

    The API resumes with a plain string or a dict carrying ``answer`` /
    ``manual_approve``.
    """
    if isinstance(value, str):
        return value.strip(), False, True
    if isinstance(value, dict):
        answer = value.get("answer")
        answer_text = answer.strip() if isinstance(answer, str) else ""
        return answer_text, bool(value.get("manual_approve")), True
    return "", False, False


def _retry_question(verification_question: Any) -> str:
    """Full question shown for a retry: incorrect-answer hint + public question."""
    question = (
        verification_question.strip()
        if isinstance(verification_question, str) and verification_question.strip()
        else ""
    )
    return f"{INCORRECT_ANSWER_MESSAGE}{question}" if question else INCORRECT_ANSWER_MESSAGE


def _next_question(state: ClaimState) -> str:
    """Question shown by the next interrupt.

    A retry keeps the original public question, prefixed with the incorrect
    answer hint; a clue-less item keeps showing the exact "未设置暗语" message.
    ``verify_claim`` already stores the fully prefixed retry question in
    ``pending_question`` so the pause checkpoint (and ``GET /threads``) never
    loses it; only a legacy/hint-only value is prefixed here, and an already
    prefixed value is returned unchanged (never double-prefixed).
    """
    pending = state.get("pending_question")
    question = pending.strip() if isinstance(pending, str) and pending.strip() else ""
    if not question:
        question = NO_SECRET_CLUE_MESSAGE

    retry_count = int(state.get("retry_count") or 0)
    if retry_count > 0 and question == INCORRECT_ANSWER_MESSAGE:
        return _retry_question(state.get("verification_question"))
    return question


def _verification_question(detail: dict[str, Any], has_secret_clue: bool) -> str | None:
    """Public question only when the item really has a secret clue."""
    if not has_secret_clue:
        return None
    question = detail.get("verification_question")
    if isinstance(question, str) and question.strip():
        return question.strip()
    return None


def _status_from_result(result: dict[str, Any], fallback: str) -> str:
    status = result.get("verification_status")
    return status if isinstance(status, str) and status else fallback


def _retry_count_from_result(result: dict[str, Any], fallback: int) -> int:
    try:
        return int(result.get("retry_count"))
    except (TypeError, ValueError):
        return fallback


def _method_from_result(result: dict[str, Any]) -> str | None:
    method = result.get("verification_method")
    return method if isinstance(method, str) and method else None


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------


def build_claim_graph(
    deps: GraphDeps,
    checkpointer: Any = None,
    *,
    unlock_cache: UnlockCache,
) -> CompiledStateGraph:
    """Compile Graph B with the fixed node names from the plan."""
    builder = StateGraph(ClaimState)

    async def load_claim_context(state: ClaimState) -> dict[str, Any]:
        target_item_id = str(state.get("target_item_id") or "")
        try:
            detail = await deps.mcp.call_tool(
                "get_item_public_detail", {"item_id": target_item_id}
            )
        except MCPToolError as exc:
            # The MCP server reports "item not found" as a tool-level error; the
            # API needs one clear claim-not-found semantic instead of a generic
            # client failure.
            raise ClaimNotFound(
                f"target item not found: {target_item_id!r}"
            ) from exc
        if not isinstance(detail, dict) or not detail.get("id"):
            raise ClaimNotFound(f"target item not found: {target_item_id!r}")

        has_secret_clue = bool(detail.get("has_secret_clue"))
        question = _verification_question(detail, has_secret_clue)
        # Never fabricate a question from the public description: a clue-less
        # item routes to manual confirmation instead.
        pending_question = question if question else NO_SECRET_CLUE_MESSAGE
        return {
            "has_secret_clue": has_secret_clue,
            "verification_question": question,
            "item_summary": _public_item_summary(detail),
            "pending_question": pending_question,
            "retry_count": int(state.get("retry_count") or 0),
            "current_node": "wait_claim_confirmation",
        }

    async def wait_claim_confirmation(state: ClaimState) -> dict[str, Any]:
        retry_count = int(state.get("retry_count") or 0)
        question = _next_question(state)
        allowed_actions = ["resume"]
        if deps.settings.demo_mode:
            allowed_actions.append("manual_approve")
        payload = {
            "question": question,
            "node": "wait_claim_confirmation",
            "allowed_actions": allowed_actions,
            "has_secret_clue": bool(state.get("has_secret_clue")),
            "attempt": retry_count + 1,
        }
        resume_value = interrupt(payload)
        answer, manual_approve, recognized = _parse_resume_value(resume_value)
        updates: dict[str, Any] = {
            "answer": answer,
            "manual_approve": manual_approve,
            # Mirror the authoritative interrupt payload so GET /threads can
            # restore the form after a refresh without digging into interrupts.
            "pending_question": question,
            "current_node": "wait_claim_confirmation",
        }
        if not recognized:
            updates["warnings"] = ["claim_resume_value_unknown"]
        return updates

    async def verify_claim(state: ClaimState) -> dict[str, Any]:
        manual_approve = bool(state.get("manual_approve"))
        has_secret_clue = bool(state.get("has_secret_clue"))

        # Demo-only backdoor guard: fail before any MCP side effect so the DB
        # can never record a manual_demo verification outside demo mode.
        if manual_approve and not deps.settings.demo_mode:
            raise ManualApprovalForbidden(
                "manual_approve requires DEMO_MODE=true"
            )

        # No secret clue: an answer can never auto-pass.  Re-interrupt and wait
        # for the (demo-only) manual approval; do not call the verification tool
        # and do not consume a retry.
        if not has_secret_clue and not manual_approve:
            return {
                "verification_status": "pending",
                "verification_method": None,
                "pending_question": NO_SECRET_CLUE_MESSAGE,
                "contact_unlocked": False,
                "current_node": "wait_claim_confirmation",
            }

        claim_id = str(state.get("claim_id") or "")
        answer_text = state.get("answer") or ""
        result = await deps.mcp.call_tool(
            "verify_and_unlock_claim",
            {
                "claim_id": claim_id,
                "claimant_answer": answer_text,
                "manual_approve": manual_approve,
            },
            # Verification mutates the claim/item rows: one logical call only.
            retry_transport=False,
        )
        if not isinstance(result, dict):
            raise RuntimeError(
                "verify_and_unlock_claim returned an unusable payload"
            )

        fallback_retry = int(state.get("retry_count") or 0)
        retry_count = _retry_count_from_result(result, fallback_retry)
        method = _method_from_result(result)
        passed = bool(result.get("passed"))

        if passed:
            contact = result.get("contact_info")
            if not isinstance(contact, str) or not contact.strip():
                raise RuntimeError(
                    "verify_and_unlock_claim passed without contact_info"
                )
            # Plaintext contact only enters the in-process cache; state only
            # gets the boolean flag (no contact/secret in checkpoints).
            unlock_cache.put(claim_id, contact)
            return {
                "verification_status": "passed",
                "verification_method": method,
                "retry_count": retry_count,
                "contact_unlocked": True,
                "pending_question": None,
                "current_node": "verify_claim",
            }

        status = _status_from_result(result, "rejected")
        if status == "pending":
            # Another attempt is allowed: the next interrupt reuses the public
            # question with the "incorrect answer" hint prefix.  Store the
            # *full* prefixed question (not just the hint) so the interrupt
            # pause checkpoint already carries what GET /threads must return.
            pending_question = _retry_question(state.get("verification_question"))
            return {
                "verification_status": "pending",
                "verification_method": None,
                "retry_count": retry_count,
                "contact_unlocked": False,
                "pending_question": pending_question,
                "current_node": "wait_claim_confirmation",
            }

        # ``rejected`` here; a stale repeat may also report the already
        # passed/rejected status with ``passed=False``.  Both are terminal and
        # never unlock the contact.
        return {
            "verification_status": status,
            "verification_method": method,
            "retry_count": retry_count,
            "contact_unlocked": False,
            "pending_question": None,
            "current_node": "verify_claim",
        }

    def route_after_verify(state: ClaimState) -> str:
        status = state.get("verification_status")
        retry_count = int(state.get("retry_count") or 0)
        if status in ("passed", "rejected"):
            return END
        if status == "pending":
            if retry_count < _MAX_CLAIM_RETRIES:
                return "wait_claim_confirmation"
            # Defensive: a clue-less claim never consumes retries, so if it
            # somehow reports pending at the limit it still must wait for the
            # manual decision instead of ending in an unresolved state.
            if not state.get("has_secret_clue") and not state.get("manual_approve"):
                return "wait_claim_confirmation"
        return END

    builder.add_node("load_claim_context", load_claim_context)
    builder.add_node("wait_claim_confirmation", wait_claim_confirmation)
    builder.add_node("verify_claim", verify_claim)

    builder.add_edge(START, "load_claim_context")
    builder.add_edge("load_claim_context", "wait_claim_confirmation")
    builder.add_edge("wait_claim_confirmation", "verify_claim")
    builder.add_conditional_edges(
        "verify_claim",
        route_after_verify,
        {"wait_claim_confirmation": "wait_claim_confirmation", END: END},
    )

    return builder.compile(checkpointer=checkpointer)


__all__ = [
    "ClaimNotFound",
    "ClaimState",
    "GraphDeps",
    "INCORRECT_ANSWER_MESSAGE",
    "ManualApprovalForbidden",
    "NO_SECRET_CLUE_MESSAGE",
    "build_claim_graph",
]
