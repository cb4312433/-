"""TDD tests for Graph B (认领核验图) — Task 7.

Everything here runs without a database or network: the MCP client is a
deterministic fake and ``MemorySaver`` keeps the interrupt/resume checkpoints
in-process.  The real DB + ``AsyncPostgresSaver`` variant lives in
``tests/integration/test_graph_b.py``.

Security contract under test: the public ``verification_question`` / item
summary may enter ``ClaimState`` (and therefore checkpoints), while the plaintext
contact info and the hidden ``secret_clue`` may never do so.  A passed claim's
contact only reaches :class:`UnlockCache`.
"""
from __future__ import annotations

import json
import uuid
from typing import Any

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from backend.app.config import Settings
from backend.app.db.repository import ClaimNotFound
from backend.app.graphs.claim_graph import (
    INCORRECT_ANSWER_MESSAGE,
    NO_SECRET_CLUE_MESSAGE,
    ManualApprovalForbidden,
    build_claim_graph,
)
from backend.app.graphs.state import GraphDeps
from backend.app.mcp_server.client import MCPToolError
from backend.app.services.unlock_cache import PendingSecretCache, UnlockCache

FAKE_CONTACT = "claim-contact-plain-xyz-000"
FAKE_CLUE = "claim-clue-secret-xyz-000"
# Deliberately not the literal hidden clue: a claimant's answer is claimant
# input (and is persisted by the repository), while the hidden clue itself may
# never appear in graph state/checkpoints.
CORRECT_ANSWER = "claim-public-answer-xyz-999"
PUBLIC_QUESTION = "请描述一处不显眼的小记号，以及它的样式和位置。"
PUBLIC_RAW_TEXT = "捡到一个蓝色保温杯，在图书馆"
PUBLIC_ATTRS = {
    "category": "生活用品",
    "color": "蓝色",
    "location_norm": "图书馆",
}


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeMCP:
    """Records every tool call; detail/verify payloads are injectable."""

    def __init__(
        self,
        *,
        detail: dict[str, Any] | None = None,
        verify_results: list[dict[str, Any]] | None = None,
        errors: dict[str, Exception] | None = None,
    ) -> None:
        self.detail = detail
        self.verify_results = list(verify_results or [])
        self.errors = dict(errors or {})
        self.calls: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        retry_transport: bool = True,
    ) -> Any:
        self.calls.append(
            (name, dict(arguments), {"retry_transport": retry_transport})
        )
        exc = self.errors.get(name)
        if exc is not None:
            raise exc
        if name == "get_item_public_detail":
            if self.detail is None:
                return None
            return dict(self.detail)
        if name == "verify_and_unlock_claim":
            assert self.verify_results, "unexpected verify_and_unlock_claim call"
            return dict(self.verify_results.pop(0))
        raise AssertionError(f"unexpected MCP tool {name!r}")

    def names(self) -> list[str]:
        return [name for name, _args, _kwargs in self.calls]

    def args_for(self, name: str) -> list[dict[str, Any]]:
        return [dict(args) for called, args, _kwargs in self.calls if called == name]

    def kwargs_for(self, name: str) -> list[dict[str, Any]]:
        return [dict(kwargs) for called, _args, kwargs in self.calls if called == name]


class _NullSpan:
    def set_output(self, payload: dict[str, Any]) -> None:  # noqa: ARG002
        return None

    async def __aenter__(self) -> "_NullSpan":
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> bool:  # noqa: ANN001
        return False


class _NullTracer:
    def span(self, name: str, *, metadata: dict[str, Any] | None = None):  # noqa: ARG002
        return _NullSpan()


class _UntouchedExtractor:
    async def extract(self, **kwargs):  # noqa: ANN003, ARG002
        raise AssertionError("Graph B must not extract attributes")


class _UntouchedEmbedder:
    dimension = 8

    async def embed(self, texts: list[str]):  # noqa: ARG002
        raise AssertionError("Graph B must not embed text")

    async def embed_one(self, text: str):  # noqa: ARG002
        raise AssertionError("Graph B must not embed text")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def public_detail(
    *,
    has_secret_clue: bool,
    verification_question: str | None,
    item_id: str | None = None,
) -> dict[str, Any]:
    """One ``get_item_public_detail`` payload, plus planted private keys.

    The planted ``secret_clue`` / ``contact_info`` keys prove the graph only
    copies the *public* projection into ``ClaimState`` (a well-behaved MCP
    server already omits them; defense in depth).
    """
    return {
        "id": item_id or str(uuid.uuid4()),
        "owner_demo_id": "finder_a",
        "post_type": "found",
        "status": "open",
        "raw_text": PUBLIC_RAW_TEXT,
        "image_path": None,
        "structured_attrs": dict(PUBLIC_ATTRS),
        "verification_question": verification_question,
        "has_secret_clue": has_secret_clue,
        "dataset_tag": "live",
        "created_at": None,
        # Planted values that must never be copied into state:
        "secret_clue": FAKE_CLUE,
        "contact_info": FAKE_CONTACT,
    }


def make_deps(
    mcp: FakeMCP,
    *,
    settings: Settings | None = None,
) -> GraphDeps:
    return GraphDeps(
        extractor=_UntouchedExtractor(),
        mcp=mcp,
        embedder=_UntouchedEmbedder(),
        reranker=None,
        llm=None,
        vision=None,
        tracer=_NullTracer(),
        settings=settings or Settings(),
        pending_secrets=PendingSecretCache(),
    )


def initial_state() -> dict[str, Any]:
    return {
        "claim_id": f"claim-{uuid.uuid4()}",
        "target_item_id": f"item-{uuid.uuid4()}",
        "claimant_demo_id": "student_a",
    }


def thread_config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


async def _interrupt_payload(result: dict[str, Any]) -> dict[str, Any]:
    return result["__interrupt__"][0].value


async def _checkpoints(saver: MemorySaver, config: dict[str, Any]) -> str:
    return _dump([tup.checkpoint async for tup in saver.alist(config)])


def _verify_result(
    *,
    passed: bool,
    verification_status: str,
    retry_count: int,
    verification_method: str | None = None,
    contact_info: str | None = None,
    reason: str | None = None,
    has_secret_clue: bool = True,
    verification_question: str | None = PUBLIC_QUESTION,
) -> dict[str, Any]:
    return {
        "passed": passed,
        "verification_status": verification_status,
        "verification_method": verification_method,
        "retry_count": retry_count,
        "contact_info": contact_info,
        "reason": reason,
        "has_secret_clue": has_secret_clue,
        "verification_question": verification_question,
    }


# ---------------------------------------------------------------------------
# load_claim_context: only public fields, no fabricated question
# ---------------------------------------------------------------------------


async def test_load_context_reads_only_public_fields_and_never_fabricates_a_question():
    mcp = FakeMCP(
        detail=public_detail(has_secret_clue=False, verification_question=None)
    )
    deps = make_deps(mcp)
    saver = MemorySaver()
    unlock = UnlockCache()
    graph = build_claim_graph(deps, saver, unlock_cache=unlock)
    state = initial_state()
    config = thread_config(f"claim:{state['claim_id']}")

    first = await graph.ainvoke(state, config)

    assert "__interrupt__" in first
    payload = await _interrupt_payload(first)
    assert payload["question"] == NO_SECRET_CLUE_MESSAGE
    assert payload["node"] == "wait_claim_confirmation"
    assert payload["allowed_actions"] == ["resume", "manual_approve"]
    assert payload["has_secret_clue"] is False
    assert payload["attempt"] == 1
    # No question may be fabricated from the public description.
    assert PUBLIC_RAW_TEXT not in payload["question"]
    assert "保温杯" not in payload["question"]

    snapshot = await graph.aget_state(config)
    assert snapshot.next == ("wait_claim_confirmation",)
    values = dict(snapshot.values)
    assert values["claim_id"] == state["claim_id"]
    assert values["target_item_id"] == state["target_item_id"]
    assert values["claimant_demo_id"] == "student_a"
    assert values["has_secret_clue"] is False
    assert values["verification_question"] is None
    assert values["pending_question"] == NO_SECRET_CLUE_MESSAGE
    assert values["current_node"] == "wait_claim_confirmation"
    assert int(values["retry_count"]) == 0
    # The public summary carries public attributes/description only.
    assert PUBLIC_RAW_TEXT in values["item_summary"]
    assert "生活用品" in values["item_summary"]
    assert "图书馆" in values["item_summary"]
    dumped = _dump(values)
    assert FAKE_CLUE not in dumped
    assert FAKE_CONTACT not in dumped
    assert "secret_clue" not in values
    assert "contact_info" not in values
    assert "contact_info_enc" not in values

    # Detail is fetched exactly once, with the default transport retry policy.
    assert mcp.names() == ["get_item_public_detail"]
    assert mcp.args_for("get_item_public_detail") == [
        {"item_id": state["target_item_id"]}
    ]
    assert mcp.kwargs_for("get_item_public_detail") == [{"retry_transport": True}]


async def test_with_clue_the_question_is_exactly_the_public_mcp_question():
    mcp = FakeMCP(
        detail=public_detail(
            has_secret_clue=True, verification_question=PUBLIC_QUESTION
        )
    )
    deps = make_deps(mcp)
    graph = build_claim_graph(deps, MemorySaver(), unlock_cache=UnlockCache())
    state = initial_state()

    first = await graph.ainvoke(
        state, thread_config(f"claim:{state['claim_id']}")
    )
    payload = await _interrupt_payload(first)

    assert payload["question"] == PUBLIC_QUESTION
    assert payload["has_secret_clue"] is True
    assert payload["allowed_actions"] == ["resume", "manual_approve"]

    snapshot = await graph.aget_state(thread_config(f"claim:{state['claim_id']}"))
    assert snapshot.values["verification_question"] == PUBLIC_QUESTION
    assert snapshot.values["pending_question"] == PUBLIC_QUESTION
    assert FAKE_CLUE not in _dump(snapshot.values)


async def test_load_context_maps_mcp_tool_error_to_claim_not_found():
    mcp = FakeMCP(
        errors={
            "get_item_public_detail": MCPToolError(
                "get_item_public_detail", "item not found"
            )
        }
    )
    deps = make_deps(mcp)
    graph = build_claim_graph(deps, MemorySaver(), unlock_cache=UnlockCache())
    state = initial_state()

    with pytest.raises(ClaimNotFound):
        await graph.ainvoke(
            state, thread_config(f"claim:{state['claim_id']}")
        )

    assert mcp.names() == ["get_item_public_detail"]
    assert mcp.kwargs_for("get_item_public_detail") == [{"retry_transport": True}]


async def test_load_context_maps_a_missing_detail_to_claim_not_found():
    mcp = FakeMCP(detail=None)
    deps = make_deps(mcp)
    graph = build_claim_graph(deps, MemorySaver(), unlock_cache=UnlockCache())
    state = initial_state()

    with pytest.raises(ClaimNotFound):
        await graph.ainvoke(
            state, thread_config(f"claim:{state['claim_id']}")
        )


# ---------------------------------------------------------------------------
# verify_claim: passed / retry / rejected
# ---------------------------------------------------------------------------


async def test_correct_answer_ends_passed_caches_contact_and_keeps_it_out_of_state():
    state = initial_state()
    claim_id = state["claim_id"]
    mcp = FakeMCP(
        detail=public_detail(
            has_secret_clue=True, verification_question=PUBLIC_QUESTION
        ),
        verify_results=[
            _verify_result(
                passed=True,
                verification_status="passed",
                verification_method="exact",
                retry_count=0,
                contact_info=FAKE_CONTACT,
            )
        ],
    )
    deps = make_deps(mcp)
    saver = MemorySaver()
    unlock = UnlockCache()
    graph = build_claim_graph(deps, saver, unlock_cache=unlock)
    config = thread_config(f"claim:{claim_id}")

    first = await graph.ainvoke(state, config)
    assert "__interrupt__" in first
    payload = await _interrupt_payload(first)
    assert payload["question"] == PUBLIC_QUESTION

    final = await graph.ainvoke(Command(resume={"answer": CORRECT_ANSWER}), config)

    assert "__interrupt__" not in final
    assert final["verification_status"] == "passed"
    assert final["verification_method"] == "exact"
    assert int(final["retry_count"]) == 0
    assert final["contact_unlocked"] is True
    assert final["answer"] == CORRECT_ANSWER
    assert unlock.pop(claim_id) == FAKE_CONTACT
    assert unlock.pop(claim_id) is None
    # The hidden clue and the plaintext contact never enter state/checkpoints.
    assert FAKE_CLUE not in _dump(final)
    assert FAKE_CONTACT not in _dump(final)
    snapshot = await graph.aget_state(config)
    assert snapshot.next == ()
    assert FAKE_CLUE not in _dump(snapshot.values)
    assert FAKE_CONTACT not in _dump(snapshot.values)
    assert FAKE_CONTACT not in await _checkpoints(saver, config)
    assert FAKE_CLUE not in await _checkpoints(saver, config)

    assert mcp.names().count("verify_and_unlock_claim") == 1
    verify_args = mcp.args_for("verify_and_unlock_claim")[0]
    assert verify_args["claim_id"] == claim_id
    assert verify_args["claimant_answer"] == CORRECT_ANSWER
    assert verify_args["manual_approve"] is False
    # Verification is side-effecting: the graph must disable transport retry.
    assert mcp.kwargs_for("verify_and_unlock_claim") == [{"retry_transport": False}]


async def test_first_wrong_answer_reinterrupts_with_retry_and_second_wrong_rejects():
    state = initial_state()
    claim_id = state["claim_id"]
    mcp = FakeMCP(
        detail=public_detail(
            has_secret_clue=True, verification_question=PUBLIC_QUESTION
        ),
        verify_results=[
            _verify_result(
                passed=False,
                verification_status="pending",
                retry_count=1,
                reason="coverage_below_threshold",
            ),
            _verify_result(
                passed=False,
                verification_status="rejected",
                retry_count=2,
                reason="coverage_below_threshold",
            ),
        ],
    )
    deps = make_deps(mcp)
    saver = MemorySaver()
    unlock = UnlockCache()
    graph = build_claim_graph(deps, saver, unlock_cache=unlock)
    config = thread_config(f"claim:{claim_id}")

    first = await graph.ainvoke(state, config)
    assert "__interrupt__" in first

    after_first_wrong = await graph.ainvoke(Command(resume="错误答案一"), config)
    assert "__interrupt__" in after_first_wrong
    retry_payload = await _interrupt_payload(after_first_wrong)
    assert retry_payload["node"] == "wait_claim_confirmation"
    assert retry_payload["attempt"] == 2
    expected_retry_question = f"{INCORRECT_ANSWER_MESSAGE}{PUBLIC_QUESTION}"
    assert retry_payload["question"] == expected_retry_question
    snapshot = await graph.aget_state(config)
    assert snapshot.values["verification_status"] == "pending"
    assert int(snapshot.values["retry_count"]) == 1
    assert snapshot.values["current_node"] == "wait_claim_confirmation"
    # The checkpointed question must already be the full prefixed question shown
    # by the retry interrupt, otherwise GET /threads loses it on refresh.
    assert snapshot.values["pending_question"] == expected_retry_question
    assert unlock.pop(claim_id) is None

    final = await graph.ainvoke(Command(resume="错误答案二"), config)

    assert "__interrupt__" not in final
    assert final["verification_status"] == "rejected"
    assert int(final["retry_count"]) == 2
    assert final["contact_unlocked"] is False
    assert final["verification_method"] is None
    assert unlock.pop(claim_id) is None
    assert mcp.names().count("verify_and_unlock_claim") == 2
    assert mcp.kwargs_for("verify_and_unlock_claim") == [
        {"retry_transport": False},
        {"retry_transport": False},
    ]


async def test_retry_question_is_never_double_prefixed_on_a_repeated_pending_result():
    state = initial_state()
    claim_id = state["claim_id"]
    mcp = FakeMCP(
        detail=public_detail(
            has_secret_clue=True, verification_question=PUBLIC_QUESTION
        ),
        # Defensive: a repeated pending result must not make the wait node
        # re-prefix the already prefixed question.
        verify_results=[
            _verify_result(
                passed=False,
                verification_status="pending",
                retry_count=1,
                reason="coverage_below_threshold",
            ),
            _verify_result(
                passed=False,
                verification_status="pending",
                retry_count=1,
                reason="coverage_below_threshold",
            ),
        ],
    )
    deps = make_deps(mcp)
    graph = build_claim_graph(deps, MemorySaver(), unlock_cache=UnlockCache())
    config = thread_config(f"claim:{claim_id}")

    await graph.ainvoke(state, config)
    await graph.ainvoke(Command(resume="错误答案一"), config)
    second_retry = await graph.ainvoke(Command(resume="错误答案二"), config)

    assert "__interrupt__" in second_retry
    payload = await _interrupt_payload(second_retry)
    expected_retry_question = f"{INCORRECT_ANSWER_MESSAGE}{PUBLIC_QUESTION}"
    assert payload["question"] == expected_retry_question
    assert payload["question"].count(INCORRECT_ANSWER_MESSAGE) == 1
    snapshot = await graph.aget_state(config)
    assert snapshot.values["pending_question"] == expected_retry_question
    assert snapshot.values["pending_question"].count(INCORRECT_ANSWER_MESSAGE) == 1


# ---------------------------------------------------------------------------
# no-secret-clue claims: re-interrupt without consuming retries, manual path
# ---------------------------------------------------------------------------


async def test_no_clue_answer_reinterrupts_without_calling_verify_or_consuming_retry():
    state = initial_state()
    claim_id = state["claim_id"]
    mcp = FakeMCP(
        detail=public_detail(has_secret_clue=False, verification_question=None)
    )
    deps = make_deps(mcp)
    saver = MemorySaver()
    unlock = UnlockCache()
    graph = build_claim_graph(deps, saver, unlock_cache=unlock)
    config = thread_config(f"claim:{claim_id}")

    first = await graph.ainvoke(state, config)
    assert "__interrupt__" in first
    payload = await _interrupt_payload(first)
    assert payload["question"] == NO_SECRET_CLUE_MESSAGE

    after_answer = await graph.ainvoke(Command(resume="随便一个答案"), config)

    assert "__interrupt__" in after_answer
    payload_again = await _interrupt_payload(after_answer)
    assert payload_again["question"] == NO_SECRET_CLUE_MESSAGE
    assert payload_again["allowed_actions"] == ["resume", "manual_approve"]
    assert payload_again["attempt"] == 1
    snapshot = await graph.aget_state(config)
    assert snapshot.values["has_secret_clue"] is False
    assert snapshot.values["verification_status"] == "pending"
    assert int(snapshot.values["retry_count"]) == 0
    assert snapshot.values["answer"] == "随便一个答案"
    # No MCP verification was attempted and no contact was unlocked.
    assert mcp.names() == ["get_item_public_detail"]
    assert unlock.pop(claim_id) is None


async def test_no_clue_manual_approval_passes_manual_demo_and_caches_contact():
    state = initial_state()
    claim_id = state["claim_id"]
    mcp = FakeMCP(
        detail=public_detail(has_secret_clue=False, verification_question=None),
        verify_results=[
            _verify_result(
                passed=True,
                verification_status="passed",
                verification_method="manual_demo",
                retry_count=0,
                contact_info=FAKE_CONTACT,
                has_secret_clue=False,
                verification_question=None,
            )
        ],
    )
    deps = make_deps(mcp)
    unlock = UnlockCache()
    graph = build_claim_graph(deps, MemorySaver(), unlock_cache=unlock)
    config = thread_config(f"claim:{claim_id}")

    first = await graph.ainvoke(state, config)
    assert "__interrupt__" in first

    final = await graph.ainvoke(Command(resume={"manual_approve": True}), config)

    assert "__interrupt__" not in final
    assert final["verification_status"] == "passed"
    assert final["verification_method"] == "manual_demo"
    assert final["contact_unlocked"] is True
    assert final["manual_approve"] is True
    assert unlock.pop(claim_id) == FAKE_CONTACT
    assert FAKE_CONTACT not in _dump(final)

    verify_args = mcp.args_for("verify_and_unlock_claim")[0]
    assert verify_args["manual_approve"] is True
    assert verify_args["claim_id"] == claim_id
    assert mcp.kwargs_for("verify_and_unlock_claim") == [{"retry_transport": False}]


async def test_manual_approve_is_forbidden_outside_demo_mode_before_any_verify_call():
    state = initial_state()
    claim_id = state["claim_id"]
    mcp = FakeMCP(
        detail=public_detail(
            has_secret_clue=True, verification_question=PUBLIC_QUESTION
        )
    )
    deps = make_deps(mcp, settings=Settings(demo_mode=False))
    unlock = UnlockCache()
    graph = build_claim_graph(deps, MemorySaver(), unlock_cache=unlock)
    config = thread_config(f"claim:{claim_id}")

    first = await graph.ainvoke(state, config)
    payload = await _interrupt_payload(first)
    # Non-demo mode never advertises the demo-only action.
    assert payload["allowed_actions"] == ["resume"]

    with pytest.raises(ManualApprovalForbidden):
        await graph.ainvoke(Command(resume={"manual_approve": True}), config)

    # The guard fires before the side-effecting verification tool.
    assert mcp.names() == ["get_item_public_detail"]
    assert unlock.pop(claim_id) is None


# ---------------------------------------------------------------------------
# Failure propagation
# ---------------------------------------------------------------------------


async def test_verify_mcp_error_propagates_instead_of_being_swallowed():
    state = initial_state()
    claim_id = state["claim_id"]
    mcp = FakeMCP(
        detail=public_detail(
            has_secret_clue=True, verification_question=PUBLIC_QUESTION
        ),
        errors={"verify_and_unlock_claim": RuntimeError("verify backend down")},
    )
    deps = make_deps(mcp)
    graph = build_claim_graph(deps, MemorySaver(), unlock_cache=UnlockCache())
    config = thread_config(f"claim:{claim_id}")

    first = await graph.ainvoke(state, config)
    assert "__interrupt__" in first

    with pytest.raises(RuntimeError, match="verify backend down"):
        await graph.ainvoke(Command(resume=CORRECT_ANSWER), config)

    assert mcp.names().count("verify_and_unlock_claim") == 1


async def test_passed_payload_without_contact_info_fails_closed():
    state = initial_state()
    claim_id = state["claim_id"]
    mcp = FakeMCP(
        detail=public_detail(
            has_secret_clue=True, verification_question=PUBLIC_QUESTION
        ),
        verify_results=[
            _verify_result(
                passed=True,
                verification_status="passed",
                verification_method="exact",
                retry_count=0,
                contact_info=None,
            )
        ],
    )
    deps = make_deps(mcp)
    unlock = UnlockCache()
    graph = build_claim_graph(deps, MemorySaver(), unlock_cache=unlock)
    config = thread_config(f"claim:{claim_id}")

    await graph.ainvoke(state, config)
    with pytest.raises(RuntimeError, match="contact_info"):
        await graph.ainvoke(Command(resume=CORRECT_ANSWER), config)

    assert unlock.pop(claim_id) is None
