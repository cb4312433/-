"""Standalone MCP server (streamable HTTP) exposing the five data-plane tools.

Rules enforced here (design §5.3, §6.2):

- The tool surface is fixed: ``persist_item_post``, ``vector_recall``,
  ``keyword_recall``, ``get_item_public_detail``, ``verify_and_unlock_claim``.
- ``demo_mode`` is a *server* setting.  Clients can pass ``manual_approve`` but
  can never override the demo guard.
- Tools only validate/shape arguments and delegate to :class:`Repository`;
  they never return ORM rows, secret clues or ciphertext.
- Secrets and contact values never reach logs.  Repository failures are logged
  by exception class only and returned as sanitized MCP ``is_error`` results.

``mcp_main`` opens the pool on the same event loop that serves HTTP, so the
async pool connections are never moved across loops (psycopg is loop-bound).
"""
from __future__ import annotations

import json
import logging
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Any, Callable, NoReturn

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from ..config import Settings, get_settings
from ..db.crypto import FernetCipher
from ..db.database import Database
from ..db.repository import (
    ClaimConflict,
    ClaimNotFound,
    DemoGuardError,
    Repository,
)
from ..loop import install_selector_event_loop_policy
from ..services.embeddings import build_embedder
from ..services.image_paths import validate_image_path
from ..services.llm_client import build_text_llm

logger = logging.getLogger(__name__)

LifespanFactory = Callable[[MCPServer], AbstractAsyncContextManager[Any]]

TOOL_NAMES: tuple[str, ...] = (
    "persist_item_post",
    "vector_recall",
    "keyword_recall",
    "get_item_public_detail",
    "verify_and_unlock_claim",
)

# Exception types whose messages are constructed locally and contain no
# caller-supplied secret/contact values.  Anything else contributes only its
# class name to the error result.
_SAFE_ERROR_TYPES = (ValueError, ClaimConflict, ClaimNotFound, DemoGuardError)


def _json(result: Any) -> str:
    """Tool wire format: plain JSON text with non-ASCII preserved."""
    return json.dumps(result, ensure_ascii=False, default=str)


def _fail(tool_name: str, exc: Exception) -> NoReturn:
    """Turn a repository failure into a sanitized MCP error result.

    Only the exception class is logged: tool arguments can carry the hidden
    clue and plaintext contact info, so neither arguments nor provider text
    may reach the logs.
    """
    logger.info("MCP tool %s failed (%s)", tool_name, type(exc).__name__)
    detail = str(exc) if isinstance(exc, _SAFE_ERROR_TYPES) else type(exc).__name__
    raise ToolError(f"{tool_name} failed: {detail}") from exc


def create_mcp_server(
    repo: Repository,
    settings: Settings,
    *,
    lifespan: LifespanFactory | None = None,
) -> MCPServer:
    """Build an ``MCPServer`` with exactly the five repository-backed tools."""
    server = MCPServer(
        name="lost_found_mcp",
        version="0.1",
        log_level="WARNING",
        lifespan=lifespan,
    )

    @server.tool()
    async def persist_item_post(
        post_type: str,
        raw_text: str,
        attrs: dict,
        contact_info: str,
        secret_clue: str | None = None,
        image_path: str | None = None,
        owner_demo_id: str = "demo",
        item_id: str | None = None,
        dataset_tag: str = "live",
        visual_caption: str | None = None,
    ) -> str:
        """Persist a lost/found item post and return its public summary JSON."""
        try:
            # MCP callers are not the API: reject arbitrary paths at this boundary
            # so a row can never carry a path the vision adapter would later read.
            # Accept only uploaded files or shipped demo images (design §9.1).
            if image_path is not None and validate_image_path(
                image_path, settings.upload_dir
            ) is None:
                raise ValueError(
                    "image_path must reference an uploaded file or a demo image"
                )
            result = await repo.persist_item_post(
                post_type=post_type,
                raw_text=raw_text,
                attrs=attrs,
                contact_info=contact_info,
                secret_clue=secret_clue,
                image_path=image_path,
                owner_demo_id=owner_demo_id,
                item_id=item_id,
                dataset_tag=dataset_tag,
                visual_caption=visual_caption,
            )
        except Exception as exc:  # noqa: BLE001 - every failure becomes is_error
            _fail("persist_item_post", exc)
        return _json(result)

    @server.tool()
    async def vector_recall(
        target_post_type: str,
        query_vector: list[float],
        exclude_id: str | None = None,
        top_k: int = 20,
        dataset_tag: str = "live",
    ) -> str:
        """Nearest-open-item recall for the requested post type."""
        try:
            result = await repo.vector_recall(
                target_post_type=target_post_type,
                query_vector=query_vector,
                exclude_id=exclude_id,
                top_k=top_k,
                dataset_tag=dataset_tag,
            )
        except Exception as exc:  # noqa: BLE001
            _fail("vector_recall", exc)
        return _json(result)

    @server.tool()
    async def keyword_recall(
        target_post_type: str,
        tokens_str: str,
        exclude_id: str | None = None,
        top_k: int = 20,
        dataset_tag: str = "live",
    ) -> str:
        """Full-text (FTS) recall for the requested post type."""
        try:
            result = await repo.keyword_recall(
                target_post_type=target_post_type,
                tokens_str=tokens_str,
                exclude_id=exclude_id,
                top_k=top_k,
                dataset_tag=dataset_tag,
            )
        except Exception as exc:  # noqa: BLE001
            _fail("keyword_recall", exc)
        return _json(result)

    @server.tool()
    async def get_item_public_detail(item_id: str) -> str:
        """Public item projection: never secret clues or contact info."""
        try:
            detail = await repo.get_item_public_detail(item_id)
        except Exception as exc:  # noqa: BLE001
            _fail("get_item_public_detail", exc)
        if detail is None:
            raise ToolError(f"get_item_public_detail failed: item not found: {item_id}")
        return _json(detail)

    @server.tool()
    async def verify_and_unlock_claim(
        claim_id: str,
        claimant_answer: str,
        manual_approve: bool = False,
    ) -> str:
        """Verify a pending claim; the server (never the client) decides demo mode."""
        try:
            result = await repo.verify_and_unlock_claim(
                claim_id=claim_id,
                claimant_answer=claimant_answer,
                manual_approve=manual_approve,
                demo_mode=settings.demo_mode,
            )
        except Exception as exc:  # noqa: BLE001
            _fail("verify_and_unlock_claim", exc)
        return _json(result)

    return server


def mcp_main() -> None:
    """Process entry point for the standalone MCP server."""
    install_selector_event_loop_policy()
    settings = get_settings()

    database = Database(settings.database_url)
    cipher = FernetCipher.from_settings(settings)
    embedder = build_embedder(settings)
    llm = build_text_llm(settings)
    repo = Repository(database, cipher, embedder, llm)

    @asynccontextmanager
    async def _lifespan(_server: MCPServer):
        # Uvicorn runs the lifespan on the serving loop, so the psycopg pool
        # (loop-bound) is opened and closed on exactly that loop.
        await database.open()
        try:
            await database.ensure_schema()
            yield None
        finally:
            await database.close()

    server = create_mcp_server(repo, settings, lifespan=_lifespan)
    server.run(
        transport="streamable-http",
        host=settings.mcp_host,
        port=settings.mcp_port,
        streamable_http_path="/mcp",
    )


if __name__ == "__main__":  # pragma: no cover - manual launch
    mcp_main()
