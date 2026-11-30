"""Recompute ``items.embedding`` for every row (e.g. after a model change)."""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    # Allow both ``python scripts/reembed.py`` and ``python -m scripts.reembed``.
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import Settings, get_settings
from backend.app.db.crypto import FernetCipher
from backend.app.db.database import Database
from backend.app.db.repository import Repository
from backend.app.loop import install_selector_event_loop_policy
from backend.app.services.embeddings import build_embedder


async def reembed(repo: Repository) -> int:
    """Recompute every stored embedding; returns the number of updated rows."""
    return await repo.reembed_all()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Recompute item embeddings.")
    parser.add_argument(
        "--database-url",
        default=None,
        help="PostgreSQL DSN; defaults to Settings.database_url",
    )
    return parser


async def _run(args: argparse.Namespace, settings: Settings) -> int:
    database = Database(args.database_url or settings.database_url)
    cipher = FernetCipher.from_settings(settings)
    embedder = build_embedder(settings)
    repository = Repository(database, cipher, embedder)

    await database.open()
    try:
        await database.ensure_schema()
        count = await reembed(repository)
    finally:
        await database.close()

    print(f"reembedded={count} items")
    return count


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    install_selector_event_loop_policy()
    settings = get_settings()
    asyncio.run(_run(args, settings))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
