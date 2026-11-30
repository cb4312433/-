"""FastAPI gateway package (Task 8).

``create_app`` composes the real MCP/graph stack inside its lifespan; import it
from here so callers never depend on the router module layout.
"""
from __future__ import annotations

from .routes import GatewayState, create_app, lifespan

__all__ = ["GatewayState", "create_app", "lifespan"]
