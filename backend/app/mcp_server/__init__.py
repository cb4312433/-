"""Standalone streamable-http MCP server and persistent client.

The server exposes exactly five repository-primitive tools; the client keeps a
single long-lived MCP session for the graph layer.
"""
from __future__ import annotations

from .client import MCPClient, MCPClientError, MCPToolError, MCPTransportError
from .server import TOOL_NAMES, create_mcp_server, mcp_main

__all__ = [
    "MCPClient",
    "MCPClientError",
    "MCPToolError",
    "MCPTransportError",
    "TOOL_NAMES",
    "create_mcp_server",
    "mcp_main",
]
