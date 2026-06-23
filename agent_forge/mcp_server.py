"""
agent_forge/mcp_server.py
--------------------------
MCP (Model Context Protocol) server for agent-forge.

Dynamically exposes every tool registered in the global ToolRegistry as an
MCP tool, supporting both **stdio** (local) and **SSE** (HTTP) transports.

CLI
---
    # stdio transport (default — for use with Claude Desktop, etc.)
    agent-forge-mcp

    # SSE transport (HTTP server on port 8001)
    agent-forge-mcp --transport sse --port 8001

Programmatic
------------
    from agent_forge.mcp_server import run_server
    run_server(transport="stdio")
    run_server(transport="sse", host="0.0.0.0", port=8001)
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from typing import Any

from mcp.server import Server
from mcp.server.models import InitializationOptions
from mcp.types import CallToolResult, ListToolsResult, TextContent, Tool

from .registry import registry

logger = logging.getLogger(__name__)

# ── MCP server instance ────────────────────────────────────────────────────────

_mcp_server = Server("agent-forge")


# ── Tool list handler ─────────────────────────────────────────────────────────

@_mcp_server.list_tools()
async def _handle_list_tools() -> list[Tool]:
    """Return the MCP Tool spec for every registered agent-forge tool."""
    schemas = registry.get_schemas()
    return [
        Tool(
            name=s["name"],
            description=s["description"],
            inputSchema=s["inputSchema"],
        )
        for s in schemas
    ]


# ── Tool call handler ─────────────────────────────────────────────────────────

@_mcp_server.call_tool()
async def _handle_call_tool(
    name: str, arguments: dict[str, Any]
) -> list[TextContent]:
    """Dispatch an MCP tool call to the matching registered function."""
    try:
        result = registry.invoke(name, arguments)
        return [TextContent(type="text", text=str(result))]
    except ValueError as exc:
        return [TextContent(type="text", text=f"ToolNotFound: {exc}")]
    except Exception as exc:
        logger.exception("Error invoking tool '%s'", name)
        return [TextContent(type="text", text=f"Error: {exc}")]


# ── Initialisation options helper ─────────────────────────────────────────────

def _init_options() -> InitializationOptions:
    return InitializationOptions(
        server_name="agent-forge",
        server_version="0.1.0",
        capabilities=_mcp_server.get_capabilities(
            notification_options=None,
            experimental_capabilities={},
        ),
    )


# ── stdio transport ───────────────────────────────────────────────────────────

async def _run_stdio() -> None:
    """Run the MCP server over stdin / stdout."""
    from mcp.server.stdio import stdio_server

    logger.info("Starting MCP server [transport=stdio]")
    async with stdio_server() as (read_stream, write_stream):
        await _mcp_server.run(read_stream, write_stream, _init_options())


# ── SSE transport ─────────────────────────────────────────────────────────────

def _run_sse(host: str = "0.0.0.0", port: int = 8001) -> None:
    """
    Run the MCP server over HTTP using Server-Sent Events (SSE).

    Clients connect to ``GET /sse`` and send tool calls via
    ``POST /messages/``.
    """
    import uvicorn
    from mcp.server.sse import SseServerTransport
    from starlette.applications import Starlette
    from starlette.requests import Request
    from starlette.routing import Mount, Route

    sse_transport = SseServerTransport("/messages/")

    async def handle_sse(request: Request) -> None:
        async with sse_transport.connect_sse(
            request.scope, request.receive, request._send  # type: ignore[attr-defined]
        ) as streams:
            await _mcp_server.run(streams[0], streams[1], _init_options())

    starlette_app = Starlette(
        routes=[
            Route("/sse", endpoint=handle_sse),
            Mount("/messages/", app=sse_transport.handle_post_message),
        ]
    )

    logger.info("Starting MCP server [transport=sse, host=%s, port=%d]", host, port)
    uvicorn.run(starlette_app, host=host, port=port, log_level="info")


# ── Public entrypoint ─────────────────────────────────────────────────────────

def run_server(
    transport: str = "stdio",
    host: str = "0.0.0.0",
    port: int = 8001,
) -> None:
    """
    Start the MCP server.

    Parameters
    ----------
    transport : str
        ``"stdio"`` (default) or ``"sse"``.
    host : str
        Bind host — only used when *transport* is ``"sse"``.
    port : int
        Listen port — only used when *transport* is ``"sse"``.

    Raises
    ------
    ValueError
        If *transport* is not ``"stdio"`` or ``"sse"``.
    """
    if transport == "stdio":
        asyncio.run(_run_stdio())
    elif transport == "sse":
        _run_sse(host=host, port=port)
    else:
        raise ValueError(
            f"Unknown transport: {transport!r}. Valid options: 'stdio', 'sse'."
        )


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    """CLI entrypoint registered as ``agent-forge-mcp`` in pyproject.toml."""
    parser = argparse.ArgumentParser(
        prog="agent-forge-mcp",
        description="Start the agent-forge MCP server.",
    )
    parser.add_argument(
        "--transport",
        choices=["stdio", "sse"],
        default="stdio",
        help="MCP transport to use (default: stdio).",
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Bind host for SSE transport (default: 0.0.0.0).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8001,
        help="Listen port for SSE transport (default: 8001).",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run_server(transport=args.transport, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
