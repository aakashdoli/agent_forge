"""
agent_forge/__init__.py
------------------------
agent-forge: A Python SDK for building, registering, and deploying
LangGraph-based ReAct agents.

Public API
----------
    from agent_forge import (
        ForgeAgent,         # base ReAct agent
        tool,               # @tool decorator
        registry,           # global ToolRegistry
        ToolRegistry,       # registry class (for type hints)
        ForgeConfig,        # LLM provider config
        LLMProvider,        # provider enum: GEMINI, OPENAI, ANTHROPIC
        fastapi_app,        # FastAPI app instance
        register_agent,     # register a ForgeAgent with the REST API
        run_mcp_server,     # start the MCP server
    )
"""

from __future__ import annotations

from .agent import ForgeAgent
from .config import ForgeConfig, LLMProvider
from .mcp_server import run_server as run_mcp_server
from .registry import ToolRegistry, registry, tool
from .server.api import app as fastapi_app
from .server.api import register_agent

__version__ = "0.1.0"
__author__ = "Agent Forge Contributors"

__all__ = [
    # Core
    "ForgeAgent",
    # Registry
    "tool",
    "registry",
    "ToolRegistry",
    # Config
    "ForgeConfig",
    "LLMProvider",
    # Servers
    "fastapi_app",
    "register_agent",
    "run_mcp_server",
    # Meta
    "__version__",
]
