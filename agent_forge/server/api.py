"""
agent_forge/server/api.py
--------------------------
FastAPI deployment server for agent-forge.

Exposes registered agents and tools via a REST API.

Endpoints
---------
GET  /                          — health check + SDK info
GET  /agents                    — list all registered agents
POST /agents/{name}/run         — run a named agent
POST /agents/{name}/stream      — stream a named agent's response (SSE)
GET  /tools                     — list all registered tools with their schemas
POST /tools/{name}/invoke       — invoke a tool directly by name

Quick start
-----------
    from agent_forge import ForgeAgent
    from agent_forge.server.api import app, register_agent
    import uvicorn

    agent = ForgeAgent()
    register_agent("my-agent", agent)

    uvicorn.run(app, host="0.0.0.0", port=8000)
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from agent_forge.registry import registry

logger = logging.getLogger(__name__)

# ── FastAPI app ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Agent Forge API",
    description=(
        "REST API for deploying LangGraph ReAct agents built with agent-forge. "
        "Use /agents to run agents and /tools to invoke tools directly."
    ),
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Agent registry ─────────────────────────────────────────────────────────────

#: Maps agent name → ForgeAgent instance.
_agent_store: dict[str, Any] = {}


def register_agent(name: str, agent: Any) -> None:
    """
    Register a :class:`~agent_forge.agent.ForgeAgent` under *name* so it
    can be served via the REST API.

    Parameters
    ----------
    name : str
        URL-safe identifier used in ``/agents/{name}/run``.
    agent : ForgeAgent
        An instantiated :class:`~agent_forge.agent.ForgeAgent`.
    """
    _agent_store[name] = agent
    logger.info("Registered agent: %s", name)


# ── Request / Response models ──────────────────────────────────────────────────

class RunRequest(BaseModel):
    query: str = Field(..., description="The user's message or question.")
    thread_id: str = Field(
        default="default",
        description="Conversation thread ID for multi-turn memory.",
    )


class RunResponse(BaseModel):
    agent: str
    thread_id: str
    result: str


class InvokeRequest(BaseModel):
    args: dict[str, Any] = Field(
        default_factory=dict,
        description="Keyword arguments to pass to the tool.",
    )


class InvokeResponse(BaseModel):
    tool: str
    result: Any


class AgentInfo(BaseModel):
    name: str
    provider: str
    tools: list[str]


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
def root() -> dict[str, str]:
    """Health check endpoint."""
    return {
        "status": "ok",
        "sdk": "agent-forge",
        "version": "0.1.0",
        "agents": str(len(_agent_store)),
        "tools": str(len(registry)),
    }


# ── Agent endpoints ────────────────────────────────────────────────────────────

@app.get("/agents", tags=["Agents"], response_model=list[AgentInfo])
def list_agents() -> list[AgentInfo]:
    """List all registered agents."""
    result = []
    for name, agent in _agent_store.items():
        result.append(
            AgentInfo(
                name=name,
                provider=getattr(
                    getattr(agent, "config", None), "llm_provider", "unknown"
                ),
                tools=[t.name for t in getattr(agent, "tools", [])],
            )
        )
    return result


@app.post(
    "/agents/{agent_name}/run",
    tags=["Agents"],
    response_model=RunResponse,
    summary="Run an agent and return its full response.",
)
def run_agent(agent_name: str, request: RunRequest) -> RunResponse:
    """
    Run a registered agent with the given *query* and return the final
    text response.

    Uses *thread_id* for multi-turn conversation memory.
    """
    agent = _agent_store.get(agent_name)
    if agent is None:
        raise HTTPException(
            status_code=404,
            detail=f"Agent '{agent_name}' not found. "
                   f"Available: {list(_agent_store.keys())}",
        )
    try:
        result = agent.run(request.query, thread_id=request.thread_id)
    except Exception as exc:
        logger.exception("Agent '%s' raised an error", agent_name)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return RunResponse(
        agent=agent_name,
        thread_id=request.thread_id,
        result=result,
    )


@app.post(
    "/agents/{agent_name}/stream",
    tags=["Agents"],
    summary="Stream an agent's response via Server-Sent Events.",
)
def stream_agent(agent_name: str, request: RunRequest) -> StreamingResponse:
    """
    Stream an agent's response as newline-delimited JSON events.

    Each event is a JSON object with a ``"content"`` field containing
    the partial message text.
    """
    agent = _agent_store.get(agent_name)
    if agent is None:
        raise HTTPException(
            status_code=404,
            detail=f"Agent '{agent_name}' not found.",
        )

    def _event_generator():
        try:
            for message in agent.stream(request.query, thread_id=request.thread_id):
                content = getattr(message, "content", str(message))
                yield json.dumps({"content": content}) + "\n"
        except Exception as exc:
            logger.exception("Streaming error for agent '%s'", agent_name)
            yield json.dumps({"error": str(exc)}) + "\n"

    return StreamingResponse(
        _event_generator(),
        media_type="application/x-ndjson",
    )


# ── Tool endpoints ─────────────────────────────────────────────────────────────

@app.get(
    "/tools",
    tags=["Tools"],
    summary="List all registered tools with their JSON Schemas.",
)
def list_tools() -> dict[str, Any]:
    """Return the name, description, and input JSON Schema for every tool."""
    return {"tools": registry.get_schemas()}


@app.post(
    "/tools/{tool_name}/invoke",
    tags=["Tools"],
    response_model=InvokeResponse,
    summary="Invoke a registered tool directly.",
)
def invoke_tool(tool_name: str, request: InvokeRequest) -> InvokeResponse:
    """
    Directly call a registered tool by name, bypassing the agent loop.

    Useful for testing tools in isolation.
    """
    try:
        result = registry.invoke(tool_name, request.args)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Tool '%s' raised an error", tool_name)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return InvokeResponse(tool=tool_name, result=result)
