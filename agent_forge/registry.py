"""
agent_forge/registry.py
-----------------------
Plugin-style tool registry for agent-forge.

Usage
-----
    from agent_forge import tool

    @tool
    def my_tool(query: str, limit: int = 10) -> str:
        \"\"\"Search for items matching a query.\"\"\"
        ...

Tools decorated with ``@tool`` are automatically added to the global
:data:`registry` and become available to:

- :class:`~agent_forge.agent.ForgeAgent` (as LangChain ``StructuredTool`` objects)
- :mod:`~agent_forge.mcp_server` (as MCP tool specs)
- :mod:`~agent_forge.server.api` (via the ``/tools`` REST endpoint)
"""

from __future__ import annotations

import functools
import inspect
import logging
from typing import Any, Callable, Optional, get_type_hints

from langchain_core.tools import StructuredTool
from pydantic import Field, create_model

logger = logging.getLogger(__name__)


class ToolRegistry:
    """
    Singleton registry that tracks all tools registered via :func:`tool`.

    Attributes
    ----------
    _tools : dict[str, _ToolEntry]
        Mapping of tool name → internal entry dict.
    """

    _instance: Optional["ToolRegistry"] = None

    def __new__(cls) -> "ToolRegistry":
        if cls._instance is None:
            instance = super().__new__(cls)
            instance._tools: dict[str, dict[str, Any]] = {}
            cls._instance = instance
        return cls._instance

    # ── Registration ────────────────────────────────────────────────────────

    def register(self, fn: Callable) -> Callable:
        """
        Register *fn* as a tool.

        The function's type hints are used to build a Pydantic model for
        argument validation and JSON-Schema generation.  The docstring is
        used as the tool description.

        Parameters
        ----------
        fn : Callable
            The function to register.  Must have type-annotated parameters.

        Returns
        -------
        Callable
            The original function, unchanged.
        """
        name = fn.__name__
        description = (fn.__doc__ or "").strip()

        sig = inspect.signature(fn)
        try:
            hints = get_type_hints(fn)
        except Exception:
            hints = {}

        # Build a Pydantic model from the function's parameters.
        fields: dict[str, Any] = {}
        for param_name, param in sig.parameters.items():
            if param_name == "return":
                continue
            annotation = hints.get(param_name, Any)
            if param.default is inspect.Parameter.empty:
                fields[param_name] = (annotation, Field(...))
            else:
                fields[param_name] = (annotation, Field(default=param.default))

        ArgsModel = create_model(f"{name}_args", **fields)

        self._tools[name] = {
            "fn": fn,
            "name": name,
            "description": description,
            "args_model": ArgsModel,
        }
        logger.debug("Registered tool: %s", name)
        return fn

    def unregister(self, name: str) -> None:
        """Remove a tool from the registry by name."""
        self._tools.pop(name, None)

    # ── Introspection ────────────────────────────────────────────────────────

    def list_tool_names(self) -> list[str]:
        """Return the names of all registered tools."""
        return list(self._tools.keys())

    def get_schemas(self) -> list[dict[str, Any]]:
        """
        Return MCP-compatible tool spec dicts for every registered tool.

        Each dict has the shape::

            {
                "name": str,
                "description": str,
                "inputSchema": <JSON Schema dict>,
            }
        """
        schemas = []
        for entry in self._tools.values():
            schema = entry["args_model"].model_json_schema()
            schemas.append(
                {
                    "name": entry["name"],
                    "description": entry["description"],
                    "inputSchema": schema,
                }
            )
        return schemas

    def get_langchain_tools(self) -> list[StructuredTool]:
        """Return all registered tools as LangChain :class:`StructuredTool` objects."""
        tools = []
        for entry in self._tools.values():
            tools.append(
                StructuredTool.from_function(
                    func=entry["fn"],
                    name=entry["name"],
                    description=entry["description"],
                    args_schema=entry["args_model"],
                )
            )
        return tools

    # ── Invocation ───────────────────────────────────────────────────────────

    def invoke(self, name: str, args: dict[str, Any]) -> Any:
        """
        Call a registered tool by name.

        Parameters
        ----------
        name : str
            The tool name (must match the registered function name).
        args : dict
            Keyword arguments to pass to the tool function.

        Raises
        ------
        ValueError
            If no tool with that name is registered.
        """
        if name not in self._tools:
            raise ValueError(
                f"Tool '{name}' not found in registry. "
                f"Available tools: {self.list_tool_names()}"
            )
        entry = self._tools[name]
        # Validate args through the Pydantic model before calling.
        validated = entry["args_model"](**args)
        return entry["fn"](**validated.model_dump())

    # ── Dunder helpers ───────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __repr__(self) -> str:
        return f"ToolRegistry(tools={self.list_tool_names()})"


# ── Global singleton ─────────────────────────────────────────────────────────

#: The global :class:`ToolRegistry` instance used by all agent-forge components.
registry = ToolRegistry()


# ── Public decorator ──────────────────────────────────────────────────────────


def tool(fn: Callable) -> Callable:
    """
    Register *fn* as an agent tool in the global :data:`registry`.

    The decorated function is returned unchanged so it can still be called
    directly as a normal Python function.

    Example
    -------
    ::

        from agent_forge import tool

        @tool
        def get_weather(city: str, units: str = "celsius") -> str:
            \"\"\"Retrieve the current weather for a given city.\"\"\"
            ...  # your implementation
    """
    registry.register(fn)

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        return fn(*args, **kwargs)

    return wrapper
