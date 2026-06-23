"""
agent_forge/agent.py
---------------------
Base LangGraph ReAct agent for agent-forge.

Usage
-----
    from agent_forge import ForgeAgent

    agent = ForgeAgent()  # uses all registered tools + Gemini by default
    response = agent.run("What is the capital of France?")
"""

from __future__ import annotations

import logging
from typing import Any, Generator, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

from .config import ForgeConfig
from .registry import registry

logger = logging.getLogger(__name__)

_DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful AI assistant. "
    "Use the available tools whenever they can help answer the user's question. "
    "Think step by step and be precise."
)


class ForgeAgent:
    """
    A LangGraph ReAct agent with plugin-style tool support.

    Parameters
    ----------
    llm : BaseChatModel, optional
        A LangChain chat model instance.  If omitted, the model defined by
        :class:`~agent_forge.config.ForgeConfig` is used (defaults to Gemini).
    tools : list[BaseTool], optional
        LangChain tools to bind to the agent.  Defaults to **all tools**
        currently registered in the global :data:`~agent_forge.registry.registry`.
    system_prompt : str
        The system / developer prompt injected at the start of every
        conversation.
    checkpointer : any
        A LangGraph checkpointer.  Defaults to an in-memory
        :class:`~langgraph.checkpoint.memory.MemorySaver`.
    config : ForgeConfig, optional
        Explicit config object.  Falls back to :meth:`ForgeConfig.from_env`.

    Examples
    --------
    **Minimal — Gemini + all registered tools:**

    .. code-block:: python

        agent = ForgeAgent()
        print(agent.run("Tell me a joke."))

    **Custom LLM + specific tools:**

    .. code-block:: python

        from langchain_openai import ChatOpenAI
        from agent_forge.tools.text_to_sql import text_to_sql

        agent = ForgeAgent(
            llm=ChatOpenAI(model="gpt-4o"),
            tools=[text_to_sql],
        )
    """

    def __init__(
        self,
        llm: Optional[BaseChatModel] = None,
        tools: Optional[list[BaseTool]] = None,
        system_prompt: str = _DEFAULT_SYSTEM_PROMPT,
        checkpointer: Any = None,
        config: Optional[ForgeConfig] = None,
    ) -> None:
        self.config = config or ForgeConfig.from_env()
        self.llm: BaseChatModel = llm or self.config.get_llm()
        self.tools: list[BaseTool] = (
            tools if tools is not None else registry.get_langchain_tools()
        )
        self.system_prompt = system_prompt
        self.checkpointer = checkpointer or MemorySaver()

        logger.info(
            "Initialising ForgeAgent | provider=%s | tools=%s",
            self.config.llm_provider.value,
            [t.name for t in self.tools],
        )

        self._graph = create_react_agent(
            model=self.llm,
            tools=self.tools,
            prompt=self.system_prompt,
            checkpointer=self.checkpointer,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def run(self, query: str, thread_id: str = "default") -> str:
        """
        Run the agent synchronously and return the final text response.

        The conversation is persisted under *thread_id* in the checkpointer,
        so multi-turn conversations work out of the box.

        Parameters
        ----------
        query : str
            The user's message.
        thread_id : str
            Conversation thread identifier (default: ``"default"``).

        Returns
        -------
        str
            The agent's final response.
        """
        config = {"configurable": {"thread_id": thread_id}}
        result = self._graph.invoke(
            {"messages": [("human", query)]},
            config=config,
        )
        messages: list[BaseMessage] = result.get("messages", [])
        return messages[-1].content if messages else ""

    def stream(
        self, query: str, thread_id: str = "default"
    ) -> Generator[BaseMessage, None, None]:
        """
        Stream agent messages as they are produced.

        Yields each :class:`~langchain_core.messages.BaseMessage` in order,
        including intermediate tool calls.

        Parameters
        ----------
        query : str
            The user's message.
        thread_id : str
            Conversation thread identifier.

        Yields
        ------
        BaseMessage
            Each message in the agent's response stream.
        """
        config = {"configurable": {"thread_id": thread_id}}
        for chunk in self._graph.stream(
            {"messages": [("human", query)]},
            config=config,
            stream_mode="values",
        ):
            messages: list[BaseMessage] = chunk.get("messages", [])
            if messages:
                yield messages[-1]

    def get_graph(self):
        """Return the underlying compiled LangGraph :class:`CompiledGraph`."""
        return self._graph

    # ── Repr ─────────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        return (
            f"ForgeAgent("
            f"provider={self.config.llm_provider.value!r}, "
            f"tools={[t.name for t in self.tools]!r}"
            f")"
        )
