"""
agent_forge/config.py
---------------------
LLM provider configuration for agent-forge.

Default provider: Google Gemini (gemini-2.0-flash-exp).
Optional providers: OpenAI, Anthropic — switchable via FORGE_LLM_PROVIDER env var.
"""

from __future__ import annotations

import os
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class LLMProvider(str, Enum):
    """Supported LLM backend providers."""

    GEMINI = "gemini"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"


class ForgeConfig(BaseModel):
    """
    Central configuration object for agent-forge.

    All fields can be overridden programmatically or sourced from environment
    variables via :meth:`from_env`.

    Environment variables
    ---------------------
    FORGE_LLM_PROVIDER       : "gemini" | "openai" | "anthropic"  (default: gemini)

    # Gemini
    GOOGLE_API_KEY           : Google AI Studio / Vertex API key
    FORGE_GEMINI_MODEL       : model name              (default: gemini-2.0-flash-exp)

    # OpenAI  (optional — requires: pip install agent-forge[openai])
    OPENAI_API_KEY           : OpenAI secret key
    FORGE_OPENAI_MODEL       : model name              (default: gpt-4o)

    # Anthropic  (optional — requires: pip install agent-forge[anthropic])
    ANTHROPIC_API_KEY        : Anthropic secret key
    FORGE_ANTHROPIC_MODEL    : model name              (default: claude-3-5-sonnet-20241022)
    """

    # ── provider selection ──────────────────────────────────────────────────
    llm_provider: LLMProvider = Field(
        default=LLMProvider.GEMINI,
        description="Active LLM backend.",
    )

    # ── Gemini ──────────────────────────────────────────────────────────────
    gemini_model: str = Field(
        default="models/gemini-2.5-flash",
        description="Google Gemini model name. Must include the 'models/' prefix, e.g. 'models/gemini-2.5-flash'.",
    )
    gemini_api_key: Optional[str] = Field(
        default=None,
        description="Google AI Studio API key (GOOGLE_API_KEY).",
    )

    # ── OpenAI (optional) ───────────────────────────────────────────────────
    openai_model: str = Field(
        default="gpt-4o",
        description="OpenAI model name.",
    )
    openai_api_key: Optional[str] = Field(
        default=None,
        description="OpenAI secret key (OPENAI_API_KEY).",
    )

    # ── Anthropic (optional) ────────────────────────────────────────────────
    anthropic_model: str = Field(
        default="claude-3-5-sonnet-20241022",
        description="Anthropic Claude model name.",
    )
    anthropic_api_key: Optional[str] = Field(
        default=None,
        description="Anthropic API key (ANTHROPIC_API_KEY).",
    )

    # ────────────────────────────────────────────────────────────────────────

    @classmethod
    def from_env(cls) -> "ForgeConfig":
        """Construct a :class:`ForgeConfig` from environment variables."""
        return cls(
            llm_provider=LLMProvider(
                os.getenv("FORGE_LLM_PROVIDER", LLMProvider.GEMINI.value)
            ),
            # Gemini
            gemini_model=os.getenv("FORGE_GEMINI_MODEL", "models/gemini-2.5-flash"),
            gemini_api_key=os.getenv("GOOGLE_API_KEY"),
            # OpenAI
            openai_model=os.getenv("FORGE_OPENAI_MODEL", "gpt-4o"),
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            # Anthropic
            anthropic_model=os.getenv(
                "FORGE_ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022"
            ),
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
        )

    def get_llm(self) -> Any:
        """
        Instantiate and return a LangChain chat model for the configured provider.

        Raises
        ------
        ImportError
            If the provider's optional dependency is not installed.
        ValueError
            If an unknown provider is configured.
        """
        if self.llm_provider == LLMProvider.GEMINI:
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI
            except ImportError as exc:
                raise ImportError(
                    "langchain-google-genai is required for the Gemini provider. "
                    "It is included in the default installation."
                ) from exc

            kwargs: dict[str, Any] = {"model": self.gemini_model}
            if self.gemini_api_key:
                kwargs["google_api_key"] = self.gemini_api_key
            return ChatGoogleGenerativeAI(**kwargs)

        elif self.llm_provider == LLMProvider.OPENAI:
            try:
                from langchain_openai import ChatOpenAI
            except ImportError as exc:
                raise ImportError(
                    "langchain-openai is required for the OpenAI provider. "
                    "Install it with: pip install agent-forge[openai]"
                ) from exc

            kwargs = {"model": self.openai_model}
            if self.openai_api_key:
                kwargs["api_key"] = self.openai_api_key
            return ChatOpenAI(**kwargs)

        elif self.llm_provider == LLMProvider.ANTHROPIC:
            try:
                from langchain_anthropic import ChatAnthropic
            except ImportError as exc:
                raise ImportError(
                    "langchain-anthropic is required for the Anthropic provider. "
                    "Install it with: pip install agent-forge[anthropic]"
                ) from exc

            kwargs = {"model": self.anthropic_model}
            if self.anthropic_api_key:
                kwargs["api_key"] = self.anthropic_api_key
            return ChatAnthropic(**kwargs)

        else:
            raise ValueError(
                f"Unknown LLM provider: {self.llm_provider!r}. "
                f"Valid options: {[p.value for p in LLMProvider]}"
            )
