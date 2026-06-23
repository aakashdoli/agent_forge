"""
agent_forge/tools/text_to_sql.py
---------------------------------
Built-in text-to-SQL tool.

Converts a natural-language query into a SQL statement using the active LLM
provider (Gemini by default).  The tool is registered automatically in the
global :data:`~agent_forge.registry.registry` when this module is imported.

Usage
-----
    # Register by importing (required before creating a ForgeAgent):
    from agent_forge.tools.text_to_sql import text_to_sql

    # Direct call:
    sql = text_to_sql(
        natural_language_query="Show the top 5 customers by revenue",
        table_schema=\"\"\"
            CREATE TABLE customers (
                id INTEGER PRIMARY KEY,
                name VARCHAR(255),
                revenue DECIMAL(12,2),
                region VARCHAR(50)
            );
        \"\"\",
    )
    print(sql)
    # → SELECT name, revenue FROM customers ORDER BY revenue DESC LIMIT 5;
"""

from __future__ import annotations

import logging
import textwrap

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from agent_forge.config import ForgeConfig
from agent_forge.registry import tool

logger = logging.getLogger(__name__)

# ── Prompt ────────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = textwrap.dedent(
    """\
    You are an expert SQL engineer.  Your sole job is to convert a natural
    language question into a correct, optimised SQL query based on the
    provided database schema.

    Rules
    -----
    • Return ONLY the raw SQL statement — no markdown fences, no explanations.
    • Use standard ANSI SQL unless the schema dialect is specified.
    • Alias columns for readability where appropriate.
    • Always add a LIMIT clause when the user asks for "top N" or the result
      set could be unbounded, unless an explicit count is already stated.
    • Do NOT invent columns or tables that are not in the schema.
    """
)

_HUMAN_PROMPT = textwrap.dedent(
    """\
    Database Schema:
    {schema}

    Question:
    {query}

    SQL:
    """
)

_sql_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", _SYSTEM_PROMPT),
        ("human", _HUMAN_PROMPT),
    ]
)


# ── Tool definition ───────────────────────────────────────────────────────────

@tool
def text_to_sql(natural_language_query: str, table_schema: str) -> str:
    """
    Convert a natural language question into a SQL query using an LLM.

    Parameters
    ----------
    natural_language_query : str
        The user's question in plain English, e.g.
        "What are the top 5 products by total sales amount?"
    table_schema : str
        DDL string describing the target table(s), e.g.:
        ``CREATE TABLE sales (id INT, product VARCHAR, amount DECIMAL, ...);``

    Returns
    -------
    str
        A SQL query string ready to be executed against the target database.

    Notes
    -----
    The LLM provider and model are read from :class:`~agent_forge.config.ForgeConfig`
    (env-var driven).  By default this uses Google Gemini (``gemini-2.0-flash-exp``).
    Switch providers by setting the ``FORGE_LLM_PROVIDER`` env var.
    """
    config = ForgeConfig.from_env()
    llm = config.get_llm()

    chain = _sql_prompt | llm | StrOutputParser()

    logger.debug(
        "text_to_sql | provider=%s | query=%r",
        config.llm_provider.value,
        natural_language_query,
    )

    sql = chain.invoke(
        {
            "schema": table_schema.strip(),
            "query": natural_language_query.strip(),
        }
    )

    # Strip any accidental markdown fences the model might include.
    sql = sql.strip()
    for fence in ("```sql", "```SQL", "```"):
        if sql.startswith(fence):
            sql = sql[len(fence):].strip()
    if sql.endswith("```"):
        sql = sql[:-3].strip()

    logger.debug("text_to_sql | generated SQL: %s", sql)
    return sql
