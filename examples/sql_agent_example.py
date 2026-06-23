"""
examples/sql_agent_example.py
==============================
Working example: Natural-language SQL agent powered by agent-forge.

This example demonstrates two usage modes:

Mode 1 — Direct (default):
    python examples/sql_agent_example.py

    Runs the agent in the terminal.  The agent converts a natural-language
    question to SQL using text_to_sql, then executes it against Snowflake
    using execute_snowflake_sql.

Mode 2 — REST API server:
    python examples/sql_agent_example.py --serve

    Deploys the agent behind a FastAPI server on http://localhost:8000.
    Try it:
        curl -X POST http://localhost:8000/agents/sql-agent/run \\
             -H "Content-Type: application/json" \\
             -d '{"query": "Show top 5 products by revenue", "thread_id": "demo"}'

Mode 3 — MCP server (stdio):
    python examples/sql_agent_example.py --mcp

Mode 4 — MCP server (SSE / HTTP):
    python examples/sql_agent_example.py --mcp --transport sse

Prerequisites
-------------
1.  Install agent-forge with all extras:
        pip install -e ".[all]"

2.  Copy .env.example → .env and fill in your credentials:
        GOOGLE_API_KEY=...
        SNOWFLAKE_ACCOUNT=...
        SNOWFLAKE_USER=...
        SNOWFLAKE_PASSWORD=...
        SNOWFLAKE_WAREHOUSE=...

3.  (Optional) Switch the LLM provider:
        FORGE_LLM_PROVIDER=openai  OPENAI_API_KEY=...
        FORGE_LLM_PROVIDER=anthropic  ANTHROPIC_API_KEY=...
"""

from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv

# Load environment variables from .env (if present)
load_dotenv()

# ── Register built-in tools ────────────────────────────────────────────────────
# Importing the modules is what triggers the @tool decorator and adds them to
# the global registry.  Only import what you need.
from agent_forge.tools.text_to_sql import text_to_sql  # noqa: F401, E402
from agent_forge.tools.snowflake import execute_snowflake_sql  # noqa: F401, E402

from agent_forge import ForgeAgent, register_agent, fastapi_app  # noqa: E402

# ── Example table schema ───────────────────────────────────────────────────────
# In a real application you would fetch this from your Snowflake information
# schema or store it in a config file.

EXAMPLE_SCHEMA = """
CREATE TABLE sales (
    id          INTEGER       NOT NULL PRIMARY KEY,
    product     VARCHAR(255)  NOT NULL,
    category    VARCHAR(100),
    amount      DECIMAL(12,2) NOT NULL,
    quantity    INTEGER       NOT NULL DEFAULT 1,
    region      VARCHAR(100),
    sale_date   DATE          NOT NULL,
    salesperson VARCHAR(255)
);

CREATE TABLE customers (
    id          INTEGER       NOT NULL PRIMARY KEY,
    name        VARCHAR(255)  NOT NULL,
    email       VARCHAR(255),
    country     VARCHAR(100),
    created_at  TIMESTAMP     NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""

# ── System prompt ─────────────────────────────────────────────────────────────
SQL_AGENT_PROMPT = f"""\
You are an expert data analyst assistant with access to a Snowflake data warehouse.

When the user asks a data question:
1. Use the `text_to_sql` tool to convert their question into SQL.
   Always pass the following table schema:

{EXAMPLE_SCHEMA}

2. Use the `execute_snowflake_sql` tool to run the generated SQL against
   the database (database="ANALYTICS", db_schema="PUBLIC").

3. Interpret the results and give the user a clear, concise answer.

If the user asks something that does not require data, answer directly.
"""

# ── Build the agent ────────────────────────────────────────────────────────────
agent = ForgeAgent(system_prompt=SQL_AGENT_PROMPT)


# ── Demo questions ─────────────────────────────────────────────────────────────
DEMO_QUESTIONS = [
    "What are the top 5 products by total sales amount?",
    "How many unique customers do we have per country?",
    "What is the average order value per region this year?",
]


def run_demo() -> None:
    """Run a few demo questions directly against the agent."""
    print("\n" + "=" * 60)
    print("  agent-forge  |  SQL Agent Demo")
    print("=" * 60)
    print(f"  Agent: {agent}")
    print("=" * 60 + "\n")

    for i, question in enumerate(DEMO_QUESTIONS, 1):
        print(f"[Q{i}] {question}")
        print("-" * 50)
        # Each question uses a unique thread_id so conversations are isolated.
        answer = agent.run(question, thread_id=f"demo-{i}")
        print(answer)
        print()


def run_api_server() -> None:
    """Deploy the agent as a FastAPI REST service."""
    import uvicorn

    register_agent("sql-agent", agent)

    print("\n" + "=" * 60)
    print("  agent-forge  |  REST API server")
    print("=" * 60)
    print("  Swagger UI : http://localhost:8000/docs")
    print("  Agents     : http://localhost:8000/agents")
    print("  Tools      : http://localhost:8000/tools")
    print("=" * 60 + "\n")

    uvicorn.run(fastapi_app, host="0.0.0.0", port=8000, log_level="info")


def run_mcp(transport: str) -> None:
    """Start the MCP server (stdio or SSE)."""
    from agent_forge import run_mcp_server

    print(f"\n[agent-forge] Starting MCP server [transport={transport}]")
    run_mcp_server(transport=transport, host="0.0.0.0", port=8001)


# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="agent-forge SQL agent example",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--serve",
        action="store_true",
        help="Deploy the agent as a FastAPI REST API server.",
    )
    mode.add_argument(
        "--mcp",
        action="store_true",
        help="Start an MCP server exposing the registered tools.",
    )
    parser.add_argument(
        "--transport",
        choices=["stdio", "sse"],
        default="stdio",
        help="MCP transport (only used with --mcp). Default: stdio.",
    )

    args = parser.parse_args()

    if args.serve:
        run_api_server()
    elif args.mcp:
        run_mcp(transport=args.transport)
    else:
        run_demo()


if __name__ == "__main__":
    main()
