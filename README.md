# agent-forge 🔨

> A Python SDK for building, registering, and deploying LangGraph-powered ReAct agents.

**agent-forge** gives you a clean, decorator-driven way to build agents with pluggable tools, expose those tools over the Model Context Protocol (MCP), convert natural language to SQL, query Snowflake, and deploy everything behind a production-ready FastAPI server — with **Google Gemini** (`gemini-2.0-flash-exp`) as the default LLM.

---

## Features

| Feature | Description |
|---|---|
| 🤖 **LangGraph ReAct Agent** | `ForgeAgent` — a stateful ReAct agent with built-in memory |
| 🔌 **Plugin Tool Registry** | `@tool` decorator — register any Python function as an agent tool |
| 🌐 **MCP Server** | Expose all registered tools via stdio **and** HTTP/SSE transports |
| 🗄️ **Text-to-SQL** | Convert natural language → SQL using your configured LLM |
| ❄️ **Snowflake Connector** | Execute SQL against Snowflake and return structured JSON results |
| 🚀 **FastAPI Deployment** | Deploy agents and tools as a REST API in one line |
| 🔄 **Multi-provider LLM** | Gemini (default), OpenAI, Anthropic — switchable via env var |

---

## Installation

### Core (Gemini provider — default)

```bash
pip install -e .
```

### With all optional extras (OpenAI, Anthropic, Snowflake)

```bash
pip install -e ".[all]"
```

### Individual extras

```bash
pip install -e ".[openai]"      # Add OpenAI support
pip install -e ".[anthropic]"   # Add Anthropic support
pip install -e ".[snowflake]"   # Add Snowflake connector
```

---

## Quick Start

### 1. Configure credentials

```bash
cp .env.example .env
# Edit .env and set your GOOGLE_API_KEY (and SNOWFLAKE_* if needed)
```

### 2. Write your first agent

```python
from dotenv import load_dotenv
load_dotenv()

from agent_forge import ForgeAgent, tool

# Register a custom tool
@tool
def get_weather(city: str, units: str = "celsius") -> str:
    """Get the current weather for a city."""
    return f"It is 22° {units} and sunny in {city}."

# Create an agent — automatically picks up all registered tools
agent = ForgeAgent()

# Run it
response = agent.run("What is the weather in Tokyo?")
print(response)
```

### 3. Run the SQL agent example

```bash
# Direct mode — runs demo queries in the terminal
python examples/sql_agent_example.py

# REST API mode — starts the FastAPI server on :8000
python examples/sql_agent_example.py --serve

# MCP server (stdio)
python examples/sql_agent_example.py --mcp

# MCP server (SSE / HTTP on :8001)
python examples/sql_agent_example.py --mcp --transport sse
```

---

## Core Concepts

### `@tool` — Registering tools

Decorate any typed Python function to add it to the global registry:

```python
from agent_forge import tool

@tool
def search_products(query: str, limit: int = 5) -> str:
    """Search the product catalog for items matching a query."""
    # your implementation
    return "Widget A, Widget B, ..."
```

- **Return type** must be `str` (tools communicate back to the agent as text).
- **Type annotations** are required — they drive Pydantic validation and JSON-Schema generation for MCP.
- The function can still be called normally: `search_products("gadgets")`.

### `ForgeAgent` — The ReAct agent

```python
from agent_forge import ForgeAgent, ForgeConfig, LLMProvider

# Default: Gemini + all registered tools + in-memory memory
agent = ForgeAgent()

# Custom: Anthropic + specific tools + custom prompt
from langchain_anthropic import ChatAnthropic
from agent_forge.tools.text_to_sql import text_to_sql

agent = ForgeAgent(
    llm=ChatAnthropic(model="claude-3-5-sonnet-20241022"),
    tools=[text_to_sql],
    system_prompt="You are a data analyst. Always think step by step.",
)

# Multi-turn conversation (thread_id persists memory)
agent.run("What were last month's total sales?", thread_id="user-42")
agent.run("Break that down by region.", thread_id="user-42")  # remembers context

# Streaming
for message in agent.stream("Summarise today's data.", thread_id="user-42"):
    print(message.content)
```

### `ForgeConfig` — LLM provider switching

```python
from agent_forge import ForgeConfig, LLMProvider

# Programmatic config
config = ForgeConfig(
    llm_provider=LLMProvider.OPENAI,
    openai_model="gpt-4o-mini",
    openai_api_key="sk-...",
)
agent = ForgeAgent(config=config)

# Or via environment variables (recommended for production)
# FORGE_LLM_PROVIDER=openai
# OPENAI_API_KEY=sk-...
```

| `FORGE_LLM_PROVIDER` | Extra required | Default model |
|---|---|---|
| `gemini` (default) | *(included)* | `gemini-2.0-flash-exp` |
| `openai` | `pip install agent-forge[openai]` | `gpt-4o` |
| `anthropic` | `pip install agent-forge[anthropic]` | `claude-3-5-sonnet-20241022` |

---

## Built-in Tools

### `text_to_sql`

Converts a natural-language query to SQL using the configured LLM.

```python
from agent_forge.tools.text_to_sql import text_to_sql

sql = text_to_sql(
    natural_language_query="What are the top 5 products by revenue?",
    table_schema="""
        CREATE TABLE sales (
            id INTEGER, product VARCHAR, amount DECIMAL, region VARCHAR
        );
    """,
)
print(sql)
# → SELECT product, SUM(amount) AS total_revenue
#   FROM sales GROUP BY product ORDER BY total_revenue DESC LIMIT 5;
```

### `execute_snowflake_sql`

Runs SQL against a Snowflake database and returns JSON results.

```python
from agent_forge.tools.snowflake import execute_snowflake_sql

results = execute_snowflake_sql(
    sql="SELECT product, SUM(amount) AS total FROM sales GROUP BY product LIMIT 5",
    database="ANALYTICS",
    schema="PUBLIC",
    warehouse="COMPUTE_WH",
)
print(results)
# → '[{"PRODUCT": "Widget A", "TOTAL": 42000.00}, ...]'
```

Required env vars:

```
SNOWFLAKE_ACCOUNT=your-org-your-account
SNOWFLAKE_USER=your-username
SNOWFLAKE_PASSWORD=your-password
```

---

## MCP Server

Expose all registered tools as MCP tools so any MCP-compatible client
(Claude Desktop, VS Code Copilot, etc.) can call them.

### stdio transport (local)

```bash
# CLI
agent-forge-mcp

# Programmatic
from agent_forge import run_mcp_server
run_mcp_server(transport="stdio")
```

**Claude Desktop config** (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "agent-forge": {
      "command": "agent-forge-mcp",
      "env": {
        "GOOGLE_API_KEY": "...",
        "SNOWFLAKE_ACCOUNT": "...",
        "SNOWFLAKE_USER": "...",
        "SNOWFLAKE_PASSWORD": "..."
      }
    }
  }
}
```

### SSE transport (HTTP)

```bash
# CLI
agent-forge-mcp --transport sse --port 8001

# Programmatic
run_mcp_server(transport="sse", host="0.0.0.0", port=8001)
```

Connect at `http://localhost:8001/sse`.

---

## FastAPI Deployment Server

```python
from dotenv import load_dotenv
load_dotenv()

# Register tools
from agent_forge.tools.text_to_sql import text_to_sql
from agent_forge.tools.snowflake import execute_snowflake_sql

from agent_forge import ForgeAgent, register_agent, fastapi_app
import uvicorn

# Build and register the agent
agent = ForgeAgent(system_prompt="You are a helpful data analyst.")
register_agent("sql-agent", agent)

# Serve
uvicorn.run(fastapi_app, host="0.0.0.0", port=8000)
```

### API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Health check |
| `GET` | `/docs` | Swagger UI |
| `GET` | `/agents` | List registered agents |
| `POST` | `/agents/{name}/run` | Run an agent (blocking) |
| `POST` | `/agents/{name}/stream` | Stream an agent's response (NDJSON) |
| `GET` | `/tools` | List all tools with JSON Schemas |
| `POST` | `/tools/{name}/invoke` | Invoke a tool directly |

### Example `curl` calls

```bash
# Run the agent
curl -X POST http://localhost:8000/agents/sql-agent/run \
     -H "Content-Type: application/json" \
     -d '{"query": "What are the top 5 products by revenue?", "thread_id": "my-session"}'

# List tools
curl http://localhost:8000/tools

# Invoke a tool directly
curl -X POST http://localhost:8000/tools/text_to_sql/invoke \
     -H "Content-Type: application/json" \
     -d '{
           "args": {
             "natural_language_query": "Count all customers",
             "table_schema": "CREATE TABLE customers (id INT, name VARCHAR);"
           }
         }'
```

---

## Project Structure

```
agent_forge/
├── pyproject.toml
├── README.md
├── .env.example
├── examples/
│   └── sql_agent_example.py   # Working end-to-end demo
└── agent_forge/
    ├── __init__.py             # Public API surface
    ├── config.py               # LLM provider config (Gemini / OpenAI / Anthropic)
    ├── registry.py             # @tool decorator + ToolRegistry singleton
    ├── agent.py                # ForgeAgent (LangGraph ReAct)
    ├── mcp_server.py           # MCP server (stdio + SSE)
    ├── tools/
    │   ├── __init__.py         # register_all() helper
    │   ├── text_to_sql.py      # NL → SQL tool
    │   └── snowflake.py        # Snowflake connector tool
    └── server/
        ├── __init__.py
        └── api.py              # FastAPI deployment server
```

---

## Environment Variables Reference

| Variable | Default | Description |
|---|---|---|
| `FORGE_LLM_PROVIDER` | `gemini` | Active LLM provider |
| `GOOGLE_API_KEY` | — | Google AI Studio key (Gemini) |
| `FORGE_GEMINI_MODEL` | `gemini-2.0-flash-exp` | Gemini model name |
| `OPENAI_API_KEY` | — | OpenAI key (optional) |
| `FORGE_OPENAI_MODEL` | `gpt-4o` | OpenAI model name |
| `ANTHROPIC_API_KEY` | — | Anthropic key (optional) |
| `FORGE_ANTHROPIC_MODEL` | `claude-3-5-sonnet-20241022` | Anthropic model name |
| `SNOWFLAKE_ACCOUNT` | — | Snowflake account identifier |
| `SNOWFLAKE_USER` | — | Snowflake username |
| `SNOWFLAKE_PASSWORD` | — | Snowflake password |
| `SNOWFLAKE_ROLE` | *(account default)* | Snowflake role |
| `SNOWFLAKE_WAREHOUSE` | *(account default)* | Default virtual warehouse |

---

## Development

```bash
# Install in editable mode with dev extras
pip install -e ".[all,dev]"

# Run tests
pytest

# Lint
ruff check agent_forge/

# Type-check
mypy agent_forge/
```

---

## License

MIT © Agent Forge Contributors
