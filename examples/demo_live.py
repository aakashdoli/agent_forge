"""
examples/demo_live.py
---------------------
Interactive live demo — shows the agent's full reasoning process:
  1. Discovers what tables exist in your Snowflake
  2. Runs a natural-language query through the full pipeline:
       User question → text_to_sql → execute_snowflake_sql → final answer
  3. Shows every tool call and intermediate step in real time

Run:
    source .venv/bin/activate
    python examples/demo_live.py
"""

from __future__ import annotations
import json, os, textwrap, time
from dotenv import load_dotenv

load_dotenv()

# ── colours ────────────────────────────────────────────────────────────────────
R   = "\033[91m"   # red
G   = "\033[92m"   # green
Y   = "\033[93m"   # yellow
B   = "\033[94m"   # blue
M   = "\033[95m"   # magenta
C   = "\033[96m"   # cyan
W   = "\033[97m"   # white bold
DIM = "\033[2m"
RST = "\033[0m"

def banner(text: str, colour: str = B) -> None:
    w = 60
    print(f"\n{colour}{'━' * w}{RST}")
    print(f"{colour}  {text}{RST}")
    print(f"{colour}{'━' * w}{RST}")

def step(icon: str, label: str, colour: str = C) -> None:
    print(f"\n{colour}{icon}  {label}{RST}")

def code_block(text: str, lang: str = "") -> None:
    print(f"{DIM}  ┌─ {lang} {'─' * max(0, 50 - len(lang))}┐{RST}")
    for line in text.strip().splitlines():
        print(f"{DIM}  │{RST}  {line}")
    print(f"{DIM}  └{'─' * 52}┘{RST}")

# ── Register tools ─────────────────────────────────────────────────────────────
from agent_forge.tools.text_to_sql import text_to_sql
from agent_forge.tools.snowflake import execute_snowflake_sql
from agent_forge import registry

# ── Step 0: discover Snowflake tables ─────────────────────────────────────────
banner("STEP 0 — Discovering your Snowflake schema", M)

SF_DB     = os.getenv("SNOWFLAKE_DATABASE", "")
SF_SCHEMA = os.getenv("SNOWFLAKE_SCHEMA", "PUBLIC")

step("🔍", "Querying INFORMATION_SCHEMA for available tables…")

# Fetch tables from information_schema
discover_sql = """
SELECT table_catalog, table_schema, table_name, table_type
FROM information_schema.tables
WHERE table_schema NOT IN ('INFORMATION_SCHEMA')
ORDER BY table_schema, table_name
LIMIT 30
"""
try:
    raw = execute_snowflake_sql(
        sql=discover_sql,
        database=SF_DB,
        db_schema=SF_SCHEMA,
    )
    tables = json.loads(raw)
    if tables:
        step("📋", f"Found {len(tables)} table(s):", G)
        for t in tables:
            db   = t.get("TABLE_CATALOG", t.get("table_catalog", ""))
            sch  = t.get("TABLE_SCHEMA",  t.get("table_schema", ""))
            name = t.get("TABLE_NAME",    t.get("table_name", ""))
            typ  = t.get("TABLE_TYPE",    t.get("table_type", ""))
            print(f"     {G}•{RST}  {db}.{sch}.{name}  {DIM}({typ}){RST}")

        # Pick the first real table for the demo
        first = tables[0]
        DEMO_TABLE = first.get("TABLE_NAME", first.get("table_name", "demo"))
        DEMO_SCHEMA = first.get("TABLE_SCHEMA", first.get("table_schema", SF_SCHEMA))
        DEMO_DB = first.get("TABLE_CATALOG", first.get("table_catalog", SF_DB))

        # Fetch its DDL for the text_to_sql prompt
        col_sql = f"""
        SELECT column_name, data_type, is_nullable
        FROM information_schema.columns
        WHERE table_name = '{DEMO_TABLE}'
          AND table_schema = '{DEMO_SCHEMA}'
        ORDER BY ordinal_position
        """
        col_raw = execute_snowflake_sql(sql=col_sql, database=DEMO_DB, db_schema=DEMO_SCHEMA)
        cols = json.loads(col_raw)
        col_defs = ",\n    ".join(
            f"{c.get('COLUMN_NAME', c.get('column_name', 'col'))} "
            f"{c.get('DATA_TYPE', c.get('data_type', 'VARCHAR'))}"
            for c in cols
        )
        SCHEMA_DDL = f"CREATE TABLE {DEMO_SCHEMA}.{DEMO_TABLE} (\n    {col_defs}\n);"
        step("📐", f"Schema for {DEMO_TABLE}:", Y)
        code_block(SCHEMA_DDL, "SQL DDL")
    else:
        step("⚠️ ", "No user tables found — demoing against INFORMATION_SCHEMA.TABLES (always exists).", Y)
        DEMO_TABLE  = "information_schema.tables"
        DEMO_SCHEMA = "INFORMATION_SCHEMA"
        DEMO_DB     = SF_DB
        SCHEMA_DDL  = """CREATE VIEW information_schema.tables (
    table_catalog VARCHAR,
    table_schema  VARCHAR,
    table_name    VARCHAR,
    table_type    VARCHAR,
    row_count     NUMBER,
    created       TIMESTAMP
);"""
except Exception as e:
    step("⚠️ ", f"Could not fetch schema ({e}) — using INFORMATION_SCHEMA.", Y)
    DEMO_TABLE  = "information_schema.tables"
    DEMO_SCHEMA = "INFORMATION_SCHEMA"
    DEMO_DB     = SF_DB
    SCHEMA_DDL  = """CREATE VIEW information_schema.tables (
    table_catalog VARCHAR,
    table_schema  VARCHAR,
    table_name    VARCHAR,
    table_type    VARCHAR,
    row_count     NUMBER,
    created       TIMESTAMP
);"""

# ── Step 1: set up the agent ───────────────────────────────────────────────────
banner("STEP 1 — Building the ForgeAgent", B)

from agent_forge import ForgeAgent, ForgeConfig

cfg = ForgeConfig.from_env()
step("🤖", f"Provider : {W}{cfg.llm_provider.value}{RST}")
step("🧠", f"Model    : {W}{cfg.gemini_model}{RST}")
step("🔧", f"Tools    : {W}{', '.join(registry.list_tool_names())}{RST}")

SYSTEM_PROMPT = f"""You are a data analyst assistant connected to a Snowflake database.

When the user asks a data question:
1. Call `text_to_sql` to convert the question to SQL.
   Always pass this table schema:
   {SCHEMA_DDL}
2. Call `execute_snowflake_sql` with:
   - sql: the generated SQL
   - database: "{DEMO_DB}"
   - db_schema: "{DEMO_SCHEMA}"
3. Summarise the results clearly for the user.

If no data question is asked, reply directly."""

agent = ForgeAgent(system_prompt=SYSTEM_PROMPT)
step("✅", "ForgeAgent ready!", G)

# ── Step 2: stream the agent with full visibility ──────────────────────────────
banner("STEP 2 — Running a live query (streaming)", B)

QUESTION = f"How many rows are in the {DEMO_TABLE} table?"

step("💬", f"User question: {W}{QUESTION}{RST}")
print()

print(f"{M}{'─' * 60}{RST}")
print(f"{M}  Agent stream (every message shown in real time){RST}")
print(f"{M}{'─' * 60}{RST}\n")

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

for i, msg in enumerate(agent.stream(QUESTION, thread_id="live-demo")):
    kind = type(msg).__name__

    if isinstance(msg, HumanMessage):
        print(f"{B}[Human]{RST}  {msg.content}")

    elif isinstance(msg, AIMessage):
        # Tool call requests
        if msg.tool_calls:
            for tc in msg.tool_calls:
                print(f"\n{Y}[Agent → Tool call]{RST}  {W}{tc['name']}{RST}")
                args_str = json.dumps(tc.get("args", {}), indent=2)
                code_block(args_str, "args")
        # Final text answer — Gemini 2.5 may return a list of content blocks
        if msg.content:
            content = msg.content
            if isinstance(content, list):
                # Extract plain text from structured blocks
                content = " ".join(
                    block.get("text", "") if isinstance(block, dict) else str(block)
                    for block in content
                ).strip()
            print(f"\n{G}[Agent → Final answer]{RST}")
            print(f"  {W}{content}{RST}")

    elif isinstance(msg, ToolMessage):
        print(f"\n{C}[Tool result]{RST}  {DIM}(from {msg.name}){RST}")
        try:
            parsed = json.loads(msg.content)
            code_block(json.dumps(parsed, indent=2), "JSON result")
        except Exception:
            short = msg.content[:300] + ("…" if len(msg.content) > 300 else "")
            code_block(short)

    time.sleep(0.05)   # small pause so output is readable

# ── Summary ────────────────────────────────────────────────────────────────────
banner("DONE — Full pipeline completed", G)
print(f"""
  {G}What just happened:{RST}

  1. {W}ForgeAgent{RST} received your natural-language question
  2. It called {W}text_to_sql{RST} → Gemini converted it to SQL
  3. It called {W}execute_snowflake_sql{RST} → ran the SQL on Snowflake
  4. It read the result and wrote a human-readable answer

  {DIM}Try the REST API next:{RST}
    python examples/sql_agent_example.py --serve
    curl -X POST http://localhost:8000/agents/sql-agent/run \\
         -H "Content-Type: application/json" \\
         -d '{{"query": "How many rows in {DEMO_TABLE}?", "thread_id": "demo"}}'
""")
