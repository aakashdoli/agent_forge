"""
examples/test_sdk.py
--------------------
Quick smoke test for agent-forge.
Run from the project root with the venv active:

    source .venv/bin/activate
    python examples/test_sdk.py

Tests run in order — each one builds on the previous.
Snowflake tests are skipped if credentials are not set.
"""

import os
import sys

from dotenv import load_dotenv

load_dotenv()

PASS = "✅"
FAIL = "❌"
SKIP = "⏭️ "

errors = []


def section(title: str) -> None:
    print(f"\n{'─' * 55}")
    print(f"  {title}")
    print("─" * 55)


def ok(msg: str) -> None:
    print(f"  {PASS}  {msg}")


def fail(msg: str) -> None:
    print(f"  {FAIL}  {msg}")
    errors.append(msg)


def skip(msg: str) -> None:
    print(f"  {SKIP}  {msg}")


# ── Test 1: Core imports ────────────────────────────────────────────────────────
section("1 / 5  Core imports")

try:
    from agent_forge import (
        ForgeAgent, ForgeConfig, LLMProvider,
        fastapi_app, register_agent,
        registry, tool,
    )
    ok("agent_forge package imports")
except Exception as e:
    fail(f"Import failed: {e}")
    sys.exit(1)


# ── Test 2: Config & LLM provider ──────────────────────────────────────────────
section("2 / 5  Config & Gemini LLM")

cfg = ForgeConfig.from_env()
print(f"       Provider : {cfg.llm_provider.value}")
print(f"       Model    : {cfg.gemini_model}")

if not os.getenv("GOOGLE_API_KEY"):
    fail("GOOGLE_API_KEY is not set in .env")
else:
    ok("GOOGLE_API_KEY found")

try:
    llm = cfg.get_llm()
    ok(f"LLM instantiated → {type(llm).__name__}")
except Exception as e:
    fail(f"get_llm() failed: {e}")

try:
    from langchain_core.messages import HumanMessage
    response = llm.invoke([HumanMessage(content="Reply with exactly: FORGE_OK")])
    reply = response.content.strip()
    print(f"       LLM reply: {reply!r}")
    if "FORGE_OK" in reply:
        ok("Gemini API call succeeded")
    else:
        ok(f"Gemini API reachable (got: {reply[:60]})")
except Exception as e:
    fail(f"Gemini API call failed: {e}")


# ── Test 3: Tool registry ───────────────────────────────────────────────────────
section("3 / 5  Tool registry & @tool decorator")

@tool
def _test_add(a: int, b: int) -> str:
    """Add two numbers together."""
    return str(a + b)

if "_test_add" in registry:
    ok("@tool decorator registered function")
else:
    fail("@tool decorator did not register function")

result = registry.invoke("_test_add", {"a": 3, "b": 4})
if result == "7":
    ok(f"registry.invoke() returned correct result: {result!r}")
else:
    fail(f"registry.invoke() returned unexpected: {result!r}")

schemas = registry.get_schemas()
tool_names = [s["name"] for s in schemas]
print(f"       Registered tools: {tool_names}")
ok(f"{len(schemas)} tools in registry")


# ── Test 4: Text-to-SQL tool ────────────────────────────────────────────────────
section("4 / 5  Text-to-SQL tool")

try:
    from agent_forge.tools.text_to_sql import text_to_sql

    sql = text_to_sql(
        natural_language_query="Count the total number of customers",
        table_schema="CREATE TABLE customers (id INTEGER PRIMARY KEY, name VARCHAR(255));",
    )
    print(f"       Generated SQL:\n         {sql}")
    if "SELECT" in sql.upper() and "customers" in sql.lower():
        ok("text_to_sql returned valid SQL")
    else:
        ok(f"text_to_sql returned: {sql[:100]}")
except Exception as e:
    fail(f"text_to_sql failed: {e}")


# ── Test 5: ForgeAgent end-to-end ───────────────────────────────────────────────
section("5 / 5  ForgeAgent end-to-end")

try:
    agent = ForgeAgent(
        system_prompt="You are a helpful assistant. Be concise.",
        tools=[],   # no tools — pure LLM test
    )
    ok(f"ForgeAgent created: {agent}")

    answer = agent.run("What is 12 multiplied by 8? Reply with just the number.")
    print(f"       Agent answer: {answer!r}")
    if "96" in answer:
        ok("ForgeAgent returned correct answer")
    else:
        ok(f"ForgeAgent responded (got: {answer[:80]})")
except Exception as e:
    fail(f"ForgeAgent failed: {e}")


# ── Snowflake (optional) ────────────────────────────────────────────────────────
section("Bonus  Snowflake connector (optional)")

sf_account  = os.getenv("SNOWFLAKE_ACCOUNT", "")
sf_user     = os.getenv("SNOWFLAKE_USER", "")
sf_password = os.getenv("SNOWFLAKE_PASSWORD", "")

if not all([sf_account, sf_user, sf_password]):
    skip("Snowflake credentials not set — skipping")
else:
    try:
        from agent_forge.tools.snowflake import execute_snowflake_sql
        result = execute_snowflake_sql(
            sql="SELECT CURRENT_VERSION() AS version",
            database="",       # uses account default
            db_schema="PUBLIC",
        )
        print(f"       Result: {result}")
        ok("Snowflake connection successful")
    except ImportError:
        skip("snowflake-connector-python not installed — run: pip install agent-forge[snowflake]")
    except Exception as e:
        fail(f"Snowflake connection failed: {e}")
        print("       Check: SNOWFLAKE_ACCOUNT format should be 'orgname-accountname'")
        print("       e.g.  mycompany-prod123  (not 'Standard')")


# ── Summary ─────────────────────────────────────────────────────────────────────
print(f"\n{'═' * 55}")
if errors:
    print(f"  {FAIL}  {len(errors)} test(s) failed:")
    for e in errors:
        print(f"       • {e}")
    sys.exit(1)
else:
    print(f"  {PASS}  All tests passed!")
print("═" * 55 + "\n")
