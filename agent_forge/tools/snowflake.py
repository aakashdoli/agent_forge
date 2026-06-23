"""
agent_forge/tools/snowflake.py
-------------------------------
Built-in Snowflake connector tool.

Executes a SQL string against a Snowflake database and returns the results
as a JSON array of row dicts.  The tool is registered automatically in the
global :data:`~agent_forge.registry.registry` when this module is imported.

Required environment variables
-------------------------------
    SNOWFLAKE_ACCOUNT   — e.g. ``myorg-myaccount``
    SNOWFLAKE_USER      — Snowflake username
    SNOWFLAKE_PASSWORD  — Snowflake password

Optional environment variables
-------------------------------
    SNOWFLAKE_ROLE      — Snowflake role (default: empty string → account default)
    SNOWFLAKE_WAREHOUSE — default warehouse (can be overridden per call)

Install extras
--------------
    pip install agent-forge[snowflake]
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from agent_forge.registry import tool

logger = logging.getLogger(__name__)


def _get_connection(
    database: str,
    schema: str,
    warehouse: str,
) -> Any:
    """
    Open and return a raw Snowflake connection.

    Credentials are read from environment variables so they are never
    hardcoded or passed through the LLM.
    """
    try:
        import snowflake.connector
    except ImportError as exc:
        raise ImportError(
            "snowflake-connector-python is required to use the Snowflake tool. "
            "Install it with: pip install agent-forge[snowflake]"
        ) from exc

    account = os.environ.get("SNOWFLAKE_ACCOUNT", "")
    user = os.environ.get("SNOWFLAKE_USER", "")
    password = os.environ.get("SNOWFLAKE_PASSWORD", "")
    role = os.environ.get("SNOWFLAKE_ROLE", "")
    env_warehouse = os.environ.get("SNOWFLAKE_WAREHOUSE", "")

    if not account or not user or not password:
        raise EnvironmentError(
            "Missing required Snowflake credentials. "
            "Set SNOWFLAKE_ACCOUNT, SNOWFLAKE_USER, and SNOWFLAKE_PASSWORD."
        )

    connect_kwargs: dict[str, Any] = {
        "account": account,
        "user": user,
        "password": password,
        "database": database,
        "schema": schema,
        "warehouse": warehouse or env_warehouse,
    }
    if role:
        connect_kwargs["role"] = role

    return snowflake.connector.connect(**connect_kwargs)


# ── Tool definition ───────────────────────────────────────────────────────────

@tool
def execute_snowflake_sql(
    sql: str,
    database: str,
    db_schema: str = "PUBLIC",
    warehouse: str = "",
) -> str:
    """
    Execute a SQL query against a Snowflake database and return the results.

    Parameters
    ----------
    sql : str
        The SQL statement to execute.  Typically the output of
        :func:`~agent_forge.tools.text_to_sql.text_to_sql`.
    database : str
        The Snowflake database to query against.
    db_schema : str
        The schema within *database* (default: ``"PUBLIC"``).
    warehouse : str
        The Snowflake virtual warehouse to use.  Falls back to the
        ``SNOWFLAKE_WAREHOUSE`` env var, then the account default.

    Returns
    -------
    str
        A JSON-encoded list of row dictionaries, e.g.::

            '[{"PRODUCT": "Widget A", "TOTAL": 42000.00}, ...]'

        Returns ``"[]"`` when the query produces no rows.

    Notes
    -----
    Credentials (account, user, password) are read exclusively from
    environment variables — they are never passed as tool arguments.
    """
    logger.info(
        "execute_snowflake_sql | db=%s schema=%s | sql=%r",
        database,
        db_schema,
        sql[:120],
    )

    conn = _get_connection(database=database, schema=db_schema, warehouse=warehouse)
    try:
        import snowflake.connector

        cursor = conn.cursor(snowflake.connector.DictCursor)
        cursor.execute(sql)
        rows: list[dict[str, Any]] = cursor.fetchall()
        result = json.dumps(rows, default=str, indent=2)
        logger.debug("execute_snowflake_sql | returned %d rows", len(rows))
        return result
    finally:
        conn.close()
