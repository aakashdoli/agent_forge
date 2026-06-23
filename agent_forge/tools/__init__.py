"""
agent_forge/tools/__init__.py
------------------------------
Built-in tools package.

Import individual modules to register their tools in the global registry:

    from agent_forge.tools import text_to_sql    # registers text_to_sql tool
    from agent_forge.tools import snowflake       # registers execute_snowflake_sql tool

Or register everything at once:

    import agent_forge.tools
    agent_forge.tools.register_all()
"""

from __future__ import annotations


def register_all() -> None:
    """
    Import and register **all** built-in agent-forge tools.

    This is a convenience function.  You can also import tools selectively:

    .. code-block:: python

        from agent_forge.tools.text_to_sql import text_to_sql
        from agent_forge.tools.snowflake import execute_snowflake_sql

    .. note::
        The ``[snowflake]`` extra must be installed for
        :mod:`agent_forge.tools.snowflake` to import successfully.
    """
    from . import text_to_sql  # noqa: F401 — side-effect: registers @tool

    try:
        from . import snowflake  # noqa: F401 — side-effect: registers @tool
    except ImportError:
        import warnings

        warnings.warn(
            "snowflake-connector-python is not installed. "
            "The execute_snowflake_sql tool will not be registered. "
            "Install it with: pip install agent-forge[snowflake]",
            ImportWarning,
            stacklevel=2,
        )
