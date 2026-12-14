"""
tools.py
--------
Defines the agent's tools: implementations + their JSON schemas (the
"function calling" contract an LLM provider needs in order to decide when
and how to call them).

Each tool is a plain Python function. TOOL_SCHEMAS is the list passed to
the LLM API's `tools` parameter so the model knows what's available, what
arguments each tool takes, and what each one does.

Four tool categories on purpose, to cover "external tools" broadly:
  1. CSV data analysis (pandas)         -> load_csv, get_csv_schema,
                                            get_summary_stats, filter_and_aggregate
  2. A local database (SQLite)          -> query_database
  3. An external API / the web          -> search_web
  4. Safe computation                   -> calculate
"""

import ast
import json
import math
import operator
import sqlite3

import pandas as pd

# ---------------------------------------------------------------------
# Tool group 1: CSV data analysis
# ---------------------------------------------------------------------
# NOTE: a module-level cache is fine for this single-user CLI demo. A
# multi-user service would keep this per-session (e.g. keyed by a session
# id) instead of a shared global.
_DATAFRAME_CACHE = {}


def load_csv(path: str) -> str:
    """Loads a CSV file into memory so the other data-analysis tools can use it."""
    df = pd.read_csv(path)
    _DATAFRAME_CACHE["df"] = df
    _DATAFRAME_CACHE["path"] = path
    return f"Loaded '{path}': {len(df)} rows, columns = {list(df.columns)}"


def get_csv_schema() -> str:
    """Returns the column names and data types of the currently loaded CSV."""
    df = _require_df()
    schema = {col: str(dtype) for col, dtype in df.dtypes.items()}
    return json.dumps(schema, indent=2)


def get_summary_stats(column: str = "") -> str:
    """Returns descriptive statistics (count, mean, std, min, max, etc.) for a column, or all columns if none is given."""
    df = _require_df()
    if column:
        if column not in df.columns:
            return f"Error: column '{column}' not found. Available: {list(df.columns)}"
        return df[column].describe().to_string()
    return df.describe(include="all").to_string()


def filter_and_aggregate(filter_expr: str = "", group_by: str = "",
                          agg_column: str = "", agg_func: str = "mean") -> str:
    """
    Filters CSV rows with a pandas query expression, then optionally groups
    by a column and aggregates another column.

    filter_expr: pandas .query() expression, e.g. "region == 'West' and sales > 100".
                 Empty string = no filter (use all rows).
    group_by:    column to group by. Empty string = no grouping.
    agg_column:  column to aggregate (used when group_by is set).
    agg_func:    one of mean, sum, count, min, max, median.
    """
    df = _require_df()
    try:
        working = df.query(filter_expr) if filter_expr else df
    except Exception as e:
        return f"Error in filter_expr: {e}"

    if group_by:
        if group_by not in working.columns:
            return f"Error: group_by column '{group_by}' not found."
        if agg_func not in {"mean", "sum", "count", "min", "max", "median"}:
            return f"Error: unsupported agg_func '{agg_func}'."
        if agg_column and agg_column not in working.columns:
            return f"Error: agg_column '{agg_column}' not found."

        grouped = working.groupby(group_by)
        result = grouped[agg_column].agg(agg_func) if agg_column else grouped.size()
        return result.to_string()

    return f"{len(working)} matching rows.\n\n{working.head(20).to_string()}"


def _require_df() -> pd.DataFrame:
    if "df" not in _DATAFRAME_CACHE:
        raise RuntimeError("No CSV loaded yet. Call load_csv first.")
    return _DATAFRAME_CACHE["df"]


# ---------------------------------------------------------------------
# Tool group 2: read-only SQL database queries
# ---------------------------------------------------------------------
def query_database(sql: str, db_path: str = "data/knowledge.db") -> str:
    """
    Runs a READ-ONLY SQL query (SELECT only) against a local SQLite database
    and returns the results as text. Any non-SELECT statement is rejected,
    since an LLM-generated query should never be trusted to mutate data.
    """
    normalized = sql.strip().lower()
    if not normalized.startswith("select"):
        return "Error: only SELECT queries are allowed through this tool."

    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.execute(sql)
        columns = [d[0] for d in cursor.description]
        rows = cursor.fetchall()
        conn.close()
    except Exception as e:
        return f"SQL error: {e}"

    if not rows:
        return "Query returned no rows."

    lines = [" | ".join(columns)]
    for row in rows[:50]:
        lines.append(" | ".join(str(v) for v in row))
    if len(rows) > 50:
        lines.append(f"... ({len(rows) - 50} more rows truncated)")
    return "\n".join(lines)


# ---------------------------------------------------------------------
# Tool group 3: web search (external API, no key required)
# ---------------------------------------------------------------------
def search_web(query: str, max_results: int = 5) -> str:
    """
    Searches the web and returns a short list of titles + snippets + URLs.
    Uses the 'ddgs' (DuckDuckGo Search) package, which needs no API key --
    swap this out for Bing/Serper/Tavily/etc. if you have a key and want
    higher-quality results.
    """
    try:
        from ddgs import DDGS
    except ImportError:
        return "Error: install the 'ddgs' package (`pip install ddgs`) to enable web search."

    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
    except Exception as e:
        return f"Web search failed: {e}"

    if not results:
        return "No results found."

    lines = []
    for i, r in enumerate(results, 1):
        lines.append(f"{i}. {r.get('title', '')}\n   {r.get('body', '')}\n   {r.get('href', '')}")
    return "\n".join(lines)


# ---------------------------------------------------------------------
# Tool group 4: a safe calculator (AST-based -- never calls eval() on
# arbitrary code, since the input can come from an LLM's generated text)
# ---------------------------------------------------------------------
_ALLOWED_OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub,
    ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Pow: operator.pow, ast.USub: operator.neg,
    ast.Mod: operator.mod,
}
_ALLOWED_FUNCS = {"sqrt": math.sqrt, "abs": abs, "round": round,
                   "min": min, "max": max, "log": math.log}


def calculate(expression: str) -> str:
    """Safely evaluates a basic arithmetic expression, e.g. '(120 - 95) / 95 * 100'."""
    try:
        return str(_safe_eval(ast.parse(expression, mode="eval").body))
    except Exception as e:
        return f"Error evaluating expression: {e}"


def _safe_eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPERATORS:
        return _ALLOWED_OPERATORS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPERATORS:
        return _ALLOWED_OPERATORS[type(node.op)](_safe_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _ALLOWED_FUNCS:
        args = [_safe_eval(a) for a in node.args]
        return _ALLOWED_FUNCS[node.func.id](*args)
    raise ValueError(f"Unsupported expression element: {ast.dump(node)}")


# ---------------------------------------------------------------------
# Registry: name -> callable, plus the JSON schemas handed to the LLM API
# ---------------------------------------------------------------------
TOOL_FUNCTIONS = {
    "load_csv": load_csv,
    "get_csv_schema": get_csv_schema,
    "get_summary_stats": get_summary_stats,
    "filter_and_aggregate": filter_and_aggregate,
    "query_database": query_database,
    "search_web": search_web,
    "calculate": calculate,
}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "load_csv",
            "description": "Load a CSV file into memory so other data-analysis tools can use it.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Path to the CSV file."}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_csv_schema",
            "description": "Get the column names and data types of the currently loaded CSV.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_summary_stats",
            "description": "Get descriptive statistics (mean, std, min, max, etc.) for a column, or the whole CSV if no column is given.",
            "parameters": {
                "type": "object",
                "properties": {"column": {"type": "string", "description": "Column name. Omit for all columns."}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "filter_and_aggregate",
            "description": "Filter CSV rows with a pandas query expression, then optionally group by a column and aggregate another.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filter_expr": {"type": "string", "description": "Pandas .query() expression, e.g. \"region == 'West' and sales > 100\". Empty string = no filter."},
                    "group_by": {"type": "string", "description": "Column to group by. Empty string = no grouping."},
                    "agg_column": {"type": "string", "description": "Column to aggregate (required if group_by is set)."},
                    "agg_func": {"type": "string", "enum": ["mean", "sum", "count", "min", "max", "median"], "description": "Aggregation function."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_database",
            "description": "Run a read-only SQL SELECT query against the local SQLite knowledge database.",
            "parameters": {
                "type": "object",
                "properties": {"sql": {"type": "string", "description": "A SELECT SQL query."}},
                "required": ["sql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search the web for current information not available in local data.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query."},
                    "max_results": {"type": "integer", "description": "Number of results to return (default 5)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Safely evaluate a basic arithmetic expression, e.g. '(120 - 95) / 95 * 100'.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "Arithmetic expression."}},
                "required": ["expression"],
            },
        },
    },
]
