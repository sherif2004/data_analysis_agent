"""
agents/sql_agent.py
--------------------
Converts a Planner plan into a DuckDB-compatible SQL query.

Architecture note:
    The SQL Agent generates SQL via OpenRouter LLM output and validates the
    result before execution.

    All generated SQL is validated against the schema before execution.
    Column names are checked to prevent accidental invalid queries.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Optional import — openai SDK (used for OpenRouter)
# ---------------------------------------------------------------------------

try:
    from openai import OpenAI
    _OPENROUTER_AVAILABLE = True
except ImportError:
    _OPENROUTER_AVAILABLE = False


# ---------------------------------------------------------------------------
# SQL templates
# ---------------------------------------------------------------------------

def _groupby_sql(plan: Dict, path: str) -> str:
    group_by = plan.get("group_by", [])
    if isinstance(group_by, str):
        group_by = [group_by]
    agg_col = plan.get("agg_column", "")
    agg_fn  = plan.get("agg_function", "SUM").upper()
    top_n   = int(plan.get("top_n", 10))
    order   = "ASC" if plan.get("sort_order", "desc") == "asc" else "DESC"

    group_str = ", ".join(f'"{c}"' for c in group_by)
    metric_alias = "count_rows" if agg_fn == "COUNT" and not agg_col else f"{agg_fn.lower()}_{agg_col}"
    metric_expr = "COUNT(*)" if agg_fn == "COUNT" and not agg_col else f'{agg_fn}("{agg_col}")'
    return (
        f'SELECT {group_str}, {metric_expr} AS "{metric_alias}"\n'
        f"FROM '{path}'\n"
        f"GROUP BY {group_str}\n"
        f'ORDER BY "{metric_alias}" {order}\n'
        f"LIMIT {top_n}"
    )


def _sort_sql(plan: Dict, path: str) -> str:
    sort_by = plan.get("sort_by") or plan.get("agg_column", "")
    order   = "ASC" if plan.get("sort_order", "desc") == "asc" else "DESC"
    top_n   = int(plan.get("top_n", 50))
    return (
        f"SELECT *\nFROM '{path}'\n"
        f'ORDER BY "{sort_by}" {order}\nLIMIT {top_n}'
    )


def _filter_sql(plan: Dict, path: str) -> str:
    conditions = plan.get("filter_conditions", [])
    top_n  = int(plan.get("top_n", 1000))
    op_map = {"==": "=", "=": "=", "!=": "<>", ">": ">", ">=": ">=", "<": "<", "<=": "<="}

    where_parts = []
    for cond in conditions:
        col = cond.get("column", "")
        op  = op_map.get(cond.get("operator", "=="), "=")
        val = cond.get("value", "")
        try:
            val_str = str(float(val))
        except (TypeError, ValueError):
            val_str = f"'{val}'"
        where_parts.append(f'"{col}" {op} {val_str}')

    where_clause  = " AND ".join(where_parts) if where_parts else "TRUE"
    sort_by       = plan.get("sort_by")
    order_clause  = f'\nORDER BY "{sort_by}"' if sort_by else ""
    return (
        f"SELECT *\nFROM '{path}'\nWHERE {where_clause}"
        f"{order_clause}\nLIMIT {top_n}"
    )


def _aggregate_sql(plan: Dict, path: str) -> str:
    agg_col = plan.get("agg_column", "")
    agg_fn  = plan.get("agg_function", "SUM").upper()
    metric_alias = "count_rows" if agg_fn == "COUNT" and not agg_col else f"{agg_fn.lower()}_{agg_col}"
    metric_expr = "COUNT(*)" if agg_fn == "COUNT" and not agg_col else f'{agg_fn}("{agg_col}")'
    return (
        f'SELECT {metric_expr} AS "{metric_alias}"\n'
        f"FROM '{path}'"
    )


def _trend_sql(plan: Dict, path: str) -> str:
    date_col  = plan.get("date_column", "")
    value_col = plan.get("value_column") or plan.get("agg_column", "")
    return (
        f'SELECT "{date_col}", "{value_col}"\n'
        f"FROM '{path}'\n"
        f'WHERE "{date_col}" IS NOT NULL\n'
        f'ORDER BY "{date_col}"\n'
        f"LIMIT 10000"
    )


def _ranking_sql(plan: Dict, path: str) -> str:
    rank_col  = plan.get("rank_column") or plan.get("agg_column", "")
    label_col = plan.get("label_column") or (plan.get("group_by") or [""])[0]
    top_n     = int(plan.get("top_n", 10))
    order     = "ASC" if plan.get("sort_order", "desc") == "asc" else "DESC"
    agg_fn    = plan.get("agg_function", "SUM").upper()
    return (
        f'SELECT "{label_col}", {agg_fn}("{rank_col}") AS total\n'
        f"FROM '{path}'\n"
        f'GROUP BY "{label_col}"\n'
        f"ORDER BY total {order}\n"
        f"LIMIT {top_n}"
    )


def _correlation_sql(plan: Dict, path: str) -> str:
    cols = plan.get("columns") or []
    if not cols:
        return f"SELECT * FROM '{path}' LIMIT 5000"
    select = ", ".join(f'"{c}"' for c in cols)
    return f"SELECT {select} FROM '{path}' LIMIT 5000"


# ---------------------------------------------------------------------------
# Template dispatcher
# ---------------------------------------------------------------------------

_TEMPLATE_MAP = {
    "groupby":     _groupby_sql,
    "sort":        _sort_sql,
    "filter":      _filter_sql,
    "aggregate":   _aggregate_sql,
    "trend":       _trend_sql,
    "ranking":     _ranking_sql,
    "correlation": _correlation_sql,
}


def build_sql_from_plan(plan: Dict, csv_path: str) -> str:
    """Build a DuckDB SQL query from a plan dict using SQL templates."""
    operation = plan.get("operation", "sort")
    builder   = _TEMPLATE_MAP.get(operation, _sort_sql)
    return builder(plan, csv_path)


# ---------------------------------------------------------------------------
# Column validation
# ---------------------------------------------------------------------------

def validate_sql_columns(sql: str, schema: Dict) -> Tuple[bool, str]:
    """
    Check that all double-quoted column names in the SQL exist in the schema.
    Returns (is_valid, error_message).
    """
    all_cols    = {c["name"] for c in schema.get("columns", [])}
    quoted_cols = re.findall(r'"([^"]+)"', sql)
    unknown     = [c for c in quoted_cols if c not in all_cols and not c.startswith("agg_")]
    if unknown:
        return False, f"Unknown columns: {unknown}. Available: {sorted(all_cols)}"
    return True, ""


# ---------------------------------------------------------------------------
# LLM SQL generation prompt
# ---------------------------------------------------------------------------

_SQL_SYSTEM = """\
You are a DuckDB SQL expert. Generate a single SQL SELECT query.

Rules:
- Use DuckDB syntax. The table is always a CSV path in single quotes: FROM 'path/to/file.csv'
- Quote all column names with double quotes: "column_name"
- Always include a LIMIT clause (max 10000)
- Output ONLY the SQL — no explanations, no markdown fences
- Never use DROP, DELETE, INSERT, UPDATE, CREATE, ALTER
"""

_SQL_USER = """\
Schema:
{schema}

Plan:
{plan}

CSV path: '{path}'

SQL:"""


# ---------------------------------------------------------------------------
# SQLAgent
# ---------------------------------------------------------------------------

class SQLAgent:
    """
    Converts a Planner plan into a validated DuckDB SQL query.

    Requires OpenRouter LLM generation.
    Deterministic template fallback can be enabled to avoid user-visible failures.
    """

    OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

    def __init__(
        self,
        openrouter_api_key: Optional[str] = None,
        model: str = "anthropic/claude-3.5-sonnet",
        site_url: Optional[str] = None,
        site_name: Optional[str] = None,
    ) -> None:
        self.openrouter_key = openrouter_api_key or os.getenv("OPENROUTER_API_KEY")
        self.model     = model
        self.site_url  = site_url  or os.getenv("OPENROUTER_SITE_URL",  "")
        self.site_name = site_name or os.getenv("OPENROUTER_SITE_NAME", "Analytics Platform")

    def generate(
        self,
        plan: Dict,
        csv_path: str,
        schema: Dict,
        allow_template_fallback: bool = True,
        allow_select_fallback: bool = True,
    ) -> Tuple[str, str]:
        """
        Generate and validate SQL for the given plan.

        Returns
        -------
        (sql, method) where method is: 'openrouter' | 'template' | 'fallback'
        """
        if not _OPENROUTER_AVAILABLE:
            raise RuntimeError("SQLAgent requires the 'openai' package for OpenRouter access.")
        if not self.openrouter_key:
            raise RuntimeError("SQLAgent requires OPENROUTER_API_KEY to generate SQL via LLM.")

        import json as _json
        schema_text = self._schema_text(schema)
        plan_text   = _json.dumps({k: v for k, v in plan.items() if v}, indent=2)
        prompt      = _SQL_USER.format(schema=schema_text, plan=plan_text, path=csv_path)

        llm_sql = self._try_openrouter(prompt)
        if llm_sql:
            is_valid, err = validate_sql_columns(llm_sql, schema)
            if is_valid:
                logger.info(f"[SQLAgent] OpenRouter SQL accepted ({self.model})")
                return llm_sql, "openrouter"
            logger.warning(f"[SQLAgent] OpenRouter SQL failed validation: {err}")

        # Template fallback
        if allow_template_fallback:
            sql = build_sql_from_plan(plan, csv_path)
            is_valid, err = validate_sql_columns(sql, schema)
            if is_valid:
                logger.info(f"[SQLAgent] Template SQL for operation='{plan.get('operation')}'")
                return sql, "template"
            logger.warning(f"[SQLAgent] Template SQL invalid: {err}")

        # Final safe fallback
        if allow_select_fallback:
            fallback = f"SELECT * FROM '{csv_path}' LIMIT 100"
            logger.warning("[SQLAgent] Using SELECT * fallback.")
            return fallback, "fallback"

        raise RuntimeError("SQLAgent could not produce valid SQL and fallbacks are disabled.")

    # ------------------------------------------------------------------
    # OpenRouter backend
    # ------------------------------------------------------------------

    def _try_openrouter(self, prompt: str) -> Optional[str]:
        try:
            extra_headers: Dict[str, str] = {}
            if self.site_url:
                extra_headers["HTTP-Referer"] = self.site_url
            if self.site_name:
                extra_headers["X-Title"] = self.site_name

            client = OpenAI(
                base_url=self.OPENROUTER_BASE_URL,
                api_key=self.openrouter_key,
                default_headers=extra_headers,
            )
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": _SQL_SYSTEM},
                    {"role": "user",   "content": prompt},
                ],
                max_tokens=512,
                temperature=0,
            )
            return self._clean_sql(response.choices[0].message.content)
        except Exception as exc:
            logger.warning(f"[SQLAgent] OpenRouter error: {exc}")
            return None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _clean_sql(text: str) -> str:
        text = re.sub(r"```(?:sql)?", "", text).replace("```", "").strip()
        return text.split(";")[0].strip()

    @staticmethod
    def _schema_text(schema: Dict) -> str:
        lines = [
            f"Dataset: {schema.get('dataset')} ({schema.get('row_count')} rows)",
            "Columns (name: type):",
        ]
        for col in schema.get("columns", []):
            lines.append(f"  {col['name']}: {col['type']} ({col['dtype']})")
        return "\n".join(lines)
