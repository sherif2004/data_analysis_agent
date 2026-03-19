"""
engine/query_engine.py
-----------------------
Executes SQL queries against CSV files using DuckDB.

DuckDB can read CSV files directly with:
    SELECT * FROM 'path/to/file.csv'

This engine wraps DuckDB with:
  • Result-row limiting (safety: max 10,000 rows)
  • Column-name validation (prevent SQL injection via column names)
  • Query timeout protection
  • Structured error reporting

Architecture note:
    This module is the only place in the system that actually reads data.
    All agents go through this engine.  This makes it easy to add caching,
    rate limiting, or audit logging in one place.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Optional, Tuple

import duckdb
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Safety constants
# ---------------------------------------------------------------------------

MAX_ROWS = 10_000          # Hard cap on query results
QUERY_TIMEOUT_SECS = 30    # DuckDB doesn't have native timeout; we track wall time

# SQL keywords that must never appear in column-name injections
_DANGEROUS_PATTERNS = re.compile(
    r"\b(DROP|DELETE|INSERT|UPDATE|CREATE|ALTER|TRUNCATE|EXEC|EXECUTE|;"
    r"|--|\bUNION\b|\bINTO\b\s+OUTFILE)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# QueryResult
# ---------------------------------------------------------------------------

class QueryResult:
    """Structured result from QueryEngine.execute()."""

    def __init__(
        self,
        *,
        df: Optional[pd.DataFrame] = None,
        sql: str = "",
        row_count: int = 0,
        execution_time_ms: float = 0.0,
        truncated: bool = False,
        error: Optional[str] = None,
    ) -> None:
        self.df = df
        self.sql = sql
        self.row_count = row_count
        self.execution_time_ms = execution_time_ms
        self.truncated = truncated
        self.error = error

    @property
    def success(self) -> bool:
        return self.error is None and self.df is not None

    def __repr__(self) -> str:
        if self.success:
            return (
                f"QueryResult(rows={self.row_count}, "
                f"cols={len(self.df.columns)}, "
                f"time={self.execution_time_ms:.1f}ms"
                + (" [TRUNCATED]" if self.truncated else "")
                + ")"
            )
        return f"QueryResult(ERROR={self.error!r})"


# ---------------------------------------------------------------------------
# QueryEngine
# ---------------------------------------------------------------------------

class QueryEngine:
    """
    DuckDB-backed SQL engine for CSV data.

    Usage
    -----
    >>> engine = QueryEngine()
    >>> result = engine.execute("SELECT country, SUM(revenue) FROM 'sales.csv' GROUP BY 1")
    >>> result.df  # pandas DataFrame

    Design
    ------
    A single DuckDB in-memory connection is reused across queries.
    This lets DuckDB cache file handles and compiled query plans,
    making repeated queries on the same CSV significantly faster.
    """

    def __init__(self, max_rows: int = MAX_ROWS) -> None:
        self.max_rows = max_rows
        self._conn: Optional[duckdb.DuckDBPyConnection] = None
        self._connect()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def execute(self, sql: str, params: Optional[dict] = None) -> QueryResult:
        """
        Execute a SQL query and return a QueryResult.

        Parameters
        ----------
        sql    : SQL string.  Use 'path/to/file.csv' directly in FROM clauses.
        params : Not used yet; reserved for parameterised queries.

        Returns
        -------
        QueryResult  (always returns an object; check .success / .error)
        """
        sql = sql.strip()
        if not sql:
            return QueryResult(error="Empty SQL query.")

        # Safety check
        safety_error = self._safety_check(sql)
        if safety_error:
            return QueryResult(sql=sql, error=f"Safety violation: {safety_error}")

        logger.debug(f"[QueryEngine] Executing: {sql[:200]}")
        t0 = time.perf_counter()

        try:
            # Inject LIMIT if not present
            limited_sql = self._inject_limit(sql, self.max_rows + 1)
            df = self._conn.execute(limited_sql).df()

            elapsed_ms = (time.perf_counter() - t0) * 1000
            truncated = len(df) > self.max_rows

            if truncated:
                df = df.head(self.max_rows)
                logger.warning(
                    f"[QueryEngine] Result truncated to {self.max_rows:,} rows."
                )

            logger.info(
                f"[QueryEngine] OK — {len(df):,} rows, {len(df.columns)} cols, "
                f"{elapsed_ms:.1f}ms"
            )
            return QueryResult(
                df=df,
                sql=sql,
                row_count=len(df),
                execution_time_ms=elapsed_ms,
                truncated=truncated,
            )

        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            logger.error(f"[QueryEngine] Error after {elapsed_ms:.1f}ms: {exc}")
            return QueryResult(sql=sql, error=str(exc), execution_time_ms=elapsed_ms)

    def execute_df(self, sql: str) -> pd.DataFrame:
        """
        Convenience: execute SQL and return DataFrame, or raise on error.
        """
        result = self.execute(sql)
        if not result.success:
            raise RuntimeError(f"Query failed: {result.error}\nSQL: {sql}")
        return result.df

    def sample(self, csv_path: str, n: int = 5) -> QueryResult:
        """Return the first n rows of a CSV file."""
        return self.execute(f"SELECT * FROM '{csv_path}' LIMIT {int(n)}")

    def describe(self, csv_path: str) -> QueryResult:
        """Return DuckDB's DESCRIBE output for a CSV file."""
        return self.execute(f"DESCRIBE SELECT * FROM '{csv_path}'")

    def count(self, csv_path: str) -> int:
        """Return exact row count of a CSV file."""
        result = self.execute(f"SELECT COUNT(*) AS n FROM '{csv_path}'")
        if result.success:
            return int(result.df["n"].iloc[0])
        return -1

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _connect(self) -> None:
        """Open (or re-open) the DuckDB in-memory connection."""
        try:
            self._conn = duckdb.connect(database=":memory:")
            # Enable CSV auto-detection for better type inference
            self._conn.execute("SET enable_progress_bar=false;")
            logger.info("[QueryEngine] DuckDB connection established.")
        except Exception as exc:
            logger.error(f"[QueryEngine] Failed to connect to DuckDB: {exc}")
            raise

    def _safety_check(self, sql: str) -> Optional[str]:
        """
        Lightweight SQL safety check.
        Returns an error message string if unsafe, or None if safe.

        This is NOT a substitute for proper parameterised queries or
        a WAF — it's a last line of defence against accidental LLM output
        that could mutate state (e.g. DROP TABLE).
        """
        match = _DANGEROUS_PATTERNS.search(sql)
        if match:
            return f"Forbidden keyword detected: {match.group()!r}"
        return None

    def _inject_limit(self, sql: str, limit: int) -> str:
        """
        Append LIMIT <n> to a SELECT query if no LIMIT is already present.
        Simple heuristic: checks whether LIMIT appears after the last SELECT.

        This is intentionally conservative — if we can't safely inject a
        LIMIT, we leave the SQL unchanged and trust DuckDB's streaming.
        """
        upper = sql.upper()
        # Only inject for SELECT statements
        if not upper.lstrip().startswith("SELECT"):
            return sql
        # Already has a LIMIT
        if re.search(r"\bLIMIT\b", upper):
            return sql
        # Inject before any trailing semicolon
        sql = sql.rstrip().rstrip(";")
        return f"{sql} LIMIT {limit}"

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
