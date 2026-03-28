"""
engine/schema_builder.py
-------------------------
Automatically inspects CSV and JSON datasets and produces a rich schema dict
that downstream agents use to generate accurate analysis plans.
"""

from __future__ import annotations

import json
import io
import logging
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from engine.document_utils import build_document_profile, load_json_documents

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Type-classification helpers (shared with DataAnalyzer)
# ---------------------------------------------------------------------------

def _classify_columns(df: pd.DataFrame) -> Dict[str, List[str]]:
    """
    Classify DataFrame columns into numeric / categorical / datetime / boolean.

    Returns
    -------
    dict with keys: numeric, categorical, datetime, boolean
    """
    bool_cols = [
        c for c in df.columns
        if pd.api.types.is_bool_dtype(df[c])
        or isinstance(df[c].dtype, pd.BooleanDtype)
    ]
    bool_set = set(bool_cols)

    numeric_cols = [
        c for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and c not in bool_set
    ]
    datetime_cols = [
        c for c in df.columns
        if pd.api.types.is_datetime64_any_dtype(df[c])
    ]
    categorical_cols = [
        c for c in df.columns
        if not pd.api.types.is_numeric_dtype(df[c])
        and not pd.api.types.is_datetime64_any_dtype(df[c])
        and c not in bool_set
    ]

    return {
        "numeric": numeric_cols,
        "categorical": categorical_cols,
        "datetime": datetime_cols,
        "boolean": bool_cols,
    }


def _sample_values(series: pd.Series, n: int = 5) -> List[Any]:
    """Return up to n representative non-null sample values."""
    samples = series.dropna().head(n).tolist()
    return [_stringify_nested_value(s) for s in samples]


def _stringify_nested_value(value: Any) -> str:
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=True, default=str)
    return str(value)


def _cell_for_schema_export(value: Any) -> Any:
    """Convert DataFrame cell values to JSON-serializable primitives."""
    if isinstance(value, (list, dict)):
        return _stringify_nested_value(value)
    if pd.isna(value) and not isinstance(value, (list, dict)):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _normalise_series_for_hashing(series: pd.Series) -> pd.Series:
    if series.empty:
        return series
    return series.apply(
        lambda value: _stringify_nested_value(value)
        if isinstance(value, (list, dict))
        else value
    )


# ---------------------------------------------------------------------------
# SchemaBuilder
# ---------------------------------------------------------------------------

class SchemaBuilder:
    """
    Builds a comprehensive schema from a CSV or JSON file.

    The schema is the lingua franca between:
      • the Planner agent (to understand available data)
      • the SQL agent (to generate valid DuckDB SQL)
      • the Statistics agent (to know which columns are numeric)
      • the Visualization agent (to select appropriate chart types)

    Usage
    -----
    >>> sb = SchemaBuilder("datasets/sales.csv")
    >>> schema = sb.build()
    """

    # How many rows to sample for type inference
    SAMPLE_ROWS = 5_000

    def __init__(self, dataset_path: str) -> None:
        self.path = Path(dataset_path).resolve()
        if not self.path.exists():
            raise FileNotFoundError(f"Dataset not found: {self.path}")
        self._schema: Optional[Dict] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(self, force: bool = False) -> Dict:
        """
        Inspect the dataset and return a schema dict.

        The result is cached in memory.  Pass force=True to re-run.

        Returns
        -------
        dict
            {
              "dataset": str,
              "path": str,
              "source_type": str,
              "row_count": int,
              "column_count": int,
              "columns": [{"name", "type", "dtype", "nullable", "sample_values",
                           "unique_count", "min", "max", "mean"}],
              "numeric_columns": [...],
              "categorical_columns": [...],
              "datetime_columns": [...],
              "boolean_columns": [...],
              "sql_ready_columns": {...},   # col → DuckDB type hint (CSV only)
              "array_fields": [...],        # JSON only
              "nested_fields": [...],       # JSON only
            }
        """
        if self._schema is not None and not force:
            return self._schema

        logger.info(f"[SchemaBuilder] Building schema for '{self.path.name}' …")

        if self.path.suffix.lower() == ".json":
            self._schema = self._build_json_schema()
        else:
            self._schema = self._build_csv_schema()

        return self._schema

    def _build_csv_schema(self) -> Dict[str, Any]:
        df_sample = pd.read_csv(self.path, nrows=self.SAMPLE_ROWS)
        total_rows = sum(1 for _ in open(self.path, "r", encoding="utf-8", errors="ignore")) - 1
        df_sample = self._infer_types(df_sample)
        classification = _classify_columns(df_sample)

        schema = {
            "dataset": self.path.stem,
            "path": str(self.path),
            "source_type": "csv",
            "row_count": total_rows,
            "column_count": len(df_sample.columns),
            "dtypes": {col: str(dtype) for col, dtype in df_sample.dtypes.astype(str).to_dict().items()},
            "sample_rows": self._sample_rows(df_sample),
            "columns": self._column_entries(df_sample, classification),
            "numeric_columns": classification["numeric"],
            "categorical_columns": classification["categorical"],
            "datetime_columns": classification["datetime"],
            "boolean_columns": classification["boolean"],
            "sql_ready_columns": self._duckdb_type_map(df_sample, classification),
            "array_fields": [],
            "nested_fields": [],
        }

        logger.info(
            f"[SchemaBuilder] CSV schema built: "
            f"{len(classification['numeric'])} numeric, "
            f"{len(classification['categorical'])} categorical, "
            f"{len(classification['datetime'])} datetime columns."
        )
        return schema

    def _build_json_schema(self) -> Dict[str, Any]:
        documents = load_json_documents(self.path)
        profile = build_document_profile(documents, max_docs=self.SAMPLE_ROWS)
        df_sample = self._infer_types(profile["flat_df"])
        classification = _classify_columns(df_sample) if not df_sample.empty else {
            "numeric": [],
            "categorical": [],
            "datetime": [],
            "boolean": [],
        }

        schema = {
            "dataset": self.path.stem,
            "path": str(self.path),
            "source_type": "json",
            "row_count": len(documents),
            "column_count": len(df_sample.columns),
            "dtypes": {col: str(dtype) for col, dtype in df_sample.dtypes.astype(str).to_dict().items()},
            "sample_rows": self._sample_rows(df_sample),
            "columns": self._column_entries(df_sample, classification),
            "numeric_columns": classification["numeric"],
            "categorical_columns": classification["categorical"],
            "datetime_columns": classification["datetime"],
            "boolean_columns": classification["boolean"],
            "sql_ready_columns": {},
            "array_fields": profile["array_fields"],
            "nested_fields": profile["nested_fields"],
        }

        logger.info(
            f"[SchemaBuilder] JSON schema built: "
            f"{len(classification['numeric'])} numeric, "
            f"{len(classification['categorical'])} categorical, "
            f"{len(classification['datetime'])} datetime fields."
        )
        return schema

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _infer_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Minimal type correction: try numeric + datetime coercion on object cols.
        Does NOT mutate the original DataFrame.
        """
        df = df.copy()
        for col in df.columns:
            if not (pd.api.types.is_object_dtype(df[col]) or
                    isinstance(df[col].dtype, pd.StringDtype)):
                continue
            non_null = df[col].notna().sum()
            if non_null == 0:
                continue

            # Try numeric
            converted = pd.to_numeric(df[col], errors="coerce")
            if converted.notna().sum() / non_null >= 0.8:
                df[col] = converted
                continue

            # Try datetime
            try:
                dt = pd.to_datetime(df[col], infer_datetime_format=True, errors="coerce")
                if dt.notna().sum() / non_null >= 0.8:
                    df[col] = dt
            except Exception:
                pass

        return df

    def _column_entries(
        self,
        df_sample: pd.DataFrame,
        classification: Dict[str, List[str]],
    ) -> List[Dict[str, Any]]:
        columns_meta = []
        for col in df_sample.columns:
            series = df_sample[col]
            safe_series = _normalise_series_for_hashing(series)
            col_type = (
                "numeric" if col in classification["numeric"] else
                "datetime" if col in classification["datetime"] else
                "boolean" if col in classification["boolean"] else
                "categorical"
            )

            entry: Dict[str, Any] = {
                "name": col,
                "type": col_type,
                "dtype": str(series.dtype),
                "nullable": bool(series.isna().any()),
                "unique_count": int(safe_series.nunique()),
                "sample_values": _sample_values(safe_series),
            }

            if col_type == "numeric":
                numeric_series = pd.to_numeric(series, errors="coerce").dropna()
                entry["min"] = float(numeric_series.min()) if len(numeric_series) else None
                entry["max"] = float(numeric_series.max()) if len(numeric_series) else None
                entry["mean"] = float(numeric_series.mean()) if len(numeric_series) else None
            elif col_type == "datetime":
                dt = pd.to_datetime(series, errors="coerce").dropna()
                entry["min"] = str(dt.min()) if len(dt) else None
                entry["max"] = str(dt.max()) if len(dt) else None
            elif col_type == "categorical":
                top = safe_series.value_counts().head(10).to_dict()
                entry["top_values"] = {str(k): int(v) for k, v in top.items()}

            columns_meta.append(entry)
        return columns_meta

    def _duckdb_type_map(
        self,
        df: pd.DataFrame,
        classification: Dict[str, List[str]],
    ) -> Dict[str, str]:
        """
        Map column names to approximate DuckDB SQL type strings.
        Used by the SQL agent to validate generated queries.
        """
        mapping = {}
        for col in df.columns:
            if col in classification["datetime"]:
                mapping[col] = "TIMESTAMP"
            elif col in classification["boolean"]:
                mapping[col] = "BOOLEAN"
            elif col in classification["numeric"]:
                dtype = str(df[col].dtype)
                mapping[col] = "DOUBLE" if "float" in dtype else "BIGINT"
            else:
                mapping[col] = "VARCHAR"
        return mapping

    @staticmethod
    def _sample_rows(df: pd.DataFrame, n: int = 5) -> List[Dict[str, Any]]:
        if df.empty:
            return []
        sample = df.head(n).copy()
        for column in sample.columns:
            sample[column] = sample[column].apply(_cell_for_schema_export)
        return sample.to_dict(orient="records")

    @property
    def schema(self) -> Dict:
        """Return cached schema, building it if needed."""
        if self._schema is None:
            self.build()
        return self._schema

    def prompt_context(self) -> str:
        """
        Return a compact string representation of the schema suitable
        for inclusion in an LLM system prompt.
        """
        s = self.schema
        lines = [
            f"Dataset: {s['dataset']} ({s['row_count']:,} rows, {s['column_count']} columns)",
            f"Path: {s['path']}",
            "",
            "Columns:",
        ]
        for col in s["columns"]:
            extras = []
            if col["type"] == "numeric":
                extras.append(f"range [{col.get('min'):.4g} – {col.get('max'):.4g}]"
                               if col.get("min") is not None else "")
            elif col["type"] == "categorical":
                top = list((col.get("top_values") or {}).keys())[:3]
                extras.append(f"top: {top}")
            line = f"  • {col['name']} ({col['type']}, {col['dtype']})"
            if any(extras):
                line += " — " + ", ".join(e for e in extras if e)
            lines.append(line)

        lines += [
            "",
            f"Numeric columns:     {s['numeric_columns']}",
            f"Categorical columns: {s['categorical_columns']}",
            f"Datetime columns:    {s['datetime_columns']}",
        ]
        return "\n".join(lines)
