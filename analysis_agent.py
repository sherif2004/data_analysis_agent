"""
analysis_agent.py
-----------------
LLM-powered Q&A agent for CSV data. Phase 2 complement to analyzer.py.

Uses Groq (llama-3.3-70b-versatile) to generate an analysis plan,
then dispatches it to safe, validated pandas tool functions.

Includes:
  - Meta-question handler (columns, rows, schema, dtypes, unique values)
  - Schema-aware prompting (fed from DataAnalyzer output)
  - Intent detection (trend / correlation / ranking / comparison / general)
  - Retry logic: up to 3 attempts on failure
  - No code execution from LLM — only structured JSON plans
  - Rule-based fallback when LLM produces invalid JSON

Install:
    pip install langchain-groq --user
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

# ── Optional Groq import ───────────────────────────────────────────────────────
try:
    from langchain_groq import ChatGroq
    _GROQ_AVAILABLE = True
except ImportError:
    _GROQ_AVAILABLE = False


# ─────────────────────────────────────────────────────────────────────────────
# Prompt
# ─────────────────────────────────────────────────────────────────────────────

_SYSTEM_MSG = """You are a data analyst assistant.
Your ONLY job is to output a single valid JSON object — no explanations, no markdown, no extra text.

Available operations:
- "groupby"     -> needs: group_by (list), agg_column, agg_function (sum/mean/count/max/min)
- "sort"        -> needs: sort_by, sort_order (asc/desc), top_n
- "filter"      -> needs: filter_conditions list [{column, operator, value}]
- "aggregate"   -> needs: agg_column, agg_function
- "trend"       -> needs: date_column, value_column
- "correlation" -> needs: columns (list, optional)
- "ranking"     -> needs: rank_column, label_column, top_n

Output ONLY this JSON (fill relevant fields, omit the rest):
{"operation":"...","group_by":[],"agg_column":"","agg_function":"","sort_by":"","sort_order":"desc","top_n":10,"filter_conditions":[],"date_column":"","value_column":"","rank_column":"","label_column":"","columns":[]}"""

_USER_TEMPLATE = """Dataset columns: {columns}
Numeric columns: {numeric}
Categorical columns: {categorical}
Datetime columns: {datetime}

Question: {question}
Intent: {intent}
{error_hint}

JSON:"""


# ─────────────────────────────────────────────────────────────────────────────
# Intent detector — keyword-based, no LLM needed
# ─────────────────────────────────────────────────────────────────────────────

def _detect_intent(question: str) -> str:
    q = question.lower()
    if any(w in q for w in ["trend", "over time", "time series", "grow", "decline", "change over"]):
        return "trend"
    if any(w in q for w in ["correlat", "relationship between", "related to"]):
        return "correlation"
    if any(w in q for w in ["top", "rank", "best", "worst", "highest", "lowest", "most", "least"]):
        return "ranking"
    if any(w in q for w in ["compare", "by group", "per ", "each ", "average", "total by", "mean"]):
        return "comparison"
    if any(w in q for w in ["anomal", "outlier", "unusual", "spike", "drop"]):
        return "anomaly"
    return "general"


def _relevant_columns(question: str, schema: Dict) -> List[str]:
    q = question.lower()
    return [col for col in schema.get("columns", []) if col.lower() in q]


# ─────────────────────────────────────────────────────────────────────────────
# Meta-question handler
# Answers questions ABOUT the dataset structure directly — no LLM needed.
# ─────────────────────────────────────────────────────────────────────────────

def _handle_meta_question(
    question: str, schema: Dict, cleaned_df: pd.DataFrame
) -> Optional[Dict]:
    q        = question.lower().strip()
    all_cols = schema.get("columns", [])
    num_cols = schema.get("numeric_columns", [])
    cat_cols = schema.get("categorical_columns", [])
    dt_cols  = schema.get("datetime_columns", [])
    n_rows   = schema.get("row_count", len(cleaned_df))

    # How many columns
    if any(p in q for p in ["how many column", "number of column", "count of column",
                             "how many feature", "how many field"]):
        result_df = pd.DataFrame([{
            "total_columns":       len(all_cols),
            "numeric_columns":     len(num_cols),
            "categorical_columns": len(cat_cols),
            "datetime_columns":    len(dt_cols),
        }])
        return {"dataframe": result_df, "title": f"Dataset has {len(all_cols)} columns"}

    # How many rows
    if any(p in q for p in ["how many row", "number of row", "count of row",
                             "how many record", "how many observation", "dataset size",
                             "how big is"]):
        result_df = pd.DataFrame([{
            "total_rows":    n_rows,
            "total_columns": len(all_cols),
            "total_cells":   n_rows * len(all_cols),
        }])
        return {"dataframe": result_df,
                "title": f"Dataset has {n_rows:,} rows × {len(all_cols)} columns"}

    # Column list / schema
    if any(p in q for p in ["what are the column", "list column", "show column",
                             "what column", "column name", "show schema",
                             "what fields", "what features", "tell me about the data",
                             "describe the data", "data schema", "show me the schema"]):
        rows = []
        for col in all_cols:
            kind = ("Numeric" if col in num_cols else
                    "Datetime" if col in dt_cols else
                    "Categorical" if col in cat_cols else
                    str(cleaned_df[col].dtype))
            rows.append({
                "column":        col,
                "type":          kind,
                "unique_values": cleaned_df[col].nunique(),
                "missing":       int(cleaned_df[col].isna().sum()),
            })
        return {"dataframe": pd.DataFrame(rows),
                "title": f"Schema: {len(all_cols)} columns"}

    # Data types
    if any(p in q for p in ["data type", "dtype", "what type", "column type",
                             "type of column", "type of each"]):
        result_df = pd.DataFrame([
            {"column": col, "dtype": str(cleaned_df[col].dtype)}
            for col in all_cols
        ])
        return {"dataframe": result_df, "title": "Column Data Types"}

    # Unique values in a specific column
    if any(p in q for p in ["unique value", "distinct value", "unique in",
                             "values in", "what values", "possible value"]):
        target = next((col for col in all_cols if col.lower() in q), None)
        if target:
            unique_vals = cleaned_df[target].dropna().unique()
            result_df   = pd.DataFrame({target: sorted(unique_vals, key=str)})
            return {"dataframe": result_df,
                    "title": f"{len(unique_vals)} unique values in '{target}'"}

    # Missing values
    if any(p in q for p in ["missing", "null", "nan", "empty", "incomplete"]):
        rows = []
        for col in all_cols:
            n_miss = int(cleaned_df[col].isna().sum())
            rows.append({
                "column":       col,
                "missing_count": n_miss,
                "missing_pct":  round(n_miss / max(n_rows, 1) * 100, 2),
            })
        result_df = pd.DataFrame(rows).sort_values("missing_count", ascending=False)
        total     = result_df["missing_count"].sum()
        return {"dataframe": result_df,
                "title": f"Missing Values — {total:,} total missing cells"}

    # Summary / overview
    if any(p in q for p in ["summary", "overview", "describe", "summarize",
                             "tell me about", "what is in", "what do we have"]):
        result_df = pd.DataFrame([{
            "rows":                n_rows,
            "columns":             len(all_cols),
            "numeric_columns":     len(num_cols),
            "categorical_columns": len(cat_cols),
            "datetime_columns":    len(dt_cols),
            "total_cells":         n_rows * len(all_cols),
        }])
        return {"dataframe": result_df, "title": "Dataset Overview"}

    return None  # Not a meta-question


# ─────────────────────────────────────────────────────────────────────────────
# Rule-based fallback planner
# Used when Groq is unavailable or returns bad JSON
# ─────────────────────────────────────────────────────────────────────────────

def _rule_based_plan(question: str, intent: str, schema: Dict) -> Dict:
    q        = question.lower()
    num_cols = schema.get("numeric_columns", [])
    cat_cols = schema.get("categorical_columns", [])
    dt_cols  = schema.get("datetime_columns", [])
    all_cols = schema.get("columns", [])

    mentioned_num = [c for c in num_cols if c.lower() in q]
    mentioned_cat = [c for c in cat_cols if c.lower() in q]
    mentioned_dt  = [c for c in dt_cols  if c.lower() in q]

    # Unique / list
    if any(w in q for w in ["unique", "distinct", "list", "show all", "values in"]):
        col = (mentioned_cat or mentioned_num or cat_cols or all_cols[:1])
        col = col[0] if col else all_cols[0]
        return {"operation": "sort", "sort_by": col, "sort_order": "asc", "top_n": 100}

    if intent == "trend":
        return {"operation": "trend",
                "date_column":  (mentioned_dt  or dt_cols  or ["date"])[0],
                "value_column": (mentioned_num or num_cols or ["value"])[0]}

    if intent == "correlation":
        return {"operation": "correlation", "columns": mentioned_num or num_cols[:4]}

    if intent in ("ranking", "comparison"):
        group = (mentioned_cat or cat_cols or ["category"])[0]
        agg   = (mentioned_num or num_cols or ["value"])[0]
        top_n = int(re.search(r"\b(\d+)\b", q).group(1)) if re.search(r"\b(\d+)\b", q) else 10
        if intent == "ranking":
            return {"operation": "ranking", "rank_column": agg,
                    "label_column": group, "top_n": top_n, "sort_order": "desc"}
        return {"operation": "groupby", "group_by": [group],
                "agg_column": agg, "agg_function": "sum",
                "top_n": top_n, "sort_order": "desc"}

    if intent == "anomaly":
        return {"operation": "trend",
                "date_column":  (mentioned_dt  or dt_cols  or ["date"])[0],
                "value_column": (mentioned_num or num_cols or ["value"])[0]}

    if mentioned_num and mentioned_cat:
        return {"operation": "groupby", "group_by": [mentioned_cat[0]],
                "agg_column": mentioned_num[0], "agg_function": "sum",
                "top_n": 20, "sort_order": "desc"}
    if mentioned_num:
        return {"operation": "sort", "sort_by": mentioned_num[0],
                "sort_order": "desc", "top_n": 20}
    if mentioned_cat:
        return {"operation": "sort", "sort_by": mentioned_cat[0],
                "sort_order": "asc", "top_n": 50}

    fallback_col = (num_cols or all_cols or [""])[0]
    return {"operation": "sort", "sort_by": fallback_col,
            "sort_order": "desc", "top_n": 20}


# ─────────────────────────────────────────────────────────────────────────────
# Safe pandas tools
# ─────────────────────────────────────────────────────────────────────────────

def _tool_groupby(df: pd.DataFrame, plan: Dict) -> Dict:
    group_by = plan.get("group_by") or []
    if isinstance(group_by, str):
        group_by = [group_by]
    agg_col    = plan.get("agg_column")
    agg_fn     = plan.get("agg_function", "sum")
    top_n      = plan.get("top_n", 20)
    sort_order = plan.get("sort_order", "desc")
    if not group_by or not agg_col:
        raise ValueError("groupby requires group_by and agg_column.")
    for col in group_by + [agg_col]:
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found.")
    fn_map = {"sum": "sum", "mean": "mean", "count": "count", "max": "max", "min": "min"}
    result = getattr(df.groupby(group_by)[agg_col], fn_map.get(agg_fn, "sum"))().reset_index()
    result = result.sort_values(agg_col, ascending=(sort_order == "asc"))
    if top_n:
        result = result.head(int(top_n))
    return {"dataframe": result,
            "title": f"{agg_fn.title()} of {agg_col} by {', '.join(group_by)}"}


def _tool_sort(df: pd.DataFrame, plan: Dict) -> Dict:
    sort_by    = plan.get("sort_by") or plan.get("agg_column")
    sort_order = plan.get("sort_order", "desc")
    top_n      = plan.get("top_n", 50)
    if not sort_by or sort_by not in df.columns:
        raise ValueError(f"sort: column '{sort_by}' not found.")
    result = df.sort_values(sort_by, ascending=(sort_order == "asc"))
    if top_n:
        result = result.head(int(top_n))
    return {"dataframe": result, "title": f"Sorted by {sort_by} ({sort_order})"}


def _tool_filter(df: pd.DataFrame, plan: Dict) -> Dict:
    conditions = plan.get("filter_conditions", [])
    if not conditions:
        raise ValueError("filter requires filter_conditions.")
    result = df.copy()
    op_map = {
        "==": lambda a, b: a == b, "!=": lambda a, b: a != b,
        ">":  lambda a, b: a >  b, ">=": lambda a, b: a >= b,
        "<":  lambda a, b: a <  b, "<=": lambda a, b: a <= b,
    }
    desc_parts = []
    for cond in conditions:
        col, op, val = cond.get("column"), cond.get("operator", "=="), cond.get("value")
        if col not in result.columns:
            raise ValueError(f"Column '{col}' not found.")
        fn = op_map.get(op)
        if not fn:
            raise ValueError(f"Unsupported operator: {op}")
        try:
            val = float(val)
        except (TypeError, ValueError):
            pass
        result = result[fn(result[col], val)]
        desc_parts.append(f"{col} {op} {val}")
    if plan.get("sort_by") and plan["sort_by"] in result.columns:
        result = result.sort_values(plan["sort_by"],
                                    ascending=(plan.get("sort_order", "desc") == "asc"))
    if plan.get("top_n"):
        result = result.head(int(plan["top_n"]))
    return {"dataframe": result, "title": f"Filtered: {' AND '.join(desc_parts)}"}


def _tool_aggregate(df: pd.DataFrame, plan: Dict) -> Dict:
    agg_col = plan.get("agg_column")
    agg_fn  = plan.get("agg_function", "sum")
    if not agg_col or agg_col not in df.columns:
        raise ValueError(f"aggregate: column '{agg_col}' not found.")
    fn_map = {"sum": np.sum, "mean": np.mean, "count": len, "max": np.max, "min": np.min}
    value  = fn_map.get(agg_fn, np.sum)(df[agg_col].dropna())
    return {"dataframe": pd.DataFrame([{"metric": f"{agg_fn}({agg_col})", "value": value}]),
            "title": f"{agg_fn.title()} of {agg_col}: {value:.4g}"}


def _tool_trend(df: pd.DataFrame, plan: Dict) -> Dict:
    date_col  = plan.get("date_column", "")
    value_col = plan.get("value_column") or plan.get("agg_column", "")
    if not date_col or not value_col:
        raise ValueError("trend requires date_column and value_column.")
    for col in [date_col, value_col]:
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found.")
    ts = df[[date_col, value_col]].copy()
    ts[date_col] = pd.to_datetime(ts[date_col], errors="coerce")
    ts = ts.dropna(subset=[date_col]).sort_values(date_col)
    ts["rolling_mean"] = ts[value_col].rolling(window=7, min_periods=1).mean()
    rolling_std = ts[value_col].rolling(window=7, min_periods=1).std().fillna(0)
    ts["is_anomaly"] = abs(ts[value_col] - ts["rolling_mean"]) > (2 * rolling_std)
    return {"dataframe": ts, "title": f"Trend: {value_col} over {date_col}",
            "date_column": date_col, "value_column": value_col,
            "anomaly_count": int(ts["is_anomaly"].sum())}


def _tool_correlation(df: pd.DataFrame, plan: Dict) -> Dict:
    cols = plan.get("columns") or plan.get("group_by")
    if isinstance(cols, str):
        cols = [cols]
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cols = [c for c in (cols or [])] if cols else num_cols
    cols = [c for c in cols if c in num_cols]
    if len(cols) < 2:
        cols = num_cols
    if len(cols) < 2:
        raise ValueError("Need at least 2 numeric columns for correlation.")
    corr = df[cols].corr(method="pearson").round(4)
    return {"dataframe": corr.reset_index().rename(columns={"index": "column"}),
            "title": "Pearson Correlation Matrix",
            "is_correlation": True, "columns": cols}


def _tool_ranking(df: pd.DataFrame, plan: Dict) -> Dict:
    rank_col  = plan.get("rank_column") or plan.get("agg_column", "")
    label_col = plan.get("label_column")
    if not label_col:
        gb = plan.get("group_by")
        label_col = gb[0] if isinstance(gb, list) and gb else (gb or "")
    top_n      = int(plan.get("top_n", 10))
    sort_order = plan.get("sort_order", "desc")
    for col in [rank_col, label_col]:
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found.")
    result = df.groupby(label_col)[rank_col].sum().reset_index()
    result = result.sort_values(rank_col, ascending=(sort_order == "asc")).head(top_n)
    result["rank"] = range(1, len(result) + 1)
    return {"dataframe": result[["rank", label_col, rank_col]],
            "title": f"Top {top_n} {label_col} by {rank_col}"}


def _dispatch(df: pd.DataFrame, operation: str, plan: Dict) -> Dict:
    return {
        "groupby":     _tool_groupby,
        "sort":        _tool_sort,
        "filter":      _tool_filter,
        "aggregate":   _tool_aggregate,
        "trend":       _tool_trend,
        "correlation": _tool_correlation,
        "ranking":     _tool_ranking,
    }.get(operation, _tool_groupby)(df, plan)


# ─────────────────────────────────────────────────────────────────────────────
# JSON parser
# ─────────────────────────────────────────────────────────────────────────────

def _parse_json(content: str) -> Dict:
    if not content or not content.strip():
        raise ValueError("LLM returned empty response.")
    content = content.strip()
    content = re.sub(r"```(?:json)?", "", content).replace("```", "").strip()
    match = re.search(r"\{.*\}", content, re.DOTALL)
    if match:
        content = match.group(0)
    return json.loads(content)


# ─────────────────────────────────────────────────────────────────────────────
# Schema builder (uses DataAnalyzer output)
# ─────────────────────────────────────────────────────────────────────────────

def build_schema_from_analysis(analysis: Dict, cleaned_df: pd.DataFrame) -> Dict:
    """Build a compact schema dict from DataAnalyzer.run() output + cleaned_df."""
    dq = analysis.get("data_quality", {})
    schema: Dict = {
        "columns":             cleaned_df.columns.tolist(),
        "dtypes":              {col: str(cleaned_df[col].dtype) for col in cleaned_df.columns},
        "numeric_columns":     dq.get("numeric_columns", []),
        "categorical_columns": dq.get("categorical_columns", []),
        "datetime_columns":    dq.get("datetime_columns", []),
        "row_count":           len(cleaned_df),
        "numeric_ranges":      {},
        "categorical_samples": {},
    }
    for col in dq.get("numeric_columns", []):
        ns = analysis.get("numeric_statistics", {}).get(col, {})
        if "min" in ns and "max" in ns:
            schema["numeric_ranges"][col] = {
                "min": ns["min"], "max": ns["max"], "mean": ns.get("mean")
            }
    for col in dq.get("categorical_columns", []):
        cs = analysis.get("categorical_statistics", {}).get(col, {})
        schema["categorical_samples"][col] = [t["category"] for t in cs.get("top_5", [])]
    return schema


# ─────────────────────────────────────────────────────────────────────────────
# Main agent entry point
# ─────────────────────────────────────────────────────────────────────────────

def run_analysis_agent(
    question: str,
    cleaned_df: pd.DataFrame,
    schema: Dict,
    groq_api_key: Optional[str] = None,
    max_retries: int = 3,
) -> Dict[str, Any]:
    """
    Run the Groq-powered analysis agent.

    Parameters
    ----------
    question      : Natural language question from the user.
    cleaned_df    : The cleaned DataFrame from DataAnalyzer.
    schema        : Schema dict from build_schema_from_analysis().
    groq_api_key  : Groq API key (get free at console.groq.com).
    max_retries   : LLM retry attempts before falling back to rule-based planner.

    Returns
    -------
    dict: success, result, plan, intent, error, attempts, used_fallback
    """
    intent   = _detect_intent(question)
    rel_cols = _relevant_columns(question, schema)

    # ── Meta-question shortcut ────────────────────────────────────────────────
    meta_result = _handle_meta_question(question, schema, cleaned_df)
    if meta_result is not None:
        return {
            "success":       True,
            "result":        meta_result,
            "plan":          {"operation": "meta"},
            "intent":        "meta",
            "error":         None,
            "attempts":      0,
            "used_fallback": False,
        }

    # ── Try Groq LLM path ─────────────────────────────────────────────────────
    if _GROQ_AVAILABLE and groq_api_key:
        llm = ChatGroq(
            model_name="llama-3.3-70b-versatile",
            groq_api_key=groq_api_key,
            temperature=0,
        )
        last_error: Optional[str] = None
        plan: Optional[Dict] = None

        for attempt in range(1, max_retries + 1):
            error_hint = ""
            if last_error:
                error_hint = (
                    f"\n[RETRY {attempt}] Previous plan failed: {last_error}\n"
                    "Fix the JSON — use only columns listed above."
                )

            prompt = _USER_TEMPLATE.format(
                columns=json.dumps(schema.get("columns", [])),
                numeric=json.dumps(schema.get("numeric_columns", [])),
                categorical=json.dumps(schema.get("categorical_columns", [])),
                datetime=json.dumps(schema.get("datetime_columns", [])),
                question=question,
                intent=intent,
                error_hint=error_hint,
            )

            messages = [
                {"role": "system", "content": _SYSTEM_MSG},
                {"role": "user",   "content": prompt},
            ]

            try:
                response  = llm.invoke(messages)
                plan      = _parse_json(response.content)
                operation = plan.get("operation", "groupby")
                result    = _dispatch(cleaned_df, operation, plan)
                return {
                    "success":       True,
                    "result":        result,
                    "plan":          plan,
                    "intent":        intent,
                    "error":         None,
                    "attempts":      attempt,
                    "used_fallback": False,
                }
            except Exception as exc:
                last_error = str(exc)

    # ── LLM only — no fallback ───────────────────────────────────────────────
    if not _GROQ_AVAILABLE:
        error_msg = "langchain-groq is not installed. Run: pip install langchain-groq"
    elif not groq_api_key:
        error_msg = "No Groq API key provided. Add your key in the sidebar."
    else:
        error_msg = last_error or "LLM failed to generate a valid response after 3 attempts."

    return {
        "success":       False,
        "result":        None,
        "plan":          None,
        "intent":        intent,
        "error":         error_msg,
        "attempts":      max_retries,
        "used_fallback": False,
    }
