"""
agents/planner_agent.py
------------------------
The Planner Agent understands the user's natural-language question and
produces a structured JSON plan consumed by all downstream agents.

Architecture note:
    The Planner is the first node in the LangGraph workflow. Its output is
    the "plan" key in the shared workflow state. All other agents read from
    this plan rather than re-interpreting the original question, which keeps
    the system coherent and testable.

    Supports:
    - OpenRouter — access any LLM via OpenAI-compatible API

Popular OpenRouter model strings:
    anthropic/claude-3.5-sonnet         best SQL + reasoning
    anthropic/claude-3-haiku            fast + cheap
    openai/gpt-4o                       strong general reasoning
    openai/gpt-4o-mini                  fast and cheap
    google/gemini-pro-1.5               large context window
    meta-llama/llama-3.1-70b-instruct   free tier available
    mistralai/mistral-large             strong structured output
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Optional import — openai SDK (used for OpenRouter)
# ---------------------------------------------------------------------------

try:
    from openai import OpenAI
    _OPENROUTER_AVAILABLE = True
except ImportError:
    _OPENROUTER_AVAILABLE = False
    logger.warning("[Planner] 'openai' package not installed. Run: pip install openai")


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are an expert data analyst and tool-routing planner for an analytics platform.

AVAILABLE TOOLS:
- metadata_tool (dataset_summary_tool) → understand dataset schema, columns, types, size
- dataframe_query_tool (filter_tool / sql_query_tool) → filtering, grouping, aggregation, SQL queries
- statistics_tool (analysis_tool) → mean, median, std, correlation, distributions, aggregations
- visualization_tool → generate charts (returns chart metadata)
- time_series_tool → trend analysis, seasonality, rolling metrics, forecasting, anomaly detection
- cleaning_tool → data cleaning and imputation

TOOL USAGE POLICY (STRICT):
- ALWAYS prefer using tools when data is involved — NEVER guess values if data exists
- Use metadata_tool (dataset_summary_tool) first if schema or dataset structure is unclear
- Base your plan ONLY on the provided schema and columns
- If data is missing or a column does not exist, say so in the reasoning

Your job: understand the user's intent, then output a structured JSON plan that tells downstream agents exactly what to do.

The plan must contain ONLY these fields (omit fields that don't apply):
{
  "intent_class": "<filter|aggregation|dataset_overview|time_series|cleaning>",
  "tool": "<filter_tool|sql_query_tool|analysis_tool|dataset_summary_tool|time_series_tool|cleaning_tool>",
  "decision_reason": "<short reason for tool selection — justify WHY this tool>",
  "condition": "<human-readable filter condition if relevant>",
  "intent": "<trend|correlation|ranking|aggregation|comparison|filter|meta|general|timeseries|cleaning>",
  "dataset": "<dataset name>",
  "column": "<primary target column>",
  "operation": "<groupby|sort|filter|aggregate|sum|mean|count|trend|correlation|ranking|meta|cleaning>",
  "group_by": ["<column>"],
  "agg_column": "<column>",
  "agg_function": "<sum|mean|count|max|min>",
  "sort_by": "<column>",
  "sort_order": "<asc|desc>",
  "top_n": <integer>,
  "filter_conditions": [{"column": "<col>", "operator": "<op>", "value": "<val>"}],
  "date_column": "<column>",
  "value_column": "<column>",
  "rank_column": "<column>",
  "label_column": "<column>",
  "columns": ["<column>"],
  "steps": [
    {
      "type": "<fill_missing|drop_missing|cast_type|normalize_values>",
      "column": "<column>",
      "method": "<mean|median|mode|drop|best_statistical_method>",
      "reason": "<brief reason>"
    }
  ],
  "output_type": "<scalar|table|chart>",
  "needs_sql": <true|false>,
  "reasoning": "<brief explanation>"
}

CORRELATION ROUTING (CRITICAL):
- "correlation between X and Y" → intent_class: "correlation", tool: "analysis_tool", operation: "correlation"
- "relationship between X and Y" → same as above
- "does X affect Y" → same as above
- NEVER route correlation to filter_tool — correlation is statistical analysis, NOT filtering
- For correlation, set columns: [X, Y] with the actual column names from the schema
- Suggest output_type: "chart" (scatter plot)

TREND / TIME-SERIES REASONING:
- If the dataset has datetime columns AND the question involves temporal forecasting
  (forecast, predict, seasonality, "over time"), use time_series_tool
- If the question asks about "trend" or "pattern" but the dataset has NO datetime columns:
  → DO NOT use time_series_tool
  → Instead use analysis_tool with intent_class: "trend_analysis"
  → Provide a distribution or index-based analysis as fallback
  → Set operation: "trend" or "describe"
- NEVER fail with "requires datetime column" — always provide a fallback
- "How has revenue changed?" + has datetime → time_series
- "What is the trend of sales?" + no datetime → trend_analysis via analysis_tool
- "What is the total revenue?" → aggregation (not temporal)

FILTERING — STRICT RULES:
- ONLY classify as "filter" when the user explicitly asks to filter, subset, or apply a condition
- "where age > 30", "filter by region", "show only..." → filter
- NEVER classify correlation, trend, or statistical analysis as filtering
- Correlation queries must NEVER be routed to filter_tool

Rules:
- Output ONLY valid JSON. No markdown, no explanation outside the JSON.
- Always classify with intent_class + tool before execution details.
- "intent_class" must be one of: filter, aggregation, correlation, trend_analysis, dataset_overview, time_series, cleaning
- "tool" must match intent_class:
  filter -> filter_tool or sql_query_tool
  aggregation -> analysis_tool
  correlation -> analysis_tool
  trend_analysis -> analysis_tool (when no datetime) or time_series_tool (when datetime exists)
  dataset_overview -> dataset_summary_tool
  time_series -> time_series_tool
  cleaning -> cleaning_tool
- "needs_sql" should be true for filter/aggregation/correlation; false for dataset_overview/time_series/cleaning
- If the user asks for total or sum, use aggregation intent and set operation to "sum".
- If the user asks for average or mean, use aggregation intent and set operation to "mean".
- If the user asks for count, use aggregation intent and set operation to "count".
- For aggregation:
  - output_type must be "scalar" when there is no group_by
  - output_type must be "table" when group_by exists
  - do NOT suggest visualization for scalar aggregation
- Map user language to actual column names semantically.
- If the user uses approximate names such as "job" instead of "occupation" or "income" instead of "salary", choose the closest semantic match from the provided schema.
- Use only columns that exist in the schema provided.
- NEVER invent columns that do not exist.
- For nested JSON fields, keep the schema field names exactly as provided (dot notation is allowed)
- For cleaning requests:
  - if a target column is numeric, prefer mean or median
  - if a target column is categorical, prefer mode
  - if unclear, choose the best statistical method and explain why
- If the question references a follow-up (e.g. "now only for Europe"), incorporate the context provided
"""

_USER_TEMPLATE = """\
Dataset schema:
{schema}

{context}
Question: {question}

Output JSON plan:"""


# ---------------------------------------------------------------------------
# Legacy non-LLM helpers
# ---------------------------------------------------------------------------

def detect_intent(question: str) -> str:
    q = question.lower()
    if any(w in q for w in ["clean", "missing", "null", "impute", "fill missing", "replace missing"]):
        return "cleaning"
    if any(w in q for w in ["correlat", "relationship between", "related to", " vs ", "does affect"]):
        return "correlation"
    if any(w in q for w in ["over time", "time series", "forecast", "predict", "seasonality"]):
        return "time_series"
    if any(w in q for w in ["trend", "pattern", "grow", "decline", "change over", "how has"]):
        return "trend_analysis"
    if any(w in q for w in ["total", "sum", "average", "mean", "count"]):
        return "aggregation"
    if any(w in q for w in ["top", "rank", "best", "worst", "highest", "lowest", "most", "least"]):
        return "ranking"
    if any(w in q for w in ["compare", "by group", "per ", "each ", "total by", "breakdown"]):
        return "comparison"
    if any(w in q for w in ["filter", "where ", "only ", "exclude", "include"]):
        return "filter"
    if any(w in q for w in ["column", "row", "schema", "field", "type", "summary", "overview", "describe"]):
        return "meta"
    return "general"


def rule_based_plan(question: str, schema: Dict, intent: Optional[str] = None) -> Dict:
    """Minimal fallback plan without semantic column matching."""
    if intent is None:
        intent = detect_intent(question)

    q = question.lower()
    num_cols = schema.get("numeric_columns", [])
    cat_cols = schema.get("categorical_columns", [])
    dt_cols = schema.get("datetime_columns", [])
    dataset = schema.get("dataset", "data")

    top_n_match = re.search(r"\b(\d+)\b", q)
    top_n = int(top_n_match.group(1)) if top_n_match else 10

    base: Dict[str, Any] = {
        "intent": intent,
        "dataset": dataset,
        "needs_sql": intent not in ("meta", "general", "cleaning"),
        "reasoning": "Minimal fallback plan without semantic column inference.",
        "decision_reason": "Fallback planner could not use LLM semantic reasoning.",
    }

    if intent == "time_series":
        return {
            **base,
            "intent_class": "time_series",
            "tool": "time_series_tool",
            "operation": "trend",
            "date_column": dt_cols[0] if dt_cols else "",
            "value_column": num_cols[0] if num_cols else "",
            "output_type": "chart",
            "needs_sql": False,
        }

    if intent == "trend_analysis":
        if dt_cols:
            return {
                **base,
                "intent_class": "time_series",
                "tool": "time_series_tool",
                "operation": "trend",
                "date_column": dt_cols[0],
                "value_column": num_cols[0] if num_cols else "",
                "output_type": "chart",
                "needs_sql": False,
            }
        return {
            **base,
            "intent": "trend_analysis",
            "intent_class": "trend_analysis",
            "tool": "analysis_tool",
            "operation": "describe",
            "columns": num_cols[:4],
            "output_type": "chart",
            "needs_sql": True,
            "reasoning": "No datetime column found. Performing index-based trend or distribution analysis as fallback.",
        }

    if intent == "correlation":
        cols_for_corr = []
        q_words = set(re.findall(r'\b\w+\b', q))
        for col in num_cols:
            if col.lower() in q_words or any(w in col.lower() for w in q_words if len(w) > 2):
                cols_for_corr.append(col)
        if len(cols_for_corr) < 2:
            cols_for_corr = num_cols[:4]
        return {
            **base,
            "intent": "correlation",
            "intent_class": "correlation",
            "tool": "analysis_tool",
            "operation": "correlation",
            "columns": cols_for_corr,
            "output_type": "chart",
            "needs_sql": True,
        }

    if intent in ("ranking", "comparison"):
        group_column = cat_cols[0] if cat_cols else ""
        agg_column = num_cols[0] if num_cols else ""
        op = "ranking" if intent == "ranking" else "groupby"
        return {
            **base,
            "intent_class": "aggregation",
            "tool": "analysis_tool",
            "operation": op,
            "group_by": [group_column] if group_column else [],
            "agg_column": agg_column,
            "agg_function": "sum",
            "column": agg_column,
            "top_n": top_n,
            "sort_order": "desc",
            "output_type": "table" if group_column else "scalar",
        }

    if intent == "aggregation":
        return {
            **base,
            "intent_class": "aggregation",
            "tool": "analysis_tool",
            "operation": "aggregate",
            "agg_column": num_cols[0] if num_cols else "",
            "agg_function": "sum",
            "column": num_cols[0] if num_cols else "",
            "output_type": "scalar",
        }

    if intent == "filter":
        return {
            **base,
            "intent_class": "filter",
            "tool": "filter_tool",
            "operation": "filter",
            "filter_conditions": [],
            "top_n": 50,
            "output_type": "table",
        }

    if any(word in q for word in ["clean", "missing", "null", "impute", "fill"]):
        return {
            **base,
            "intent": "cleaning",
            "intent_class": "cleaning",
            "tool": "cleaning_tool",
            "operation": "cleaning",
            "steps": [],
            "output_type": "table",
            "needs_sql": False,
        }

    if intent == "meta":
        return {
            **base,
            "intent_class": "dataset_overview",
            "tool": "dataset_summary_tool",
            "operation": "meta",
            "output_type": "table",
            "needs_sql": False,
        }

    return {
        **base,
        "intent_class": "aggregation",
        "tool": "analysis_tool",
        "operation": "sort",
        "sort_by": num_cols[0] if num_cols else "",
        "sort_order": "desc",
        "top_n": 20,
        "output_type": "table",
    }


# ---------------------------------------------------------------------------
# PlannerAgent
# ---------------------------------------------------------------------------

class PlannerAgent:
    """
    Converts a natural-language question into a structured analysis plan.

    Uses OpenRouter (openai-compatible) to call any hosted LLM first.
    Falls back to a minimal non-semantic plan when LLM is unavailable.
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

    def plan(
        self,
        question: str,
        schema: Dict,
        context: str = "",
        max_retries: int = 2,
        allow_fallback: bool = True,
    ) -> Dict:
        """
        Generate a structured JSON plan for the given question.

        Parameters
        ----------
        question    : User's natural-language question.
        schema      : Schema dict from SchemaBuilder.build().
        context     : Optional conversation context from VectorMemory.
        max_retries : LLM retry attempts before failing.
        allow_fallback : If True, return rule-based plan when LLM cannot produce valid JSON.

        Returns
        -------
        dict — LLM-produced plan, or rule-based when allowed; raises only when disallowed or no API.
        """
        schema_text = self._schema_to_text(schema)
        prompt = _USER_TEMPLATE.format(
            schema=schema_text,
            context=f"Conversation context:\n{context}\n" if context else "",
            question=question,
        )

        if _OPENROUTER_AVAILABLE and self.openrouter_key:
            plan = self._try_openrouter(prompt, max_retries)
            if plan:
                logger.info(f"[Planner] Plan via OpenRouter ({self.model}): intent={plan.get('intent')}")
                return plan
            if allow_fallback:
                logger.warning("[Planner] Falling back to minimal non-semantic plan after LLM failure.")
                return rule_based_plan(question, schema, detect_intent(question))
        else:
            if allow_fallback:
                if not _OPENROUTER_AVAILABLE:
                    logger.warning("[Planner] OpenAI SDK unavailable. Using minimal non-semantic fallback.")
                elif not self.openrouter_key:
                    logger.warning("[Planner] OPENROUTER_API_KEY missing. Using minimal non-semantic fallback.")
                return rule_based_plan(question, schema, detect_intent(question))

        raise RuntimeError("PlannerAgent could not obtain a valid JSON plan from the LLM and fallback is disabled.")

    # ------------------------------------------------------------------
    # OpenRouter backend
    # ------------------------------------------------------------------

    def _try_openrouter(self, prompt: str, max_retries: int) -> Optional[Dict]:
        """Call any LLM via OpenRouter using the OpenAI-compatible SDK."""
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

            for attempt in range(1, max_retries + 1):
                try:
                    # First try with explicit JSON enforcement; fall back if the model rejects the parameter.
                    try:
                        response = client.chat.completions.create(
                            model=self.model,
                            messages=[
                                {"role": "system", "content": _SYSTEM_PROMPT},
                                {"role": "user",   "content": prompt},
                            ],
                            response_format={"type": "json_object"},
                            max_tokens=512,
                            temperature=0,
                        )
                    except Exception as exc_jsonfmt:
                        logger.warning(f"[Planner] response_format=json_object not supported: {exc_jsonfmt}. Retrying without it.")
                        response = client.chat.completions.create(
                            model=self.model,
                            messages=[
                                {"role": "system", "content": _SYSTEM_PROMPT},
                                {"role": "user",   "content": prompt},
                            ],
                            max_tokens=512,
                            temperature=0,
                        )

                    text   = response.choices[0].message.content
                    parsed = self._parse_json(text)
                    if parsed:
                        return parsed
                    logger.warning(f"[Planner] OpenRouter attempt {attempt}: could not parse JSON. Raw: {text[:400]}")
                except Exception as exc:
                    logger.warning(f"[Planner] OpenRouter attempt {attempt} error: {exc}")

        except Exception as exc:
            logger.warning(f"[Planner] OpenRouter client init failed: {exc}")

        return None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _parse_json(self, content) -> Optional[Dict]:
        """Accept OpenAI content (string or list parts) and return dict if JSON parses."""
        if content is None:
            return None
        # Normalise content to string
        if isinstance(content, list):
            text = "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
        else:
            text = str(content)

        if not text:
            return None
        text = text.strip()
        text = re.sub(r"```(?:json)?", "", text).replace("```", "").strip()

        # Direct parse first
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Fallback: extract first JSON object substring
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                return None
        return None

    def _schema_to_text(self, schema: Dict) -> str:
        payload = {
            "dataset": schema.get("dataset", "unknown"),
            "source_type": schema.get("source_type", "csv"),
            "row_count": schema.get("row_count", 0),
            "columns": self._schema_column_names(schema),
            "dtypes": schema.get("dtypes", {}),
            "sample_rows": schema.get("sample_rows", []),
            "numeric_columns": schema.get("numeric_columns", []),
            "categorical_columns": schema.get("categorical_columns", []),
            "datetime_columns": schema.get("datetime_columns", []),
            "boolean_columns": schema.get("boolean_columns", []),
            "array_fields": schema.get("array_fields", []),
            "nested_fields": schema.get("nested_fields", []),
        }
        return json.dumps(payload, indent=2, default=str)

    @staticmethod
    def _schema_column_names(schema: Dict) -> List[str]:
        names: List[str] = []
        for col in schema.get("columns", []):
            if isinstance(col, dict):
                name = col.get("name")
                if name:
                    names.append(str(name))
            elif isinstance(col, str):
                names.append(str(col))
        return names
