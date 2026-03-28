"""
agents/reflection_agent.py
--------------------------
Self-reflection agent for the LangGraph analytics workflow.

The reflection pass runs after execution and decides whether the previous
plan should be repaired and retried. Column-repair decisions are LLM-driven
using schema context, dtypes, and sample rows. If no LLM backend is available,
the fallback returns the original plan unchanged rather than guessing.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


try:
    from openai import OpenAI
    _OPENROUTER_AVAILABLE = True
except ImportError:
    _OPENROUTER_AVAILABLE = False


_SYSTEM_PROMPT = """\
You are a self-reflection AI agent for a data analytics system.

Your task is to diagnose WHY a plan failed and produce a corrected version.

DIAGNOSIS STEPS:
1. Identify the root cause: wrong column? bad filter? wrong tool? empty result?
2. Check the schema for the correct column name (use semantic similarity)
3. Verify the fix will not repeat the same mistake
4. Ensure the fixed plan preserves the user's original intent

REPAIR RULES:
- Return ONLY valid JSON
- Keep the fixed plan executable and schema-aware
- Use only columns that exist in the provided schema
- NEVER repeat the same mistake — if a column was wrong, find the correct one
- If the previous plan failed due to incorrect column mapping, fix the column name using semantic similarity from the available schema
- Use the provided user intent, dtypes, and sample rows to choose the right column
- If the classified intent is aggregation, do NOT convert it into stats, summaries, or distribution analysis
- If the classified intent is aggregation and the plan is missing an operation or valid column, repair those fields while keeping it an aggregation query
- If the result was empty, relax filters or correct the aggregation only when it still matches the user intent
- If an aggregation query produced a chart instead of a scalar or introduced unrelated columns, correct the plan to a scalar/table aggregation and remove visualization
- Preserve the user's analytical intent unless it is truly impossible
- ALWAYS provide a meaningful reasoning — never return an empty or generic explanation

FALLBACK STRATEGY (try in order):
1. SQL failed → switch to dataframe_query_tool with equivalent pandas operation
2. Visualization failed → remove chart, provide text explanation only
3. Statistics tool failed → simplify to basic descriptive stats (mean/count/min/max)
4. Column not found → use semantic similarity to find closest match
5. Filter returned empty → relax or remove filters, explain the change
6. Tool timeout → reduce data scope (add LIMIT, sample rows)

CRITICAL:
- NEVER repeat the exact same failed plan
- Track the previous_attempts list to avoid loops
- MUST explain what changed between the failed plan and the new plan
- NEVER return an empty fixed_plan
- If the error is about missing data, suggest alternative columns or approaches
- If the tool was wrong, switch to the appropriate tool

Return JSON:
{
  "fixed_plan": { ... },
  "reasoning": "<specific explanation of what was wrong and what you fixed>"
}
"""

_USER_TEMPLATE = """\
Question:
{question}

Schema:
{schema}

Available columns:
{columns}

Classified intent:
{intent}

Intent confidence:
{intent_confidence}

Previous plan:
{plan}

Execution error:
{error}

Result summary:
{result}

Transformations applied:
{transformations}

Previous failed attempts (DO NOT repeat these):
{previous_attempts}

Output JSON:"""


def is_bad_result(result: Any) -> bool:
    """Return True when the execution output should trigger reflection."""
    try:
        if result is None:
            return True
        if hasattr(result, "empty"):
            return bool(result.empty)
        if isinstance(result, (list, tuple, set, dict)):
            return len(result) == 0
        if isinstance(result, str):
            return not result.strip()
        return False
    except Exception:
        return True


class ReflectionAgent:
    OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

    def __init__(
        self,
        openrouter_api_key: Optional[str] = None,
        model: str = "anthropic/claude-3.5-sonnet",
        site_url: Optional[str] = None,
        site_name: Optional[str] = None,
    ) -> None:
        self.openrouter_key = openrouter_api_key or os.getenv("OPENROUTER_API_KEY")
        self.model = model
        self.site_url = site_url or os.getenv("OPENROUTER_SITE_URL", "")
        self.site_name = site_name or os.getenv("OPENROUTER_SITE_NAME", "Analytics Platform")
        self._previous_attempts: List[Dict[str, Any]] = []

    def reflect_and_fix(
        self,
        *,
        question: str,
        plan: Dict[str, Any],
        error: Optional[str],
        result: Any,
        transformations: List[Dict[str, Any]],
        schema: Optional[Dict[str, Any]] = None,
        intent: Optional[str] = None,
        intent_confidence: float = 0.0,
        allow_fallback: bool = True,
    ) -> Dict[str, Any]:
        schema = schema or {}

        self._previous_attempts.append({
            "plan": dict(plan),
            "error": str(error or ""),
            "tool": plan.get("tool", ""),
        })

        if _OPENROUTER_AVAILABLE and self.openrouter_key:
            llm_response = self._try_openrouter(
                question=question,
                plan=plan,
                error=error,
                result=result,
                transformations=transformations,
                schema=schema,
                intent=intent,
                intent_confidence=intent_confidence,
            )
            if llm_response:
                fixed = llm_response.get("fixed_plan", {})
                if not self._is_repeat(fixed):
                    return llm_response
                logger.info("[Reflection] LLM produced a repeat plan, trying fallback chain.")

        if not allow_fallback:
            raise RuntimeError("ReflectionAgent could not produce a valid repair plan.")

        return self._multi_fallback(
            question=question,
            plan=plan,
            error=error,
            result=result,
            transformations=transformations,
            schema=schema,
            intent=intent,
        )

    def _is_repeat(self, new_plan: Dict[str, Any]) -> bool:
        """Check if the proposed plan duplicates any previous attempt."""
        new_tool = new_plan.get("tool", "")
        new_col = new_plan.get("column") or new_plan.get("agg_column") or ""
        new_op = new_plan.get("operation", "")
        for attempt in self._previous_attempts:
            prev = attempt.get("plan", {})
            if (
                prev.get("tool", "") == new_tool
                and (prev.get("column") or prev.get("agg_column") or "") == new_col
                and prev.get("operation", "") == new_op
            ):
                return True
        return False

    def reset_attempts(self) -> None:
        """Clear the attempt history (call at the start of each new user query)."""
        self._previous_attempts.clear()

    def _multi_fallback(
        self,
        *,
        question: str,
        plan: Dict[str, Any],
        error: Optional[str],
        result: Any,
        transformations: List[Dict[str, Any]],
        schema: Dict[str, Any],
        intent: Optional[str],
    ) -> Dict[str, Any]:
        """Try multiple fallback strategies in order until one doesn't repeat."""
        strategies = [
            self._fallback_switch_tool,
            self._fallback_simplify_stats,
            self._fallback_relax_filters,
            self._fallback_fix,
        ]
        for strategy in strategies:
            result_dict = strategy(
                question=question,
                plan=plan,
                error=error,
                result=result,
                transformations=transformations,
                schema=schema,
                intent=intent,
            )
            if not self._is_repeat(result_dict.get("fixed_plan", {})):
                return result_dict

        fixed = dict(plan)
        fixed["_fallback_exhausted"] = True
        return {
            "fixed_plan": fixed,
            "reasoning": "All fallback strategies exhausted. Returning original plan with exhaustion flag.",
        }

    def _fallback_switch_tool(self, *, plan, error, **kwargs) -> Dict[str, Any]:
        """SQL failed → dataframe tool; viz failed → text-only; correlation/trend misrouted → fix."""
        fixed = dict(plan)
        err_str = str(error or "").lower()
        tool = str(fixed.get("tool", "")).lower()
        intent = str(fixed.get("intent") or "").lower()
        question = str(kwargs.get("question", "")).lower()

        if "filter" in err_str and ("correlat" in question or "relationship" in question):
            fixed["intent"] = "correlation"
            fixed["intent_class"] = "correlation"
            fixed["tool"] = "analysis_tool"
            fixed["operation"] = "correlation"
            fixed.pop("filter_conditions", None)
            fixed.pop("condition", None)
            return {
                "fixed_plan": fixed,
                "reasoning": "Correlation query was misrouted to filter. Rerouted to analysis_tool with correlation operation.",
            }

        if "datetime" in err_str or "time" in err_str:
            if intent in ("trend", "timeseries", "time_series", "trend_analysis"):
                fixed["intent"] = "trend_analysis"
                fixed["intent_class"] = "trend_analysis"
                fixed["tool"] = "analysis_tool"
                fixed["operation"] = "describe"
                fixed["needs_sql"] = True
                return {
                    "fixed_plan": fixed,
                    "reasoning": "No datetime column available. Switched from time_series_tool to analysis_tool with distribution/description fallback.",
                }

        if "sql" in err_str or tool == "sql_tool":
            fixed["tool"] = "analysis_tool"
            fixed["needs_sql"] = False
            return {
                "fixed_plan": fixed,
                "reasoning": "SQL execution failed. Switching to dataframe-based analysis tool.",
            }

        if "viz" in err_str or "chart" in err_str or tool == "visualization_tool":
            fixed["tool"] = "analysis_tool"
            fixed.pop("chart_type", None)
            return {
                "fixed_plan": fixed,
                "reasoning": "Visualization failed. Falling back to text-only explanation.",
            }

        return {"fixed_plan": plan, "reasoning": "No tool-switch applicable."}

    def _fallback_simplify_stats(self, *, plan, error, **kwargs) -> Dict[str, Any]:
        """Simplify to basic descriptive stats when complex stats fail."""
        fixed = dict(plan)
        err_str = str(error or "").lower()
        if "stat" in err_str or "computation" in err_str or "math" in err_str:
            fixed["operation"] = "describe"
            fixed["tool"] = "analysis_tool"
            return {
                "fixed_plan": fixed,
                "reasoning": "Complex statistics failed. Simplified to basic descriptive stats.",
            }
        return {"fixed_plan": plan, "reasoning": "Stats simplification not applicable."}

    def _fallback_relax_filters(self, *, plan, result, **kwargs) -> Dict[str, Any]:
        """If result was empty, remove or relax filters."""
        fixed = dict(plan)
        if is_bad_result(result) and fixed.get("filters"):
            removed_filters = fixed.pop("filters", [])
            return {
                "fixed_plan": fixed,
                "reasoning": f"Empty result. Removed filters: {removed_filters}.",
            }
        return {"fixed_plan": plan, "reasoning": "Filter relaxation not applicable."}

    def _try_openrouter(
        self,
        *,
        question: str,
        plan: Dict[str, Any],
        error: Optional[str],
        result: Any,
        transformations: List[Dict[str, Any]],
        schema: Dict[str, Any],
        intent: Optional[str],
        intent_confidence: float,
    ) -> Optional[Dict[str, Any]]:
        try:
            client = OpenAI(
                api_key=self.openrouter_key,
                base_url=self.OPENROUTER_BASE_URL,
            )
            prev_summary = [
                {"tool": a.get("plan", {}).get("tool", ""), "error": a.get("error", "")[:200]}
                for a in self._previous_attempts[-5:]
            ]
            prompt = _USER_TEMPLATE.format(
                question=question or "",
                schema=json.dumps(self._schema_summary(schema), indent=2),
                columns=json.dumps(self._schema_column_names(schema), indent=2),
                intent=str(intent or "unknown"),
                intent_confidence=f"{float(intent_confidence or 0.0):.2f}",
                plan=json.dumps(plan or {}, indent=2),
                error=error or "None",
                result=json.dumps(self._result_summary(result), indent=2),
                transformations=json.dumps(transformations or [], indent=2),
                previous_attempts=json.dumps(prev_summary, indent=2) if prev_summary else "None",
            )
            messages = [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ]
            extra_headers = {}
            if self.site_url:
                extra_headers["HTTP-Referer"] = self.site_url
            if self.site_name:
                extra_headers["X-Title"] = self.site_name

            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.1,
                response_format={"type": "json_object"},
                extra_headers=extra_headers or None,
            )
            content = (response.choices[0].message.content or "").strip()
            parsed = json.loads(content)
            fixed_plan = parsed.get("fixed_plan")
            if isinstance(fixed_plan, dict):
                return {
                    "fixed_plan": fixed_plan,
                    "reasoning": str(parsed.get("reasoning", "")).strip(),
                }
        except Exception as exc:
            logger.warning("[Reflection] OpenRouter reflection failed: %s", exc)
        return None

    def _fallback_fix(
        self,
        *,
        question: str,
        plan: Dict[str, Any],
        error: Optional[str],
        result: Any,
        transformations: List[Dict[str, Any]],
        schema: Dict[str, Any],
        intent: Optional[str],
    ) -> Dict[str, Any]:
        fixed_plan = dict(plan or {})
        classified_intent = str(intent or fixed_plan.get("intent") or "").lower().strip()
        question_lc = (question or "").lower()

        if any(w in question_lc for w in ["correlat", "relationship between", "related", " vs "]):
            fixed_plan["intent"] = "correlation"
            fixed_plan["intent_class"] = "correlation"
            fixed_plan["tool"] = "analysis_tool"
            fixed_plan["operation"] = "correlation"
            fixed_plan["needs_sql"] = True
            fixed_plan["output_type"] = "chart"
            fixed_plan.pop("filter_conditions", None)
            fixed_plan.pop("condition", None)
            return {
                "fixed_plan": fixed_plan,
                "reasoning": "Fallback detected correlation intent and rerouted away from filtering.",
            }

        if any(w in question_lc for w in ["trend", "pattern", "change"]):
            dt_cols = (schema or {}).get("datetime_columns", [])
            if dt_cols:
                fixed_plan["intent"] = "timeseries"
                fixed_plan["intent_class"] = "time_series"
                fixed_plan["tool"] = "time_series_tool"
                fixed_plan["needs_sql"] = False
                fixed_plan["date_column"] = dt_cols[0]
            else:
                fixed_plan["intent"] = "trend_analysis"
                fixed_plan["intent_class"] = "trend_analysis"
                fixed_plan["tool"] = "analysis_tool"
                fixed_plan["operation"] = "describe"
                fixed_plan["needs_sql"] = True
            return {
                "fixed_plan": fixed_plan,
                "reasoning": f"Fallback detected trend intent. {'Using time_series_tool.' if dt_cols else 'No datetime column — using distribution analysis.'}",
            }

        if classified_intent == "aggregation":
            if any(token in question_lc for token in ["average", "avg", "mean"]):
                fixed_plan["agg_function"] = "mean"
            elif "count" in question_lc:
                fixed_plan["agg_function"] = "count"
            elif "max" in question_lc or "highest" in question_lc:
                fixed_plan["agg_function"] = "max"
            elif "min" in question_lc or "lowest" in question_lc:
                fixed_plan["agg_function"] = "min"
            else:
                fixed_plan["agg_function"] = str(
                    fixed_plan.get("agg_function") or "sum"
                ).lower()

            group_by = fixed_plan.get("group_by") or []
            if isinstance(group_by, str):
                group_by = [group_by]

            fixed_plan["intent"] = "aggregation"
            fixed_plan["intent_class"] = "aggregation"
            fixed_plan["tool"] = "analysis_tool"
            fixed_plan["needs_sql"] = True
            fixed_plan["operation"] = "groupby" if group_by else "aggregate"
            fixed_plan["output_type"] = "table" if group_by else "scalar"
            fixed_plan.pop("chart_type", None)
            return {
                "fixed_plan": fixed_plan,
                "reasoning": "Fallback preserved aggregation intent and repaired the aggregation execution shape.",
            }

        return {
            "fixed_plan": fixed_plan,
            "reasoning": (
                "No LLM repair backend was available, so semantic column mapping "
                "could not be corrected safely."
            ),
        }

    @staticmethod
    def _schema_column_names(schema: Dict[str, Any]) -> List[str]:
        names: List[str] = []
        for column in schema.get("columns", []) or []:
            if isinstance(column, dict):
                name = column.get("name")
                if name:
                    names.append(str(name))
            elif isinstance(column, str):
                names.append(column)
        return names

    @staticmethod
    def _schema_summary(schema: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "dataset": schema.get("dataset"),
            "source_type": schema.get("source_type"),
            "columns": ReflectionAgent._schema_column_names(schema),
            "dtypes": schema.get("dtypes", {}),
            "sample_rows": schema.get("sample_rows", []),
            "numeric_columns": schema.get("numeric_columns", []),
            "categorical_columns": schema.get("categorical_columns", []),
            "datetime_columns": schema.get("datetime_columns", []),
        }

    @staticmethod
    def _result_summary(result: Any) -> Dict[str, Any]:
        if result is None:
            return {"type": "none", "empty": True}
        if isinstance(result, pd.DataFrame):
            preview = result.head(5).to_dict(orient="records")
            return {
                "type": "dataframe",
                "empty": result.empty,
                "row_count": int(len(result)),
                "columns": [str(col) for col in result.columns],
                "preview": preview,
            }
        if isinstance(result, dict):
            return {"type": "dict", "keys": list(result.keys())[:20], "empty": len(result) == 0}
        if isinstance(result, (list, tuple)):
            return {"type": "list", "length": len(result), "preview": list(result)[:5]}
        return {"type": type(result).__name__, "value": str(result)[:500]}
