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

Your task is to repair a failed or low-quality execution plan.

Rules:
- Return ONLY valid JSON
- Keep the fixed plan executable and schema-aware
- Use only columns that exist in the provided schema
- Avoid repeating the same mistake
- If the previous plan failed due to incorrect column mapping, fix the column name using semantic similarity from the available schema.
- Use the provided user intent, dtypes, and sample rows to choose the right column.
- If the classified intent is aggregation, do not convert the task into stats, summaries, or distribution analysis.
- If the classified intent is aggregation and the plan is missing an operation or valid column, repair those fields while keeping it an aggregation query.
- If the result was empty, relax filters or correct the aggregation only when it still matches the user intent.
- If an aggregation query produced a chart instead of a scalar or introduced unrelated columns, correct the plan to a scalar/table aggregation and remove visualization.
- Preserve the user's analytical intent unless it is impossible

Return JSON:
{
  "fixed_plan": { ... },
  "reasoning": "<short explanation of the fix>"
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
                return llm_response

        if not allow_fallback:
            raise RuntimeError("ReflectionAgent could not produce a valid repair plan.")

        return self._fallback_fix(
            question=question,
            plan=plan,
            error=error,
            result=result,
            transformations=transformations,
            schema=schema,
            intent=intent,
        )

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
