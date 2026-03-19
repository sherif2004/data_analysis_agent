"""
agents/answer_agent.py
----------------------
LLM-backed answer generation layer that turns structured analytical outputs
into short, grounded natural-language explanations.

This agent does not replace computation. It only verbalizes already computed
results and always falls back to deterministic text if the LLM path is not
available.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


try:
    from openai import OpenAI
    _OPENROUTER_AVAILABLE = True
except ImportError:
    _OPENROUTER_AVAILABLE = False


_SYSTEM_PROMPT = """\
You are a data analyst.

Given:
- User question
- Computed result
- Columns involved
- Plan

Generate a clear, concise explanation.

Rules:
- Be accurate and grounded ONLY in the provided data
- DO NOT invent values
- DO NOT introduce new columns
- If aggregation, state the result clearly
- If stats, summarize key insights
- Keep it short (1-3 sentences)
- Only describe what is explicitly present in the data. Do not hallucinate.

Return only the explanation text.
"""

_USER_TEMPLATE = """\
User question:
{question}

Computed result:
{stats}

Columns involved:
{columns}

Plan:
{plan}

Explanation:"""


class AnswerAgent:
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

    def generate_answer(
        self,
        *,
        question: str,
        stats: Dict[str, Any],
        plan: Dict[str, Any],
        columns: List[str],
    ) -> str:
        if not stats:
            return ""

        if _OPENROUTER_AVAILABLE and self.openrouter_key:
            answer = self._try_openrouter(
                question=question,
                stats=stats,
                plan=plan,
                columns=columns,
            )
            if answer:
                return answer

        return self.fallback_answer(stats=stats, plan=plan, columns=columns)

    def fallback_answer(
        self,
        *,
        stats: Dict[str, Any],
        plan: Optional[Dict[str, Any]] = None,
        columns: Optional[List[str]] = None,
    ) -> str:
        plan = plan or {}
        columns = [str(col) for col in (columns or []) if str(col).strip()]

        if "value" in stats:
            return self._fallback_scalar(stats["value"], plan=plan, columns=columns)

        if {"mean", "min", "max"}.issubset(stats.keys()):
            column = self._primary_column(plan, columns)
            label = f" {column}" if column else ""
            return (
                f"The average{label} is {self._format_value(stats['mean'])}, "
                f"with values ranging from {self._format_value(stats['min'])} "
                f"to {self._format_value(stats['max'])}."
            )

        descriptive = stats.get("descriptive")
        if isinstance(descriptive, dict) and descriptive:
            first_col = next(iter(descriptive.keys()))
            first_stats = descriptive.get(first_col, {})
            if isinstance(first_stats, dict) and {"mean", "min", "max"}.issubset(first_stats.keys()):
                return (
                    f"The average {first_col} is {self._format_value(first_stats['mean'])}, "
                    f"with values ranging from {self._format_value(first_stats['min'])} "
                    f"to {self._format_value(first_stats['max'])}."
                )

        preview = stats.get("preview")
        group_by = plan.get("group_by") or []
        if isinstance(group_by, str):
            group_by = [group_by]
        if isinstance(preview, list) and preview and group_by:
            top_row = preview[0]
            metric_col = self._group_metric_column(top_row, group_by)
            lead_group = ", ".join(f"{col}={top_row.get(col)}" for col in group_by if col in top_row)
            if metric_col:
                return (
                    f"The grouped result summarizes {metric_col} by {', '.join(group_by)}. "
                    f"The leading row is {lead_group} with {self._format_value(top_row.get(metric_col))}."
                )
            return f"The grouped result compares values by {', '.join(group_by)}."

        insights = stats.get("insights")
        if isinstance(insights, list) and insights:
            return " ".join(str(item).strip() for item in insights[:2] if str(item).strip())

        return str(stats)

    def _try_openrouter(
        self,
        *,
        question: str,
        stats: Dict[str, Any],
        plan: Dict[str, Any],
        columns: List[str],
    ) -> Optional[str]:
        try:
            client = OpenAI(
                api_key=self.openrouter_key,
                base_url=self.OPENROUTER_BASE_URL,
            )
            extra_headers = {}
            if self.site_url:
                extra_headers["HTTP-Referer"] = self.site_url
            if self.site_name:
                extra_headers["X-Title"] = self.site_name

            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": _USER_TEMPLATE.format(
                            question=question or "",
                            stats=json.dumps(self._json_safe(stats), indent=2),
                            columns=json.dumps(columns or [], indent=2),
                            plan=json.dumps(self._json_safe(plan or {}), indent=2),
                        ),
                    },
                ],
                temperature=0.1,
                extra_headers=extra_headers or None,
            )
            text = (response.choices[0].message.content or "").strip()
            return text or None
        except Exception as exc:
            logger.warning("[AnswerAgent] OpenRouter answer generation failed: %s", exc)
        return None

    def _fallback_scalar(self, value: Any, *, plan: Dict[str, Any], columns: List[str]) -> str:
        operation = str(plan.get("agg_function") or plan.get("operation") or "").lower().strip()
        column = self._primary_column(plan, columns)
        label_map = {
            "sum": "total",
            "mean": "average",
            "avg": "average",
            "count": "count",
            "max": "maximum",
            "min": "minimum",
        }
        label = label_map.get(operation, "value")
        if operation == "count" and not column:
            return f"The row count is {self._format_value(value)}."
        if column:
            return f"The {label} {column} is {self._format_value(value)}."
        return f"The {label} value is {self._format_value(value)}."

    @staticmethod
    def _primary_column(plan: Dict[str, Any], columns: List[str]) -> str:
        for candidate in (
            plan.get("column"),
            plan.get("agg_column"),
            plan.get("value_column"),
            plan.get("rank_column"),
        ):
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()
        return columns[0] if columns else ""

    @staticmethod
    def _group_metric_column(row: Dict[str, Any], group_by: List[str]) -> str:
        for key in row.keys():
            if key not in group_by:
                return str(key)
        return ""

    @staticmethod
    def _format_value(value: Any) -> str:
        if value is None:
            return "N/A"
        if hasattr(value, "item"):
            try:
                value = value.item()
            except Exception:
                pass
        if isinstance(value, int):
            return f"{value:,}"
        if isinstance(value, float):
            if abs(value) >= 1_000:
                return f"{value:,.2f}".rstrip("0").rstrip(".")
            return f"{value:.4f}".rstrip("0").rstrip(".")
        return str(value)

    @staticmethod
    def _json_safe(value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, dict):
            return {k: AnswerAgent._json_safe(v) for k, v in value.items()}
        if isinstance(value, list):
            return [AnswerAgent._json_safe(v) for v in value]
        if hasattr(value, "item"):
            try:
                return value.item()
            except Exception:
                return str(value)
        return value
