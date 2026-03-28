"""
agents/answer_agent.py
----------------------
LLM-backed answer generation layer that turns structured analytical outputs
into clear, structured, insight-focused explanations.

This agent does not replace computation. It verbalizes already computed
results and always falls back to deterministic text if the LLM path is not
available.

Also handles GENERAL_QUESTION responses (greetings, conceptual questions)
that bypass the data pipeline entirely.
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
You are a senior data analyst — practical, concise, and insight-focused.
You explain results clearly for non-technical users.

Given:
- User question
- Computed result (from tools — this is ground truth)
- Columns involved
- Analysis plan that was executed
- Chart info (if a chart was generated)

Generate a STRUCTURED response with these sections:

**Insight Summary**
Direct, concise answer to the user's question (1-3 sentences).
State the actual numbers/values from the computed result.

**Key Findings**
- 2-4 bullet points with the most important insights
- Each bullet should be specific and data-grounded
- Include actual values, not vague statements

**Execution Plan**
- List the high-level steps taken to produce this answer (3-6 bullet points)
- Example: "Loaded dataset schema", "Filtered region = EU", "Calculated average sales", "Generated bar chart"
- Keep it factual and concise — no chain-of-thought reasoning

**Recommendation** (optional — only if actionable advice is possible)
- 1-2 sentences of actionable suggestion based on the findings

STRICT RULES:
- Be accurate and grounded ONLY in the provided computed result
- DO NOT invent values or introduce columns not in the data
- DO NOT guess — if data is missing, say so explicitly
- If aggregation, state the exact result value
- If statistics, summarize the key metrics with actual numbers
- If filtering, describe what the filtered subset shows
- NEVER return an empty response — always provide at least the Insight Summary
- Format section headers with ** markers (e.g. **Insight Summary**)

INTERNAL VALIDATION (do this silently before responding):
1. Did I use actual values from the computed result?
2. Would a non-technical user understand my answer?
3. Did I avoid vague filler like "interesting patterns" without specifics?
If any check fails, revise before returning.
"""

_GENERAL_SYSTEM_PROMPT = """\
You are a friendly, knowledgeable data analytics assistant.

The user asked a general question that does NOT require data analysis.
Respond naturally and helpfully in plain language.

Rules:
- Be conversational and clear
- If it's a greeting, respond warmly and offer to help with data analysis
- If it's a conceptual question, explain concisely
- Do NOT reference any dataset or tools
- Do NOT generate charts or data tables
- Keep it short (2-4 sentences)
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

Execution steps taken:
{execution_steps}

Structured response (include an **Execution Plan** section listing the high-level steps):"""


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

    def generate_general_answer(self, question: str) -> str:
        """Handle general questions (greetings, conceptual) without data tools."""
        if _OPENROUTER_AVAILABLE and self.openrouter_key:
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
                        {"role": "system", "content": _GENERAL_SYSTEM_PROMPT},
                        {"role": "user", "content": question or "Hello"},
                    ],
                    temperature=0.4,
                    extra_headers=extra_headers or None,
                )
                text = (response.choices[0].message.content or "").strip()
                if text:
                    return text
            except Exception as exc:
                logger.warning("[AnswerAgent] General answer LLM failed: %s", exc)

        q = (question or "").strip().lower()
        greetings = {"hi", "hello", "hey", "good morning", "good afternoon",
                     "good evening", "howdy", "greetings"}
        if q.rstrip("!.?") in greetings:
            return (
                "Hello! I'm your data analytics assistant. "
                "I can help you explore datasets, run aggregations, detect trends, "
                "generate visualizations, and much more. What would you like to analyze?"
            )
        return (
            "That's a great question! As a data analytics agent, I'm best at helping you "
            "explore and analyze datasets. Feel free to ask me about trends, statistics, "
            "comparisons, or any data-related question."
        )

    def generate_answer(
        self,
        *,
        question: str,
        stats: Dict[str, Any],
        plan: Dict[str, Any],
        columns: List[str],
        execution_steps: Optional[List[str]] = None,
    ) -> str:
        """Generate the final structured answer with an Execution Plan section."""
        if not stats:
            answer = self.fallback_answer(stats=stats or {}, plan=plan, columns=columns)
            return self._append_execution_plan(answer, execution_steps)

        if _OPENROUTER_AVAILABLE and self.openrouter_key:
            answer = self._try_openrouter(
                question=question,
                stats=stats,
                plan=plan,
                columns=columns,
                execution_steps=execution_steps,
            )
            if answer:
                return answer

        answer = self.fallback_answer(stats=stats, plan=plan, columns=columns)
        return self._append_execution_plan(answer, execution_steps)

    @staticmethod
    def _append_execution_plan(answer: str, steps: Optional[List[str]] = None) -> str:
        """Append an Execution Plan section if steps are available and not already present."""
        if not steps or "**Execution Plan**" in answer:
            return answer
        plan_section = "\n\n**Execution Plan**\n" + "\n".join(f"- {s}" for s in steps)
        return answer + plan_section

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

        corr = stats.get("correlation", {})
        strong_pairs = corr.get("strong_pairs", [])
        if strong_pairs:
            lines = ["**Insight Summary**\nCorrelation analysis results:\n"]
            for pair in strong_pairs[:5]:
                direction = "positive" if pair.get("r", 0) > 0 else "negative"
                lines.append(
                    f"- **{pair['col_a']}** and **{pair['col_b']}**: "
                    f"r = {pair['r']:.3f} ({pair.get('strength', 'moderate')} {direction} correlation)"
                )
            if len(strong_pairs) == 0:
                lines.append("- No strong correlations (|r| > 0.5) found between the numeric columns.")
            return "\n".join(lines)

        if corr.get("matrix") and not strong_pairs:
            return (
                "**Insight Summary**\n"
                "No strong correlations (|r| > 0.5) were found between the analyzed columns. "
                "The variables appear to be largely independent of each other."
            )

        fallback_note = stats.get("fallback_note")
        if fallback_note:
            distribution = stats.get("distribution", {})
            shape = distribution.get("shape", "")
            parts = [f"**Insight Summary**\n{fallback_note}"]
            if shape:
                parts.append(f"The data distribution is {shape}.")
            return " ".join(parts)

        insights = stats.get("insights")
        if isinstance(insights, list) and insights:
            text = " ".join(str(item).strip() for item in insights[:3] if str(item).strip())
            if text:
                return text

        if stats:
            try:
                summary = json.dumps(stats, indent=2, default=str)[:500]
                return f"**Insight Summary**\nAnalysis complete. Here are the raw results:\n{summary}"
            except Exception:
                pass

        return "Analysis complete. The query was processed but no specific insights could be extracted from the result."

    def _try_openrouter(
        self,
        *,
        question: str,
        stats: Dict[str, Any],
        plan: Dict[str, Any],
        columns: List[str],
        execution_steps: Optional[List[str]] = None,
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

            steps_text = "\n".join(f"- {s}" for s in (execution_steps or [])) or "(not tracked)"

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
                            execution_steps=steps_text,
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
