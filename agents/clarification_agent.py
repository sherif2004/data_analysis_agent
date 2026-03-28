"""
agents/clarification_agent.py
-------------------------------
Detects ambiguous user queries and generates a single concise
clarification question rather than guessing the wrong interpretation.

Trigger conditions:
  - Multiple plausible interpretations (e.g. "by region" vs "over time")
  - Missing required context (column name, aggregation type)
  - Vague references when dataset has many similar columns

The agent NEVER proceeds with analysis when it asks for clarification.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

try:
    from openai import OpenAI
    _OPENROUTER_AVAILABLE = True
except ImportError:
    _OPENROUTER_AVAILABLE = False


_SYSTEM_PROMPT = """\
You are an ambiguity-detection agent for a data analytics platform.

Given:
- A user query
- The dataset schema (columns, types)
- The intent classification

Decide whether the query is CLEAR enough to proceed or AMBIGUOUS.

A query is AMBIGUOUS when:
1. It could mean two or more different analyses (e.g. "show sales" — by region? over time? total?)
2. It references a column name that matches multiple schema columns equally well
3. It is missing a critical piece of information (which column, which aggregation, which time range)
4. It uses pronouns or vague references without prior context

A query is CLEAR when:
- The intent, columns, and operation can be determined with reasonable confidence
- Even if approximate, the closest interpretation is unambiguous

Rules:
- If CLEAR → return needs_clarification: false
- If AMBIGUOUS → return needs_clarification: true with exactly ONE short clarification question
- The clarification question must be specific and offer concrete options
- NEVER ask more than one question at a time
- Keep the question under 30 words

Return ONLY valid JSON:
{
  "needs_clarification": true/false,
  "clarification_question": "..." or null,
  "reason": "brief explanation",
  "ambiguity_type": "multiple_interpretations" | "missing_column" | "missing_aggregation" | "vague_reference" | null
}
"""

_USER_TEMPLATE = """\
User query: {question}
Intent: {intent}
Confidence: {confidence}

Dataset columns: {columns}
Numeric columns: {numeric}
Categorical columns: {categorical}
Datetime columns: {datetime}

Session context (recent queries):
{session_context}

JSON:"""


class ClarificationAgent:
    """Detects ambiguous queries and asks for clarification before proceeding."""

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

    def check(
        self,
        *,
        question: str,
        schema: Dict[str, Any],
        intent: str = "",
        confidence: float = 0.0,
        session_context: str = "",
    ) -> Dict[str, Any]:
        """
        Check whether the query needs clarification.

        Returns
        -------
        dict with keys: needs_clarification, clarification_question, reason, ambiguity_type
        """
        if confidence >= 0.90:
            return self._clear()

        if _OPENROUTER_AVAILABLE and self.openrouter_key:
            result = self._check_with_llm(
                question=question,
                schema=schema,
                intent=intent,
                confidence=confidence,
                session_context=session_context,
            )
            if result is not None:
                return result

        return self._rule_based_check(
            question=question,
            schema=schema,
            intent=intent,
            confidence=confidence,
        )

    def _check_with_llm(
        self,
        *,
        question: str,
        schema: Dict[str, Any],
        intent: str,
        confidence: float,
        session_context: str,
    ) -> Optional[Dict[str, Any]]:
        try:
            client = OpenAI(
                api_key=self.openrouter_key,
                base_url=self.OPENROUTER_BASE_URL,
            )
            columns = _column_names(schema)
            prompt = _USER_TEMPLATE.format(
                question=question,
                intent=intent,
                confidence=f"{confidence:.2f}",
                columns=json.dumps(columns),
                numeric=json.dumps(schema.get("numeric_columns", [])),
                categorical=json.dumps(schema.get("categorical_columns", [])),
                datetime=json.dumps(schema.get("datetime_columns", [])),
                session_context=session_context or "(none)",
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
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
                response_format={"type": "json_object"},
                extra_headers=extra_headers or None,
            )
            parsed = json.loads((response.choices[0].message.content or "").strip())
            needs = bool(parsed.get("needs_clarification", False))
            q_text = str(parsed.get("clarification_question") or "").strip()
            return {
                "needs_clarification": needs,
                "clarification_question": q_text if needs else None,
                "reason": str(parsed.get("reason", "")).strip(),
                "ambiguity_type": parsed.get("ambiguity_type"),
            }
        except Exception as exc:
            logger.warning("[ClarificationAgent] LLM check failed: %s", exc)
        return None

    def _rule_based_check(
        self,
        *,
        question: str,
        schema: Dict[str, Any],
        intent: str,
        confidence: float,
    ) -> Dict[str, Any]:
        """Deterministic ambiguity detection."""
        q = (question or "").lower().strip()

        if len(q.split()) <= 2 and intent == "general_analysis":
            num = schema.get("numeric_columns", [])
            cat = schema.get("categorical_columns", [])
            if len(num) > 3 and len(cat) > 2:
                return {
                    "needs_clarification": True,
                    "clarification_question": (
                        f"Your query is quite broad. Would you like a summary of the dataset, "
                        f"or analysis of a specific column like {num[0]} or {cat[0]}?"
                    ),
                    "reason": "Very short query with large schema — ambiguous target.",
                    "ambiguity_type": "multiple_interpretations",
                }

        vague_patterns = [r"^show\s+\w+$", r"^analyze\s+\w+$", r"^get\s+\w+$"]
        for pattern in vague_patterns:
            if re.match(pattern, q):
                return {
                    "needs_clarification": True,
                    "clarification_question": (
                        "Could you be more specific? For example, would you like a total, "
                        "average, trend over time, or comparison by category?"
                    ),
                    "reason": "Vague action verb with single target.",
                    "ambiguity_type": "missing_aggregation",
                }

        dt_cols = schema.get("datetime_columns", [])
        if intent in ("trend_analysis", "trend") and not dt_cols:
            num = schema.get("numeric_columns", [])
            if len(num) > 1:
                return {
                    "needs_clarification": False,
                    "clarification_question": None,
                    "reason": (
                        "No datetime column found. Will perform distribution/index-based analysis as fallback. "
                        f"Numeric columns available: {num[:5]}"
                    ),
                    "ambiguity_type": None,
                }

        return self._clear()

    @staticmethod
    def _clear() -> Dict[str, Any]:
        return {
            "needs_clarification": False,
            "clarification_question": None,
            "reason": "Query is clear enough to proceed.",
            "ambiguity_type": None,
        }


def _column_names(schema: Dict[str, Any]) -> List[str]:
    names: List[str] = []
    for col in schema.get("columns", []):
        if isinstance(col, dict):
            name = col.get("name")
            if name:
                names.append(str(name))
        elif isinstance(col, str):
            names.append(col)
    return names
