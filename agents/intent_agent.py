"""
agents/intent_agent.py
----------------------
Intent classification agent used ahead of planning.

The classifier is deliberately narrow: it decides whether the user is asking
for aggregation, filtering, grouping, visualization, or general analysis.
That label is then enforced downstream so aggregation requests do not drift
into stats-only or visualization-only paths.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


try:
    from openai import OpenAI
    _OPENROUTER_AVAILABLE = True
except ImportError:
    _OPENROUTER_AVAILABLE = False


_SYSTEM_PROMPT = """\
You are an intent classification system.

Classify the user query into exactly one of:
- aggregation
- filtering
- grouping
- visualization
- general_analysis

Rules:
- "total", "sum" -> aggregation
- "average", "mean" -> aggregation
- "count" -> aggregation
- Do not confuse aggregation with general analysis
- Prefer aggregation when a query includes both an aggregation keyword and grouping language such as "by" or "per"
- Return ONLY valid JSON

Return JSON:
{
  "intent": "...",
  "confidence": 0.0,
  "reason": "..."
}
"""

_USER_TEMPLATE = """\
User Query:
{question}

Output JSON:"""


class IntentAgent:
    OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
    VALID_INTENTS = {
        "aggregation",
        "filtering",
        "grouping",
        "visualization",
        "general_analysis",
    }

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

    def classify_intent(self, question: str) -> Dict[str, Any]:
        if _OPENROUTER_AVAILABLE and self.openrouter_key:
            llm_result = self._classify_with_openrouter(question)
            if llm_result:
                return llm_result
        return self._fallback_classification(question)

    def _classify_with_openrouter(self, question: str) -> Optional[Dict[str, Any]]:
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
                    {"role": "user", "content": _USER_TEMPLATE.format(question=question or "")},
                ],
                temperature=0,
                response_format={"type": "json_object"},
                extra_headers=extra_headers or None,
            )
            parsed = json.loads((response.choices[0].message.content or "").strip())
            intent = str(parsed.get("intent", "")).strip().lower()
            confidence = float(parsed.get("confidence", 0.0) or 0.0)
            reason = str(parsed.get("reason", "")).strip()
            if intent in self.VALID_INTENTS:
                return {
                    "intent": intent,
                    "confidence": max(0.0, min(confidence, 1.0)),
                    "reason": reason or "LLM intent classification.",
                }
        except Exception as exc:
            logger.warning("[IntentAgent] OpenRouter classification failed: %s", exc)
        return None

    def _fallback_classification(self, question: str) -> Dict[str, Any]:
        q = (question or "").strip().lower()

        if any(token in q for token in ["plot", "chart", "graph", "visualize", "histogram", "scatter"]):
            return {
                "intent": "visualization",
                "confidence": 0.9,
                "reason": "Visualization wording detected in the query.",
            }

        aggregation_patterns = [
            r"\btotal\b",
            r"\bsum\b",
            r"\baverage\b",
            r"\bavg\b",
            r"\bmean\b",
            r"\bcount\b",
        ]
        if any(re.search(pattern, q) for pattern in aggregation_patterns):
            return {
                "intent": "aggregation",
                "confidence": 0.95,
                "reason": "Aggregation keyword detected in the query.",
            }

        if (
            " where " in f" {q} "
            or any(token in q for token in ["greater than", "less than", "equal to", "between", "filter"])
            or re.search(r"(>=|<=|!=|=|>|<)", q)
        ):
            return {
                "intent": "filtering",
                "confidence": 0.88,
                "reason": "Filtering condition detected in the query.",
            }

        if any(token in q for token in [" by ", " per ", "group by", "grouped by", "each "]):
            return {
                "intent": "grouping",
                "confidence": 0.82,
                "reason": "Grouping language detected in the query.",
            }

        return {
            "intent": "general_analysis",
            "confidence": 0.65,
            "reason": "Defaulted to general analysis because no stronger signal was found.",
        }
