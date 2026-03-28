"""
agents/intent_agent.py
----------------------
LLM-driven intent classification agent.

Two-level classification:
  1. Category — GENERAL_QUESTION  vs  DATA_ANALYSIS
  2. Intent   — fine-grained label used by downstream agents

General questions (greetings, conceptual, non-data) bypass the tool pipeline
entirely and receive a direct natural-language response.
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
You are an intelligent intent classification system for a data analytics platform.

Your job is to understand the user's TRUE intent using reasoning — NOT rigid keyword matching.

Step 1 — Classify the query into one of TWO categories:

  A) GENERAL_QUESTION
     • Greetings (hi, hello, hey, good morning)
     • Conceptual / educational questions (what is…, explain…, why does…, how does…)
     • Questions that do NOT require working with the loaded dataset
     • Casual conversation or platform usage questions

  B) DATA_ANALYSIS
     • Requires working with the dataset (aggregation, filtering, grouping, statistics)
     • Requires transformation, computation, or querying the data
     • May benefit from visualization or charts
     • Involves time-based reasoning (trend, forecast, seasonality, anomaly)
     • Asks about specific column values, distributions, or patterns in the data

Step 2 — If DATA_ANALYSIS, assign a fine-grained intent:
  • aggregation      — sum, total, average, mean, count, max, min
  • filtering        — where, filter, rows matching a condition, comparisons with explicit conditions
  • grouping         — by, per, each, group by, breakdown
  • correlation      — correlation between X and Y, relationship between columns, does X affect Y, scatter
  • trend_analysis   — trend, pattern, how does it change, growth, decline (may or may NOT involve time)
  • visualization    — plot, chart, graph, visualize, show me a chart
  • time_series      — forecast, predict, seasonality, anomaly detection, explicitly mentions "over time"
  • general_analysis — any other data question not covered above

CRITICAL ROUTING RULES (must follow):

CORRELATION detection:
- "correlation between age and income" → correlation (NOT filtering)
- "relationship between X and Y" → correlation
- "does X affect Y" → correlation
- "how are X and Y related" → correlation
- "scatter plot of X vs Y" → correlation (with visualization)
- NEVER route correlation queries to filtering

TREND vs TIME_SERIES distinction:
- "what is the trend" / "show the trend" → trend_analysis (may not require datetime)
- "trend over time" / "forecast next month" → time_series (requires temporal data)
- "how has X changed" → trend_analysis (time-agnostic until confirmed)
- "pattern in X" → trend_analysis

FILTERING — only when the user explicitly asks to filter, subset, or apply a condition:
- "where age > 30" → filtering
- "filter by region" → filtering
- "show only rows where..." → filtering
- NEVER classify statistical analysis (correlation, trend) as filtering

IMPORTANT REASONING RULES:
- Use semantic understanding, not just keyword detection
- "What is the average salary?" → DATA_ANALYSIS (aggregation) — it references data
- "What is a standard deviation?" → GENERAL_QUESTION — it is a conceptual question
- "Hi, can you help me?" → GENERAL_QUESTION — it is a greeting
- "Correlation between age and fnlwgt" → DATA_ANALYSIS (correlation) — NOT filtering
- "What is the trend" → DATA_ANALYSIS (trend_analysis) — does NOT require datetime
- Prefer aggregation when a query includes both an aggregation word AND grouping language (by/per)

Return ONLY valid JSON:
{
  "category": "general_question" or "data_analysis",
  "intent": "<one of: general_question, aggregation, filtering, grouping, correlation, trend_analysis, visualization, time_series, general_analysis>",
  "confidence": 0.0,
  "reason": "<1-sentence explanation of your reasoning>"
}
"""

_USER_TEMPLATE = """\
User Query:
{question}

Output JSON:"""


class IntentAgent:
    OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
    VALID_INTENTS = {
        "general_question",
        "aggregation",
        "filtering",
        "grouping",
        "correlation",
        "trend_analysis",
        "visualization",
        "time_series",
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
            category = str(parsed.get("category", "data_analysis")).strip().lower()
            intent = str(parsed.get("intent", "")).strip().lower()
            confidence = float(parsed.get("confidence", 0.0) or 0.0)
            reason = str(parsed.get("reason", "")).strip()

            if category == "general_question":
                intent = "general_question"

            if intent in self.VALID_INTENTS:
                return {
                    "category": category,
                    "intent": intent,
                    "confidence": max(0.0, min(confidence, 1.0)),
                    "reason": reason or "LLM intent classification.",
                }
        except Exception as exc:
            logger.warning("[IntentAgent] OpenRouter classification failed: %s", exc)
        return None

    def _fallback_classification(self, question: str) -> Dict[str, Any]:
        q = (question or "").strip().lower()

        greetings = {"hi", "hello", "hey", "good morning", "good afternoon",
                     "good evening", "howdy", "greetings", "yo", "sup"}
        if q.strip().rstrip("!.?") in greetings:
            return {
                "category": "general_question",
                "intent": "general_question",
                "confidence": 0.95,
                "reason": "Greeting detected.",
            }

        conceptual_starts = [
            "what is a ", "what is an ", "what are ", "explain ",
            "define ", "why does ", "why do ", "how does ", "how do ",
            "tell me about ", "can you explain ", "what does ",
        ]
        if any(q.startswith(p) for p in conceptual_starts):
            data_signals = [
                "column", "row", "dataset", "average", "total", "sum",
                "count", "mean", "min", "max", "by ", "per ", "filter",
                "where", "trend", "forecast", "anomal",
            ]
            if not any(s in q for s in data_signals):
                return {
                    "category": "general_question",
                    "intent": "general_question",
                    "confidence": 0.85,
                    "reason": "Conceptual or educational question that does not reference the dataset.",
                }

        correlation_patterns = [
            r"correlat\w*\s+between",
            r"correlat\w*\s+of",
            r"correlation",
            r"relationship\s+between",
            r"related\s+to",
            r"does\s+\w+\s+affect",
            r"how\s+are\s+\w+\s+and\s+\w+\s+related",
            r"\w+\s+vs\.?\s+\w+",
        ]
        if any(re.search(p, q) for p in correlation_patterns):
            return {
                "category": "data_analysis",
                "intent": "correlation",
                "confidence": 0.95,
                "reason": "Correlation or relationship analysis detected.",
            }

        ts_explicit = ["over time", "forecast", "predict", "seasonality", "seasonal", "time series"]
        if any(p in q for p in ts_explicit):
            return {
                "category": "data_analysis",
                "intent": "time_series",
                "confidence": 0.90,
                "reason": "Explicit temporal or forecasting language detected.",
            }

        trend_patterns = [
            "trend", "pattern", "how does it change", "how has",
            "growth", "decline", "spike", "unusual", "anomal",
        ]
        if any(p in q for p in trend_patterns):
            return {
                "category": "data_analysis",
                "intent": "trend_analysis",
                "confidence": 0.85,
                "reason": "Trend or pattern analysis detected (time-agnostic).",
            }

        if any(token in q for token in ["scatter"]):
            return {
                "category": "data_analysis",
                "intent": "correlation",
                "confidence": 0.85,
                "reason": "Scatter plot implies correlation analysis.",
            }

        if any(token in q for token in ["plot", "chart", "graph", "visualize", "histogram"]):
            return {
                "category": "data_analysis",
                "intent": "visualization",
                "confidence": 0.9,
                "reason": "Visualization wording detected in the query.",
            }

        aggregation_patterns = [
            r"\btotal\b", r"\bsum\b", r"\baverage\b",
            r"\bavg\b", r"\bmean\b", r"\bcount\b",
        ]
        if any(re.search(pattern, q) for pattern in aggregation_patterns):
            return {
                "category": "data_analysis",
                "intent": "aggregation",
                "confidence": 0.95,
                "reason": "Aggregation keyword detected in the query.",
            }

        if (
            " where " in f" {q} "
            or any(token in q for token in ["greater than", "less than", "equal to", "filter"])
            or re.search(r"(>=|<=|!=|>|<)\s*\d", q)
        ):
            return {
                "category": "data_analysis",
                "intent": "filtering",
                "confidence": 0.88,
                "reason": "Explicit filtering condition detected in the query.",
            }

        if any(token in q for token in [" by ", " per ", "group by", "grouped by", "each "]):
            return {
                "category": "data_analysis",
                "intent": "grouping",
                "confidence": 0.82,
                "reason": "Grouping language detected in the query.",
            }

        return {
            "category": "data_analysis",
            "intent": "general_analysis",
            "confidence": 0.65,
            "reason": "Defaulted to general analysis because no stronger signal was found.",
        }
