"""
agents/dataset_router_agent.py
---------------------------------
Multi-dataset support: selects the right dataset(s) based on the user query
when multiple datasets are loaded in the platform.

Responsibilities:
  - Match user query to the most relevant dataset
  - Support explicit dataset references ("in the sales data…")
  - Fall back to the currently active dataset
  - Indicate when a cross-dataset join might be needed
"""

from __future__ import annotations

import json
import logging
import os
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

try:
    from openai import OpenAI
    _OPENROUTER_AVAILABLE = True
except ImportError:
    _OPENROUTER_AVAILABLE = False

_SYSTEM_PROMPT = """\
You are a dataset routing agent for a multi-dataset analytics platform.

Given:
- A user query
- A list of available datasets with their schemas (columns, types)
- The currently active dataset

Your job: decide which dataset(s) the user is referring to.

Rules:
- If the user explicitly names a dataset, select it
- If the query references columns that exist in only one dataset, select that one
- If ambiguous, prefer the currently active dataset
- If the query requires data from multiple datasets, indicate a join is needed
- Return ONLY valid JSON

Return JSON:
{
  "selected_dataset": "<dataset_name>",
  "confidence": 0.0-1.0,
  "reason": "...",
  "needs_join": false,
  "join_datasets": []
}
"""


class DatasetRouterAgent:
    """Routes queries to the correct dataset in a multi-dataset environment."""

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

    def route(
        self,
        *,
        question: str,
        available_datasets: Dict[str, Dict[str, Any]],
        active_dataset: str = "",
    ) -> Dict[str, Any]:
        """
        Select the best dataset for the user query.

        Parameters
        ----------
        question           : The user's natural-language query.
        available_datasets : {name: schema_dict} for each loaded dataset.
        active_dataset     : Currently active dataset name.

        Returns
        -------
        dict with: selected_dataset, confidence, reason, needs_join, join_datasets
        """
        if len(available_datasets) <= 1:
            name = active_dataset or next(iter(available_datasets), "")
            return {
                "selected_dataset": name,
                "confidence": 1.0,
                "reason": "Only one dataset available.",
                "needs_join": False,
                "join_datasets": [],
            }

        if _OPENROUTER_AVAILABLE and self.openrouter_key:
            result = self._route_with_llm(
                question=question,
                available_datasets=available_datasets,
                active_dataset=active_dataset,
            )
            if result:
                return result

        return self._rule_based_route(
            question=question,
            available_datasets=available_datasets,
            active_dataset=active_dataset,
        )

    def _route_with_llm(
        self,
        *,
        question: str,
        available_datasets: Dict[str, Dict[str, Any]],
        active_dataset: str,
    ) -> Optional[Dict[str, Any]]:
        try:
            client = OpenAI(
                api_key=self.openrouter_key,
                base_url=self.OPENROUTER_BASE_URL,
            )
            ds_summary = {}
            for name, schema in available_datasets.items():
                cols = []
                for c in schema.get("columns", []):
                    cols.append(c.get("name") if isinstance(c, dict) else c)
                ds_summary[name] = {
                    "columns": cols[:20],
                    "row_count": schema.get("row_count", 0),
                }

            prompt = (
                f"User query: {question}\n"
                f"Active dataset: {active_dataset}\n"
                f"Available datasets:\n{json.dumps(ds_summary, indent=2, default=str)}\n"
                f"Select the best dataset. Return JSON:"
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
            selected = str(parsed.get("selected_dataset", "")).strip()
            if selected not in available_datasets:
                return None
            return {
                "selected_dataset": selected,
                "confidence": float(parsed.get("confidence", 0.8)),
                "reason": str(parsed.get("reason", "")),
                "needs_join": bool(parsed.get("needs_join", False)),
                "join_datasets": parsed.get("join_datasets") or [],
            }
        except Exception as exc:
            logger.warning("[DatasetRouter] LLM routing failed: %s", exc)
        return None

    def _rule_based_route(
        self,
        *,
        question: str,
        available_datasets: Dict[str, Dict[str, Any]],
        active_dataset: str,
    ) -> Dict[str, Any]:
        """Keyword and column overlap matching."""
        q = question.lower()
        scores: Dict[str, float] = {}

        for name, schema in available_datasets.items():
            score = 0.0
            if name.lower() in q:
                score += 5.0
            name_sim = SequenceMatcher(None, q, name.lower()).ratio()
            score += name_sim

            cols = []
            for c in schema.get("columns", []):
                cols.append((c.get("name") if isinstance(c, dict) else c) or "")
            for col in cols:
                if col.lower() in q:
                    score += 2.0

            if name == active_dataset:
                score += 1.0

            scores[name] = score

        best = max(scores, key=scores.get)  # type: ignore[arg-type]
        return {
            "selected_dataset": best,
            "confidence": min(scores[best] / 10.0, 1.0),
            "reason": f"Best column/name overlap score for '{best}'.",
            "needs_join": False,
            "join_datasets": [],
        }
