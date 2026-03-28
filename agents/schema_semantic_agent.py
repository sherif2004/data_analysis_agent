"""
agents/schema_semantic_agent.py
--------------------------------
Semantic column mapping: resolves user natural-language column references
to actual dataset column names.

Example: "revenue" → "sales_amount_usd", "job" → "occupation"

Uses LLM when available; falls back to fuzzy string matching.
"""

from __future__ import annotations

import json
import logging
import os
import re
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

try:
    from openai import OpenAI
    _OPENROUTER_AVAILABLE = True
except ImportError:
    _OPENROUTER_AVAILABLE = False


_SYSTEM_PROMPT = """\
You are a column-mapping specialist for a data analytics platform.

Given:
- A user query mentioning column names in natural language
- The actual dataset columns with their types and sample values

Your job: identify which actual columns the user is referring to.

Rules:
- Map EVERY user-mentioned field to the closest actual column
- Use semantic similarity (e.g. "revenue" → "sales_amount_usd")
- If no match exists, set the value to null
- Return ONLY columns that exist in the schema
- Return ONLY valid JSON

Return JSON:
{
  "mappings": {
    "<user_term>": "<actual_column_name or null>"
  },
  "confidence": 0.0-1.0,
  "notes": "<optional explanation>"
}
"""

_USER_TEMPLATE = """\
User query: {question}

Available columns:
{columns}

Column types:
{dtypes}

Sample values:
{samples}

Return JSON mappings:"""


class SchemaSemanticAgent:
    """Maps user natural-language references to actual dataset column names."""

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

    def resolve(
        self,
        *,
        question: str,
        schema: Dict[str, Any],
        plan: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Resolve column references in the question/plan against the schema.

        Returns
        -------
        dict with keys: mappings, confidence, resolved_plan
          - mappings: {user_term: actual_column}
          - confidence: float 0–1
          - resolved_plan: plan with columns replaced (if plan was provided)
        """
        columns = self._extract_column_names(schema)
        if not columns:
            return {"mappings": {}, "confidence": 0.0, "resolved_plan": plan or {}}

        if _OPENROUTER_AVAILABLE and self.openrouter_key:
            result = self._resolve_with_llm(question=question, schema=schema, columns=columns)
            if result:
                resolved_plan = self._apply_mappings(plan or {}, result.get("mappings", {}), columns)
                result["resolved_plan"] = resolved_plan
                return result

        mappings = self._fuzzy_resolve(question=question, columns=columns)
        resolved_plan = self._apply_mappings(plan or {}, mappings, columns)
        return {
            "mappings": mappings,
            "confidence": 0.7 if mappings else 0.0,
            "resolved_plan": resolved_plan,
        }

    def _resolve_with_llm(
        self,
        *,
        question: str,
        schema: Dict[str, Any],
        columns: List[str],
    ) -> Optional[Dict[str, Any]]:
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

            dtypes = schema.get("dtypes", {})
            samples = schema.get("sample_rows", [])[:3]

            prompt = _USER_TEMPLATE.format(
                question=question,
                columns=json.dumps(columns),
                dtypes=json.dumps(dtypes, default=str),
                samples=json.dumps(samples, default=str)[:1000],
            )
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
            mappings = parsed.get("mappings", {})
            validated = {
                k: v for k, v in mappings.items()
                if isinstance(v, str) and v in columns
            }
            return {
                "mappings": validated,
                "confidence": float(parsed.get("confidence", 0.8)),
            }
        except Exception as exc:
            logger.warning("[SemanticAgent] LLM resolve failed: %s", exc)
        return None

    def _fuzzy_resolve(
        self,
        *,
        question: str,
        columns: List[str],
    ) -> Dict[str, str]:
        """Fallback: extract candidate terms from question and fuzzy-match to columns."""
        words = re.findall(r"[a-zA-Z_]\w*", question.lower())
        col_lower = {c.lower(): c for c in columns}
        mappings: Dict[str, str] = {}

        for word in words:
            if len(word) < 3:
                continue
            if word in col_lower:
                mappings[word] = col_lower[word]
                continue
            best_score = 0.0
            best_col = ""
            for cl, original in col_lower.items():
                score = SequenceMatcher(None, word, cl).ratio()
                if score > best_score:
                    best_score = score
                    best_col = original
            if best_score >= 0.6:
                mappings[word] = best_col

        return mappings

    def _apply_mappings(
        self,
        plan: Dict[str, Any],
        mappings: Dict[str, str],
        valid_columns: List[str],
    ) -> Dict[str, Any]:
        """Replace unrecognised column references in the plan with mapped columns."""
        if not mappings or not plan:
            return plan

        resolved = dict(plan)
        col_fields = [
            "column", "agg_column", "value_column", "date_column",
            "rank_column", "label_column", "sort_by",
        ]
        reverse_map = {k.lower(): v for k, v in mappings.items()}

        for field_name in col_fields:
            val = resolved.get(field_name)
            if isinstance(val, str) and val.strip() and val not in valid_columns:
                mapped = reverse_map.get(val.lower().strip())
                if mapped:
                    resolved[field_name] = mapped

        group_by = resolved.get("group_by") or []
        if isinstance(group_by, str):
            group_by = [group_by]
        if isinstance(group_by, list):
            resolved["group_by"] = [
                reverse_map.get(g.lower().strip(), g) if g not in valid_columns else g
                for g in group_by
            ]

        return resolved

    @staticmethod
    def _extract_column_names(schema: Dict[str, Any]) -> List[str]:
        names: List[str] = []
        for col in schema.get("columns", []):
            if isinstance(col, dict):
                name = col.get("name")
                if name:
                    names.append(str(name))
            elif isinstance(col, str):
                names.append(col)
        return names
