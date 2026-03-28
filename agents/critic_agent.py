"""
agents/critic_agent.py
-----------------------
Hard validation gate inserted AFTER answer_agent in the workflow.

The critic inspects the final answer for quality issues:
  - missing or empty explanation
  - weak reasoning (no specific data values cited)
  - hallucinated values not present in tool outputs
  - missing visualization justification when a chart was generated

If issues are found the critic rewrites the answer; otherwise it approves.
The output is ALWAYS non-empty.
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
You are a quality-assurance critic for a data analytics platform.

You receive:
- The original user query
- The final answer produced by the answer agent
- Tool outputs (data, stats, chart info) that were used to generate the answer
- The execution plan that was followed

Your job is to validate the answer and either APPROVE it or REWRITE it.

CHECK FOR THESE ISSUES:
1. MISSING EXPLANATION — answer is empty, generic ("Analysis complete"), or lacks substance
2. WEAK REASONING — answer makes claims without citing specific values from the tool outputs
3. HALLUCINATED VALUES — answer contains numbers or facts NOT present in the tool outputs
4. MISSING VIZ JUSTIFICATION — a chart was generated but the answer does not mention what it shows
5. INCOMPLETE — answer does not address the user's actual question

RULES:
- If ALL checks pass → return status "approved" with the original answer
- If ANY check fails → return status "needs_revision" with an improved_answer
- The improved_answer MUST fix all detected issues
- The improved_answer MUST be grounded ONLY in the provided tool outputs
- NEVER return an empty improved_answer
- Keep the improved answer structured: Insight Summary, Key Findings, Recommendation

Return ONLY valid JSON:
{
  "status": "approved" or "needs_revision",
  "issues": ["list of issues found, empty if approved"],
  "improved_answer": "the corrected answer text (same as original if approved)"
}
"""

_USER_TEMPLATE = """\
User query:
{question}

Final answer from answer agent:
{answer}

Tool outputs (ground truth):
{tool_outputs}

Execution plan:
{plan}

Chart generated: {has_chart}

Validate and return JSON:"""


class CriticAgent:
    """Hard validation gate that ensures answer quality before final output."""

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

    def validate(
        self,
        *,
        question: str,
        answer: str,
        tool_outputs: Dict[str, Any],
        plan: Dict[str, Any],
        has_chart: bool = False,
    ) -> Dict[str, Any]:
        """
        Validate the final answer.

        Returns
        -------
        dict with keys: status, issues, improved_answer
        """
        issues = self._rule_based_checks(
            answer=answer,
            tool_outputs=tool_outputs,
            has_chart=has_chart,
        )

        if not issues and answer and len(answer.strip()) > 20:
            return {
                "status": "approved",
                "issues": [],
                "improved_answer": answer,
            }

        if _OPENROUTER_AVAILABLE and self.openrouter_key:
            llm_result = self._validate_with_llm(
                question=question,
                answer=answer,
                tool_outputs=tool_outputs,
                plan=plan,
                has_chart=has_chart,
            )
            if llm_result:
                return llm_result

        improved = self._fallback_improve(
            answer=answer,
            tool_outputs=tool_outputs,
            plan=plan,
            issues=issues,
        )
        return {
            "status": "needs_revision" if issues else "approved",
            "issues": issues,
            "improved_answer": improved,
        }

    def _rule_based_checks(
        self,
        *,
        answer: str,
        tool_outputs: Dict[str, Any],
        has_chart: bool,
    ) -> List[str]:
        """Fast deterministic checks before LLM validation."""
        issues: List[str] = []
        text = (answer or "").strip()

        if not text or len(text) < 10:
            issues.append("MISSING_EXPLANATION: Answer is empty or too short.")
            return issues

        generic_phrases = [
            "analysis complete",
            "no specific insights",
            "the query was processed",
        ]
        if any(p in text.lower() for p in generic_phrases) and len(text) < 100:
            issues.append("WEAK_REASONING: Answer is generic without specific data values.")

        if has_chart and not any(
            w in text.lower()
            for w in ["chart", "plot", "graph", "visual", "figure", "shows", "displays"]
        ):
            issues.append("MISSING_VIZ_JUSTIFICATION: A chart was generated but not referenced.")

        has_numbers = bool(re.search(r"\d+\.?\d*", text))
        stats = tool_outputs.get("stats") or {}
        if stats and not has_numbers and "value" not in text.lower():
            issues.append("WEAK_REASONING: Answer does not cite specific values from the computed result.")

        return issues

    def _validate_with_llm(
        self,
        *,
        question: str,
        answer: str,
        tool_outputs: Dict[str, Any],
        plan: Dict[str, Any],
        has_chart: bool,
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

            safe_outputs = _json_safe_truncated(tool_outputs, max_chars=3000)
            prompt = _USER_TEMPLATE.format(
                question=question or "",
                answer=answer or "(empty)",
                tool_outputs=json.dumps(safe_outputs, indent=2, default=str),
                plan=json.dumps(plan or {}, indent=2, default=str),
                has_chart="Yes" if has_chart else "No",
            )
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                response_format={"type": "json_object"},
                extra_headers=extra_headers or None,
            )
            parsed = json.loads((response.choices[0].message.content or "").strip())
            status = str(parsed.get("status", "approved")).lower().strip()
            issues = parsed.get("issues") or []
            improved = str(parsed.get("improved_answer") or answer or "").strip()
            if not improved:
                improved = answer or "Analysis complete."
            return {
                "status": status if status in ("approved", "needs_revision") else "approved",
                "issues": issues if isinstance(issues, list) else [],
                "improved_answer": improved,
            }
        except Exception as exc:
            logger.warning("[CriticAgent] LLM validation failed: %s", exc)
        return None

    def _fallback_improve(
        self,
        *,
        answer: str,
        tool_outputs: Dict[str, Any],
        plan: Dict[str, Any],
        issues: List[str],
    ) -> str:
        """Deterministic answer improvement when LLM is unavailable."""
        if answer and len(answer.strip()) > 20 and not issues:
            return answer

        parts = [answer.strip()] if answer and answer.strip() else []

        stats = tool_outputs.get("stats") or {}
        if isinstance(stats, dict):
            desc = stats.get("descriptive") or {}
            if isinstance(desc, dict):
                for col, s in list(desc.items())[:2]:
                    if isinstance(s, dict) and "mean" in s:
                        parts.append(
                            f"{col}: mean={s['mean']}, min={s['min']}, max={s['max']}."
                        )

            value = stats.get("value")
            if value is not None:
                parts.append(f"Computed value: {value}.")

        if not parts:
            parts.append("Analysis complete. The query was processed successfully.")

        return " ".join(parts)


def _json_safe_truncated(obj: Any, max_chars: int = 3000) -> Any:
    """Recursively convert to JSON-safe types and truncate large payloads."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        result = {}
        budget = max_chars
        for k, v in obj.items():
            if budget <= 0:
                result["__truncated__"] = True
                break
            safe = _json_safe_truncated(v, max_chars=max(200, budget // 2))
            chunk = json.dumps(safe, default=str)
            budget -= len(chunk)
            result[k] = safe
        return result
    if isinstance(obj, list):
        return [_json_safe_truncated(item, max_chars=max(100, max_chars // len(obj))) for item in obj[:20]]
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            return str(obj)
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    return obj
