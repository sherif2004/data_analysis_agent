"""
agents/memory_agent.py
-----------------------
Session, dataset, and visualization memory for the analytics platform.

Three memory layers:
  A) Session Memory — recent queries, filters, charts within a conversation
  B) Dataset Memory — schema summary, column meanings, detected time column, key metrics
  C) Visualization Memory — last chart config for "same chart" / "like before" follow-ups

Storage is in-memory (dict) for now, designed for future Redis/vector DB migration.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional

logger = logging.getLogger(__name__)

_MAX_SESSION_HISTORY = 50
_MAX_DATASET_CACHE = 20


@dataclass
class SessionEntry:
    """Single entry in session history."""
    question: str
    intent: str
    plan: Dict[str, Any] = field(default_factory=dict)
    filters: List[Dict[str, Any]] = field(default_factory=list)
    chart_config: Optional[Dict[str, Any]] = None
    answer_summary: str = ""
    timestamp: float = field(default_factory=time.time)


@dataclass
class DatasetProfile:
    """Cached understanding of a dataset."""
    name: str
    schema_summary: Dict[str, Any] = field(default_factory=dict)
    column_meanings: Dict[str, str] = field(default_factory=dict)
    time_column: Optional[str] = None
    key_metrics: List[str] = field(default_factory=list)
    row_count: int = 0
    last_accessed: float = field(default_factory=time.time)


class MemoryAgent:
    """
    Manages session, dataset, and visualization memory.

    Usage
    -----
    >>> mem = MemoryAgent()
    >>> mem.update_session(question="total sales", intent="aggregation", plan={...})
    >>> ctx = mem.get_context(question="now by region", dataset="sales")
    """

    def __init__(self) -> None:
        self._session_history: Deque[SessionEntry] = deque(maxlen=_MAX_SESSION_HISTORY)
        self._dataset_profiles: Dict[str, DatasetProfile] = {}
        self._last_chart: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------
    # Session Memory
    # ------------------------------------------------------------------

    def update_session(
        self,
        *,
        question: str,
        intent: str = "",
        plan: Optional[Dict[str, Any]] = None,
        filters: Optional[List[Dict[str, Any]]] = None,
        chart_config: Optional[Dict[str, Any]] = None,
        answer_summary: str = "",
    ) -> None:
        """Append a query to session history."""
        entry = SessionEntry(
            question=question,
            intent=intent,
            plan=plan or {},
            filters=filters or [],
            chart_config=chart_config,
            answer_summary=answer_summary,
        )
        self._session_history.append(entry)

        if chart_config:
            self._last_chart = dict(chart_config)

        logger.debug("[MemoryAgent] Session updated: %s", question[:60])

    def get_session_history(self, last_n: int = 10) -> List[Dict[str, Any]]:
        """Return the last N session entries as dicts."""
        entries = list(self._session_history)[-last_n:]
        return [
            {
                "question": e.question,
                "intent": e.intent,
                "filters": e.filters,
                "answer_summary": e.answer_summary[:200],
                "timestamp": e.timestamp,
            }
            for e in entries
        ]

    def get_previous_filters(self) -> List[Dict[str, Any]]:
        """Return filters from the most recent query that had filters."""
        for entry in reversed(self._session_history):
            if entry.filters:
                return entry.filters
        return []

    # ------------------------------------------------------------------
    # Dataset Memory
    # ------------------------------------------------------------------

    def update_dataset(
        self,
        *,
        name: str,
        schema: Optional[Dict[str, Any]] = None,
        column_meanings: Optional[Dict[str, str]] = None,
        time_column: Optional[str] = None,
        key_metrics: Optional[List[str]] = None,
    ) -> None:
        """Store or update a dataset profile."""
        profile = self._dataset_profiles.get(name)
        if profile is None:
            profile = DatasetProfile(name=name)
            self._dataset_profiles[name] = profile

        if schema:
            profile.schema_summary = {
                "dataset": schema.get("dataset", name),
                "columns": [
                    c.get("name") if isinstance(c, dict) else c
                    for c in schema.get("columns", [])
                ],
                "numeric_columns": schema.get("numeric_columns", []),
                "categorical_columns": schema.get("categorical_columns", []),
                "datetime_columns": schema.get("datetime_columns", []),
                "row_count": schema.get("row_count", 0),
            }
            profile.row_count = schema.get("row_count", 0)

        if column_meanings:
            profile.column_meanings.update(column_meanings)
        if time_column is not None:
            profile.time_column = time_column
        if key_metrics is not None:
            profile.key_metrics = key_metrics

        profile.last_accessed = time.time()
        self._evict_datasets()

    def get_dataset_profile(self, name: str) -> Optional[Dict[str, Any]]:
        """Return the cached dataset profile as a dict."""
        profile = self._dataset_profiles.get(name)
        if profile is None:
            return None
        profile.last_accessed = time.time()
        return {
            "name": profile.name,
            "schema_summary": profile.schema_summary,
            "column_meanings": profile.column_meanings,
            "time_column": profile.time_column,
            "key_metrics": profile.key_metrics,
            "row_count": profile.row_count,
        }

    def _evict_datasets(self) -> None:
        if len(self._dataset_profiles) <= _MAX_DATASET_CACHE:
            return
        oldest = min(self._dataset_profiles, key=lambda k: self._dataset_profiles[k].last_accessed)
        del self._dataset_profiles[oldest]

    # ------------------------------------------------------------------
    # Visualization Memory
    # ------------------------------------------------------------------

    def update_chart(self, config: Dict[str, Any]) -> None:
        """Store the latest chart configuration."""
        self._last_chart = dict(config) if config else None

    def get_last_chart(self) -> Optional[Dict[str, Any]]:
        """Return the last chart config for 'same chart' / 'like before' queries."""
        return dict(self._last_chart) if self._last_chart else None

    def is_chart_followup(self, question: str) -> bool:
        """Detect if the user is asking for a chart variation."""
        q = (question or "").lower()
        triggers = [
            "same chart", "like before", "same plot", "same graph",
            "but for", "same visualization", "update the chart",
            "modify the chart", "change the chart",
        ]
        return any(t in q for t in triggers)

    # ------------------------------------------------------------------
    # Unified Context (for planner / answer agents)
    # ------------------------------------------------------------------

    def get_context(
        self,
        question: str = "",
        dataset: str = "",
    ) -> str:
        """
        Build a context string combining session history and dataset memory.

        This is the primary interface for other agents that need memory context.
        """
        parts: List[str] = []

        history = self.get_session_history(last_n=5)
        if history:
            recent = [f"  - {h['question']}" for h in history[-3:]]
            parts.append("Recent queries:\n" + "\n".join(recent))

        prev_filters = self.get_previous_filters()
        if prev_filters:
            parts.append(f"Previous filters: {prev_filters}")

        if dataset:
            profile = self.get_dataset_profile(dataset)
            if profile:
                if profile.get("time_column"):
                    parts.append(f"Known time column: {profile['time_column']}")
                if profile.get("key_metrics"):
                    parts.append(f"Key metrics: {profile['key_metrics']}")
                if profile.get("column_meanings"):
                    meanings = [f"{k}={v}" for k, v in list(profile["column_meanings"].items())[:5]]
                    parts.append(f"Column meanings: {', '.join(meanings)}")

        last_chart = self.get_last_chart()
        if last_chart and self.is_chart_followup(question):
            parts.append(f"Previous chart config: {last_chart}")

        return "\n".join(parts) if parts else ""

    def update_context(
        self,
        *,
        question: str,
        intent: str = "",
        plan: Optional[Dict[str, Any]] = None,
        filters: Optional[List[Dict[str, Any]]] = None,
        chart_config: Optional[Dict[str, Any]] = None,
        answer_summary: str = "",
        dataset_name: str = "",
        schema: Optional[Dict[str, Any]] = None,
    ) -> None:
        """One-call update for both session and dataset memory."""
        self.update_session(
            question=question,
            intent=intent,
            plan=plan,
            filters=filters,
            chart_config=chart_config,
            answer_summary=answer_summary,
        )
        if dataset_name and schema:
            self.update_dataset(name=dataset_name, schema=schema)
