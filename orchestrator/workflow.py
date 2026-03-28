"""
orchestrator/workflow.py
-------------------------
LangGraph multi-agent workflow — upgraded with TimeSeries node.

Graph topology
--------------
    START
      ↓
    planner_node          (PlannerAgent → structured plan)
      ↓
    [conditional routing]
      ├── "timeseries" → ts_node → reflection_node ─┬─ retry → timeseries
      │                                              └─ done  → memory_node → END
      ├── "sql"        → sql_node → execute_node → reflection_node ─┬─ retry → sql
      │                                                              └─ done  → stats_node → viz_node → memory_node → END
      └── "memory"     → memory_node → END   (meta / schema queries)

New in this version
-------------------
- ts_node: calls TimeSeriesTool when intent is forecast/trend/anomaly
- reflection_node: validates results, repairs plans, retries up to a max
- WorkflowState gains retry/reflection bookkeeping keys
- _route_after_planner and _route_after_reflection handle bounded retries
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional, TypedDict

import pandas as pd

from agents.reflection_agent import is_bad_result
from engine.json_pipeline_builder import build_pipeline_from_plan

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Typed workflow state
# ---------------------------------------------------------------------------

class WorkflowState(TypedDict, total=False):
    # Input
    question:      str
    dataset_name:  str
    csv_path:      str
    source_type:   str
    dataset_checksum: str
    schema:        Dict
    openrouter_key: Optional[str]
    model:         Optional[str]
    classified_intent: str
    intent_confidence: float
    intent_reason: str

    # Planner output
    messages:      List[Dict[str, Any]]
    raw_data:      Any
    current_data:  Any
    transformations: List[Dict[str, Any]]
    plan:          Dict
    intent:        str
    decision:      Dict[str, Any]
    output_type:   str

    # SQL agent output
    sql:           str
    sql_method:    str
    query_language: str
    mongo_pipeline: List[Dict[str, Any]]

    # Query result
    df:            Optional[pd.DataFrame]
    last_result:   Any
    query_error:   Optional[str]
    row_count:     int
    execution_ms:  float
    truncated:     bool
    retries:       int
    reflection_retry: bool
    reflection_notes: Optional[str]

    # Stats + viz
    stats:         Dict
    figure:        Any
    viz_config:    Dict
    viz_decision:  Dict[str, Any]
    chart_explanations: List[str]
    dashboard:     Optional[Dict[str, Any]]

    # Time-series result (new)
    ts_result:     Optional[Any]   # TSResult dataclass

    # Memory
    memory_context: str

    # Critic agent
    critic_status:  str                  # "approved" | "needs_revision"
    critic_issues:  List[str]

    # Clarification agent
    needs_clarification: bool
    clarification_question: Optional[str]

    # Semantic mapping
    column_mappings: Dict[str, str]

    # Execution plan tracking
    execution_steps: List[str]

    # Final
    explanation:    str
    answer_summary: str
    insights:       List[str]
    error:          Optional[str]
    total_time_ms:  float
    tool_output:    Dict[str, Any]


# ---------------------------------------------------------------------------
# Time-series intent keywords — defined in timeseries_tool, re-exported here
# ---------------------------------------------------------------------------

from agents.timeseries_tool import TS_KEYWORDS, is_timeseries_question  # noqa: F401


# ---------------------------------------------------------------------------
# AnalyticsWorkflow
# ---------------------------------------------------------------------------

class AnalyticsWorkflow:
    """
    LangGraph-orchestrated analytics pipeline.

    Usage
    -----
    >>> wf = AnalyticsWorkflow(engine, planner, sql_agent, stats_agent,
    ...                        viz_agent, ts_tool, memory, cache)
    >>> result = wf.run("Forecast revenue for next 30 days", schema, "sales.csv")
    """

    def __init__(
        self,
        query_engine,
        json_worker_client,
        planner_agent,
        sql_agent,
        stats_agent,
        viz_agent,
        answer_agent = None,
        intent_agent = None,
        reflection_agent = None,
        ts_tool       = None,   # TimeSeriesTool instance (optional)
        vector_memory = None,
        query_cache   = None,
        max_reflection_retries: int = 3,
        critic_agent  = None,
        memory_agent  = None,
        semantic_agent = None,
        clarification_agent = None,
        dataset_router = None,
    ) -> None:
        self.engine       = query_engine
        self.json_worker  = json_worker_client
        self.planner      = planner_agent
        self.sql          = sql_agent
        self.stats        = stats_agent
        self.viz          = viz_agent
        self.answer       = answer_agent
        self.intent_classifier = intent_agent
        self.reflection   = reflection_agent
        self.ts           = ts_tool
        self.memory       = vector_memory
        self.cache        = query_cache
        self.max_reflection_retries = max(0, int(max_reflection_retries))
        self.critic       = critic_agent
        self.session_memory = memory_agent
        self.semantic     = semantic_agent
        self.clarification = clarification_agent
        self.dataset_router = dataset_router
        self._graph       = self._build_graph()

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(
        self,
        question:       str,
        schema:         Dict,
        csv_path:       str,
        dataset_name:   Optional[str] = None,
        source_type:    Optional[str] = None,
        dataset_checksum: Optional[str] = None,
        openrouter_key: Optional[str] = None,
        model:          Optional[str] = None,
    ) -> WorkflowState:
        """Execute the full analytics pipeline. Always returns, never raises."""
        t0 = time.perf_counter()

        if self.reflection is not None and hasattr(self.reflection, "reset_attempts"):
            self.reflection.reset_attempts()

        session_ctx = ""
        session_mem = self._get_session_memory()
        if session_mem:
            session_ctx = session_mem.get_context(question=question, dataset=dataset_name or "")

        initial: WorkflowState = {
            "question":       question,
            "dataset_name":   dataset_name or schema.get("dataset", ""),
            "csv_path":       csv_path,
            "source_type":    source_type or schema.get("source_type", "csv"),
            "dataset_checksum": dataset_checksum or "",
            "schema":         schema,
            "openrouter_key": openrouter_key,
            "model":          model,
            "classified_intent": "",
            "intent":         "",
            "intent_confidence": 0.0,
            "intent_reason":  "",
            "messages":       [],
            "raw_data":       None,
            "current_data":   None,
            "transformations": [],
            "memory_context": session_ctx or self._get_context(question, dataset_name),
            "tool_output":    self._empty_tool_output(),
            "decision":       {},
            "output_type":    "chart",
            "explanation":    "",
            "viz_decision":   {},
            "chart_explanations": [],
            "dashboard":      None,
            "last_result":    None,
            "query_error":    None,
            "error":          None,
            "row_count":      0,
            "execution_ms":   0.0,
            "truncated":      False,
            "retries":        0,
            "reflection_retry": False,
            "reflection_notes": None,
            "critic_status":  "",
            "critic_issues":  [],
            "needs_clarification": False,
            "clarification_question": None,
            "column_mappings": {},
            "execution_steps": [f"Received query: '{question[:60]}...'"] if len(question) > 60 else [f"Received query: '{question}'"],
        }

        try:
            final = (
                self._run_langgraph(initial)
                if self._graph is not None
                else self._run_sequential(initial)
            )
            final["total_time_ms"] = (time.perf_counter() - t0) * 1000
            return final
        except Exception as exc:
            logger.error(f"[Workflow] Unhandled error: {exc}", exc_info=True)
            return {
                **initial,
                "error": str(exc),
                "tool_output": {
                    **self._empty_tool_output(),
                    "explanation": str(exc),
                },
                "total_time_ms": (time.perf_counter() - t0) * 1000,
            }

    # ------------------------------------------------------------------
    # LangGraph construction
    # ------------------------------------------------------------------

    def _build_graph(self):
        try:
            from langgraph.graph import StateGraph, END

            b = StateGraph(WorkflowState)
            b.add_node("intent",     self._intent_node)
            b.add_node("clarification", self._clarification_node)
            b.add_node("general_answer", self._general_answer_node)
            b.add_node("semantic_mapping", self._semantic_mapping_node)
            b.add_node("planner",    self._planner_node)
            b.add_node("timeseries", self._ts_node)
            b.add_node("sql",        self._sql_node)
            b.add_node("execute",    self._execute_node)
            b.add_node("reflection", self._reflection_node)
            b.add_node("stats",      self._stats_node)
            b.add_node("answer",     self._answer_node)
            b.add_node("critic",     self._critic_node)
            b.add_node("viz",        self._viz_node)
            b.add_node("memory",     self._memory_node)

            b.set_entry_point("intent")
            b.add_conditional_edges(
                "intent",
                self._route_after_intent,
                {
                    "general_answer": "general_answer",
                    "clarification": "clarification",
                    "planner": "planner",
                },
            )
            b.add_edge("general_answer", "memory")
            b.add_conditional_edges(
                "clarification",
                self._route_after_clarification,
                {
                    "memory": "memory",
                    "semantic_mapping": "semantic_mapping",
                },
            )
            b.add_edge("semantic_mapping", "planner")

            b.add_conditional_edges(
                "planner",
                self._route_after_planner,
                {
                    "timeseries": "timeseries",
                    "sql":        "sql",
                    "reflection": "reflection",
                    "memory":     "memory",
                },
            )

            b.add_edge("timeseries", "reflection")
            b.add_edge("sql",        "execute")
            b.add_edge("execute",    "reflection")
            b.add_conditional_edges(
                "reflection",
                self._route_after_reflection,
                {
                    "timeseries": "timeseries",
                    "sql":        "sql",
                    "stats":      "stats",
                    "answer":     "answer",
                    "memory":     "memory",
                },
            )
            b.add_edge("stats",      "answer")
            b.add_conditional_edges(
                "answer",
                self._route_after_answer,
                {
                    "viz": "viz",
                    "critic": "critic",
                    "memory": "memory",
                },
            )
            b.add_edge("critic",     "viz")
            b.add_conditional_edges(
                "viz",
                self._route_after_viz,
                {
                    "memory": "memory",
                },
            )
            b.add_edge("memory",     END)

            graph = b.compile()
            logger.info("[Workflow] LangGraph graph compiled (with critic, semantic, clarification nodes).")
            return graph
        except ImportError:
            logger.warning("[Workflow] langgraph not installed — sequential mode.")
            return None
        except Exception as exc:
            logger.warning(f"[Workflow] Graph compile error: {exc}")
            return None

    # ------------------------------------------------------------------
    # Routing
    # ------------------------------------------------------------------

    def _route_after_intent(self, state: WorkflowState) -> str:
        """Route general questions directly, others through clarification check."""
        intent = str(state.get("classified_intent") or state.get("intent") or "").lower().strip()
        if intent == "general_question":
            return "general_answer"
        return "clarification"

    def _route_after_clarification(self, state: WorkflowState) -> str:
        """If clarification needed, stop pipeline and return question to user."""
        if state.get("needs_clarification"):
            return "memory"
        return "semantic_mapping"

    def _route_after_viz(self, state: WorkflowState) -> str:
        return "memory"

    def _route_after_planner(self, state: WorkflowState) -> str:
        if state.get("query_error"):
            return "reflection" if state.get("plan") else "memory"

        decision = state.get("decision", {})
        plan = state.get("plan", {})
        tool = str(decision.get("tool", "")).lower().strip()
        intent = str(state.get("intent") or plan.get("intent") or "general").lower().strip()
        intent_class = str(plan.get("intent_class") or "").lower().strip()

        if intent in ("correlation", "trend_analysis") or intent_class in ("correlation", "trend_analysis"):
            return "sql"

        if tool == "time_series_tool":
            return "timeseries"
        if tool in {"dataset_summary_tool", "cleaning_tool"}:
            return "memory"
        if tool in ("filter_tool", "sql_query_tool", "analysis_tool"):
            return "sql"

        needs_sql = plan.get("needs_sql", True)
        if intent in ("timeseries", "forecast", "anomaly", "seasonality", "anomaly_detection"):
            return "timeseries"
        if intent == "trend" and state.get("schema", {}).get("datetime_columns"):
            return "timeseries"
        if intent == "trend":
            return "sql"
        if intent == "meta" or not needs_sql:
            return "memory"
        return "sql"

    def _route_after_reflection(self, state: WorkflowState) -> str:
        if state.get("reflection_retry"):
            intent = str(state.get("intent", "")).lower().strip()
            if intent in {"timeseries", "forecast", "anomaly", "seasonality", "anomaly_detection"}:
                return "timeseries"
            return "sql"

        if state.get("query_error") or state.get("error"):
            return "memory"

        classified_intent = str(state.get("classified_intent") or "").lower().strip()
        intent = str(state.get("intent", "")).lower().strip()
        intent_class = str(state.get("plan", {}).get("intent_class") or "").lower().strip()

        if classified_intent == "aggregation":
            return "answer"
        if classified_intent in ("correlation", "trend_analysis") or intent_class in ("correlation", "trend_analysis"):
            return "stats"
        if intent in {"meta", "cleaning"}:
            return "memory"
        if intent in {"timeseries", "forecast", "trend", "anomaly", "seasonality", "anomaly_detection"}:
            return "memory"
        return "stats"

    def _route_after_answer(self, state: WorkflowState) -> str:
        if state.get("query_error") or state.get("error"):
            return "memory"
        return "critic"

    # ------------------------------------------------------------------
    # Nodes
    # ------------------------------------------------------------------

    def _intent_node(self, state: WorkflowState) -> WorkflowState:
        logger.info(f"[Workflow:intent] Q: {state['question'][:80]}")
        classifier = self._get_intent_classifier()
        if classifier is None:
            return {
                **state,
                "intent": "general_analysis",
                "intent_confidence": 0.0,
                "intent_reason": "Intent classifier unavailable; using planner only.",
            }

        try:
            result = classifier.classify_intent(state.get("question", ""))
        except Exception as exc:
            logger.warning("[Workflow:intent] Classification failed: %s", exc)
            result = {
                "category": "data_analysis",
                "intent": "general_analysis",
                "confidence": 0.0,
                "reason": str(exc),
            }

        classified_intent = str(result.get("intent") or "general_analysis").strip().lower()
        category = str(result.get("category", "data_analysis")).strip().lower()
        confidence = float(result.get("confidence", 0.0) or 0.0)
        reason = str(result.get("reason", "")).strip()

        if category == "general_question" or classified_intent == "general_question":
            classified_intent = "general_question"

        return {
            **state,
            "classified_intent": classified_intent,
            "intent": classified_intent,
            "intent_confidence": confidence,
            "intent_reason": reason,
            "execution_steps": self._track_step(state, f"Classified intent: {classified_intent} (confidence: {confidence:.0%})"),
            "transformations": self._append_transformation(
                state,
                {
                    "stage": "intent",
                    "status": "ok",
                    "category": category,
                    "intent": classified_intent,
                    "confidence": confidence,
                    "reason": reason,
                },
            ),
        }

    def _general_answer_node(self, state: WorkflowState) -> WorkflowState:
        """Handle general questions (greetings, conceptual) with a direct LLM response — no tools."""
        logger.info("[Workflow:general_answer] Responding to general question.")
        agent = self._get_answer_agent()
        explanation = ""
        if agent is not None:
            try:
                explanation = agent.generate_general_answer(state.get("question", ""))
            except Exception as exc:
                logger.warning("[Workflow:general_answer] Failed: %s", exc)

        if not explanation:
            explanation = (
                "Hello! I'm your data analytics assistant. "
                "I can help you explore datasets, run aggregations, detect trends, "
                "and generate visualizations. What would you like to analyze?"
            )

        return {
            **state,
            "explanation": explanation,
            "answer_summary": explanation,
            "intent": "general_question",
            "output_type": "text",
            "transformations": self._append_transformation(
                state,
                {
                    "stage": "general_answer",
                    "status": "ok",
                    "note": "General question — no data tools used.",
                },
            ),
        }

    def _clarification_node(self, state: WorkflowState) -> WorkflowState:
        """Check if the query is ambiguous and needs clarification before proceeding."""
        logger.info("[Workflow:clarification] Checking query ambiguity.")
        agent = self._get_clarification_agent()
        session_ctx = ""
        if self.session_memory:
            session_ctx = self.session_memory.get_context(
                question=state.get("question", ""),
                dataset=state.get("dataset_name", ""),
            )
        try:
            result = agent.check(
                question=state.get("question", ""),
                schema=state.get("schema", {}),
                intent=str(state.get("classified_intent") or state.get("intent") or ""),
                confidence=float(state.get("intent_confidence", 0.0) or 0.0),
                session_context=session_ctx,
            )
        except Exception as exc:
            logger.warning("[Workflow:clarification] Failed: %s", exc)
            result = {"needs_clarification": False}

        if result.get("needs_clarification"):
            cq = str(result.get("clarification_question") or "Could you be more specific?")
            return {
                **state,
                "needs_clarification": True,
                "clarification_question": cq,
                "explanation": cq,
                "answer_summary": cq,
                "execution_steps": self._track_step(state, "Detected ambiguous query — asking for clarification"),
                "transformations": self._append_transformation(
                    state,
                    {
                        "stage": "clarification",
                        "status": "needs_clarification",
                        "question": cq,
                        "reason": result.get("reason", ""),
                    },
                ),
            }

        return {
            **state,
            "needs_clarification": False,
            "clarification_question": None,
            "execution_steps": self._track_step(state, "Query is clear — proceeding with analysis"),
            "transformations": self._append_transformation(
                state,
                {"stage": "clarification", "status": "clear"},
            ),
        }

    def _semantic_mapping_node(self, state: WorkflowState) -> WorkflowState:
        """Resolve user language column references to actual dataset columns."""
        logger.info("[Workflow:semantic_mapping] Resolving column references.")
        agent = self._get_semantic_agent()
        try:
            result = agent.resolve(
                question=state.get("question", ""),
                schema=state.get("schema", {}),
                plan=state.get("plan"),
            )
        except Exception as exc:
            logger.warning("[Workflow:semantic_mapping] Failed: %s", exc)
            result = {"mappings": {}, "confidence": 0.0, "resolved_plan": state.get("plan")}

        mappings = result.get("mappings", {})
        return {
            **state,
            "column_mappings": mappings,
            "execution_steps": self._track_step(
                state,
                f"Mapped column references: {mappings}" if mappings else "No column mapping needed",
            ),
            "transformations": self._append_transformation(
                state,
                {
                    "stage": "semantic_mapping",
                    "status": "ok",
                    "mappings": mappings,
                    "confidence": result.get("confidence", 0.0),
                },
            ),
        }

    def _planner_node(self, state: WorkflowState) -> WorkflowState:
        logger.info(f"[Workflow:planner] Q: {state['question'][:80]}")
        planner_context = state.get("memory_context", "")
        classified_intent = str(state.get("classified_intent") or state.get("intent") or "").strip().lower()
        if classified_intent:
            planner_context = (
                f"{planner_context}\n\n"
                f"Detected intent: {classified_intent} "
                f"(confidence={float(state.get('intent_confidence', 0.0) or 0.0):.2f}). "
                f"Reason: {state.get('intent_reason', '')}"
            ).strip()

        plan = self.planner.plan(
            question=state["question"],
            schema=state["schema"],
            context=planner_context,
            allow_fallback=True,
        )
        plan.setdefault("dataset", state.get("dataset_name", ""))

        normalized = self._normalize_plan_and_decision(
            question=state.get("question", ""),
            plan=plan,
            schema=state.get("schema", {}),
        )
        normalized = self._enforce_intent(state, normalized)

        plan_error = self._validate_plan(normalized, state.get("schema", {}))
        validation_error = self._validate_planner_decision(
            csv_path=state.get("csv_path", ""),
            schema=state.get("schema", {}),
            plan=normalized,
            decision=normalized.get("decision", {}),
        )
        combined_error = validation_error or plan_error
        if combined_error:
            return {
                **state,
                "plan": normalized,
                "classified_intent": classified_intent,
                "intent": normalized.get("intent", "general"),
                "intent_confidence": float(state.get("intent_confidence", 0.0) or 0.0),
                "intent_reason": str(state.get("intent_reason", "")),
                "decision": normalized.get("decision", {}),
                "output_type": normalized.get("output_type", self._determine_output_type(normalized)),
                "query_error": combined_error,
                "last_result": None,
                "reflection_retry": False,
                "transformations": self._append_transformation(
                    state,
                    {
                        "stage": "planner",
                        "status": "invalid",
                        "plan": normalized,
                        "error": combined_error,
                    },
                ),
            }

        return {
            **state,
            "plan": normalized,
            "classified_intent": classified_intent,
            "intent": normalized.get("intent", "general"),
            "intent_confidence": float(state.get("intent_confidence", 0.0) or 0.0),
            "intent_reason": str(state.get("intent_reason", "")),
            "decision": normalized.get("decision", {}),
            "output_type": normalized.get("output_type", self._determine_output_type(normalized)),
            "query_error": None,
            "reflection_retry": False,
            "transformations": self._append_transformation(
                state,
                {
                    "stage": "planner",
                    "status": "ok",
                    "plan": normalized,
                },
            ),
        }

    def _ts_node(self, state: WorkflowState) -> WorkflowState:
        """Time-series node — runs TimeSeriesTool."""
        logger.info("[Workflow:timeseries] Running TimeSeriesTool.")

        if self.ts is None:
            from agents.timeseries_tool import TimeSeriesTool
            self.ts = TimeSeriesTool()

        plan     = state.get("plan", {})
        schema   = state.get("schema", {})
        question = state.get("question", "")

        # Resolve columns from plan or schema
        time_col = plan.get("date_column") or (schema.get("datetime_columns") or [None])[0]
        value_col = plan.get("value_column") or plan.get("agg_column") or (schema.get("numeric_columns") or [None])[0]

        if not time_col or not value_col:
            return {**state,
                    "query_error": "Cannot run time-series: no datetime or numeric column found.",
                    "error": None,
                    "last_result": None,
                    "intent": "timeseries"}
        if time_col not in schema.get("datetime_columns", []):
            return {**state, "query_error": f"Time column '{time_col}' is not a datetime column in this dataset.", "error": None, "last_result": None}
        if value_col not in self._schema_column_names(schema):
            return {**state, "query_error": f"Value column '{value_col}' does not exist in this dataset.", "error": None, "last_result": None}

        df, load_error = self._load_dataframe_for_timeseries(
            state=state,
            plan=plan,
            time_col=time_col,
            value_col=value_col,
        )
        if load_error:
            return {**state, "query_error": load_error, "error": None, "last_result": None}

        # Parse periods from question
        import re as _re
        periods_match = _re.search(r"\b(\d+)\s*(?:day|week|month|period|step|point)", question.lower())
        periods = int(periods_match.group(1)) if periods_match else 30

        task = self._infer_timeseries_task(question)
        result = self.ts.run(
            df=df,
            time_col=time_col,
            value_col=value_col,
            task=task,
            periods=periods,
        )

        if not result.success:
            return {
                **state,
                "query_error": result.error,
                "error": None,
                "last_result": None,
                "ts_result": result,
                "transformations": self._append_transformation(
                    state,
                    {
                        "stage": "timeseries",
                        "status": "error",
                        "task": task,
                        "error": result.error,
                    },
                ),
            }

        # Surface result fields into state so the UI doesn't need to
        # know about TSResult internals
        insights = []
        if result.explanation:
            for line in result.explanation.split("\n\n"):
                clean = line.strip().replace("**", "")
                if clean:
                    insights.append(clean)

        anomaly_points: List[Dict[str, Any]] = []
        if task == "anomaly" and result.history_df is not None and "is_anomaly" in result.history_df.columns:
            anom_df = result.history_df[result.history_df["is_anomaly"]]
            if not anom_df.empty:
                cols = [c for c in [time_col, value_col, "z_score"] if c in anom_df.columns]
                anomaly_points = self._json_safe(anom_df[cols].head(200).to_dict(orient="records"))

        return {
            **state,
            "ts_result":    result,
            "df":           result.full_df,
            "current_data": result.full_df,
            "last_result":  result.full_df,
            "figure":       result.figure,
            "row_count":    len(result.full_df) if result.full_df is not None else 0,
            "query_language": "mongodb" if state.get("source_type") == "json" else "duckdb",
            "viz_config":   {"type": "timeseries", "model": result.model_used},
            "stats":        {
                "trend":     result.trend,
                "anomalies": {**result.anomalies, "points": anomaly_points},
                "accuracy":  result.accuracy,
                "seasonality": result.seasonality,
            },
            "insights": insights,
            "intent":   "timeseries",
            "query_error": None,
            "error": None,
            "reflection_retry": False,
            "transformations": self._append_transformation(
                state,
                {
                    "stage": "timeseries",
                    "status": "ok",
                    "task": task,
                    "rows": len(result.full_df) if result.full_df is not None else 0,
                    "time_column": time_col,
                    "value_column": value_col,
                },
            ),
        }

    def _sql_node(self, state: WorkflowState) -> WorkflowState:
        logger.info("[Workflow:sql]")
        if state.get("source_type") == "json":
            pipeline = build_pipeline_from_plan(state["plan"])
            return {
                **state,
                "sql": json.dumps(pipeline, indent=2),
                "sql_method": "mongo_template",
                "query_language": "mongodb",
                "mongo_pipeline": pipeline,
                "transformations": self._append_transformation(
                    state,
                    {
                        "stage": "planner_to_query",
                        "language": "mongodb",
                        "pipeline": pipeline,
                    },
                ),
            }

        sql, method = self.sql.generate(
            plan=state["plan"],
            csv_path=state["csv_path"],
            schema=state["schema"],
            allow_template_fallback=True,
            allow_select_fallback=True,
        )
        return {
            **state,
            "sql": sql,
            "sql_method": method,
            "query_language": "duckdb",
            "transformations": self._append_transformation(
                state,
                {
                    "stage": "planner_to_query",
                    "language": "duckdb",
                    "method": method,
                    "sql": sql,
                },
            ),
        }

    def _execute_node(self, state: WorkflowState) -> WorkflowState:
        logger.info(f"[Workflow:execute] {state.get('sql', '')[:80]}")
        sql = state.get("sql", "")
        if self.cache:
            cached = self.cache.get(sql)
            if cached is not None:
                scalar_result = self._extract_scalar_result(cached, state.get("plan", {}), state.get("output_type", "chart"))
                return {
                    **state,
                    "df": cached,
                    "current_data": cached,
                    "last_result": scalar_result if scalar_result is not None else cached,
                    "row_count": len(cached),
                    "execution_ms": 0.0,
                    "truncated": False,
                    "query_error": None,
                    "error": None,
                    "transformations": self._append_transformation(
                        state,
                        {
                            "stage": "execute",
                            "status": "cache_hit",
                            "language": state.get("query_language"),
                            "rows": len(cached),
                        },
                    ),
                }

        if state.get("source_type") == "json":
            return self._execute_json_query(state)

        result = self.engine.execute(sql)
        if result.success:
            if self.cache:
                self.cache.set(sql, result.df)
            scalar_result = self._extract_scalar_result(result.df, state.get("plan", {}), state.get("output_type", "chart"))
            return {
                **state,
                "df": result.df,
                "current_data": result.df,
                "last_result": scalar_result if scalar_result is not None else result.df,
                "row_count": result.row_count,
                "execution_ms": result.execution_time_ms,
                "truncated": result.truncated,
                "query_error": None,
                "error": None,
                "transformations": self._append_transformation(
                    state,
                    {
                        "stage": "execute",
                        "status": "ok",
                        "language": "duckdb",
                        "rows": result.row_count,
                        "truncated": result.truncated,
                    },
                ),
            }
        return {
            **state,
            "df": None,
            "current_data": None,
            "last_result": None,
            "query_error": result.error,
            "error": None,
            "row_count": 0,
            "transformations": self._append_transformation(
                state,
                {
                    "stage": "execute",
                    "status": "error",
                    "language": "duckdb",
                    "error": result.error,
                },
            ),
        }

    def _reflection_node(self, state: WorkflowState) -> WorkflowState:
        logger.info("[Workflow:reflection]")
        error_msg = state.get("query_error") or state.get("error")
        result = state.get("last_result", state.get("df"))
        bad_result = is_bad_result(result)
        unresolved_msg = error_msg or "Execution produced an empty or invalid result."

        if not error_msg and not bad_result:
            return {
                **state,
                "reflection_retry": False,
                "reflection_notes": None,
            }

        retries = int(state.get("retries", 0) or 0)
        if retries >= self.max_reflection_retries:
            note = f"Reflection retry limit reached ({self.max_reflection_retries})."
            return {
                **state,
                "reflection_retry": False,
                "reflection_notes": note,
                "error": f"{unresolved_msg} {note}".strip(),
                "transformations": self._append_transformation(
                    state,
                    {
                        "stage": "reflection",
                        "status": "limit_reached",
                        "error": error_msg,
                    },
                ),
            }

        reflection_agent = self._get_reflection_agent()
        try:
            reflection = reflection_agent.reflect_and_fix(
                question=state.get("question", ""),
                plan=state.get("plan", {}),
                error=error_msg,
                result=result,
                transformations=state.get("transformations", []),
                schema=state.get("schema", {}),
                intent=state.get("classified_intent") or state.get("intent"),
                intent_confidence=float(state.get("intent_confidence", 0.0) or 0.0),
                allow_fallback=True,
            )
        except Exception as exc:
            return {
                **state,
                "reflection_retry": False,
                "reflection_notes": str(exc),
                "error": unresolved_msg if bad_result else state.get("error"),
                "transformations": self._append_transformation(
                    state,
                    {
                        "stage": "reflection",
                        "status": "error",
                        "error": str(exc),
                    },
                ),
            }

        candidate = reflection.get("fixed_plan") if isinstance(reflection, dict) else None
        if not isinstance(candidate, dict):
            return {
                **state,
                "reflection_retry": False,
                "reflection_notes": "Reflection agent did not return a valid fixed plan.",
                "error": unresolved_msg if bad_result else state.get("error"),
            }

        normalized = self._normalize_plan_and_decision(
            question=state.get("question", ""),
            plan=candidate,
            schema=state.get("schema", {}),
        )
        normalized = self._enforce_intent(state, normalized)
        plan_error = self._validate_plan(normalized, state.get("schema", {}))
        validation_error = self._validate_planner_decision(
            csv_path=state.get("csv_path", ""),
            schema=state.get("schema", {}),
            plan=normalized,
            decision=normalized.get("decision", {}),
        )
        combined_error = validation_error or plan_error
        if combined_error:
            return {
                **state,
                "reflection_retry": False,
                "reflection_notes": combined_error,
                "error": unresolved_msg if bad_result else state.get("error"),
                "transformations": self._append_transformation(
                    state,
                    {
                        "stage": "reflection",
                        "status": "invalid_fix",
                        "error": combined_error,
                    },
                ),
            }

        if self._plans_equivalent(state.get("plan", {}), normalized):
            return {
                **state,
                "reflection_retry": False,
                "reflection_notes": "Reflection produced the same plan, so retry was skipped.",
                "error": unresolved_msg if bad_result else state.get("error"),
                "transformations": self._append_transformation(
                    state,
                    {
                        "stage": "reflection",
                        "status": "no_change",
                        "error": error_msg,
                    },
                ),
            }

        note = str(reflection.get("reasoning", "")).strip() if isinstance(reflection, dict) else ""
        normalized_intent = normalized.get("intent", state.get("intent", "general"))
        if normalized_intent in {"meta", "cleaning"}:
            return {
                **state,
                "plan": normalized,
                "intent": normalized_intent,
                "decision": normalized.get("decision", state.get("decision", {})),
                "output_type": normalized.get("output_type", self._determine_output_type(normalized)),
                "retries": retries + 1,
                "reflection_retry": False,
                "reflection_notes": note or "Reflection repaired the plan.",
                "query_error": None,
                "error": None,
                "transformations": self._append_transformation(
                    state,
                    {
                        "stage": "reflection",
                        "status": "fixed_without_retry",
                        "retry": retries + 1,
                        "reason": note,
                        "fixed_plan": normalized,
                    },
                ),
            }

        return {
            **state,
            "plan": normalized,
            "intent": normalized_intent,
            "decision": normalized.get("decision", state.get("decision", {})),
            "output_type": normalized.get("output_type", self._determine_output_type(normalized)),
            "retries": retries + 1,
            "reflection_retry": True,
            "reflection_notes": note or "Reflection repaired the plan and scheduled a retry.",
            "df": None,
            "current_data": None,
            "last_result": None,
            "explanation": "",
            "figure": None,
            "viz_config": {},
            "viz_decision": {},
            "chart_explanations": [],
            "dashboard": None,
            "stats": {},
            "ts_result": None,
            "sql": "",
            "mongo_pipeline": [],
            "row_count": 0,
            "execution_ms": 0.0,
            "truncated": False,
            "query_error": None,
            "error": None,
            "transformations": self._append_transformation(
                state,
                {
                    "stage": "reflection",
                    "status": "retry",
                    "retry": retries + 1,
                    "reason": note,
                    "fixed_plan": normalized,
                },
            ),
        }

    def _stats_node(self, state: WorkflowState) -> WorkflowState:
        logger.info("[Workflow:stats]")
        df = state.get("df")
        if df is None or df.empty:
            return {**state, "stats": {}, "insights": []}
        s = self.stats.analyse(df, state["plan"], state["schema"])
        return {**state, "stats": s, "insights": s.get("insights", [])}

    def _answer_node(self, state: WorkflowState) -> WorkflowState:
        logger.info("[Workflow:answer]")
        payload = self._answer_payload(state)
        exec_steps = list(state.get("execution_steps") or [])

        if not payload:
            existing = state.get("explanation", "")
            if not existing:
                existing = self._generate_analytical_explanation(state)
            return {
                **state,
                "explanation": existing,
                "execution_steps": self._track_step(state, "Generated answer from available data"),
            }

        explanation = ""
        agent = self._get_answer_agent()
        if agent is not None:
            explanation = agent.generate_answer(
                question=state.get("question", ""),
                stats=payload,
                plan=state.get("plan", {}),
                columns=self._columns_for_answer(state),
                execution_steps=exec_steps,
            )

        if not explanation:
            explanation = self._generate_analytical_explanation(state)

        return {
            **state,
            "explanation": explanation,
            "execution_steps": self._track_step(state, "Generated structured answer"),
            "transformations": self._append_transformation(
                state,
                {
                    "stage": "answer",
                    "status": "ok" if explanation else "empty",
                },
            ),
        }

    def _critic_node(self, state: WorkflowState) -> WorkflowState:
        """Hard validation gate — validates and optionally rewrites the answer."""
        logger.info("[Workflow:critic] Validating answer quality.")
        critic = self._get_critic_agent()
        has_chart = state.get("figure") is not None or bool(state.get("viz_config", {}).get("type"))

        tool_outputs = {
            "stats": state.get("stats", {}),
            "plan": state.get("plan", {}),
            "row_count": state.get("row_count", 0),
            "insights": state.get("insights", []),
        }

        try:
            result = critic.validate(
                question=state.get("question", ""),
                answer=state.get("explanation", ""),
                tool_outputs=tool_outputs,
                plan=state.get("plan", {}),
                has_chart=has_chart,
            )
        except Exception as exc:
            logger.warning("[Workflow:critic] Validation failed: %s", exc)
            result = {
                "status": "approved",
                "issues": [],
                "improved_answer": state.get("explanation", ""),
            }

        status = str(result.get("status", "approved"))
        improved = str(result.get("improved_answer") or state.get("explanation") or "")
        issues = result.get("issues", [])

        if status == "needs_revision" and improved:
            logger.info("[Workflow:critic] Answer revised. Issues: %s", issues)

        return {
            **state,
            "explanation": improved or state.get("explanation", ""),
            "critic_status": status,
            "critic_issues": issues if isinstance(issues, list) else [],
            "execution_steps": self._track_step(
                state,
                f"Answer validated by critic: {status}" + (f" ({len(issues)} issues fixed)" if issues else ""),
            ),
            "transformations": self._append_transformation(
                state,
                {
                    "stage": "critic",
                    "status": status,
                    "issues": issues,
                },
            ),
        }

    def _viz_node(self, state: WorkflowState) -> WorkflowState:
        logger.info("[Workflow:viz]")
        df = state.get("df")
        if df is None:
            return {
                **state,
                "figure": None,
                "viz_config": {"type": "none"},
                "viz_decision": {"charts": [], "summary": "No visualizations generated"},
                "chart_explanations": [],
                "dashboard": None,
            }
        bundle = self.viz.generate_bundle(
            df=df,
            plan=state["plan"],
            stats=state.get("stats", {}),
            output_type=state.get("output_type", "chart"),
            title=state.get("question", "")[:60],
            question=state.get("question", ""),
            schema=state.get("schema", {}),
            openrouter_key=state.get("openrouter_key"),
            model=state.get("model"),
        )
        return {
            **state,
            "figure": bundle.get("figure"),
            "viz_config": bundle.get("viz_config", {}),
            "viz_decision": bundle.get("viz_decision", {}),
            "chart_explanations": bundle.get("chart_explanations", []),
            "dashboard": bundle.get("dashboard"),
        }

    def _memory_node(self, state: WorkflowState) -> WorkflowState:
        if state.get("query_error") or state.get("error"):
            err_msg = state.get("query_error") or state.get("error") or "Request failed."
            final_state = {**state, "answer_summary": err_msg}
            tool_output = {
                **self._empty_tool_output(),
                "explanation": err_msg,
            }
            result = tool_output
            print("Tool Output:", result)
            return {**final_state, "tool_output": tool_output}

        # General questions bypass data tools entirely.
        if str(state.get("intent", "")).lower().strip() == "general_question":
            explanation = state.get("explanation") or state.get("answer_summary") or "How can I help you?"
            tool_output = {
                **self._empty_tool_output(),
                "explanation": explanation,
            }
            result = tool_output
            print("Tool Output:", result)
            return {**state, "answer_summary": explanation, "tool_output": tool_output}

        # Meta/no-SQL questions still need renderable output for the UI.
        intent = state.get("intent", "general")
        needs_sql = state.get("plan", {}).get("needs_sql", True)
        decision_tool = str(state.get("decision", {}).get("tool", "")).lower().strip()
        df = state.get("df")
        if (
            decision_tool == "dataset_summary_tool" or intent == "meta" or not needs_sql
        ) and (df is None or df.empty):
            summary = self._dataset_summary_tool(
                state.get("csv_path", ""),
                state.get("schema", {}),
                state.get("source_type", "csv"),
            )
            state = {
                **state,
                "df": summary["preview_df"],
                "stats": summary["stats"],
                "insights": [summary["explanation"]],
                "row_count": int(summary["row_count"]),
            }

        summary = state.get("explanation") or self._generate_analytical_explanation(state)

        if self.memory is not None:
            try:
                from memory.vector_store import MemoryEntry
                self.memory.store(MemoryEntry(
                    question=state["question"],
                    answer_summary=summary,
                    dataset=state.get("dataset_name", ""),
                    plan=state.get("plan", {}),
                    sql=state.get("sql"),
                ))
            except Exception as exc:
                logger.debug(f"[Workflow:memory] Store failed: {exc}")

        session_mem = self._get_session_memory()
        try:
            chart_config = None
            viz_cfg = state.get("viz_config") or {}
            if viz_cfg and viz_cfg.get("type") and viz_cfg.get("type") != "none":
                chart_config = dict(viz_cfg)
            session_mem.update_context(
                question=state.get("question", ""),
                intent=str(state.get("classified_intent") or state.get("intent") or ""),
                plan=state.get("plan"),
                chart_config=chart_config,
                answer_summary=summary[:300],
                dataset_name=state.get("dataset_name", ""),
                schema=state.get("schema"),
            )
        except Exception as exc:
            logger.debug("[Workflow:memory] Session memory update failed: %s", exc)

        final_state = {**state, "explanation": summary, "answer_summary": summary}
        tool_output = self._build_tool_output(final_state)
        result = tool_output
        print("Tool Output:", result)
        return {**final_state, "tool_output": tool_output}

    # ------------------------------------------------------------------
    # Sequential fallback
    # ------------------------------------------------------------------

    def _run_sequential(self, state: WorkflowState) -> WorkflowState:
        state = self._intent_node(state)

        if str(state.get("classified_intent") or "").lower().strip() == "general_question":
            state = self._general_answer_node(state)
            return self._memory_node(state)

        state = self._clarification_node(state)
        if state.get("needs_clarification"):
            return self._memory_node(state)

        state = self._semantic_mapping_node(state)

        state = self._planner_node(state)
        if state.get("query_error"):
            state = self._reflection_node(state)
            if state.get("query_error") or state.get("error"):
                return self._memory_node(state)
            if str(state.get("intent", "")).lower().strip() in {"meta", "cleaning"}:
                return self._memory_node(state)

        while True:
            intent = str(state.get("intent", "general")).lower().strip()

            if intent in ("timeseries", "forecast", "trend", "anomaly", "seasonality", "anomaly_detection"):
                state = self._ts_node(state)
            elif state.get("plan", {}).get("needs_sql", True) and intent != "meta":
                state = self._sql_node(state)
                state = self._execute_node(state)
            else:
                break

            state = self._reflection_node(state)
            if state.get("reflection_retry"):
                continue

            if state.get("query_error") or state.get("error"):
                return self._memory_node(state)

            if str(state.get("classified_intent", "")).lower().strip() == "aggregation":
                state = self._answer_node(state)
                state = self._critic_node(state)
                return self._memory_node(state)
            if intent in ("timeseries", "forecast", "trend", "anomaly", "seasonality", "anomaly_detection", "cleaning"):
                return self._memory_node(state)

            state = self._stats_node(state)
            state = self._answer_node(state)
            state = self._critic_node(state)
            state = self._viz_node(state)
            break

        return self._memory_node(state)

    def _run_langgraph(self, state: WorkflowState) -> WorkflowState:
        return self._graph.invoke(state)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _execute_json_query(self, state: WorkflowState) -> WorkflowState:
        if self.json_worker is None:
            return {**state, "df": None, "current_data": None, "last_result": None, "query_error": "JSON worker client is not configured.", "error": None, "row_count": 0}

        try:
            response = self.json_worker.execute_plan(
                dataset_name=state.get("dataset_name", ""),
                dataset_path=state.get("csv_path", ""),
                checksum=state.get("dataset_checksum", ""),
                question=state.get("question", ""),
                plan=state.get("plan", {}),
                schema=state.get("schema", {}),
                pipeline=state.get("mongo_pipeline"),
            )
        except Exception as exc:
            return {**state, "df": None, "current_data": None, "last_result": None, "query_error": str(exc), "error": None, "row_count": 0}

        if not response.get("success", False):
            return {
                **state,
                "df": None,
                "current_data": None,
                "last_result": None,
                "query_error": response.get("error", "JSON worker query failed."),
                "error": None,
                "row_count": 0,
            }

        records = response.get("data", []) or []
        df = pd.DataFrame(records)
        for column in state.get("schema", {}).get("datetime_columns", []):
            if column in df.columns:
                df[column] = pd.to_datetime(df[column], errors="ignore")

        if self.cache:
            self.cache.set(state.get("sql", ""), df)

        return {
            **state,
            "df": df,
            "current_data": df,
            "last_result": self._extract_scalar_result(df, state.get("plan", {}), state.get("output_type", "chart")) or df,
            "row_count": int(response.get("row_count", len(df))),
            "execution_ms": float(response.get("execution_ms", 0.0)),
            "truncated": bool(response.get("truncated", False)),
            "query_error": response.get("error"),
            "error": None,
            "transformations": self._append_transformation(
                state,
                {
                    "stage": "execute",
                    "status": "ok" if not response.get("error") else "warning",
                    "language": "mongodb",
                    "rows": int(response.get("row_count", len(df))),
                    "pipeline": state.get("mongo_pipeline", []),
                },
            ),
        }

    def _load_dataframe_for_timeseries(
        self,
        *,
        state: WorkflowState,
        plan: Dict[str, Any],
        time_col: str,
        value_col: str,
    ) -> tuple[Optional[pd.DataFrame], Optional[str]]:
        if state.get("source_type") != "json":
            try:
                return pd.read_csv(state.get("csv_path", ""), low_memory=False), None
            except Exception as exc:
                return None, f"Failed to load CSV: {exc}"

        if self.json_worker is None:
            return None, "JSON worker client is not configured."

        ts_plan = {
            **plan,
            "operation": "timeseries",
            "date_column": time_col,
            "value_column": value_col,
            "top_n": int(plan.get("top_n", 10_000) or 10_000),
        }
        try:
            response = self.json_worker.execute_plan(
                dataset_name=state.get("dataset_name", ""),
                dataset_path=state.get("csv_path", ""),
                checksum=state.get("dataset_checksum", ""),
                question=state.get("question", ""),
                plan=ts_plan,
                schema=state.get("schema", {}),
                pipeline=build_pipeline_from_plan(ts_plan, limit=10_000),
            )
        except Exception as exc:
            return None, str(exc)
        if not response.get("success", False):
            return None, response.get("error", "Failed to load JSON time-series data.")

        df = pd.DataFrame(response.get("data", []) or [])
        if time_col in df.columns:
            df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
        return df, None

    def _get_reflection_agent(self):
        if self.reflection is None:
            from agents.reflection_agent import ReflectionAgent
            self.reflection = ReflectionAgent()
        return self.reflection

    def _get_answer_agent(self):
        if self.answer is None:
            from agents.answer_agent import AnswerAgent
            self.answer = AnswerAgent()
        return self.answer

    def _get_intent_classifier(self):
        if self.intent_classifier is None:
            from agents.intent_agent import IntentAgent
            self.intent_classifier = IntentAgent()
        return self.intent_classifier

    def _get_critic_agent(self):
        if self.critic is None:
            from agents.critic_agent import CriticAgent
            self.critic = CriticAgent()
        return self.critic

    def _get_clarification_agent(self):
        if self.clarification is None:
            from agents.clarification_agent import ClarificationAgent
            self.clarification = ClarificationAgent()
        return self.clarification

    def _get_semantic_agent(self):
        if self.semantic is None:
            from agents.schema_semantic_agent import SchemaSemanticAgent
            self.semantic = SchemaSemanticAgent()
        return self.semantic

    def _get_session_memory(self):
        if self.session_memory is None:
            from agents.memory_agent import MemoryAgent
            self.session_memory = MemoryAgent()
        return self.session_memory

    @staticmethod
    def _track_step(state: WorkflowState, step: str) -> List[str]:
        """Append a high-level execution step for the Execution Plan section."""
        existing = list(state.get("execution_steps") or [])
        existing.append(step)
        return existing

    def _answer_payload(self, state: WorkflowState) -> Dict[str, Any]:
        if str(state.get("output_type", "")).lower().strip() == "scalar":
            scalar_value = state.get("last_result")
            if scalar_value is None:
                scalar_value = self._extract_scalar_result(
                    state.get("df"),
                    state.get("plan", {}),
                    "scalar",
                )
            if scalar_value is not None:
                return {"value": self._json_safe(scalar_value)}

        stats = state.get("stats") or {}
        if stats:
            return self._json_safe(stats)

        df = state.get("df")
        if df is not None and not df.empty:
            return {
                "row_count": int(len(df)),
                "preview": self._json_safe(df.head(5).to_dict(orient="records")),
            }
        return {}

    def _columns_for_answer(self, state: WorkflowState) -> List[str]:
        plan = state.get("plan", {}) or {}
        columns: List[str] = []

        def add_column(value: Any) -> None:
            if isinstance(value, str) and value.strip() and value.strip() not in columns:
                columns.append(value.strip())

        for key in ("column", "agg_column", "value_column", "date_column", "rank_column", "label_column"):
            add_column(plan.get(key))

        group_by = plan.get("group_by") or []
        if isinstance(group_by, str):
            group_by = [group_by]
        if isinstance(group_by, list):
            for value in group_by:
                add_column(value)

        if not columns:
            df = state.get("df")
            if df is not None:
                columns = [str(col) for col in df.columns[:5]]
        return columns

    @staticmethod
    def _append_transformation(state: WorkflowState, entry: Dict[str, Any]) -> List[Dict[str, Any]]:
        existing = list(state.get("transformations", []) or [])
        existing.append(entry)
        return existing

    @staticmethod
    def _plans_equivalent(left: Dict[str, Any], right: Dict[str, Any]) -> bool:
        try:
            return json.dumps(left or {}, sort_keys=True, default=str) == json.dumps(right or {}, sort_keys=True, default=str)
        except Exception:
            return left == right

    def _get_context(self, question: str, dataset: Optional[str]) -> str:
        if self.memory is None:
            return ""
        try:
            return self.memory.build_context(question, dataset=dataset)
        except Exception:
            return ""

    @staticmethod
    def _schema_column_names(schema: Dict) -> List[str]:
        cols = schema.get("columns", [])
        names: List[str] = []
        for col in cols:
            if isinstance(col, dict):
                name = col.get("name")
                if name:
                    names.append(str(name))
            elif isinstance(col, str):
                names.append(col)
        return names

    @staticmethod
    def _intent_to_internal_class(intent: str) -> str:
        intent = str(intent or "").strip().lower()
        return {
            "aggregation": "aggregation",
            "grouping": "aggregation",
            "filtering": "filter",
            "correlation": "correlation",
            "trend_analysis": "trend_analysis",
            "visualization": "",
            "general_analysis": "",
            "general_question": "",
            "time_series": "time_series",
        }.get(intent, "")

    @staticmethod
    def _infer_aggregation_function(question: str, plan: Dict[str, Any]) -> str:
        q = (question or "").lower()
        existing = str(plan.get("agg_function") or plan.get("operation") or "").lower().strip()
        if existing in {"sum", "mean", "avg", "count", "max", "min"}:
            return "mean" if existing == "avg" else existing
        if any(token in q for token in ["average", "avg", "mean"]):
            return "mean"
        if "count" in q:
            return "count"
        if "max" in q or "highest" in q:
            return "max"
        if "min" in q or "lowest" in q:
            return "min"
        return "sum"

    @staticmethod
    def _is_row_count_aggregation(plan: Dict[str, Any], question: str = "") -> bool:
        agg_function = str(plan.get("agg_function") or plan.get("operation") or "").lower().strip()
        if agg_function != "count":
            return False
        if str(plan.get("count_target") or "").lower().strip() == "rows":
            return True
        target_column = str(plan.get("agg_column") or plan.get("column") or "").strip()
        if target_column:
            return False
        q = (question or "").lower()
        return any(token in q for token in ["count rows", "row count", "number of rows", "count records", "count entries"])

    def _enforce_intent(self, state: WorkflowState, plan: Dict[str, Any]) -> Dict[str, Any]:
        enforced = dict(plan or {})
        classified_intent = str(state.get("classified_intent") or state.get("intent") or "").strip().lower()
        internal_intent = self._intent_to_internal_class(classified_intent)

        if internal_intent == "aggregation":
            agg_function = self._infer_aggregation_function(state.get("question", ""), enforced)
            group_by = enforced.get("group_by") or []
            if isinstance(group_by, str):
                group_by = [group_by]
            if classified_intent == "grouping" and not group_by:
                label_column = str(enforced.get("label_column") or "").strip()
                if label_column:
                    group_by = [label_column]

            enforced["intent_class"] = "aggregation"
            enforced["intent"] = "aggregation"
            enforced["tool"] = "analysis_tool"
            enforced["needs_sql"] = True
            enforced["agg_function"] = agg_function
            enforced["operation"] = "groupby" if group_by else "aggregate"
            if group_by:
                enforced["group_by"] = group_by
            if self._is_row_count_aggregation(enforced, state.get("question", "")):
                enforced["column"] = ""
                enforced["agg_column"] = ""
                enforced["count_target"] = "rows"
            else:
                target_column = str(enforced.get("agg_column") or enforced.get("column") or "").strip()
                if target_column:
                    enforced["column"] = target_column
                    enforced["agg_column"] = target_column
            enforced["output_type"] = self._determine_output_type(enforced)

        elif internal_intent == "correlation":
            enforced["intent_class"] = "correlation"
            enforced["intent"] = "correlation"
            enforced["tool"] = "analysis_tool"
            enforced["operation"] = "correlation"
            enforced["needs_sql"] = True
            enforced["output_type"] = "chart"

        elif internal_intent == "trend_analysis":
            schema = state.get("schema", {})
            if schema.get("datetime_columns"):
                enforced["intent_class"] = "time_series"
                enforced["intent"] = "timeseries"
                enforced["tool"] = "time_series_tool"
                enforced["needs_sql"] = False
            else:
                enforced["intent_class"] = "trend_analysis"
                enforced["intent"] = "trend_analysis"
                enforced["tool"] = "analysis_tool"
                enforced["operation"] = enforced.get("operation") or "describe"
                enforced["needs_sql"] = True
                enforced["output_type"] = "chart"

        elif internal_intent == "filter":
            enforced["intent_class"] = "filter"
            enforced["intent"] = "filter"
            enforced["tool"] = "filter_tool"
            enforced["operation"] = "filter"
            enforced["needs_sql"] = True

        elif classified_intent == "visualization":
            if str(enforced.get("output_type") or "").lower().strip() == "scalar":
                enforced["output_type"] = "chart"

        decision = dict(enforced.get("decision", {}) or {})
        decision["intent"] = enforced.get("intent_class", decision.get("intent"))
        decision["tool"] = enforced.get("tool", decision.get("tool"))
        if state.get("intent_reason"):
            decision["intent_reason"] = state.get("intent_reason")
        enforced["decision"] = decision
        return enforced

    def _normalize_plan_and_decision(self, question: str, plan: Dict, schema: Dict) -> Dict:
        plan = dict(plan or {})
        q = (question or "").lower().strip()
        if isinstance(plan.get("column"), str) and plan.get("column").strip() and not plan.get("agg_column"):
            plan["agg_column"] = plan["column"].strip()

        raw_intent_class = str(
            plan.get("intent_class")
            or plan.get("intent")
            or "aggregation"
        ).lower().strip()

        intent_map = {
            "filter": "filter",
            "row_selection": "filter",
            "aggregation": "aggregation",
            "comparison": "aggregation",
            "correlation": "aggregation",
            "ranking": "aggregation",
            "dataset_overview": "dataset_overview",
            "meta": "dataset_overview",
            "summary": "dataset_overview",
            "cleaning": "cleaning",
            "time_series": "time_series",
            "timeseries": "time_series",
            "trend": "time_series",
            "forecast": "time_series",
            "anomaly": "time_series",
            "anomaly_detection": "time_series",
            "seasonality": "time_series",
        }
        if plan.get("operation") == "cleaning" or plan.get("steps"):
            raw_intent_class = "cleaning"

        intent_class = intent_map.get(raw_intent_class, "aggregation")

        # Guardrail corrections for common, high-confidence user requests.
        if any(p in q for p in ["dataset summary", "describe the dataset", "what columns", "column names", "dataset overview"]):
            intent_class = "dataset_overview"
        elif any(p in q for p in ["forecast", "seasonality", "seasonal", "anomal", "outlier", "spike", "unusual", "over time", "trend"]):
            intent_class = "time_series"
        elif re.search(r"\bwhere\b", q) or re.search(r"(>=|<=|!=|=|>|<)", q):
            intent_class = "filter"

        tool = str(plan.get("tool", "")).lower().strip()
        if tool not in {
            "filter_tool", "sql_query_tool", "analysis_tool",
            "dataset_summary_tool", "time_series_tool", "cleaning_tool",
        }:
            tool = {
                "filter": "filter_tool",
                "aggregation": "analysis_tool",
                "dataset_overview": "dataset_summary_tool",
                "time_series": "time_series_tool",
                "cleaning": "cleaning_tool",
            }[intent_class]

        # Enforce hard routing constraints.
        if intent_class == "time_series":
            tool = "time_series_tool"
        if intent_class == "filter" and tool == "time_series_tool":
            tool = "filter_tool"
        if intent_class == "dataset_overview":
            tool = "dataset_summary_tool"
        if intent_class == "cleaning":
            tool = "cleaning_tool"
        if intent_class == "aggregation" and tool in {"dataset_summary_tool", "time_series_tool"}:
            tool = "analysis_tool"

        if intent_class == "dataset_overview":
            plan["intent"] = "meta"
            plan["operation"] = "meta"
            plan["needs_sql"] = False
        elif intent_class == "time_series":
            plan["intent"] = "timeseries"
            plan["operation"] = plan.get("operation", "trend")
            plan["needs_sql"] = False
            dt_cols = schema.get("datetime_columns", []) or []
            num_cols = schema.get("numeric_columns", []) or []
            plan.setdefault("date_column", dt_cols[0] if dt_cols else "")
            plan.setdefault("value_column", plan.get("agg_column") or (num_cols[0] if num_cols else ""))
        elif intent_class == "filter":
            plan["intent"] = "filter"
            plan["operation"] = "filter"
            plan["needs_sql"] = True
        elif intent_class == "cleaning":
            plan["intent"] = "cleaning"
            plan["operation"] = "cleaning"
            plan["needs_sql"] = False
            plan["steps"] = self._normalize_cleaning_steps(plan.get("steps"))
        else:
            plan["intent"] = plan.get("intent") or "aggregation"
            raw_operation = str(plan.get("operation", "")).lower().strip()
            if raw_operation in {"sum", "mean", "avg", "count", "max", "min"}:
                plan["agg_function"] = "mean" if raw_operation == "avg" else raw_operation
                plan["operation"] = "groupby" if plan.get("group_by") else "aggregate"
            elif plan.get("operation") not in {"groupby", "aggregate", "ranking", "correlation", "sort"}:
                plan["operation"] = "groupby" if plan.get("group_by") else "aggregate"
            plan["needs_sql"] = True

        plan["output_type"] = self._determine_output_type(plan)

        decision = {
            "intent": intent_class,
            "tool": tool,
            "condition": plan.get("condition"),
            "decision_reason": plan.get("decision_reason") or plan.get("reasoning"),
        }
        plan["intent_class"] = intent_class
        plan["tool"] = tool
        plan["decision"] = decision
        return plan

    def _validate_planner_decision(
        self,
        csv_path: str,
        schema: Dict,
        plan: Dict,
        decision: Dict[str, Any],
    ) -> Optional[str]:
        if not csv_path:
            return "No dataset path provided. Please select a dataset."
        if not os.path.exists(csv_path):
            return f"Dataset file not found: {csv_path}"

        intent_class = str(decision.get("intent", "")).lower().strip()
        tool = str(decision.get("tool", "")).lower().strip()
        cols = set(self._schema_column_names(schema))

        if not cols:
            return "No schema columns available. Please reload the dataset."

        if intent_class == "time_series":
            if tool != "time_series_tool":
                return "Invalid tool routing for time-series query."
            if not schema.get("datetime_columns"):
                logger.info("[Workflow:validate] No datetime column for time_series — will downgrade to trend_analysis.")
                plan["intent_class"] = "trend_analysis"
                plan["tool"] = "analysis_tool"
                plan["operation"] = "describe"
                plan["needs_sql"] = True
                decision["intent"] = "trend_analysis"
                decision["tool"] = "analysis_tool"
                return None

        if intent_class == "trend_analysis":
            if tool not in ("analysis_tool", "time_series_tool"):
                plan["tool"] = "analysis_tool"
                decision["tool"] = "analysis_tool"

        if intent_class == "correlation":
            if tool not in ("analysis_tool", "sql_query_tool"):
                plan["tool"] = "analysis_tool"
                decision["tool"] = "analysis_tool"

        if intent_class == "filter" and tool == "time_series_tool":
            return "Filtering queries cannot use the time-series tool."

        if intent_class == "dataset_overview" and tool != "dataset_summary_tool":
            return "Dataset overview queries must use dataset_summary_tool."
        if intent_class == "cleaning" and tool != "cleaning_tool":
            return "Cleaning queries must use cleaning_tool."

        requested: List[str] = []
        group_by = plan.get("group_by", [])
        if isinstance(group_by, str):
            group_by = [group_by]
        requested.extend([c for c in group_by if c])
        for key in ("column", "agg_column", "sort_by", "date_column", "value_column", "rank_column", "label_column"):
            val = plan.get(key)
            if isinstance(val, str) and val.strip():
                requested.append(val.strip())
        listed_cols = plan.get("columns", [])
        if isinstance(listed_cols, str):
            listed_cols = [listed_cols]
        requested.extend([c for c in listed_cols if isinstance(c, str) and c.strip()])
        for cond in plan.get("filter_conditions", []) or []:
            col = cond.get("column")
            if isinstance(col, str) and col.strip():
                requested.append(col.strip())

        unknown = sorted({c for c in requested if c not in cols})
        if unknown:
            available = sorted(cols)
            return f"Unknown column(s): {unknown}. Available columns: {available}"

        for cond in plan.get("filter_conditions", []) or []:
            op = str(cond.get("operator", "")).strip()
            if op not in {"=", "==", "!=", ">", ">=", "<", "<="}:
                return f"Unsupported filter operator '{op}'. Use one of: =, !=, >, >=, <, <="
            col = str(cond.get("column", "")).strip()
            if not col:
                return "Filter condition is missing a column name."

        actual_intent = str(plan.get("intent") or "").lower().strip()
        if actual_intent in ("correlation", "trend_analysis", "trend", "general_analysis"):
            pass
        elif intent_class == "filter" and not (plan.get("filter_conditions") or []):
            logger.info("[Workflow:validate] Filter intent without conditions — reclassifying as general_analysis.")
            plan["intent_class"] = "aggregation"
            plan["tool"] = "analysis_tool"
            plan["operation"] = "describe"
            decision["intent"] = "general_analysis"
            decision["tool"] = "analysis_tool"

        return None

    def _validate_plan(self, plan: Dict[str, Any], schema: Dict[str, Any]) -> Optional[str]:
        cols = set(self._schema_column_names(schema))
        requested: List[str] = []
        intent = str(plan.get("intent") or plan.get("intent_class") or "").lower().strip()

        def add_column(value: Any) -> None:
            if isinstance(value, str) and value.strip():
                requested.append(value.strip())

        group_by = plan.get("group_by", [])
        if isinstance(group_by, str):
            group_by = [group_by]
        if isinstance(group_by, list):
            for value in group_by:
                add_column(value)

        listed_columns = plan.get("columns", [])
        if isinstance(listed_columns, str):
            listed_columns = [listed_columns]
        if isinstance(listed_columns, list):
            for value in listed_columns:
                add_column(value)

        for key in ("column", "agg_column", "sort_by", "date_column", "value_column", "rank_column", "label_column"):
            add_column(plan.get(key))

        for cond in plan.get("filter_conditions", []) or []:
            if not isinstance(cond, dict):
                return "Filter conditions must be JSON objects."
            add_column(cond.get("column"))

        for step in self._normalize_cleaning_steps(plan.get("steps")):
            add_column(step.get("column"))

        unknown = sorted({column for column in requested if column not in cols})
        if unknown:
            return f"Invalid column(s) in plan: {unknown}. Available columns: {sorted(cols)}"
        if intent == "aggregation":
            return self._validate_aggregation(plan, schema)
        return None

    def _validate_aggregation(self, plan: Dict[str, Any], schema: Dict[str, Any]) -> Optional[str]:
        cols = set(self._schema_column_names(schema))
        agg_operation = str(plan.get("agg_function") or plan.get("operation") or "").lower().strip()
        if agg_operation not in {"sum", "mean", "avg", "count", "max", "min", "aggregate", "groupby", "ranking"}:
            return "Missing aggregation operation."

        agg_column = str(plan.get("agg_column") or plan.get("column") or "").strip()
        if agg_column:
            if agg_column not in cols:
                return f"Invalid column: {agg_column}"
            return None

        if self._is_row_count_aggregation(plan):
            return None

        return "Aggregation queries must reference a valid column."

    @staticmethod
    def _normalize_cleaning_steps(steps: Any) -> List[Dict[str, Any]]:
        if not isinstance(steps, list):
            return []
        normalized: List[Dict[str, Any]] = []
        for step in steps:
            if not isinstance(step, dict):
                continue
            normalized.append({
                "type": str(step.get("type", "")).strip(),
                "column": str(step.get("column", "")).strip(),
                "method": str(step.get("method", "")).strip(),
                "reason": str(step.get("reason", "")).strip(),
            })
        return normalized

    @staticmethod
    def _determine_output_type(plan: Dict[str, Any]) -> str:
        intent = str(plan.get("intent") or plan.get("intent_class") or "").lower().strip()
        operation = str(plan.get("operation", "")).lower().strip()
        group_by = plan.get("group_by") or []
        if isinstance(group_by, str):
            group_by = [group_by]

        if operation == "ranking":
            return "table"
        if intent == "aggregation" or operation in {"aggregate", "groupby", "sum", "mean", "avg", "count", "max", "min"}:
            return "table" if group_by else "scalar"
        return str(plan.get("output_type") or "chart").lower().strip() or "chart"

    @staticmethod
    def _extract_scalar_result(df: Optional[pd.DataFrame], plan: Dict[str, Any], output_type: str) -> Optional[Any]:
        if output_type != "scalar" or df is None or df.empty:
            return None
        target_column = (
            str(plan.get("column") or plan.get("agg_column") or "").strip()
        )
        agg_function = str(plan.get("agg_function") or plan.get("operation") or "").lower().strip()
        candidate_names: List[str] = []
        if target_column:
            candidate_names.extend([
                f"{agg_function}_{target_column}",
                target_column,
            ])
        elif agg_function == "count":
            candidate_names.extend(["count_rows", "row_count", "count"])
        for name in candidate_names:
            if name in df.columns:
                return df.iloc[0][name]
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        if numeric_cols:
            return df.iloc[0][numeric_cols[0]]
        return df.iloc[0][df.columns[0]] if len(df.columns) else None

    @staticmethod
    def _infer_timeseries_task(question: str) -> str:
        q = (question or "").lower()
        if any(w in q for w in ["anomaly", "anomalies", "outlier", "outliers", "spike", "unusual"]):
            return "anomaly"
        if any(w in q for w in ["trend", "growth", "over time"]):
            return "trend"
        if any(w in q for w in ["forecast", "predict", "future", "next", "upcoming"]):
            return "forecast"
        if any(w in q for w in ["seasonality", "seasonal"]):
            return "full"
        return "full"

    @staticmethod
    def _format_value(value: Any) -> str:
        try:
            if value is None:
                return "N/A"
            if isinstance(value, (int,)):
                return f"{value:,}"
            if isinstance(value, float):
                if abs(value) >= 1_000:
                    return f"{value:,.1f}"
                return f"{value:.2f}"
            return str(value)
        except Exception:
            return str(value)

    @staticmethod
    def _build_condition_text(plan: Dict) -> str:
        if plan.get("condition"):
            return str(plan.get("condition"))
        conds = plan.get("filter_conditions", []) or []
        if not conds:
            return ""
        parts = []
        for cond in conds:
            col = cond.get("column")
            op = cond.get("operator")
            val = cond.get("value")
            if col and op:
                parts.append(f"{col} {op} {val}")
        return " and ".join(parts)

    @staticmethod
    def _finalize_explanation(sentences: List[str]) -> str:
        cleaned: List[str] = []
        seen = set()
        for s in sentences:
            s2 = " ".join(str(s).split()).strip()
            if not s2:
                continue
            if s2[-1] not in ".!?":
                s2 += "."
            key = s2.lower()
            if key in seen:
                continue
            seen.add(key)
            cleaned.append(s2)
        while len(cleaned) < 3:
            cleaned.append("This pattern is directionally useful for follow-up analysis and decision-making.")
        return " ".join(cleaned[:5])

    def _generate_analytical_explanation(self, state: WorkflowState) -> str:
        decision = state.get("decision", {})
        intent_class = str(decision.get("intent", "")).lower().strip()
        plan = state.get("plan", {})
        stats = state.get("stats", {}) or {}
        df = state.get("df")
        ts_result = state.get("ts_result")

        if plan.get("operation") == "cleaning":
            steps = self._normalize_cleaning_steps(plan.get("steps"))
            if steps:
                parts = []
                for step in steps[:5]:
                    column = step.get("column") or "unknown column"
                    method = step.get("method") or "best_statistical_method"
                    reason = step.get("reason") or "schema-aware LLM reasoning"
                    parts.append(f"Fill or repair `{column}` using `{method}` because {reason}.")
                return " ".join(parts)
            return "The planner identified this as a cleaning task, but it did not return executable cleaning steps."

        if str(state.get("output_type", "")).lower().strip() == "scalar" and intent_class == "aggregation":
            column = str(plan.get("column") or plan.get("agg_column") or "").strip()
            operation = str(plan.get("agg_function") or plan.get("operation") or "aggregate").lower().strip()
            scalar_value = state.get("last_result")
            if scalar_value is None and df is not None:
                scalar_value = self._extract_scalar_result(df, plan, "scalar")
            operation_label = {
                "sum": "Total",
                "mean": "Average",
                "avg": "Average",
                "count": "Count",
                "max": "Maximum",
                "min": "Minimum",
            }.get(operation, operation.title() or "Result")
            if operation == "count" and not column:
                return f"Row count = {self._format_value(scalar_value)}."
            if column:
                return f"{operation_label} {column} = {self._format_value(scalar_value)}."
            return f"{operation_label} = {self._format_value(scalar_value)}."

        if str(state.get("output_type", "")).lower().strip() == "table" and intent_class == "aggregation":
            metric_column = str(plan.get("agg_column") or plan.get("column") or "").strip()
            group_by = plan.get("group_by") or []
            if isinstance(group_by, str):
                group_by = [group_by]
            if df is not None and not df.empty and group_by:
                display_metric = metric_column or next((c for c in df.columns if c not in group_by), "")
                top_row = df.iloc[0].to_dict()
                lead_group = top_row.get(group_by[0])
                lead_metric = top_row.get(display_metric) if display_metric else None
                return (
                    f"The grouped aggregation reports {display_metric or 'the requested metric'} by "
                    f"{', '.join(group_by)}. The leading result is {lead_group} with "
                    f"{self._format_value(lead_metric)}."
                )

        if intent_class == "time_series" or state.get("intent") == "timeseries":
            if ts_result and ts_result.explanation:
                raw = ts_result.explanation.replace("**", " ")
                parts = [p.strip() for p in re.split(r"[\n\r]+|(?<=[.!?])\s+", raw) if p.strip()]
                if parts:
                    return self._finalize_explanation(parts[:5])

            trend = stats.get("trend", {})
            anomalies = stats.get("anomalies", {})
            seasonality = stats.get("seasonality", {})
            direction = trend.get("direction", "stable")
            r2 = trend.get("r_squared")
            anom_count = anomalies.get("count", anomalies.get("iqr_count", 0))
            sentences = [
                f"The time-series analysis indicates a generally {direction} pattern in the target metric."
            ]
            if r2 is not None:
                sentences.append(
                    f"The fitted trend explains a meaningful share of historical variation (R² about {self._format_value(r2)}), suggesting the direction is not random noise."
                )
            if anom_count is not None:
                if int(anom_count) > 0:
                    sentences.append(
                        f"A small number of unusual points were detected ({int(anom_count)}), which may reflect special events or operational disruptions."
                    )
                else:
                    sentences.append("No material anomaly spikes were detected, so the baseline pattern appears relatively stable.")
            if seasonality:
                sentences.append("Seasonality signals are present, indicating recurring demand cycles that can improve planning and timing decisions.")
            return self._finalize_explanation(sentences)

        if intent_class == "dataset_overview" or plan.get("operation") == "meta":
            row_count = stats.get("row_count", state.get("row_count", 0))
            cols = stats.get("columns", [])
            dtypes = stats.get("dtypes", {})
            numeric_count = sum(1 for _, dt in dtypes.items() if any(t in str(dt).lower() for t in ["int", "float", "double", "number"]))
            datetime_count = sum(1 for _, dt in dtypes.items() if any(t in str(dt).lower() for t in ["date", "time"]))
            categorical_count = max(len(cols) - numeric_count - datetime_count, 0)
            sentences = [
                f"This dataset provides a broad view of the problem space with {self._format_value(row_count)} records across {self._format_value(len(cols))} variables."
            ]
            sentences.append(
                f"The structure is mixed: about {numeric_count} numeric fields, {categorical_count} categorical fields, and {datetime_count} time-related fields, which supports both profiling and deeper analytical segmentation."
            )
            describe = stats.get("describe", {})
            if describe and isinstance(describe, dict):
                num_candidates = [c for c, v in describe.items() if isinstance(v, dict) and "mean" in v and "max" in v and "min" in v]
                if num_candidates:
                    col = num_candidates[0]
                    m = describe[col].get("mean")
                    mn = describe[col].get("min")
                    mx = describe[col].get("max")
                    sentences.append(
                        f"For {col}, values center near {self._format_value(m)} and span from {self._format_value(mn)} to {self._format_value(mx)}, indicating the scale and spread analysts should expect."
                    )
            sentences.append("Overall, the dataset is suitable for descriptive, comparative, and predictive analysis depending on the business question.")
            return self._finalize_explanation(sentences)

        if intent_class == "filter" or plan.get("operation") == "filter":
            condition = self._build_condition_text(plan)
            sentences = [
                f"The result isolates records that satisfy the condition {condition}." if condition else "The result isolates the subset requested by the filtering condition."
            ]
            if df is not None and not df.empty:
                num_cols = df.select_dtypes(include="number").columns.tolist()
                if num_cols:
                    col = num_cols[0]
                    s = df[col].dropna()
                    if not s.empty:
                        sentences.append(
                            f"Within this subset, {col} averages around {self._format_value(float(s.mean()))}, with observed values ranging from {self._format_value(float(s.min()))} to {self._format_value(float(s.max()))}."
                        )
                cat_cols = df.select_dtypes(exclude="number").columns.tolist()
                if cat_cols:
                    c = cat_cols[0]
                    vc = df[c].dropna().astype(str).value_counts()
                    if not vc.empty:
                        top_label = vc.index[0]
                        top_pct = (vc.iloc[0] / max(vc.sum(), 1)) * 100.0
                        sentences.append(
                            f"The subset is concentrated around '{top_label}' in {c} (about {self._format_value(top_pct)}%), which suggests a dominant profile after filtering."
                        )
            sentences.append("This focused view is useful for diagnosing segment-specific behavior before comparing it with the full population.")
            return self._finalize_explanation(sentences)

        # Default: aggregation / statistical analysis explanation.
        sentences: List[str] = [
            "The analysis reveals meaningful variation across the requested groups rather than a flat distribution."
        ]
        if df is not None and not df.empty:
            num_cols = df.select_dtypes(include="number").columns.tolist()
            label_cols = [c for c in df.columns if c not in num_cols]
            if num_cols:
                value_col = num_cols[0]
                ordered = df[[value_col] + label_cols].copy()
                ordered = ordered.sort_values(value_col, ascending=False)
                top_val = ordered[value_col].iloc[0]
                bot_val = ordered[value_col].iloc[-1]
                if label_cols:
                    label_col = label_cols[0]
                    top_label = ordered[label_col].iloc[0]
                    bot_label = ordered[label_col].iloc[-1]
                    sentences.append(
                        f"{top_label} leads on {value_col} at about {self._format_value(top_val)}, while {bot_label} is at the lower end near {self._format_value(bot_val)}."
                    )
                else:
                    sentences.append(
                        f"The top observed value for {value_col} is about {self._format_value(top_val)}, compared with a lower bound near {self._format_value(bot_val)}."
                    )
                spread = float(ordered[value_col].std()) if len(ordered) > 1 else 0.0
                sentences.append(
                    f"The spread in {value_col} (standard deviation around {self._format_value(spread)}) indicates that performance is uneven and may benefit from segment-specific actions."
                )
        corr = stats.get("correlation", {})
        strong = corr.get("strong_pairs", []) if isinstance(corr, dict) else []
        if strong:
            s0 = strong[0]
            sentences.append(
                f"A notable {s0.get('strength', 'meaningful')} relationship appears between {s0.get('col_a')} and {s0.get('col_b')} (r={self._format_value(s0.get('r'))}), which can guide feature prioritization."
            )
        sentences.append("These differences suggest targeted interventions are likely to be more effective than one-size-fits-all decisions.")
        return self._finalize_explanation(sentences)

    @staticmethod
    def _empty_tool_output() -> Dict[str, Any]:
        return {
            "chart": None,
            "charts": None,
            "dashboard": None,
            "table": None,
            "stats": None,
            "sql": None,
            "explanation": None,
            "summary": None,
            "viz_decision": None,
            "chart_explanations": None,
        }

    @staticmethod
    def _json_safe(value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, dict):
            return {k: AnalyticsWorkflow._json_safe(v) for k, v in value.items()}
        if isinstance(value, list):
            return [AnalyticsWorkflow._json_safe(v) for v in value]
        if isinstance(value, tuple):
            return [AnalyticsWorkflow._json_safe(v) for v in value]
        if isinstance(value, (pd.Timestamp,)):
            return value.isoformat()
        if hasattr(value, "item"):
            try:
                value = value.item()
            except Exception:
                pass
        if isinstance(value, float) and pd.isna(value):
            return None
        return value

    def _dataset_summary_tool(self, csv_path: str, schema: Dict, source_type: str = "csv") -> Dict[str, Any]:
        try:
            if source_type == "json":
                from engine.document_utils import flatten_documents, load_json_documents

                documents = load_json_documents(csv_path)
                df = flatten_documents(documents, max_docs=500)
            else:
                df = pd.read_csv(csv_path, low_memory=False)
        except Exception as exc:
            return {
                "preview_df": pd.DataFrame(),
                "stats": {
                    "row_count": int(schema.get("row_count", 0)),
                    "columns": schema.get("columns", []),
                    "dtypes": schema.get("dtypes", {}),
                    "describe": {},
                    "array_fields": schema.get("array_fields", []),
                    "nested_fields": schema.get("nested_fields", []),
                    "error": str(exc),
                },
                "row_count": int(schema.get("row_count", 0)),
                "explanation": f"Dataset summary failed: {exc}",
            }

        row_count = int(schema.get("row_count", len(df)))
        preview_df = df.head(10).copy()
        describe_df = df.describe(include="all") if not df.empty else pd.DataFrame()
        describe = describe_df.where(pd.notna(describe_df), None).to_dict() if not describe_df.empty else {}
        dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}
        stats = {
            "row_count": row_count,
            "columns": list(df.columns),
            "dtypes": dtypes,
            "describe": self._json_safe(describe),
            "array_fields": schema.get("array_fields", []),
            "nested_fields": schema.get("nested_fields", []),
        }
        return {
            "preview_df": preview_df,
            "stats": stats,
            "row_count": row_count,
            "explanation": "Summary statistics of the dataset including descriptive metrics.",
        }

    def _build_tool_output(self, state: WorkflowState) -> Dict[str, Any]:
        out = self._empty_tool_output()

        fig = state.get("figure")
        if fig is not None:
            out["chart"] = fig

        dashboard = state.get("dashboard")
        if dashboard:
            out["dashboard"] = dashboard
            out["charts"] = dashboard.get("charts")

        df = state.get("df")
        if df is not None and not df.empty:
            out["table"] = self._json_safe(df.head(500).to_dict(orient="records"))

        stats = state.get("stats")
        if stats:
            out["stats"] = self._json_safe(stats)

        sql = state.get("sql")
        if sql:
            out["sql"] = sql

        viz_decision = state.get("viz_decision")
        if viz_decision:
            out["viz_decision"] = self._json_safe(viz_decision)

        chart_explanations = state.get("chart_explanations")
        if chart_explanations:
            out["chart_explanations"] = self._json_safe(chart_explanations)

        explanation = state.get("explanation") or state.get("answer_summary")
        if not explanation:
            insights = state.get("insights", [])
            if insights:
                explanation = " | ".join(insights[:2])
        if not explanation:
            explanation = "Analysis complete. The query was processed successfully."
        out["explanation"] = explanation
        out["summary"] = (
            state.get("viz_decision", {}).get("summary")
            or state.get("viz_config", {}).get("summary")
            or explanation
        )

        exec_steps = state.get("execution_steps")
        if exec_steps:
            out["execution_steps"] = exec_steps

        if state.get("needs_clarification"):
            out["needs_clarification"] = True
            out["clarification_question"] = state.get("clarification_question", "")

        critic_status = state.get("critic_status")
        if critic_status:
            out["critic_status"] = critic_status
            out["critic_issues"] = state.get("critic_issues", [])

        return out

    def _ts_plan_from_schema(self, question: str, schema: Dict) -> Dict:
        """Build a minimal TS plan without calling the LLM."""
        import re as _re
        q        = question.lower()
        dt_cols  = schema.get("datetime_columns", [])
        num_cols = schema.get("numeric_columns", [])

        mentioned_num = [c for c in num_cols if c.lower() in q]
        mentioned_dt  = [c for c in dt_cols  if c.lower() in q]

        top_n_m = _re.search(r"\b(\d+)\s*(?:day|week|month|period|step)", q)
        periods = int(top_n_m.group(1)) if top_n_m else 30

        return {
            "intent":       "timeseries",
            "operation":    "timeseries",
            "dataset":      schema.get("dataset", ""),
            "date_column":  (mentioned_dt  or dt_cols  or [""])[0],
            "value_column": (mentioned_num or num_cols or [""])[0],
            "top_n":        periods,
            "needs_sql":    False,
            "reasoning":    "Fast-path TS plan (no LLM call needed)",
        }
