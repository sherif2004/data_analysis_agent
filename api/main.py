"""
api/main.py
-----------
FastAPI application entry point for the Analytics Agent Platform.

Startup sequence:
  1. Initialise DatasetManager → auto-discover CSV and JSON files in datasets/
  2. Initialise QueryEngine (DuckDB)
  3. Initialise JSON worker client (MongoDB-backed document analytics)
  4. Initialise VectorMemory (Chroma)
  5. Initialise QueryCache
  6. Initialise all agents (Planner, SQL, Stats, Viz) — using OpenRouter
  7. Build AnalyticsWorkflow (LangGraph)
  8. Register all API routes
  9. Start FastAPI

Run with:
    uvicorn api.main:app --reload --port 8000

Environment variables:
    OPENROUTER_API_KEY    your OpenRouter key (sk-or-v1-...)
    OPENROUTER_MODEL      model string, default: anthropic/claude-3.5-sonnet
    OPENROUTER_SITE_URL   optional — shown in OpenRouter dashboard
    OPENROUTER_SITE_NAME  optional — shown in OpenRouter dashboard
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s — %(message)s")


# ---------------------------------------------------------------------------
# Lifespan context (startup / shutdown)
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=== Analytics Agent Platform — Starting up ===")

    project_root = Path(__file__).parent.parent
    datasets_dir = project_root / "datasets"
    datasets_dir.mkdir(exist_ok=True)

    from engine.dataset_manager import DatasetManager
    from engine.schema_builder   import SchemaBuilder
    from engine.query_engine     import QueryEngine
    from engine.json_worker_client import JSONWorkerClient
    from memory.cache            import QueryCache
    from memory.vector_store     import VectorMemory
    from agents.answer_agent     import AnswerAgent
    from agents.intent_agent     import IntentAgent
    from agents.planner_agent    import PlannerAgent
    from agents.reflection_agent import ReflectionAgent
    from agents.sql_agent        import SQLAgent
    from agents.stats_agent      import StatisticsAgent
    from agents.viz_agent        import VizAgent
    from orchestrator.workflow   import AnalyticsWorkflow
    from api.routes              import set_platform

    # Read OpenRouter config from environment
    openrouter_key  = os.getenv("OPENROUTER_API_KEY")
    openrouter_model = os.getenv("OPENROUTER_MODEL", "anthropic/claude-3.5-sonnet")
    site_url  = os.getenv("OPENROUTER_SITE_URL",  "")
    site_name = os.getenv("OPENROUTER_SITE_NAME", "Analytics Platform")

    if openrouter_key:
        logger.info(f"OpenRouter enabled — model: {openrouter_model}")
    else:
        logger.warning("OPENROUTER_API_KEY not set — rule-based fallback mode.")

    # --- Dataset manager ---
    dm = DatasetManager(str(datasets_dir))
    discovered = dm.auto_discover()
    logger.info(f"Discovered {len(discovered)} dataset(s).")

    # --- Schema cache ---
    schemas = {}
    for meta in discovered:
        try:
            sb = SchemaBuilder(meta.path)
            schemas[meta.name] = sb.build()
        except Exception as exc:
            logger.warning(f"Could not build schema for '{meta.name}': {exc}")

    # --- Core engine ---
    engine = QueryEngine(max_rows=10_000)
    json_worker = JSONWorkerClient()

    # --- Cache ---
    cache = QueryCache(
        max_size=200,
        ttl_seconds=3600,
        cache_dir=str(project_root / ".cache"),
    )

    # --- Vector memory ---
    memory = VectorMemory(persist_dir=str(project_root / ".memory"))

    # --- Agents (all share the same OpenRouter config) ---
    planner = PlannerAgent(
        openrouter_api_key=openrouter_key,
        model=openrouter_model,
        site_url=site_url,
        site_name=site_name,
    )
    intent_agent = IntentAgent(
        openrouter_api_key=openrouter_key,
        model=openrouter_model,
        site_url=site_url,
        site_name=site_name,
    )
    sql_agent = SQLAgent(
        openrouter_api_key=openrouter_key,
        model=openrouter_model,
        site_url=site_url,
        site_name=site_name,
    )
    reflection_agent = ReflectionAgent(
        openrouter_api_key=openrouter_key,
        model=openrouter_model,
        site_url=site_url,
        site_name=site_name,
    )
    stats_agent = StatisticsAgent()
    answer_agent = AnswerAgent(
        openrouter_api_key=openrouter_key,
        model=openrouter_model,
        site_url=site_url,
        site_name=site_name,
    )
    viz_agent   = VizAgent()

    # --- Workflow ---
    workflow = AnalyticsWorkflow(
        query_engine=engine,
        json_worker_client=json_worker,
        planner_agent=planner,
        sql_agent=sql_agent,
        stats_agent=stats_agent,
        viz_agent=viz_agent,
        answer_agent=answer_agent,
        intent_agent=intent_agent,
        reflection_agent=reflection_agent,
        vector_memory=memory,
        query_cache=cache,
    )

    set_platform({
        "dataset_manager": dm,
        "query_engine":    engine,
        "json_worker":     json_worker,
        "schemas":         schemas,
        "cache":           cache,
        "memory":          memory,
        "workflow":        workflow,
    })

    for meta in discovered:
        if meta.source_type != "json":
            continue
        try:
            json_worker.ensure_ingested(
                dataset_name=meta.collection_name or meta.name,
                dataset_path=meta.path,
                checksum=meta.checksum,
            )
        except Exception as exc:
            logger.warning(f"JSON worker ingest skipped for '{meta.name}': {exc}")

    logger.info("=== Analytics Agent Platform — Ready ===")
    yield

    logger.info("=== Analytics Agent Platform — Shutting down ===")
    engine.close()


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Analytics Agent Platform",
    description=(
        "Production-grade AI analytics platform for CSV and JSON datasets. "
        "Powered by OpenRouter — swap any LLM via OPENROUTER_MODEL env var."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from api.routes import router
app.include_router(router, prefix="/api/v1")


@app.get("/")
async def root():
    return {
        "name":    "Analytics Agent Platform",
        "version": "1.0.0",
        "llm":     os.getenv("OPENROUTER_MODEL", "anthropic/claude-3.5-sonnet"),
        "docs":    "/docs",
        "api":     "/api/v1",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
