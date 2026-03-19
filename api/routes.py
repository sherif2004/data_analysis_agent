"""
api/routes.py
--------------
FastAPI route definitions for the Analytics Agent Platform.

Endpoints
---------
GET  /health                     → Health check (includes active LLM model)
GET  /datasets                   → List registered datasets
POST /datasets/upload            → Upload + register a new CSV dataset
GET  /datasets/{name}/schema     → Get dataset schema
POST /query                      → Natural-language query (via OpenRouter)
POST /sql                        → Raw DuckDB SQL execution
GET  /cache/stats                → Cache performance statistics
DELETE /cache                    → Clear query cache
GET  /memory/stats               → Vector memory statistics
DELETE /memory                   → Clear conversational memory
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

router = APIRouter()


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    question:          str           = Field(..., description="Natural-language question")
    dataset:           str           = Field(..., description="Registered dataset name")
    openrouter_key:    Optional[str] = Field(None, description="OpenRouter API key (overrides env)")
    model:             Optional[str] = Field(None, description="OpenRouter model string override")


class SQLRequest(BaseModel):
    sql:     str = Field(..., description="DuckDB SQL query")
    dataset: str = Field(..., description="Registered dataset name (for context)")


class QueryResponse(BaseModel):
    success:      bool
    question:     str
    dataset:      str
    source_type:  str
    intent:       str
    sql:          Optional[str]
    sql_method:   Optional[str]
    query_language: Optional[str]
    rows:         int
    columns:      List[str]
    data:         List[Dict]
    stats:        Dict
    insights:     List[str]
    viz_config:   Dict
    execution_ms: float
    total_ms:     float
    truncated:    bool
    error:        Optional[str]
    tool_output:  Dict[str, Any]
    decision:     Dict[str, Any]


# ---------------------------------------------------------------------------
# Platform dependency injection
# ---------------------------------------------------------------------------

_platform: Dict[str, Any] = {}


def set_platform(components: Dict[str, Any]) -> None:
    _platform.update(components)


def _get(key: str) -> Any:
    obj = _platform.get(key)
    if obj is None:
        raise HTTPException(status_code=503, detail=f"Platform component '{key}' not ready.")
    return obj


def _serialise_plotly_payload(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, dict):
        return {k: _serialise_plotly_payload(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_serialise_plotly_payload(v) for v in value]
    if hasattr(value, "to_plotly_json"):
        try:
            return value.to_plotly_json()
        except Exception:
            return None
    return value


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.get("/health")
async def health() -> Dict:
    """Health check — includes which LLM model is active."""
    workflow = _platform.get("workflow")
    active_model = "rule-based (no key)"
    if workflow:
        planner = getattr(workflow, "planner", None)
        if planner and getattr(planner, "openrouter_key", None):
            active_model = getattr(planner, "model", "unknown")

    return {
        "status":    "ok",
        "timestamp": time.time(),
        "llm_model": active_model,
        "components": {
            "dataset_manager": "dataset_manager" in _platform,
            "query_engine":    "query_engine"    in _platform,
            "json_worker":     "json_worker"     in _platform,
            "workflow":        "workflow"         in _platform,
            "cache":           "cache"            in _platform,
            "memory":          "memory"           in _platform,
        },
    }


@router.get("/datasets")
async def list_datasets() -> Dict:
    dm = _get("dataset_manager")
    return {"datasets": [m.to_dict() for m in dm.list_all()]}


@router.post("/datasets/upload")
async def upload_dataset(
    file: UploadFile = File(...),
    tags: Optional[str] = Form(None),
) -> Dict:
    """Upload a CSV or JSON file and register it as a dataset."""
    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".csv", ".json"}:
        raise HTTPException(status_code=400, detail="Only CSV and JSON files are accepted.")

    dm          = _get("dataset_manager")
    datasets_dir = Path(dm.datasets_dir)
    dest        = datasets_dir / file.filename
    dest.write_bytes(await file.read())

    tag_list = [t.strip() for t in tags.split(",")] if tags else []
    try:
        meta = dm.register(str(dest), tags=tag_list)
        from engine.schema_builder import SchemaBuilder
        schemas = _get("schemas")
        schemas[meta.name] = SchemaBuilder(meta.path).build()

        if meta.source_type == "json":
            json_worker = _platform.get("json_worker")
            if json_worker is None:
                raise RuntimeError("JSON worker client not configured.")
            json_worker.ensure_ingested(
                dataset_name=meta.collection_name or meta.name,
                dataset_path=meta.path,
                checksum=meta.checksum,
            )

        return {"success": True, "dataset": meta.to_dict()}
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/datasets/{name}/schema")
async def get_schema(name: str) -> Dict:
    dm   = _get("dataset_manager")
    meta = dm.get(name)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"Dataset '{name}' not found.")

    schemas = _get("schemas")
    if name not in schemas:
        from engine.schema_builder import SchemaBuilder
        schemas[name] = SchemaBuilder(meta.path).build()

    return schemas[name]


@router.post("/query", response_model=QueryResponse)
async def run_query(req: QueryRequest) -> QueryResponse:
    """Run a natural-language query against a registered dataset."""
    dm   = _get("dataset_manager")
    meta = dm.get(req.dataset)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"Dataset '{req.dataset}' not found.")

    schemas = _get("schemas")
    if req.dataset not in schemas:
        from engine.schema_builder import SchemaBuilder
        schemas[req.dataset] = SchemaBuilder(meta.path).build()

    schema   = schemas[req.dataset]
    workflow = _get("workflow")

    # Allow per-request key/model override
    or_key   = req.openrouter_key or os.getenv("OPENROUTER_API_KEY")
    or_model = req.model          or os.getenv("OPENROUTER_MODEL", "anthropic/claude-3.5-sonnet")

    if or_key:
        workflow.planner.openrouter_key = or_key
        workflow.planner.model          = or_model
        if getattr(workflow, "answer", None) is not None:
            workflow.answer.openrouter_key = or_key
            workflow.answer.model = or_model
        if getattr(workflow, "intent_classifier", None) is not None:
            workflow.intent_classifier.openrouter_key = or_key
            workflow.intent_classifier.model = or_model
        workflow.sql.openrouter_key     = or_key
        workflow.sql.model              = or_model
        if getattr(workflow, "viz", None) is not None:
            workflow.viz.openrouter_key = or_key
            workflow.viz.model = or_model
        if getattr(workflow, "reflection", None) is not None:
            workflow.reflection.openrouter_key = or_key
            workflow.reflection.model = or_model

    result = workflow.run(
        question=req.question,
        schema=schema,
        csv_path=meta.path,
        dataset_name=req.dataset,
        source_type=meta.source_type,
        dataset_checksum=meta.checksum,
    )

    tool_output = result.get("tool_output") or {
        "chart": None,
        "table": None,
        "stats": None,
        "sql": None,
        "explanation": None,
    }

    # Chart objects are not API-serialisable by default.
    chart_payload = _serialise_plotly_payload(tool_output.get("chart"))
    dashboard_payload = _serialise_plotly_payload(tool_output.get("dashboard"))
    charts_payload = _serialise_plotly_payload(tool_output.get("charts"))

    table_payload = tool_output.get("table")
    data_records: List[Dict] = []
    columns: List[str] = []

    if isinstance(table_payload, list) and table_payload:
        data_records = table_payload[:500]
        columns = list(data_records[0].keys())
    else:
        df = result.get("df")
        if df is not None and not df.empty:
            data_records = df.head(500).to_dict(orient="records")
            columns = df.columns.tolist()

    # Sanitise non-serialisable types
    for row in data_records:
        for k, v in row.items():
            if hasattr(v, "item"):
                row[k] = v.item()
            elif not isinstance(v, (list, dict)) and pd.isna(v):
                row[k] = None

    return QueryResponse(
        success=not bool(result.get("query_error") or result.get("error")),
        question=req.question,
        dataset=req.dataset,
        source_type=meta.source_type,
        intent=result.get("intent", "general"),
        sql=result.get("sql"),
        sql_method=result.get("sql_method"),
        query_language=result.get("query_language"),
        rows=result.get("row_count", 0),
        columns=columns,
        data=data_records,
        stats=result.get("stats", {}),
        insights=result.get("insights", []),
        viz_config=result.get("viz_config", {}),
        execution_ms=result.get("execution_ms", 0.0),
        total_ms=result.get("total_time_ms", 0.0),
        truncated=result.get("truncated", False),
        error=result.get("query_error") or result.get("error"),
        tool_output={
            "chart": chart_payload,
            "charts": charts_payload,
            "dashboard": dashboard_payload,
            "table": data_records if data_records else None,
            "stats": tool_output.get("stats") or result.get("stats", {}),
            "sql": tool_output.get("sql") or result.get("sql"),
            "explanation": tool_output.get("explanation") or result.get("answer_summary"),
            "summary": tool_output.get("summary"),
            "viz_decision": tool_output.get("viz_decision"),
            "chart_explanations": tool_output.get("chart_explanations"),
        },
        decision=result.get("decision", {}),
    )


@router.post("/sql")
async def run_sql(req: SQLRequest) -> Dict:
    """Execute a raw DuckDB SQL query directly."""
    dm   = _get("dataset_manager")
    meta = dm.get(req.dataset)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"Dataset '{req.dataset}' not found.")
    if meta.source_type != "csv":
        raise HTTPException(
            status_code=400,
            detail="Raw SQL execution is only supported for CSV datasets. Use /query for JSON datasets.",
        )

    engine = _get("query_engine")
    result = engine.execute(req.sql)

    if not result.success:
        raise HTTPException(status_code=400, detail=result.error)

    return {
        "success":      True,
        "rows":         result.row_count,
        "columns":      result.df.columns.tolist(),
        "data":         result.df.head(500).to_dict(orient="records"),
        "execution_ms": result.execution_time_ms,
        "truncated":    result.truncated,
    }


@router.get("/cache/stats")
async def cache_stats() -> Dict:
    cache = _platform.get("cache")
    if cache is None:
        return {"enabled": False}
    return {"enabled": True, **cache.stats()}


@router.delete("/cache")
async def clear_cache() -> Dict:
    cache = _platform.get("cache")
    if cache:
        cache.clear()
    return {"success": True, "message": "Cache cleared."}


@router.get("/memory/stats")
async def memory_stats() -> Dict:
    memory = _platform.get("memory")
    if memory is None:
        return {"enabled": False}
    return {"enabled": True, "entries": memory.count()}


@router.delete("/memory")
async def clear_memory() -> Dict:
    memory = _platform.get("memory")
    if memory:
        memory.clear()
    return {"success": True, "message": "Memory cleared."}
