from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from analysis_tools import (
    aggregate_collection,
    build_pipeline_from_plan,
    query_collection,
    sample_schema,
    to_table_rows,
)
from json_loader import insert_documents
from mongo_client import get_collection, get_database, get_mongo_client, sanitize_collection_name


class IngestRequest(BaseModel):
    dataset_name: str = Field(..., description="Logical dataset name / collection name")
    raw_json: str = Field(..., description="Raw JSON payload")
    checksum: str = Field(..., description="Source checksum for idempotent ingest")
    force: bool = Field(False, description="Force a collection reload even if checksum matches")


class QueryRequest(BaseModel):
    dataset_name: str = Field(..., description="Registered dataset / collection name")
    question: str = Field("", description="Original user question for tracing")
    plan: Dict[str, Any] = Field(default_factory=dict)
    schema: Dict[str, Any] = Field(default_factory=dict)
    pipeline: Optional[List[Dict[str, Any]]] = Field(None, description="Precomputed Mongo aggregation pipeline")


app = FastAPI(
    title="worker-json",
    description="MongoDB-backed analytics worker for JSON/document datasets",
    version="1.0.0",
)


@app.get("/health")
def health() -> Dict[str, Any]:
    try:
        get_mongo_client().admin.command("ping")
        mongo_status = "ok"
    except Exception as exc:
        mongo_status = f"error: {exc}"

    return {
        "status": "ok",
        "service": "worker-json",
        "mongo": mongo_status,
        "database": os.getenv("MONGO_DB", "analysis_db"),
    }


@app.post("/datasets/ingest")
def ingest_dataset(req: IngestRequest) -> Dict[str, Any]:
    try:
        result = insert_documents(
            dataset_name=req.dataset_name,
            raw_json=req.raw_json,
            checksum=req.checksum,
            force=req.force,
        )
        collection = get_collection(result["collection"])
        return {
            "success": True,
            **result,
            "schema": sample_schema(collection),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/datasets/{dataset_name}/schema")
def dataset_schema(dataset_name: str) -> Dict[str, Any]:
    collection_name = sanitize_collection_name(dataset_name)
    if collection_name not in get_database().list_collection_names():
        raise HTTPException(status_code=404, detail=f"Collection '{collection_name}' not found.")
    return {
        "success": True,
        "collection": collection_name,
        "schema": sample_schema(get_collection(collection_name)),
    }


@app.post("/query")
def run_query(req: QueryRequest) -> Dict[str, Any]:
    collection_name = sanitize_collection_name(req.dataset_name)
    if collection_name not in get_database().list_collection_names():
        raise HTTPException(
            status_code=404,
            detail=f"Collection '{collection_name}' not found. Ingest the dataset first.",
        )

    collection = get_collection(collection_name)
    operation = str(req.plan.get("operation", "sort")).lower().strip()
    started = time.perf_counter()

    if req.pipeline is not None:
        pipeline = req.pipeline
        raw_rows = aggregate_collection(collection, pipeline)
    elif operation in {"filter", "sort"}:
        limit = int(req.plan.get("top_n", 1000) or 1000)
        sort_by = str(req.plan.get("sort_by") or req.plan.get("agg_column", "")).strip()
        sort_spec = None
        if sort_by:
            direction = 1 if str(req.plan.get("sort_order", "desc")).lower() == "asc" else -1
            sort_spec = [(sort_by, direction)]
        pipeline = build_pipeline_from_plan(req.plan, limit=limit)
        raw_rows = query_collection(
            collection,
            pipeline[0].get("$match", {}),
            limit=limit,
            sort=sort_spec,
        )
    else:
        pipeline = build_pipeline_from_plan(req.plan)
        raw_rows = aggregate_collection(collection, pipeline)

    execution_ms = (time.perf_counter() - started) * 1000
    table_rows = to_table_rows(raw_rows, max_rows=500)

    return {
        "success": True,
        "collection": collection_name,
        "query_language": "mongodb",
        "pipeline": pipeline,
        "execution_ms": execution_ms,
        "row_count": len(raw_rows),
        "truncated": len(raw_rows) > len(table_rows),
        "columns": list(table_rows[0].keys()) if table_rows else [],
        "data": table_rows,
        "stats": {
            "schema": sample_schema(collection),
            "question": req.question,
        },
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "worker:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8001")),
        reload=False,
    )
