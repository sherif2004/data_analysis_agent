# Autonomous Data Analytics Agent Platform

Production-grade analytics platform for CSV and JSON/document datasets.

The project started as a CSV analysis system built around Pandas and DuckDB. It has now been extended into a source-aware, multi-agent analytics platform with:

- CSV analytics through DuckDB/Pandas
- JSON/document analytics through MongoDB
- LangGraph orchestration
- LLM-first planning with safe fallbacks
- time-series analysis
- conversational memory and query caching
- a dedicated JSON worker microservice
- a self-reflection agent that retries failed or bad executions automatically

## What Changed

The platform now includes these major upgrades:

- JSON dataset registration and schema inference
- MongoDB-backed document analytics through `worker-json`
- automatic routing between CSV and JSON execution paths
- dynamic MongoDB aggregation pipeline generation
- Plotly-ready structured outputs from all workers
- a dedicated JSON/Mongo test console in the Streamlit UI
- JSON dataset support in the local profiling tabs
- self-reflection and bounded retries in the LangGraph workflow
- LLM-driven semantic column inference instead of hardcoded column matching
- schema injection with `columns`, `dtypes`, and `sample_rows`
- structured cleaning plans with type-aware imputation methods
- explicit planner validation before execution
- **V3 Upgrade (Advanced Multi-Step Planner)**: Session memory, step-by-step semantic execution, auto-recovery via LLM tracebacks, forecasting tools, and schema fuzzy-matching inside the core `analysis_agent.py`.
- **V4 Upgrade (Full Analytical System)**: Complete query classification into 7 core types (`descriptive`, `diagnostic`, `predictive`, `prescriptive`, `time_series`, `distribution`, `anomaly`), combined with a type-aware smart expansion engine and a new `generate_recommendations` tool.
- **V5 Upgrade (Execution Parity)**: Hardened pipeline integrity by separating visualization/insight tools from transformational filters, guaranteeing robust context continuity in the execution loop.
- **V6 Upgrade (Mega Advanced Toolkit)**: Deployed a strict schema-mapped dictionary hosting 24 advanced ML & Statistical algorithms (K-Means Clustering, Random Forests, Granger Causality, A/B Testing, Sensitivity Analysis). Bound entirely to a deeply upgraded explicit semantic classifier (`eda`, `statistical`, `diagnostic`, `pattern`, `predictive`, `prescriptive`).

## Core Capabilities

- Natural-language analytics over CSV datasets
- Natural-language analytics over JSON/document datasets
- strict intent classification before execution
- SQL generation for CSV datasets
- MongoDB aggregation pipeline generation for JSON datasets
- time-series forecasting, trend analysis, anomaly detection, and seasonality analysis
- schema-aware validation of generated plans
- semantic column mapping from user language to real schema columns
- LLM-driven cleaning-step generation
- standardized tool output for UI and API consumers
- local profiling views for uploaded datasets
- conversational memory with vector search
- query-result caching

## High-Level Architecture

```text
User
  |
  v
Streamlit UI / FastAPI API
  |
  v
AnalyticsWorkflow (LangGraph)
  |
  +--> PlannerAgent
  |      |
  |      +--> structured plan + routing decision
  |
  +--> CSV path
  |      |
  |      +--> SQLAgent
  |      +--> QueryEngine (DuckDB)
  |
  +--> JSON path
  |      |
  |      +--> json_pipeline_builder
  |      +--> JSONWorkerClient
  |      +--> worker-json
  |      +--> MongoDB
  |
  +--> TimeSeriesTool
  |
  +--> ReflectionAgent
  |      |
  |      +--> detect bad result / fix plan / retry
  |
  +--> StatisticsAgent
  +--> VizAgent
  +--> VectorMemory
  +--> QueryCache
```

## End-to-End Workflow

### 1. Dataset Registration

`DatasetManager` scans `datasets/` and registers:

- `.csv`
- `.json`

For each dataset it stores:

- dataset name
- absolute file path
- row count
- column count
- columns
- column dtypes
- checksum
- source type
- collection name for JSON datasets

### 2. Schema Inference

`SchemaBuilder` infers:

- numeric fields
- categorical fields
- datetime fields
- nested JSON fields
- arrays
- document metadata for JSON datasets

It also injects richer planner context:

- `columns`
- `dtypes`
- `sample_rows`

For JSON files, the system loads documents, flattens nested objects, and normalizes list/dict values so schema inference and UI profiling do not fail on unhashable values.

### 3. Planning and Routing

`PlannerAgent` converts a user question into a structured plan containing:

- `intent_class`
- `tool`
- `decision_reason`
- `intent`
- `operation`
- requested columns
- aggregation info
- filter conditions
- time-series fields
- cleaning `steps`
- `needs_sql`

The planner is now explicitly schema-driven. It receives:

```python
{
  "question": user_query,
  "schema": {
    "columns": [...],
    "dtypes": {...},
    "sample_rows": [...]
  }
}
```

This enables the LLM to:

- infer approximate user terms semantically
- map natural language like `job` to a real schema column like `occupation`
- map natural language like `income` to a real schema column like `salary`
- choose cleaning methods based on actual column type

The system no longer relies on hardcoded keyword replacements or fuzzy column matching inside the workflow.

The workflow then routes automatically:

- CSV dataset -> SQL/DuckDB path
- JSON dataset -> MongoDB/worker path
- time-series intent -> TimeSeriesTool
- dataset overview intent -> summary path
- cleaning intent -> structured cleaning response path

Example cleaning plan:

```json
{
  "operation": "cleaning",
  "steps": [
    {
      "type": "fill_missing",
      "column": "occupation",
      "method": "mode",
      "reason": "categorical column"
    }
  ]
}
```

### 4. Execution

CSV execution:

- `SQLAgent` generates validated DuckDB SQL
- `QueryEngine` executes it

JSON execution:

- `json_pipeline_builder` converts the plan into a MongoDB aggregation pipeline
- `JSONWorkerClient` sends the request to `worker-json`
- `worker-json` ensures ingestion and executes the pipeline on MongoDB

### 5. Reflection and Retry

After execution, the workflow now runs a self-reflection step:

- inspect `last_result`
- inspect `query_error` / `error`
- detect empty or invalid outputs
- repair the plan
- retry automatically up to 3 times

Typical fixes include:

- wrong column names
- missing aggregation metric
- invalid time-series columns
- overly restrictive filters causing empty results
- incorrect semantic column mapping from the planner

Before execution, the workflow also validates the plan against the schema. Invalid columns are rejected and forwarded to reflection instead of being auto-rewritten silently.

### 6. Result Enrichment

After successful execution, the system:

- computes statistics with `StatisticsAgent`
- generates a visualization config with `VizAgent`
- stores memory context in `VectorMemory`
- returns a standardized `tool_output`

## LangGraph Multi-Agent Design

The workflow in `orchestrator/workflow.py` is the orchestration backbone.

Current graph shape:

```text
planner
  |
  +--> timeseries --> reflection --> retry timeseries or memory
  |
  +--> sql --> execute --> reflection --> retry sql or stats
  |
  +--> memory

stats --> viz --> memory
```

The shared workflow state now includes retry and reflection tracking:

```python
messages
raw_data
current_data
transformations
plan
last_result
error
retries
reflection_retry
reflection_notes
```

The orchestration layer now follows this safety sequence:

```text
question
  -> planner
  -> normalize plan
  -> validate plan against schema
  -> reflection if invalid
  -> execute only when valid
```

## Project Structure

```text
V2/
├── api/
│   ├── main.py
│   └── routes.py
├── agents/
│   ├── planner_agent.py
│   ├── reflection_agent.py
│   ├── sql_agent.py
│   ├── stats_agent.py
│   ├── timeseries_tool.py
│   └── viz_agent.py
├── datasets/
│   └── sales.json
├── engine/
│   ├── csv_loader.py
│   ├── dataset_manager.py
│   ├── document_utils.py
│   ├── json_pipeline_builder.py
│   ├── json_worker_client.py
│   ├── query_engine.py
│   └── schema_builder.py
├── memory/
│   ├── cache.py
│   └── vector_store.py
├── orchestrator/
│   └── workflow.py
├── services/
│   └── worker-json/
│       ├── .env
│       ├── Dockerfile
│       ├── analysis_tools.py
│       ├── json_loader.py
│       ├── mongo_client.py
│       ├── requirements.txt
│       └── worker.py
├── ui/
│   └── streamlit_app.py
├── analyzer.py
├── analysis_agent.py
├── docker-compose.yml
└── requirements.txt
```

## File-by-File Responsibilities

### API Layer

`api/main.py`

- initializes datasets, schemas, engines, agents, cache, and memory
- auto-discovers CSV and JSON datasets
- initializes the workflow with planner, SQL, stats, viz, and reflection agents
- wires the platform into FastAPI

`api/routes.py`

- dataset listing
- dataset upload
- schema retrieval
- natural-language query execution
- raw SQL execution for CSV datasets
- cache and memory operations

### Agents

`analysis_agent.py`
- End-to-end Advanced Analytics Engine categorizing semantic requests into 6 rigorous intents (`eda`, `statistical`, `diagnostic`, `pattern`, `predictive`, `prescriptive`) along with strict `filtering`.
- Advanced multi-step planner governed by a deeply-coupled JSON Schema metadata dictionary.
- 24 integrated analytical nodes, ranging from basic descriptive stats to massive ML structures (RandomForest Regressors/Classifiers, KMeans clustering, Scipy Hypothesis Testing, SciPy T-Test validation).
- Fallback resilient: Safely intercepts uninstalled local environment libraries (sklearn, statsmodels) converting errors to smooth analytical dataframe outputs.
- Context-aware session memory for conversational follow-ups.
- Robust Python Traceback Auto-Recovery engine communicating directly with the LLM.
- Smart Expansion Engine that automatically generates type-aware contextual next steps.

`agents/planner_agent.py`

- LLM-first planning via OpenRouter-compatible API
- semantic column inference from schema context
- type-aware cleaning plan generation
- minimal fallback plan generation when no LLM backend is available
- schema-aware intent detection
- structured tool routing contract

`agents/reflection_agent.py`

- validates bad execution results
- builds reflection prompts
- repairs plans with LLM using available columns, dtypes, and sample rows
- avoids unsafe guessed column rewrites when no LLM backend is available
- applies bounded retry behavior

`agents/sql_agent.py`

- converts structured plans to DuckDB SQL
- validates generated column references
- blocks dangerous SQL behavior
- supports template fallback

`agents/stats_agent.py`

- computes statistical summaries over execution results
- feeds insights into the final analytical response

`agents/viz_agent.py`

- selects chart type and configuration
- returns Plotly-ready visualization metadata

`agents/timeseries_tool.py`

- trend analysis
- forecasting
- anomaly detection
- seasonality analysis

### Engine

`engine/dataset_manager.py`

- unified registry for CSV and JSON datasets
- metadata persistence
- checksum-based re-indexing

`engine/schema_builder.py`

- schema inference for both CSV and JSON datasets
- field typing and profiling
- exports `dtypes` and `sample_rows` for planner/reflection prompts
- JSON-safe normalization to avoid unhashable list/dict failures

`engine/document_utils.py`

- load JSON documents from file
- flatten nested document structures
- normalize nested values for tabular views

`engine/json_pipeline_builder.py`

- convert structured plans into MongoDB aggregation pipelines
- supports grouping, filtering, sorting, ranking, and time-series extraction

`engine/json_worker_client.py`

- HTTP client for `worker-json`
- ingestion and execution requests
- health checks for UI and backend

`engine/query_engine.py`

- DuckDB-backed execution for CSV datasets
- row limits and safe query handling

`engine/csv_loader.py`

- optimized CSV loading path for the UI
- chunked/fast local dataset reading

### JSON Worker Service

`services/worker-json/worker.py`

- FastAPI microservice for JSON analytics
- ingestion endpoint
- execution endpoint
- health endpoint

`services/worker-json/mongo_client.py`

- reusable PyMongo client
- shared connection pool
- environment-driven Mongo configuration

`services/worker-json/json_loader.py`

- load JSON files
- flatten nested objects when needed
- normalize payloads for Mongo ingestion
- insert documents into collections

`services/worker-json/analysis_tools.py`

- query collection
- aggregate collection
- sample schema
- detect numeric fields

`services/worker-json/Dockerfile`

- container definition for the JSON worker service

### Memory

`memory/cache.py`

- in-process query result cache
- TTL and size bounds

`memory/vector_store.py`

- vector memory for question/answer context
- follow-up query support

### UI

`ui/streamlit_app.py`

- upload CSV and JSON datasets
- AI query interface
- local dataset profiling tabs
- time-series interface
- JSON/Mongo console
- worker health checks
- manual Mongo pipeline execution

## CSV Analytics Path

CSV datasets stay on the original tabular architecture.

Flow:

```text
question
  -> PlannerAgent
  -> SQLAgent
  -> QueryEngine (DuckDB)
  -> StatisticsAgent
  -> VizAgent
  -> tool_output
```

Supported behaviors:

- filtering
- grouping
- ranking
- aggregation
- cleaning plan generation
- dataset overview
- correlation-oriented result extraction
- time-series analysis when datetime columns exist

## JSON / Mongo Analytics Path

JSON datasets use a separate execution path.

Flow:

```text
question
  -> PlannerAgent
  -> json_pipeline_builder
  -> JSONWorkerClient
  -> worker-json
  -> MongoDB aggregation
  -> DataFrame / structured records
  -> StatisticsAgent / VizAgent
```

Supported behaviors:

- document ingestion into MongoDB collections
- nested-field analysis
- aggregation pipelines
- structured tabular output for UI/API/Plotly

Example question:

```text
average sales per region
```

Example pipeline:

```json
[
  { "$match": {} },
  {
    "$group": {
      "_id": "$region",
      "mean_sales": { "$avg": "$sales" }
    }
  },
  {
    "$project": {
      "_id": 0,
      "region": "$_id",
      "mean_sales": 1
    }
  },
  { "$sort": { "mean_sales": -1 } },
  { "$limit": 1000 }
]
```

## Self-Reflection Agent

The platform now includes a post-execution correction loop.

Trigger conditions:

- executor error
- `None` result
- empty DataFrame
- invalid/meaningless output

Reflection behavior:

- inspect current plan
- inspect error message
- inspect transformations already applied
- generate a corrected plan
- prevent infinite retries
- fix invalid column mappings using schema-aware semantic reasoning

Reflection prompt behavior now explicitly includes:

- available columns
- schema dtypes
- sample rows
- prior plan
- user intent

This is used to repair mistakes like:

- `job` -> `occupation`
- `income` -> `salary`

Max retries:

- `3`

The reflection layer improves resilience for prompts such as:

```text
average salary by department
```

If the initial plan uses the wrong column name or returns no rows, the system can revise the plan and retry automatically.

## Streamlit UI

The Streamlit UI supports both exploration and agent-driven analytics.

Key areas:

- dataset upload
- AI Agent tab
- local profiling tabs:
  - Overview
  - Cleaning
  - Numeric
  - Categorical
  - Correlations
- time-series analysis views
- JSON / Mongo test console

For JSON datasets, the local profiling tabs use a flattened in-memory view of the document dataset so they behave similarly to CSV profiling.

The JSON/Mongo tab adds:

- worker health checks
- schema inspection
- numeric/nested/array field inspection
- manual aggregation pipeline testing
- manual re-ingestion

## FastAPI API

Base path:

```text
/api/v1
```

Endpoints:

- `GET /health`
- `GET /datasets`
- `POST /datasets/upload`
- `GET /datasets/{name}/schema`
- `POST /query`
- `POST /sql`
- `GET /cache/stats`
- `DELETE /cache`
- `GET /memory/stats`
- `DELETE /memory`

### Example Query Request

```bash
curl -X POST http://localhost:8000/api/v1/query ^
  -H "Content-Type: application/json" ^
  -d "{\"question\":\"top 5 products by sales\",\"dataset\":\"sales\"}"
```

### Standardized Query Response

```json
{
  "success": true,
  "question": "top 5 products by sales",
  "dataset": "sales",
  "source_type": "json",
  "intent": "aggregation",
  "sql": "[...]",
  "query_language": "mongodb",
  "rows": 5,
  "columns": ["product", "total_sales"],
  "data": [],
  "stats": {},
  "insights": [],
  "viz_config": {},
  "execution_ms": 0.0,
  "total_ms": 0.0,
  "truncated": false,
  "error": null,
  "tool_output": {
    "chart": null,
    "table": null,
    "stats": null,
    "sql": null,
    "explanation": null
  },
  "decision": {}
}
```

## Docker Architecture

`docker-compose.yml` now includes:

- `mongodb`
- `worker-json`

Expected services:

```yaml
mongodb:
  image: mongo:7
  ports:
    - "27017:27017"

worker-json:
  build: ./services/worker-json
  depends_on:
    - mongodb
```

Volume:

```yaml
volumes:
  mongo_data:
```

### Start JSON Stack

```bash
docker compose up --build mongodb worker-json
```

## Environment Variables

### Main App

- `OPENROUTER_API_KEY`
- `OPENROUTER_MODEL`
- `OPENROUTER_SITE_URL`
- `OPENROUTER_SITE_NAME`
- `JSON_WORKER_URL`

### JSON Worker

- `MONGO_URI=mongodb://mongodb:27017`
- `MONGO_DB=analysis_db`

## Installation

### 1. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 2. Install JSON worker dependencies

```bash
cd services/worker-json
pip install -r requirements.txt
```

### 3. Configure environment

Windows PowerShell:

```powershell
$env:OPENROUTER_API_KEY="sk-or-v1-..."
$env:OPENROUTER_MODEL="anthropic/claude-3.5-sonnet"
$env:JSON_WORKER_URL="http://localhost:8001"
```

## Running the Platform

### FastAPI

```bash
uvicorn api.main:app --reload --port 8000
```

### Streamlit

```bash
streamlit run ui/streamlit_app.py
```

### JSON Worker

```bash
cd services/worker-json
uvicorn worker:app --host 0.0.0.0 --port 8001
```

### MongoDB

Use Docker:

```bash
docker compose up --build mongodb
```

## Dataset Examples

Example JSON dataset:

`datasets/sales.json`

```json
{
  "region": "EU",
  "product": "Laptop",
  "sales": 1200
}
```

The platform also supports single-document JSON objects and arrays of documents.

Nested and array fields are normalized for schema/profile usage while preserving document structure for MongoDB ingestion.

## Safety and Guardrails

- row limits on execution results
- SQL validation against known schema columns
- blocking of destructive SQL statements
- schema-aware routing constraints
- planner output validation before execution
- no hardcoded workflow-side column rewriting
- bounded retry count in reflection loop
- no `eval()`-style execution of LLM output

## Memory and Cache

`QueryCache`

- caches query results
- reduces repeated execution cost

`VectorMemory`

- stores question/answer context
- helps follow-up questions stay grounded in prior interactions

## Troubleshooting

### JSON Worker Unavailable

Error:

```text
No connection could be made because the target machine actively refused it
```

Meaning:

- `worker-json` is not running
- or `JSON_WORKER_URL` points to the wrong host/port

Fix:

```bash
docker compose up --build mongodb worker-json
```

or:

```bash
cd services/worker-json
uvicorn worker:app --host 0.0.0.0 --port 8001
```

### JSON Upload Gives `unhashable type: 'list'`

This was caused by list/dict values in flattened JSON views.

The project now fixes this in:

- `engine/document_utils.py`
- `engine/schema_builder.py`
- `ui/streamlit_app.py`

by normalizing nested values into stable JSON-safe strings for profiling and schema inference.

### JSON Dataset Does Not Work in CSV-Like Tabs

JSON datasets are now supported in:

- Overview
- Cleaning
- Numeric
- Categorical
- Correlations

These tabs use a flattened local DataFrame view of the document dataset.

### Reflection Does Not Retry Forever

This is intentional.

The workflow stops after 3 retries and returns a final error state if it still cannot repair the request.

### Why Some Requests Now Depend More On The LLM

Semantic column matching and cleaning decisions are now intentionally LLM-driven.

That means:

- the planner uses schema context instead of hardcoded aliases
- the workflow validates the plan rather than guessing corrections
- reflection attempts to repair invalid mappings using schema semantics

If no LLM backend is available, the system falls back to minimal safe planning instead of silently inventing column matches.

## Current Design Notes

- CSV and JSON paths are intentionally separate at execution time
- visualization is not tightly coupled to the worker services
- the planner contract is shared across both data-source types
- worker services return structured records, not UI-specific payloads
- semantic column resolution is planner/reflection driven, not workflow hardcoded
- the reflection layer is modular and can be extended later with stronger semantic ranking or embeddings

## Summary

This project is no longer only a CSV analysis demo. It is now a modular analytics platform with:

- CSV + JSON dataset support
- LangGraph multi-agent orchestration
- MongoDB-backed document analytics
- DuckDB-backed tabular analytics
- time-series tooling
- memory and caching
- self-reflection and automatic retry
- Streamlit and FastAPI interfaces

It preserves the existing architecture while extending it into a scalable multi-source analytics system.
