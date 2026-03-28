"""
ui/streamlit_app.py
--------------------
Production Streamlit UI — Dark Mode + Time-Series Edition

New in this version
-------------------
• Fast CSV upload via csv_loader (chunked, Polars fast-path, cache)
• Time-series tab: Prophet forecast, trend, anomaly detection
• TS question suggestions injected automatically
• Question persists across reruns (key= binding)
• All Phase 1 tabs preserved
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from engine.dataset_manager import DatasetManager
from engine.document_utils import flatten_documents, load_json_documents
from engine.json_worker_client import JSONWorkerClient
from engine.schema_builder  import SchemaBuilder
from engine.query_engine    import QueryEngine
from engine.csv_loader      import load_csv, cache_stats as loader_cache_stats, invalidate_cache
from memory.cache           import QueryCache
from memory.vector_store    import VectorMemory
from agents.answer_agent    import AnswerAgent
from agents.intent_agent    import IntentAgent
from agents.planner_agent   import PlannerAgent
from agents.reflection_agent import ReflectionAgent
from agents.sql_agent       import SQLAgent
from agents.stats_agent     import StatisticsAgent
from agents.viz_agent       import VizAgent
from agents.timeseries_tool import TimeSeriesTool, run_timeseries, is_timeseries_question, TS_KEYWORDS
from orchestrator.workflow  import AnalyticsWorkflow
from analyzer               import DataAnalyzer

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Analytics Agent Platform",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Dark Mode CSS
# ---------------------------------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"],
.main, .block-container {
    background-color: #0D1117 !important;
    color: #E6EDF3 !important;
    font-family: 'Inter', sans-serif !important;
}
[data-testid="stSidebar"] {
    background-color: #161B22 !important;
    border-right: 1px solid #30363D !important;
}
[data-testid="stSidebar"] * { color: #E6EDF3 !important; }

.stTextInput input, .stTextArea textarea, .stSelectbox > div > div,
.stNumberInput input {
    background: #161B22 !important;
    border: 1px solid #30363D !important;
    color: #E6EDF3 !important;
    border-radius: 6px !important;
}
.stTextInput input:focus, .stTextArea textarea:focus {
    border-color: #58A6FF !important;
    box-shadow: 0 0 0 2px rgba(88,166,255,0.15) !important;
}
.stButton > button {
    background: #21262D !important; border: 1px solid #30363D !important;
    color: #E6EDF3 !important; border-radius: 6px !important;
    font-size: 0.82rem !important; transition: all 0.15s !important;
}
.stButton > button:hover { background: #30363D !important; border-color: #58A6FF !important; color: #58A6FF !important; }
[data-testid="baseButton-primary"] > button,
.stButton > button[kind="primary"] {
    background: #1F6FEB !important; border-color: #1F6FEB !important;
    color: #FFFFFF !important; font-weight: 600 !important;
}
[data-testid="baseButton-primary"] > button:hover { background: #388BFD !important; }

.stTabs [data-baseweb="tab-list"] { background: #161B22 !important; border-bottom: 1px solid #30363D !important; }
.stTabs [data-baseweb="tab"] { background: transparent !important; color: #8B949E !important; border: none !important; padding: 8px 14px !important; font-size: 0.84rem !important; }
.stTabs [aria-selected="true"] { background: #0D1117 !important; color: #58A6FF !important; border-bottom: 2px solid #58A6FF !important; font-weight: 600 !important; }

.stDataFrame thead th { background: #21262D !important; color: #8B949E !important; font-size: 0.78rem !important; }
.stDataFrame tbody td { background: #161B22 !important; color: #E6EDF3 !important; font-size: 0.84rem !important; }
.stDataFrame tbody tr:hover td { background: #21262D !important; }

[data-testid="metric-container"] { background: #161B22 !important; border: 1px solid #30363D !important; border-radius: 8px !important; padding: 12px 16px !important; }
[data-testid="stMetricValue"] { color: #58A6FF !important; font-weight: 700 !important; }
[data-testid="stMetricLabel"] { color: #8B949E !important; font-size: 0.78rem !important; }

.streamlit-expanderHeader { background: #161B22 !important; border: 1px solid #30363D !important; border-radius: 6px !important; color: #E6EDF3 !important; }
.streamlit-expanderContent { background: #0D1117 !important; border: 1px solid #30363D !important; border-top: none !important; }

hr { border-color: #30363D !important; }
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: #0D1117; }
::-webkit-scrollbar-thumb { background: #30363D; border-radius: 3px; }

.platform-header {
    background: linear-gradient(135deg, #0D1117 0%, #0D2137 50%, #0D1117 100%);
    border: 1px solid #30363D; color: #E6EDF3;
    padding: 26px 32px; border-radius: 12px; margin-bottom: 20px;
}
.platform-header h1 { font-size: 1.75rem; font-weight: 700; margin: 0; letter-spacing: -0.5px; }
.platform-header p  { font-size: 0.88rem; color: #8B949E; margin: 6px 0 0; }

.agent-card { border-radius: 8px; padding: 14px 18px; margin-bottom: 10px; border: 1px solid #30363D; }
.agent-card.user   { background:#0D2137; border-left:4px solid #58A6FF; }
.agent-card.system { background:#0D2A1A; border-left:4px solid #3FB950; }
.agent-card.ts     { background:#1A0D2E; border-left:4px solid #BC8CFF; }
.agent-card.error  { background:#2D0F0F; border-left:4px solid #F85149; }

.insight-item { background:#161B22; border-left:3px solid #58A6FF; padding:8px 14px; border-radius:0 6px 6px 0; margin:4px 0; font-size:0.87rem; color:#C9D1D9; }
.sql-box      { background:#010409; color:#79C0FF; font-family:'JetBrains Mono',monospace; padding:16px; border-radius:8px; font-size:0.82rem; white-space:pre-wrap; line-height:1.7; border:1px solid #30363D; }
.section-title { font-size:0.9rem; font-weight:600; color:#58A6FF; border-bottom:1px solid #30363D; padding-bottom:8px; margin-bottom:14px; text-transform:uppercase; letter-spacing:0.05em; }
.ts-badge  { display:inline-block; background:#1A0D2E; color:#BC8CFF; border:1px solid #6E40C9; border-radius:20px; padding:3px 10px; font-size:0.72rem; font-weight:600; }

.badge        { display:inline-block; padding:2px 8px; border-radius:20px; font-size:0.72rem; font-weight:600; font-family:'JetBrains Mono',monospace; margin:2px; }
.badge-blue   { background:#0D2137; color:#58A6FF;  border:1px solid #1F6FEB; }
.badge-green  { background:#0D2A1A; color:#3FB950;  border:1px solid #238636; }
.badge-amber  { background:#2D1F0A; color:#E3B341;  border:1px solid #9E6A03; }
.badge-purple { background:#1A0D2E; color:#BC8CFF;  border:1px solid #6E40C9; }
.badge-red    { background:#2D0F0F; color:#F85149;  border:1px solid #B91C1C; }
.ds-card { background:#21262D; border:1px solid #30363D; border-radius:8px; padding:10px 12px; margin:4px 0; font-size:0.82rem; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# OpenRouter models
# ---------------------------------------------------------------------------

OPENROUTER_MODELS = {
    "anthropic/claude-3.5-sonnet":        "Claude 3.5 Sonnet — best reasoning",
    "anthropic/claude-3-haiku":           "Claude 3 Haiku — fast + cheap",
    "openai/gpt-4o":                      "GPT-4o — strong general",
    "openai/gpt-4o-mini":                 "GPT-4o Mini — fast + cheap",
    "google/gemini-pro-1.5":              "Gemini Pro 1.5 — large context",
    "meta-llama/llama-3.1-70b-instruct":  "Llama 3.1 70B — free tier",
    "mistralai/mistral-large":            "Mistral Large — structured output",
}

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

DATASETS_DIR = _PROJECT_ROOT / "datasets"
DATASETS_DIR.mkdir(exist_ok=True)

for _k, _v in {
    "agent_history":    [],
    "active_dataset":   None,
    "sql_history":      [],
    "current_question": "",
    "upload_progress":  0,
}.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ---------------------------------------------------------------------------
# Platform init
# ---------------------------------------------------------------------------

@st.cache_resource
def init_platform():
    dm      = DatasetManager(str(DATASETS_DIR))
    dm.auto_discover()
    engine  = QueryEngine(max_rows=10_000)
    json_worker = JSONWorkerClient(base_url=os.getenv("JSON_WORKER_URL", "http://localhost:8001"))
    cache   = QueryCache(max_size=200, ttl_seconds=3600)
    memory  = VectorMemory()
    answer_agent = AnswerAgent()
    intent_agent = IntentAgent()
    planner = PlannerAgent()
    reflection = ReflectionAgent()
    sql_ag  = SQLAgent()
    stats   = StatisticsAgent()
    viz     = VizAgent()
    ts_tool = TimeSeriesTool(dark_mode=True)
    workflow = AnalyticsWorkflow(
        query_engine=engine, json_worker_client=json_worker, planner_agent=planner, sql_agent=sql_ag,
        stats_agent=stats, viz_agent=viz, answer_agent=answer_agent, intent_agent=intent_agent, reflection_agent=reflection, ts_tool=ts_tool,
        vector_memory=memory, query_cache=cache,
    )
    for meta in dm.list_all():
        if meta.source_type != "json":
            continue
        try:
            json_worker.ensure_ingested(
                dataset_name=meta.collection_name or meta.name,
                dataset_path=meta.path,
                checksum=meta.checksum,
            )
        except Exception:
            pass
    return {"dm": dm, "engine": engine, "json_worker": json_worker, "cache": cache,
            "memory": memory, "workflow": workflow, "schemas": {},
            "load_results": {}}   # path → LoadResult


platform = init_platform()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("""
    <div style="padding:10px 0 18px;">
      <div style="font-size:1.2rem;font-weight:700;color:#58A6FF;">⚡ Analytics Platform</div>
      <div style="font-size:0.72rem;color:#8B949E;margin-top:2px;">OpenRouter · Prophet · DuckDB · Dark</div>
    </div>
    """, unsafe_allow_html=True)

    # ── Upload ────────────────────────────────────────────────────────────
    st.markdown("**📂 Upload Dataset**")
    uploaded = st.file_uploader(
        "CSV or JSON",
        type=["csv", "json"],
        label_visibility="collapsed",
        help="CSV uses the local fast loader. JSON is schema-profiled and ingested into the MongoDB worker.",
    )

    if uploaded:
        dest = DATASETS_DIR / uploaded.name
        file_bytes = uploaded.read()
        file_mb    = len(file_bytes) / 1_048_576

        with st.spinner(f"Saving {file_mb:.1f} MB…"):
            dest.write_bytes(file_bytes)

        with st.spinner("Indexing schema…"):
            try:
                meta = platform["dm"].register(str(dest))
                sb   = SchemaBuilder(str(dest))
                schema = sb.build()

                if meta.source_type == "csv":
                    lr = load_csv(str(dest))
                    platform["load_results"][str(dest)] = lr
                    if lr.datetime_cols:
                        schema["datetime_columns"] = lr.datetime_cols
                        schema["is_time_series"]   = lr.is_time_series
                        schema["primary_dt_col"]   = lr.primary_dt_col
                    status_line = (
                        f"{lr.row_count:,} rows · {lr.col_count} cols · "
                        f"engine={lr.engine_used} {'⏱ Time-series' if lr.is_time_series else ''}"
                    )
                else:
                    worker_status = "engine=MongoDB worker"
                    try:
                        platform["json_worker"].ensure_ingested(
                            dataset_name=meta.collection_name or meta.name,
                            dataset_path=str(dest),
                            checksum=meta.checksum,
                        )
                    except Exception:
                        worker_status = "engine=local flattened view (worker offline)"
                    platform["load_results"][str(dest)] = None
                    status_line = (
                        f"{meta.row_count:,} documents · {meta.column_count} flattened fields · "
                        f"{worker_status}"
                    )

                platform["schemas"][meta.name] = schema

                st.success(
                    f"✅ **{meta.name}** ({meta.source_type.upper()}) registered  \n{status_line}"
                )
                st.session_state.active_dataset = meta.name
                st.rerun()
            except Exception as e:
                st.error(f"Error: {e}")

    st.divider()

    # ── Dataset selector ──────────────────────────────────────────────────
    all_datasets = platform["dm"].list_all()
    if all_datasets:
        st.markdown("**📊 Active Dataset**")
        names = [m.name for m in all_datasets]
        idx   = names.index(st.session_state.active_dataset) \
                if st.session_state.active_dataset in names else 0
        selected = st.selectbox("Dataset", names, index=idx, label_visibility="collapsed")
        st.session_state.active_dataset = selected
        meta = platform["dm"].get(selected)
        if meta:
            lr = platform["load_results"].get(meta.path)
            ts_flag = " ⏱" if (lr and getattr(lr, "is_time_series", False)) else ""
            source_badge = meta.source_type.upper()
            st.markdown(f"""
            <div class="ds-card">
              <b style="color:#58A6FF;">{meta.name}{ts_flag}</b>
              <span style="float:right;color:#8B949E;">{source_badge}</span><br>
              <span style="color:#8B949E;">{meta.row_count:,} rows · {meta.column_count} cols · {meta.file_size_bytes/1_048_576:.1f} MB</span>
            </div>""", unsafe_allow_html=True)
    else:
        st.info("Upload a CSV or JSON dataset to get started.")

    st.divider()

    # ── OpenRouter ─────────────────────────────────────────────────────────
    st.markdown("**🔑 OpenRouter**")
    openrouter_key = st.text_input("API Key", type="password",
                                    value=os.getenv("OPENROUTER_API_KEY", ""),
                                    placeholder="sk-or-v1-...",
                                    help="openrouter.ai → Keys")
    model_label = st.selectbox("Model", list(OPENROUTER_MODELS.keys()),
                                format_func=lambda m: OPENROUTER_MODELS[m], index=0)
    if openrouter_key:
        st.success(f"✅ {model_label.split('/')[1]}")
    else:
        st.warning("⚠️ No key — rule-based mode")

    # ── Forecast settings ──────────────────────────────────────────────────
    st.divider()
    st.markdown("**📅 Forecast Settings**")
    forecast_periods = st.slider("Forecast periods ahead", 7, 365, 30,
                                  help="Number of future steps to forecast")

    st.divider()
    cs = platform["cache"].stats()
    lcs = loader_cache_stats()
    c1, c2 = st.columns(2)
    c1.metric("Query cache%", f"{cs['hit_rate']}%")
    c2.metric("Loader cache", f"{lcs['entries']} files")

    if st.button("🗑 Clear All Caches", use_container_width=True):
        platform["cache"].clear()
        invalidate_cache()
        st.rerun()


# ---------------------------------------------------------------------------
# Apply LLM config
# ---------------------------------------------------------------------------

def _apply_llm():
    w = platform["workflow"]
    w.planner.openrouter_key = openrouter_key or None
    w.planner.model          = model_label
    if getattr(w, "answer", None) is not None:
        w.answer.openrouter_key = openrouter_key or None
        w.answer.model          = model_label
    if getattr(w, "intent_classifier", None) is not None:
        w.intent_classifier.openrouter_key = openrouter_key or None
        w.intent_classifier.model          = model_label
    w.sql.openrouter_key     = openrouter_key or None
    w.sql.model              = model_label
    if getattr(w, "viz", None) is not None:
        w.viz.openrouter_key = openrouter_key or None
        w.viz.model          = model_label
    if getattr(w, "reflection", None) is not None:
        w.reflection.openrouter_key = openrouter_key or None
        w.reflection.model          = model_label


# ---------------------------------------------------------------------------
# Guard
# ---------------------------------------------------------------------------

if not platform["dm"].list_all():
    st.markdown("""
    <div class="platform-header">
      <h1>⚡ Analytics Agent Platform</h1>
      <p>Upload a CSV or JSON file from the sidebar to begin.</p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

if not st.session_state.active_dataset:
    st.warning("Select a dataset from the sidebar.")
    st.stop()

active_name = st.session_state.active_dataset
active_meta = platform["dm"].require(active_name)
source_type = active_meta.source_type

if active_name not in platform["schemas"]:
    with st.spinner("Building schema…"):
        platform["schemas"][active_name] = SchemaBuilder(active_meta.path).build()

schema   = platform["schemas"][active_name]
csv_path = active_meta.path

# Ensure LoadResult is available
if source_type == "csv" and csv_path not in platform["load_results"]:
    with st.spinner("Loading dataset into memory…"):
        lr = load_csv(csv_path)
        platform["load_results"][csv_path] = lr
        if lr.datetime_cols:
            schema["datetime_columns"] = lr.datetime_cols
            schema["is_time_series"]   = lr.is_time_series
            schema["primary_dt_col"]   = lr.primary_dt_col

lr = platform["load_results"].get(csv_path) if source_type == "csv" else None

# ---------------------------------------------------------------------------
# Dynamic example questions
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def build_example_questions(path: str, schema_json: str, dataset_source: str) -> List[str]:
    import json as _j
    s   = _j.loads(schema_json)
    if dataset_source == "json":
        df = flatten_documents(load_json_documents(path), max_docs=300)
    else:
        df = pd.read_csv(path, nrows=300)

    num_cols = s.get("numeric_columns", [])
    cat_cols = s.get("categorical_columns", [])
    dt_cols  = s.get("datetime_columns", [])
    is_ts    = s.get("is_time_series", False)
    questions: List[str] = []

    # Time-series questions (injected first when dataset is TS)
    if is_ts and dt_cols and num_cols:
        dt, val = dt_cols[0], num_cols[0]
        questions += [
            f"Forecast {val} for the next 30 days",
            f"Predict next 60 days of {val}",
            f"Show trend of {val} over time",
            f"Detect anomalies in {val}",
            f"What is the seasonality pattern in {val}?",
            f"Is {val} trending up or down?",
        ]

    # Standard analytical questions
    for cat in cat_cols[:2]:
        for num in num_cols[:2]:
            questions.append(f"Top 10 {cat} by {num}")
            questions.append(f"Average {num} by {cat}")

    for num in num_cols[:3]:
        questions.append(f"What is the total {num}?")

    if len(num_cols) >= 2:
        questions.append(f"Correlation between {num_cols[0]} and {num_cols[1]}")

    for cat in cat_cols[:1]:
        if cat in df.columns:
            try:
                vals = df[cat].dropna().value_counts().head(2).index.tolist()
                for v in vals[:1]:
                    questions.append(f"Show rows where {cat} = {v}")
            except Exception:
                pass

    questions += ["Show dataset summary", "What columns are available?"]

    seen, unique = set(), []
    for q in questions:
        if q not in seen:
            seen.add(q)
            unique.append(q)
    return unique[:24]


schema_json       = json.dumps(
    {**schema, "is_time_series": schema.get("is_time_series", lr.is_time_series if lr else False)},
    default=str,
)
example_questions = build_example_questions(csv_path, schema_json, source_type)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

ts_pill = ""
if lr and lr.is_time_series:
    ts_pill = f"""<span style="background:rgba(188,140,255,0.15);color:#BC8CFF;
                       padding:2px 10px;border-radius:20px;font-size:0.78rem;
                       margin-left:8px;border:1px solid rgba(188,140,255,0.3);">
                    ⏱ Time-Series
                  </span>"""

model_short = model_label.split("/")[-1]
source_pill = (
    f'<span style="background:rgba(227,179,65,0.12);color:#E3B341;padding:2px 10px;'
    f'border-radius:20px;font-size:0.78rem;margin-left:6px;'
    f'border:1px solid rgba(227,179,65,0.3);">{source_type.upper()}</span>'
)
st.markdown(f"""
<div class="platform-header">
  <h1>⚡ Autonomous Data Analytics Agent</h1>
  <p>
    Multi-agent AI · DuckDB · Prophet · LangGraph · OpenRouter
    <span style="background:rgba(88,166,255,0.15);color:#58A6FF;padding:2px 10px;
                 border-radius:20px;font-size:0.78rem;margin-left:8px;
                 border:1px solid rgba(88,166,255,0.3);">{model_short}</span>
    <span style="background:rgba(63,185,80,0.12);color:#3FB950;padding:2px 10px;
                 border-radius:20px;font-size:0.78rem;margin-left:6px;
                 border:1px solid rgba(63,185,80,0.3);">{active_name}</span>
    {source_pill}
    {ts_pill}
  </p>
</div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Phase 1 (cached)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner="Running statistical analysis…")
def run_phase1(path: str):
    # Reuse Polars/cached fast path from csv_loader (same cache as AI / TS tabs).
    df = load_csv(path, use_cache=True).df
    a  = DataAnalyzer(df)
    return a.run(), a.cleaned_df


def _normalize_document_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    normalized = df.copy()
    for column in normalized.columns:
        normalized[column] = normalized[column].apply(
            lambda value: json.dumps(value, ensure_ascii=True, default=str)
            if isinstance(value, (list, dict))
            else value
        )
    return normalized


@st.cache_data(show_spinner="Profiling flattened JSON documents…")
def run_json_phase1(path: str):
    df = flatten_documents(load_json_documents(path), max_docs=None)
    df = _normalize_document_dataframe(df)
    a  = DataAnalyzer(df)
    return a.run(), a.cleaned_df


if source_type == "csv":
    analysis, cleaned_df = run_phase1(csv_path)
else:
    analysis, cleaned_df = run_json_phase1(csv_path)


# ---------------------------------------------------------------------------
# Dark figure helper
# ---------------------------------------------------------------------------

def _dark(fig, h: int = 350) -> go.Figure:
    fig.update_layout(
        paper_bgcolor="#161B22", plot_bgcolor="#161B22", font_color="#C9D1D9",
        height=h,
        xaxis=dict(gridcolor="#21262D", zerolinecolor="#30363D"),
        yaxis=dict(gridcolor="#21262D", zerolinecolor="#30363D"),
    )
    return fig


def _fmt(v, d=4):
    if v is None: return "—"
    if isinstance(v, float): return f"{v:.{d}f}"
    return str(v)


# ---------------------------------------------------------------------------
# TABS
# ---------------------------------------------------------------------------

TABS = [
    "🤖 AI Agent",
    "📅 Time-Series",
    "🍃 JSON / Mongo",
    "📁 Overview",
    "🧹 Cleaning",
    "🔢 Numeric",
    "🔤 Categorical",
    "🔗 Correlations",
    "⏳ Phase1 TS",
    "🔍 SQL Console",
    "📐 Schema",
    "📈 History",
    "⚙️ Platform",
]

tabs = st.tabs(TABS)

# ============================================================
# TAB 0 — AI Agent
# ============================================================

with tabs[0]:
    st.markdown('<div class="section-title">Natural Language Analytics</div>', unsafe_allow_html=True)

    if lr and lr.is_time_series:
        st.markdown(
            '<span class="ts-badge">⏱ Time-series dataset detected — '
            'ask forecast/trend/anomaly questions for advanced analysis</span>',
            unsafe_allow_html=True,
        )
        st.markdown("")

    # Chips
    st.markdown("**💡 Suggestions from your data:**")
    for row_start in range(0, min(10, len(example_questions)), 5):
        chip_cols = st.columns(5)
        for col, q in zip(chip_cols, example_questions[row_start:row_start + 5]):
            if col.button(q, key=f"chip_{q}", use_container_width=True):
                st.session_state.current_question = q

    if len(example_questions) > 10:
        with st.expander(f"Show {len(example_questions) - 10} more suggestions"):
            for row_start in range(10, len(example_questions), 5):
                chip_cols = st.columns(5)
                for col, q in zip(chip_cols, example_questions[row_start:row_start + 5]):
                    if col.button(q, key=f"chip2_{q}", use_container_width=True):
                        st.session_state.current_question = q

    st.markdown("")

    question = st.text_input(
        "Ask a question about your data",
        placeholder="e.g. Forecast revenue for next 30 days",
        key="current_question",
    )

    c1, c2, c3 = st.columns([4, 1, 1])
    run_btn    = c1.button("🚀 Ask Agent",  type="primary", use_container_width=True, key="run_btn")
    clear_btn  = c2.button("🗑 Clear",                      use_container_width=True, key="clear_btn")
    export_btn = c3.button("📥 Export",                     use_container_width=True, key="export_btn")

    if clear_btn:
        st.session_state.agent_history    = []
        st.session_state.current_question = ""
        st.rerun()

    if export_btn and st.session_state.agent_history:
        st.download_button(
            "Download History JSON",
            json.dumps([{
                "question": h["question"],
                "intent": h["result"].get("intent"),
                "sql": h["result"].get("sql"),
                "insights": h["result"].get("insights", []),
                "decision": h["result"].get("decision", {}),
                "model": h.get("model", ""),
            } for h in st.session_state.agent_history], indent=2, default=str),
            file_name="query_history.json", mime="application/json", key="export_dl",
        )

    if run_btn and question.strip():
        _apply_llm()
        with st.spinner("🤖 Agents working…"):
            result = platform["workflow"].run(
                question=question.strip(),
                schema=schema,
                csv_path=csv_path,
                dataset_name=active_name,
                source_type=source_type,
                dataset_checksum=active_meta.checksum,
            )
        st.session_state.agent_history.insert(0, {
            "question":  question.strip(),
            "result":    result,
            "timestamp": time.time(),
            "model":     model_label,
        })

    # History
    for i, entry in enumerate(st.session_state.agent_history):
        q    = entry["question"]
        res  = entry["result"]
        ts_e = time.strftime("%H:%M:%S", time.localtime(entry["timestamp"]))
        used_model = entry.get("model", "").split("/")[-1]

        st.markdown(f"""
        <div class="agent-card user">
          🧑 <strong>{q}</strong>
          <span style="float:right;font-size:0.72rem;color:#8B949E;">{ts_e}</span>
        </div>""", unsafe_allow_html=True)

        has_error = res.get("query_error") or res.get("error")
        if has_error:
            st.markdown(f'<div class="agent-card error">⚠️ <strong>Error:</strong> {has_error}</div>',
                        unsafe_allow_html=True)
            continue

        tool_output_raw = res.get("tool_output") or {}
        if tool_output_raw.get("needs_clarification") or res.get("needs_clarification"):
            cq = tool_output_raw.get("clarification_question") or res.get("clarification_question") or "Could you be more specific?"
            st.markdown(f"""
            <div class="agent-card system">
              🤔 <strong>Clarification Needed</strong>
              <span class="badge badge-amber">ambiguous query</span>
            </div>""", unsafe_allow_html=True)
            st.markdown(f'<div class="insight-item">❓ {cq}</div>', unsafe_allow_html=True)
            st.divider()
            continue

        intent      = res.get("intent", "")

        if intent == "general_question":
            general_text = (res.get("tool_output") or {}).get("explanation") or res.get("explanation") or res.get("answer_summary") or ""
            if general_text:
                st.markdown(f"""
                <div class="agent-card system">
                  🤖 <strong>Agent</strong>
                  <span class="badge badge-blue">conversation</span>
                  <span class="badge badge-amber">{res.get("total_time_ms", 0):.0f}ms</span>
                </div>""", unsafe_allow_html=True)
                st.markdown(f'<div class="insight-item">💬 {general_text}</div>', unsafe_allow_html=True)
            st.divider()
            continue
        sql_method  = res.get("sql_method", "")
        insights    = res.get("insights", [])
        total_ms    = res.get("total_time_ms", 0)
        ts_result   = res.get("ts_result")
        decision    = res.get("decision", {})
        tool_output = res.get("tool_output") or {}
        viz_decision = tool_output.get("viz_decision") or res.get("viz_decision") or {}
        dashboard = tool_output.get("dashboard") or res.get("dashboard")
        chart_explanations = tool_output.get("chart_explanations") or res.get("chart_explanations", [])
        viz_summary = tool_output.get("summary") or viz_decision.get("summary", "")

        fig = tool_output.get("chart")
        if fig is None:
            fig = res.get("figure")

        table_payload = tool_output.get("table")
        if table_payload is None:
            df_result = res.get("df")
        elif isinstance(table_payload, list):
            df_result = pd.DataFrame(table_payload)
        elif isinstance(table_payload, dict):
            df_result = pd.DataFrame([table_payload])
        else:
            df_result = pd.DataFrame()

        stats_res = tool_output.get("stats")
        if stats_res is None:
            stats_res = res.get("stats", {})

        sql_str = tool_output.get("sql")
        if not sql_str:
            sql_str = res.get("sql", "")

        explanation = tool_output.get("explanation")
        if not explanation:
            explanation = res.get("answer_summary", "")

        is_ts_result = intent == "timeseries" or ts_result is not None
        card_class   = "ts" if is_ts_result else "system"
        ts_badge     = '<span class="badge badge-purple">prophet</span>' \
                       if (ts_result and ts_result.model_used == "prophet") else ""

        st.markdown(f"""
        <div class="agent-card {card_class}">
          🤖 <strong>Agent</strong>
          <span class="badge badge-blue">{intent}</span>
          {ts_badge}
          <span class="badge badge-green">{sql_method or 'ts-tool'}</span>
          <span class="badge badge-purple">{used_model}</span>
          <span class="badge badge-amber">{total_ms:.0f}ms</span>
          {"<span class='badge badge-red'>TRUNCATED</span>" if res.get("truncated") else ""}
        </div>""", unsafe_allow_html=True)

        for ins in insights:
            st.markdown(f'<div class="insight-item">💡 {ins}</div>', unsafe_allow_html=True)
        if insights:
            st.markdown("")

        sections: List[tuple[str, str]] = []
        if fig is not None or dashboard:
            sections.append(("chart", "📊 Chart"))
        if df_result is not None and not df_result.empty:
            sections.append(("table", "📋 Table"))
        if is_ts_result and ts_result:
            sections.append(("details", "🔍 SQL / TS"))
        elif sql_str:
            sections.append(("details", "🔍 SQL / TS"))
        elif decision:
            sections.append(("details", "🔍 Decision"))
        elif viz_decision:
            sections.append(("details", "🔍 Decision"))
        if stats_res:
            sections.append(("stats", "📈 Stats"))
        if explanation:
            sections.append(("explanation", "📝 Explanation"))

        if not sections:
            st.info("No renderable output.")
            st.divider()
            continue

        result_tabs = st.tabs([label for _, label in sections])

        for tab, section in zip(result_tabs, sections):
            section_key = section[0]
            with tab:
                if section_key == "chart":
                    if dashboard and dashboard.get("charts"):
                        if dashboard.get("title"):
                            st.markdown(f"**{dashboard['title']}**")
                        if viz_summary:
                            st.caption(viz_summary)
                        st.caption(f"Layout: {dashboard.get('layout', 'single')}")
                        for j, chart_entry in enumerate(dashboard.get("charts", []), start=1):
                            st.markdown(f"**Chart {j} · {str(chart_entry.get('type', 'chart')).title()}**")
                            plot = chart_entry.get("plot")
                            if plot is not None:
                                st.plotly_chart(plot, use_container_width=True, key=f"fig_{i}_{j}")
                            expl = chart_entry.get("explanation")
                            if expl:
                                st.markdown(
                                    f'<div class="insight-item">📌 {expl}</div>',
                                    unsafe_allow_html=True,
                                )
                    elif fig is not None:
                        st.plotly_chart(fig, use_container_width=True, key=f"fig_{i}")
                        if chart_explanations:
                            st.markdown(
                                f'<div class="insight-item">📌 {chart_explanations[0]}</div>',
                                unsafe_allow_html=True,
                            )
                elif section_key == "table":
                    st.caption(f"{len(df_result):,} rows × {len(df_result.columns)} columns")
                    st.dataframe(df_result, use_container_width=True, hide_index=True)
                    st.download_button(
                        "⬇️ Download CSV", df_result.to_csv(index=False),
                        file_name=f"result_{i}.csv", mime="text/csv", key=f"dl_{i}",
                    )
                elif section_key == "details":
                    if decision:
                        st.markdown("**Decision**")
                        st.json(decision)
                    if viz_decision:
                        st.markdown("**Visualization Decision**")
                        st.json(viz_decision)
                    if is_ts_result and ts_result:
                        st.markdown(f"""
                        <div class="agent-card ts">
                          <b>Time-Series Tool</b>
                          <span class="badge badge-purple">{ts_result.model_used}</span>
                          <span class="badge badge-amber">{ts_result.elapsed_ms:.0f}ms</span>
                          <br><small style="color:#8B949E;">
                            {ts_result.value_col} · {ts_result.periods_ahead} periods ahead
                          </small>
                        </div>""", unsafe_allow_html=True)
                        if ts_result.forecast_df is not None:
                            st.dataframe(ts_result.forecast_df.head(10),
                                         use_container_width=True, hide_index=True)
                    elif sql_str:
                        st.markdown(f'<div class="sql-box">{sql_str}</div>', unsafe_allow_html=True)
                elif section_key == "stats":
                    if isinstance(stats_res, dict) and stats_res.get("descriptive"):
                        desc = stats_res.get("descriptive", {})
                        st.markdown("**Descriptive**")
                        st.dataframe(
                            pd.DataFrame(desc).T.reset_index().rename(columns={"index": "column"}),
                            use_container_width=True,
                            hide_index=True,
                        )
                        trend = stats_res.get("trend", {})
                        if trend:
                            st.markdown("**Trend**")
                            st.json(trend)
                        anom = stats_res.get("anomalies", {})
                        if anom:
                            st.markdown("**Anomalies**")
                            st.json(anom)
                        acc = stats_res.get("accuracy", {})
                        if acc:
                            st.markdown("**Forecast Accuracy**")
                            st.json(acc)
                        seas = stats_res.get("seasonality", {})
                        if seas:
                            st.markdown("**Seasonality**")
                            st.json(seas)
                    else:
                        st.json(stats_res)
                elif section_key == "explanation":
                    st.markdown(f'<div class="insight-item">💡 {explanation}</div>',
                                unsafe_allow_html=True)
                    if len(chart_explanations) > 1:
                        st.markdown("**Chart Notes**")
                        for note in chart_explanations:
                            st.markdown(f'<div class="insight-item">📌 {note}</div>',
                                        unsafe_allow_html=True)

        exec_steps = tool_output_raw.get("execution_steps") or res.get("execution_steps") or []
        if exec_steps:
            with st.expander("📋 Execution Plan", expanded=False):
                for step_text in exec_steps:
                    st.markdown(f"- {step_text}")

        critic_status = tool_output_raw.get("critic_status") or res.get("critic_status", "")
        if critic_status == "needs_revision":
            critic_issues = tool_output_raw.get("critic_issues") or res.get("critic_issues", [])
            if critic_issues:
                with st.expander("🔍 Quality Review", expanded=False):
                    for issue in critic_issues:
                        st.markdown(f"- {issue}")

        st.divider()


# ============================================================
# TAB 1 — Time-Series Dedicated Panel
# ============================================================

with tabs[1]:
    st.markdown('<div class="section-title">Time-Series Analysis & Forecasting</div>',
                unsafe_allow_html=True)

    if source_type != "csv":
        st.info("This panel currently uses the local CSV loader. For JSON datasets, run time-series questions from the AI Agent tab.")
    else:
        dt_cols_schema  = schema.get("datetime_columns", [])
        num_cols_schema = schema.get("numeric_columns", [])

        if not dt_cols_schema:
            st.info("No datetime columns detected in this dataset. Time-series analysis unavailable.")
        elif not num_cols_schema:
            st.info("No numeric columns to analyse.")
        else:
        # Controls
            col_a, col_b, col_c, col_d = st.columns([2, 2, 1, 1])
            ts_time_col  = col_a.selectbox("Time column",  dt_cols_schema,  key="ts_time")
            ts_value_col = col_b.selectbox("Value column", num_cols_schema, key="ts_val")
            ts_periods   = col_c.number_input("Periods", 7, 365, forecast_periods, key="ts_per")
            ts_task      = col_d.selectbox("Task",
                                            ["full", "forecast", "trend", "anomaly"],
                                            key="ts_task")

            run_ts = st.button("▶ Run Time-Series Analysis", type="primary",
                               use_container_width=True, key="run_ts")

            if run_ts:
                with st.spinner("Running Prophet / ARIMA…"):
                    df_loaded = load_csv(csv_path).df
                    ts_tool   = platform["workflow"].ts or TimeSeriesTool(dark_mode=True)
                    ts_res    = ts_tool.run(
                        df=df_loaded,
                        time_col=ts_time_col,
                        value_col=ts_value_col,
                        task=ts_task,
                        periods=int(ts_periods),
                    )
                st.session_state["_last_ts_result"] = ts_res

            ts_res = st.session_state.get("_last_ts_result")

            if ts_res:
                if not ts_res.success:
                    st.error(f"Error: {ts_res.error}")
                else:
                # Metadata badges
                    st.markdown(
                        f'<span class="badge badge-purple">{ts_res.model_used}</span>'
                        f'<span class="badge badge-amber">{ts_res.elapsed_ms:.0f}ms</span>'
                        f'<span class="badge badge-green">{ts_res.periods_ahead} periods ahead</span>',
                        unsafe_allow_html=True,
                    )
                    st.markdown("")

                # Explanation
                    if ts_res.explanation:
                        for line in ts_res.explanation.split("\n\n"):
                            st.markdown(f'<div class="insight-item">💡 {line.replace("**","")}</div>',
                                        unsafe_allow_html=True)
                        st.markdown("")

                # Chart
                    if ts_res.figure:
                        st.plotly_chart(ts_res.figure, use_container_width=True, key="ts_main_fig")

                # Metrics
                    m1, m2, m3, m4, m5 = st.columns(5)
                    t = ts_res.trend
                    m1.metric("Direction",  t.get("direction", "—").title())
                    m2.metric("R²",         _fmt(t.get("r_squared"), 4))
                    m3.metric("Slope/day",  _fmt(t.get("slope_per_day"), 6))
                    m4.metric("Anomalies",  str(ts_res.anomalies.get("count", 0)))
                    acc = ts_res.accuracy
                    m5.metric("MAPE",       f"{acc.get('mape', 0):.1f}%" if acc else "—")

                # Sub-tabs
                    st_tabs = st.tabs(["📋 Forecast Table", "📊 Trend Stats",
                                       "🔍 Anomalies", "🌊 Seasonality"])

                    with st_tabs[0]:
                        if ts_res.forecast_df is not None and len(ts_res.forecast_df) > 0:
                            st.caption(f"{len(ts_res.forecast_df)} forecast steps")
                            st.dataframe(ts_res.forecast_df, use_container_width=True, hide_index=True)
                            st.download_button(
                                "⬇️ Download Forecast CSV",
                                ts_res.forecast_df.to_csv(index=False),
                                file_name="forecast.csv", mime="text/csv",
                                key="dl_forecast",
                            )
                        else:
                            st.info("No forecast generated for this task.")

                    with st_tabs[1]:
                        if ts_res.trend:
                            st.json(ts_res.trend)
                        else:
                            st.info("No trend info.")

                    with st_tabs[2]:
                        hist_anom = ts_res.history_df
                        if hist_anom is not None and "is_anomaly" in hist_anom.columns:
                            anom_df = hist_anom[hist_anom["is_anomaly"]]
                            st.caption(f"{len(anom_df)} anomalous points detected")
                            if not anom_df.empty:
                                st.dataframe(anom_df[[ts_time_col, ts_value_col, "z_score"]],
                                             use_container_width=True, hide_index=True)
                        else:
                            st.info("Run anomaly detection first.")

                    with st_tabs[3]:
                        if ts_res.seasonality:
                            st.json(ts_res.seasonality)
                        else:
                            st.info("Seasonality breakdown only available with Prophet.")


# ============================================================
# TAB 2 — JSON / Mongo
# ============================================================

with tabs[2]:
    st.markdown('<div class="section-title">JSON / Mongo Test Console</div>', unsafe_allow_html=True)

    if source_type != "json":
        st.info("Select a JSON dataset to test MongoDB ingestion and aggregation pipelines here.")
    else:
        worker = platform["json_worker"]
        try:
            health = worker.health()
            c1, c2, c3 = st.columns(3)
            c1.metric("Worker", health.get("status", "unknown"))
            c2.metric("Mongo", health.get("mongo", "unknown"))
            c3.metric("Database", health.get("database", "analysis_db"))
        except Exception as exc:
            st.error(f"JSON worker unavailable: {exc}")

        st.markdown("**Document Schema**")
        st.json({
            "collection": active_meta.collection_name or active_name,
            "nested_fields": schema.get("nested_fields", []),
            "array_fields": schema.get("array_fields", []),
            "numeric_fields": schema.get("numeric_columns", []),
            "categorical_fields": schema.get("categorical_columns", []),
            "datetime_fields": schema.get("datetime_columns", []),
        })

        default_pipeline = json.dumps(
            [
                {"$group": {"_id": "$region", "avg_sales": {"$avg": "$sales"}}},
                {"$project": {"_id": 0, "region": "$_id", "avg_sales": 1}},
                {"$sort": {"avg_sales": -1}},
            ],
            indent=2,
        )
        pipeline_text = st.text_area(
            "Mongo aggregation pipeline",
            value=default_pipeline,
            height=180,
            key="json_pipeline_input",
        )

        q1, q2 = st.columns(2)
        if q1.button("▶ Run Pipeline", type="primary", use_container_width=True, key="run_json_pipeline"):
            try:
                pipeline = json.loads(pipeline_text)
                response = worker.execute_plan(
                    dataset_name=active_name,
                    dataset_path=csv_path,
                    checksum=active_meta.checksum,
                    question="Manual pipeline execution",
                    plan={"operation": "aggregate"},
                    schema=schema,
                    pipeline=pipeline,
                )
                st.caption(f"✅ {response.get('row_count', 0):,} rows · {response.get('execution_ms', 0.0):.1f}ms")
                st.dataframe(pd.DataFrame(response.get("data", [])), use_container_width=True, hide_index=True)
                st.code(json.dumps(response.get("pipeline", pipeline), indent=2), language="json")
            except Exception as exc:
                st.error(f"Pipeline execution failed: {exc}")

        if q2.button("↻ Re-ingest Dataset", use_container_width=True, key="reingest_json"):
            try:
                worker.ensure_ingested(
                    dataset_name=active_name,
                    dataset_path=csv_path,
                    checksum=active_meta.checksum,
                    force=True,
                )
                st.success("Dataset re-ingested into MongoDB.")
            except Exception as exc:
                st.error(f"Re-ingest failed: {exc}")


# ============================================================
# TAB 3 — Overview (Phase 1)
# ============================================================

with tabs[3]:
    st.markdown('<div class="section-title">Dataset Overview</div>', unsafe_allow_html=True)

    if source_type == "json":
        st.markdown(f"""
        <div style="background:#161B22;border:1px solid #30363D;border-radius:8px;padding:14px 18px;margin-bottom:16px;font-size:0.85rem;">
          <b style="color:#58A6FF;">📂 Document View</b> &nbsp;
          Source: <code>flattened JSON</code> &nbsp;|&nbsp;
          Nested fields: <code>{len(schema.get("nested_fields", []))}</code> &nbsp;|&nbsp;
          Array fields: <code>{len(schema.get("array_fields", []))}</code> &nbsp;|&nbsp;
          Documents: <code>{schema['row_count']:,}</code>
        </div>
        """, unsafe_allow_html=True)
    elif lr:
        st.markdown(f"""
        <div style="background:#161B22;border:1px solid #30363D;border-radius:8px;padding:14px 18px;margin-bottom:16px;font-size:0.85rem;">
          <b style="color:#58A6FF;">📂 Load Info</b> &nbsp;
          Engine: <code>{lr.engine_used}</code> &nbsp;|&nbsp;
          Time: <code>{lr.load_time_ms:.0f}ms</code> &nbsp;|&nbsp;
          Size: <code>{lr.file_size_bytes/1_048_576:.1f} MB</code> &nbsp;|&nbsp;
          {'⏱ <b style="color:#BC8CFF;">Time-series</b>' if lr.is_time_series else '📊 Tabular'}
          {'&nbsp;|&nbsp; Primary dt: <code>' + lr.primary_dt_col + '</code>' if lr.primary_dt_col else ''}
        </div>
        """, unsafe_allow_html=True)

    raw_meta   = analysis["metadata"]["raw"]
    clean_meta = analysis["metadata"]["cleaned"]
    dq         = analysis["data_quality"]

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Before Cleaning**")
        mc = st.columns(4)
        mc[0].metric("Rows",      f"{raw_meta['rows']:,}")
        mc[1].metric("Columns",   str(raw_meta['columns']))
        mc[2].metric("Memory",    f"{raw_meta['memory_bytes']/1024:.1f} KB")
        mc[3].metric("Duplicates",f"{raw_meta['duplicate_percentage']}%")
    with c2:
        st.markdown("**After Cleaning**")
        mc = st.columns(4)
        mc[0].metric("Rows",        f"{clean_meta['rows']:,}")
        mc[1].metric("Completeness",f"{dq['completeness_pct']}%")
        mc[2].metric("Missing",     str(dq['missing_cells']))
        mc[3].metric("Numeric",     str(len(dq['numeric_columns'])))

    st.divider()
    flagged = analysis["cleaning_report"].get("flagged_columns", [])
    col_rows = []
    for col in cleaned_df.columns:
        kind = ("Numeric"   if pd.api.types.is_numeric_dtype(cleaned_df[col])
                else "Datetime" if pd.api.types.is_datetime64_any_dtype(cleaned_df[col])
                else "Categorical")
        col_rows.append({"Column": col, "Type": kind, "DType": str(cleaned_df[col].dtype),
                          "Missing": int(cleaned_df[col].isna().sum()),
                          "Unique": cleaned_df[col].nunique(),
                          "Flag": "⚠️" if col in flagged else ""})
    st.dataframe(pd.DataFrame(col_rows), use_container_width=True, hide_index=True)
    st.dataframe(cleaned_df.head(50), use_container_width=True)


# ============================================================
# TAB 4 — Cleaning (Phase 1)
# ============================================================

with tabs[4]:
    cr = analysis["cleaning_report"]
    st.markdown('<div class="section-title">Cleaning Report</div>', unsafe_allow_html=True)
    tok_rep  = cr.get("token_replacements", {})
    total_tok = sum(tok_rep.values())
    mc = st.columns(5)
    mc[0].metric("Duplicates",    str(cr["duplicates_removed"]))
    mc[1].metric("Sentinel→NaN",  f"{total_tok:,}")
    mc[2].metric("Imputed",       str(len(cr["imputed_columns"])))
    mc[3].metric("Type Conversions", str(len(cr["type_conversions"])))
    mc[4].metric("Flagged",       str(len(cr["flagged_columns"])))

    st.divider()
    ca, cb = st.columns(2)
    with ca:
        st.markdown("**Imputation**")
        if cr["imputed_columns"]:
            st.dataframe(pd.DataFrame(list(cr["imputed_columns"].items()),
                                      columns=["Column","Strategy"]),
                         use_container_width=True, hide_index=True)
        st.markdown("**Type Conversions**")
        if cr["type_conversions"]:
            st.dataframe(pd.DataFrame(list(cr["type_conversions"].items()),
                                      columns=["Column","Conversion"]),
                         use_container_width=True, hide_index=True)
    with cb:
        st.markdown("**Flagged ⚠️**")
        for fc in cr.get("flagged_columns", []):
            st.markdown(f'<span class="badge badge-amber">{fc}</span>', unsafe_allow_html=True)
        ms = {k: v for k, v in cr.get("missing_summary", {}).items() if v["missing_count"] > 0}
        if ms:
            ms_df = pd.DataFrame([{"Column":k,"Count":v["missing_count"],"Pct%":v["missing_pct"]}
                                   for k,v in ms.items()]).sort_values("Pct%", ascending=False)
            fig_ms = px.bar(ms_df, x="Column", y="Pct%", color="Pct%",
                            color_continuous_scale="Reds")
            st.plotly_chart(_dark(fig_ms, 260), use_container_width=True)


# ============================================================
# TAB 5 — Numeric (Phase 1)
# ============================================================

with tabs[5]:
    num_stats = analysis.get("numeric_statistics", {})
    if num_stats:
        st.markdown('<div class="section-title">Numeric Column Inspector</div>', unsafe_allow_html=True)
        sel = st.selectbox("Column", list(num_stats.keys()), key="num_sel")
        s   = num_stats.get(sel, {})
        if "error" not in s:
            sc1, sc2 = st.columns([1, 2])
            with sc1:
                rows = [("Count",_fmt(s.get("count"),0)),("Mean",_fmt(s.get("mean"))),
                        ("Median",_fmt(s.get("median"))),("Std",_fmt(s.get("std"))),
                        ("Min",_fmt(s.get("min"))),("Max",_fmt(s.get("max"))),
                        ("Skewness",_fmt(s.get("skewness"))),("Kurtosis",_fmt(s.get("kurtosis"))),
                        ("Outlier%",_fmt(s.get("outlier_pct_iqr"),2))]
                st.dataframe(pd.DataFrame(rows, columns=["Metric","Value"]),
                             use_container_width=True, hide_index=True)
            with sc2:
                col_data = cleaned_df[sel].dropna()
                st.plotly_chart(_dark(px.histogram(col_data, nbins=40,
                    color_discrete_sequence=["#58A6FF"], title=f"Distribution — {sel}"), 250),
                    use_container_width=True)
                st.plotly_chart(_dark(px.box(col_data,
                    color_discrete_sequence=["#3FB950"], title=f"Boxplot — {sel}"), 200),
                    use_container_width=True)


# ============================================================
# TAB 6 — Categorical (Phase 1)
# ============================================================

with tabs[6]:
    cat_stats = analysis.get("categorical_statistics", {})
    if cat_stats:
        st.markdown('<div class="section-title">Categorical Inspector</div>', unsafe_allow_html=True)
        sel_cat  = st.selectbox("Column", list(cat_stats.keys()), key="cat_sel")
        cat_data = cat_stats.get(sel_cat, {})
        if "error" not in cat_data:
            mc = st.columns(3)
            mc[0].metric("Records", f"{cat_data.get('count',0):,}")
            mc[1].metric("Unique",  str(cat_data.get("unique","—")))
            mc[2].metric("Entropy", _fmt(cat_data.get("entropy"),4))
            top5 = cat_data.get("top_5", [])
            if top5:
                top5_df = pd.DataFrame(top5)
                cc1, cc2 = st.columns([2,1])
                with cc1:
                    fig_b = px.bar(top5_df, x="category", y="count", color="pct",
                                   color_continuous_scale="Blues", text="pct",
                                   title=f"Top 5 — {sel_cat}")
                    fig_b.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                    st.plotly_chart(_dark(fig_b, 300), use_container_width=True)
                with cc2:
                    st.dataframe(top5_df, use_container_width=True, hide_index=True)


# ============================================================
# TAB 7 — Correlations (Phase 1)
# ============================================================

with tabs[7]:
    corr_data = analysis.get("correlations", {})
    pearson   = corr_data.get("pearson", {})
    if pearson:
        st.markdown('<div class="section-title">Correlation Matrix</div>', unsafe_allow_html=True)
        method = st.radio("Type", ["Pearson", "Spearman"], horizontal=True)
        mat    = corr_data.get("pearson" if method == "Pearson" else "spearman", {})
        fig_hm = px.imshow(pd.DataFrame(mat), text_auto=".2f",
                           color_continuous_scale="RdBu", zmin=-1, zmax=1, aspect="auto")
        st.plotly_chart(_dark(fig_hm, 440), use_container_width=True)
        strong = corr_data.get("strong_pairs", [])
        if strong:
            st.dataframe(pd.DataFrame(strong), use_container_width=True, hide_index=True)


# ============================================================
# TAB 8 — Phase 1 Time-Series
# ============================================================

with tabs[8]:
    if source_type != "csv":
        st.info("Phase 1 time-series diagnostics are only available for CSV datasets.")
    else:
        ts_p1 = analysis.get("time_series_analysis", {})
        if not ts_p1.get("available"):
            st.info("No datetime columns — Phase 1 time-series unavailable.")
        else:
            dt_col    = ts_p1["datetime_column"]
            trends_p1 = ts_p1.get("numeric_trends", {})
            t_cols    = [c for c, v in trends_p1.items() if "error" not in v]
            if t_cols:
                sel_ts = st.selectbox("Metric", t_cols, key="ts_p1_sel")
                ts_plt = cleaned_df[[dt_col, sel_ts]].dropna().sort_values(dt_col)
                fig_ts = go.Figure()
                fig_ts.add_trace(go.Scatter(x=ts_plt[dt_col], y=ts_plt[sel_ts],
                                            mode="lines", line=dict(color="#58A6FF", width=1.5)))
                st.plotly_chart(_dark(fig_ts, 300), use_container_width=True)

                col_ts = trends_p1.get(sel_ts, {})
                trend_p1 = col_ts.get("trend", {})
                if trend_p1:
                    mc = st.columns(4)
                    mc[0].metric("Direction",  trend_p1.get("direction","—").title())
                    mc[1].metric("Slope/day",  _fmt(trend_p1.get("slope_per_day"),6))
                    mc[2].metric("R²",         _fmt(trend_p1.get("r_squared"),4))
                    mc[3].metric("p-value",    _fmt(trend_p1.get("p_value"),6))


# ============================================================
# TAB 9 — SQL Console
# ============================================================

with tabs[9]:
    if source_type != "csv":
        st.info("The SQL console is only available for CSV datasets. Use the JSON / Mongo tab for document datasets.")
    else:
        st.markdown('<div class="section-title">DuckDB SQL Console</div>', unsafe_allow_html=True)
        tc1, tc2, tc3 = st.columns(3)
        sql_tmpl = None
        if tc1.button("COUNT rows", use_container_width=True, key="t1"): sql_tmpl = f"SELECT COUNT(*) AS row_count\nFROM '{csv_path}'"
        if tc2.button("SAMPLE 20",  use_container_width=True, key="t2"): sql_tmpl = f"SELECT *\nFROM '{csv_path}'\nLIMIT 20"
        if tc3.button("DESCRIBE",   use_container_width=True, key="t3"): sql_tmpl = f"DESCRIBE SELECT * FROM '{csv_path}'"

        sql_input = st.text_area("SQL", value=sql_tmpl or f"SELECT *\nFROM '{csv_path}'\nLIMIT 50",
                                  height=140, key="sql_in")
        if st.button("▶ Execute SQL", type="primary", key="run_sql"):
            with st.spinner("Executing…"):
                r = platform["engine"].execute(sql_input.strip())
            if r.success:
                st.caption(f"✅ {r.row_count:,} rows · {r.execution_time_ms:.1f}ms")
                st.dataframe(r.df, use_container_width=True, hide_index=True)
                st.session_state.sql_history.insert(0, {
                    "sql": sql_input.strip(), "rows": r.row_count,
                    "ms": r.execution_time_ms, "ts": time.time(),
                })
            else:
                st.error(f"Error: {r.error}")
        for h in st.session_state.sql_history[:5]:
            ts_e = time.strftime("%H:%M:%S", time.localtime(h["ts"]))
            st.markdown(f'<code style="color:#79C0FF;font-size:0.77rem;">{h["sql"][:90]}…</code>'
                        f' <span style="color:#8B949E;font-size:0.72rem;">{h["rows"]} rows · {ts_e}</span>',
                        unsafe_allow_html=True)


# ============================================================
# TAB 10 — Schema
# ============================================================

with tabs[10]:
    st.markdown('<div class="section-title">Dataset Schema</div>', unsafe_allow_html=True)
    mc = st.columns(5)
    mc[0].metric("Rows",        f"{schema['row_count']:,}")
    mc[1].metric("Columns",     str(schema['column_count']))
    mc[2].metric("Numeric",     str(len(schema.get('numeric_columns',[]))))
    mc[3].metric("Categorical", str(len(schema.get('categorical_columns',[]))))
    mc[4].metric("Datetime",    str(len(schema.get('datetime_columns',[]))))
    st.divider()
    for col in schema["columns"]:
        with st.expander(f"**{col['name']}** — `{col['type']}` (`{col['dtype']}`)"):
            c1, c2 = st.columns([1, 2])
            c1.markdown(f"**Nullable:** {'Yes' if col['nullable'] else 'No'}")
            c1.markdown(f"**Unique:** {col['unique_count']:,}")
            if col["type"] == "numeric":
                c1.markdown(f"**Range:** {col.get('min')} → {col.get('max')}")
            elif col["type"] == "categorical":
                top = col.get("top_values", {})
                if top:
                    c2.dataframe(pd.DataFrame(list(top.items()), columns=["Value","Count"]),
                                 use_container_width=True, hide_index=True)
            c1.markdown(f"**Sample:** `{', '.join(col.get('sample_values',[])[:3])}`")


# ============================================================
# TAB 11 — History
# ============================================================

with tabs[11]:
    st.markdown('<div class="section-title">Query History</div>', unsafe_allow_html=True)
    if not st.session_state.agent_history:
        st.info("No queries yet.")
    else:
        st.dataframe(
            pd.DataFrame([{
                "Time":    time.strftime("%H:%M:%S", time.localtime(h["timestamp"])),
                "Question": h["question"],
                "Intent":  h["result"].get("intent",""),
                "Model":   h.get("model","").split("/")[-1],
                "Rows":    h["result"].get("row_count",0),
                "Total ms":round(h["result"].get("total_time_ms",0),1),
                "Error":   bool(h["result"].get("query_error") or h["result"].get("error")),
            } for h in st.session_state.agent_history]),
            use_container_width=True, hide_index=True,
        )
        if st.button("🗑️ Clear History", key="clear_hist"):
            st.session_state.agent_history = []
            st.rerun()


# ============================================================
# TAB 12 — Platform
# ============================================================

with tabs[12]:
    st.markdown('<div class="section-title">Platform Status</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Datasets**")
        for m in platform["dm"].list_all():
            lr2 = platform["load_results"].get(m.path)
            ts_flag2 = " ⏱" if (lr2 and lr2.is_time_series) else ""
            st.markdown(f'<div class="ds-card"><b style="color:#58A6FF;">{m.name}{ts_flag2}</b><br>'
                        f'<span style="color:#8B949E;">{m.row_count:,} rows · {m.column_count} cols</span></div>',
                        unsafe_allow_html=True)
    with c2:
        st.markdown("**Cache Stats**")
        for k, v in cs.items():
            st.markdown(f"- `{k}`: {v}")
        st.markdown("**Loader Cache**")
        for k, v in loader_cache_stats().items():
            st.markdown(f"- `{k}`: {v}")
    with c3:
        st.markdown("**Models Available**")
        for m, desc in OPENROUTER_MODELS.items():
            is_active = m == model_label
            color = "#58A6FF" if is_active else "#8B949E"
            mark  = "✅ " if is_active else "· "
            st.markdown(f'<span style="color:{color};font-size:0.82rem;">{mark}<code>{m.split("/")[1]}</code></span>',
                        unsafe_allow_html=True)

    st.divider()
    st.code("""
Workflow (LangGraph StateGraph)
─────────────────────────────────────────────────────────
  START → planner_node
           ├─ [is_timeseries?] → ts_node (TimeSeriesTool)
           │                        └─ Prophet | ARIMA
           ├─ [needs_sql?]    → sql_node → execute_node
           │                        → stats_node → viz_node
           └─ [meta?]         → skip to memory_node
                                         └─ END

TimeSeriesTool pipeline:
  prepare() → analyse_trend() → detect_anomalies()
  → prophet_forecast() [or arima_forecast()]
  → build_figure() → explain()

CSVLoader pipeline (engine/csv_loader.py):
  _read_polars() [if installed] or _read_pandas(chunked)
  → _detect_and_convert_datetimes()
  → _detect_time_series()
  → cache result in _LoadCache
    """, language="text")
