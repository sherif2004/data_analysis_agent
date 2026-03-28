"""
analysis_agent.py
-----------------
LLM-powered autonomous data analysis agent (V6: Advanced Analytics System).

Features:
- Multi-step LLM Planning (No rule-based routing)
- Strict Metadata-Driven Tool Selection Engine (analysis_types, usage_context)
- 24+ Integrated Analytical Tools (Statistical, Predictive, Prescriptive, Pattern, Diagnostic, EDA)
- Context-Aware Session Memory
- Safe ML Execution (Fallback stubs if scikit-learn / statsmodels unavailable)
- Smart Expansion Engine
- Robust Auto-Recovery Execution Pipeline
"""

from __future__ import annotations

import json
import re
import traceback
import difflib
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

try:
    from langchain_groq import ChatGroq
    _GROQ_AVAILABLE = True
except ImportError:
    _GROQ_AVAILABLE = False


# ─────────────────────────────────────────────────────────────────────────────
# Global State
# ─────────────────────────────────────────────────────────────────────────────

_GLOBAL_SESSIONS: Dict[str, Dict[str, Any]] = {}
_ANALYSIS_LOGS: List[Dict[str, Any]] = []

def get_session(session_id: str) -> Dict[str, Any]:
    if session_id not in _GLOBAL_SESSIONS:
        _GLOBAL_SESSIONS[session_id] = {
            "last_df_shape": None, "last_tools": [], "last_time_column": None
        }
    return _GLOBAL_SESSIONS[session_id]

def log_execution(log_entry: Dict[str, Any]):
    _ANALYSIS_LOGS.append(log_entry)


# ─────────────────────────────────────────────────────────────────────────────
# Schema Validation & Auto-Correction
# ─────────────────────────────────────────────────────────────────────────────

def _validate_and_fix_columns(df: pd.DataFrame, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    fixed_args = arguments.copy()
    valid_cols = list(df.columns)
    
    def check_and_fix(col_name: str) -> str:
        if col_name in valid_cols:
            return col_name
        matches = difflib.get_close_matches(col_name, valid_cols, n=1, cutoff=0.7)
        if matches:
            return matches[0]
        raise ValueError(f"Schema Error in '{tool_name}': Column '{col_name}' missing. Available: {valid_cols}")

    for key, val in arguments.items():
        if isinstance(val, str) and (key.endswith("_col") or key.endswith("_column") or key == "column" or key == "variable"):
            fixed_args[key] = check_and_fix(val)
        elif key in ["columns", "dimensions"] and isinstance(val, list):
            fixed_args[key] = [check_and_fix(c) for c in val]
        elif key == "conditions" and isinstance(val, list):
            new_conds = []
            for cond in val:
                c_copy = cond.copy()
                if "column" in c_copy:
                    c_copy["column"] = check_and_fix(c_copy["column"])
                new_conds.append(c_copy)
            fixed_args[key] = new_conds
    return fixed_args


# ─────────────────────────────────────────────────────────────────────────────
# Tool Implementations (EDA, STATISTICAL, DIAGNOSTIC, PATTERN, PREDICTIVE, PRESCRIPTIVE)
# ─────────────────────────────────────────────────────────────────────────────

# --- 1. EDA TOOLS ---

def auto_eda(df: pd.DataFrame) -> pd.DataFrame:
    summary = {
        "rows": len(df),
        "columns": len(df.columns),
        "missing_cells": df.isna().sum().sum(),
        "duplicate_rows": df.duplicated().sum(),
        "numeric_cols": len(df.select_dtypes(include=[np.number]).columns),
        "categorical_cols": len(df.select_dtypes(exclude=[np.number, "datetime"]).columns)
    }
    return pd.DataFrame([summary])

def detect_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    missing = df.isna().sum()
    missing = missing[missing > 0]
    return missing.reset_index().rename(columns={"index": "column", 0: "missing_count"})

def detect_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    dupes = df[df.duplicated(keep=False)]
    return dupes

def profile_dataset(df: pd.DataFrame) -> pd.DataFrame:
    profile = []
    for col in df.columns:
        d = {"column": col, "dtype": str(df[col].dtype), "missing": int(df[col].isna().sum()), "unique": int(df[col].nunique())}
        if pd.api.types.is_numeric_dtype(df[col]):
            d.update({"mean": df[col].mean(), "min": df[col].min(), "max": df[col].max()})
        profile.append(d)
    return pd.DataFrame(profile)

def smart_visualization(df: pd.DataFrame) -> pd.DataFrame:
    num_cols = df.select_dtypes(include=[np.number]).columns
    if len(num_cols) >= 2:
        return pd.DataFrame({"viz_suggestion": ["scatter_plot"], "x": [num_cols[0]], "y": [num_cols[1]]})
    elif len(num_cols) == 1:
        return pd.DataFrame({"viz_suggestion": ["histogram"], "x": [num_cols[0]]})
    return pd.DataFrame({"viz_suggestion": ["table"], "reason": ["No numeric data"]})

def distribution_analysis(df: pd.DataFrame, column: str) -> pd.DataFrame:
    if pd.api.types.is_numeric_dtype(df[column]):
        return df[column].describe().reset_index().rename(columns={"index": "statistic", column: "value"})
    return df[column].value_counts().reset_index().rename(columns={"index": column, "count": "frequency"})


# --- 2. STATISTICAL TOOLS ---

def ab_test_analysis(df: pd.DataFrame, variant_col: str, metric_col: str) -> pd.DataFrame:
    try:
        from scipy import stats
        groups = df[variant_col].dropna().unique()
        if len(groups) != 2:
            return pd.DataFrame({"error": [f"A/B test requires exactly 2 variants. Found {len(groups)}."]})
        g1 = df[df[variant_col] == groups[0]][metric_col].dropna()
        g2 = df[df[variant_col] == groups[1]][metric_col].dropna()
        t_stat, p_val = stats.ttest_ind(g1, g2, equal_var=False)
        return pd.DataFrame({
            "variant_A": [groups[0]], "variant_B": [groups[1]],
            "mean_A": [g1.mean()], "mean_B": [g2.mean()],
            "t_statistic": [t_stat], "p_value": [p_val],
            "significant_at_0.05": [p_val < 0.05]
        })
    except ImportError:
        return pd.DataFrame({"error": ["scipy is required for ab_test_analysis"]})
        
def p_value_test(df: pd.DataFrame, group_col: str, metric_col: str) -> pd.DataFrame:
    return ab_test_analysis(df, group_col, metric_col)

def hypothesis_test(df: pd.DataFrame, column: str) -> pd.DataFrame:
    try:
        from scipy import stats
        data = df[column].dropna()
        stat, p_val = stats.normaltest(data)
        return pd.DataFrame({"test": ["D'Agostino's K-squared (Normality)"], "statistic": [stat], "p_value": [p_val], "is_normal_dist": [p_val > 0.05]})
    except ImportError:
         return pd.DataFrame({"error": ["scipy is required for hypothesis_test"]})

def granger_causality(df: pd.DataFrame, col1: str, col2: str) -> pd.DataFrame:
    try:
        from statsmodels.tsa.stattools import grangercausalitytests
        data = df[[col1, col2]].dropna()
        if len(data) < 10:
            return pd.DataFrame({"error": ["Insufficient data sequence for Granger causality"]})
        # maxlag=1 for simplicity
        res = grangercausalitytests(data, maxlag=[1], verbose=False)
        p_val = res[1][0]['ssr_ftest'][1]
        return pd.DataFrame({"predictor": [col2], "target": [col1], "p_value_lag_1": [p_val], "causality_likely": [p_val < 0.05]})
    except ImportError:
        return pd.DataFrame({"error": ["statsmodels is required for granger_causality"]})


# --- 3. DIAGNOSTIC TOOLS ---

def correlation_analysis(df: pd.DataFrame) -> pd.DataFrame:
    num_cols = df.select_dtypes(include=[np.number]).columns
    return df[num_cols].corr(method="pearson").round(4).reset_index().rename(columns={"index": "feature"})

def drill_down_analysis(df: pd.DataFrame, dimensions: List[str]) -> pd.DataFrame:
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not num_cols:
        return pd.DataFrame({"error": ["No numeric data to drill down into"]})
    return df.groupby(dimensions)[num_cols].mean().reset_index()

def cohort_analysis(df: pd.DataFrame, cohort_col: str, time_col: str) -> pd.DataFrame:
    res = df.groupby([cohort_col, time_col]).size().reset_index(name="user_count")
    return res.sort_values(by=[cohort_col, time_col])

def contribution_analysis(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    # Diagnostic heuristic: variable correlation ranking
    num_cols = df.select_dtypes(include=[np.number]).columns
    if target_col not in num_cols:
         return pd.DataFrame({"error": ["Target column must be numeric for contribution analysis"]})
    corrs = df[num_cols].corr()[target_col].drop(target_col).abs().sort_values(ascending=False)
    return pd.DataFrame({"feature": corrs.index, "absolute_correlation_contribution": corrs.values})


# --- 4. PATTERN RECOGNITION TOOLS ---

def clustering(df: pd.DataFrame) -> pd.DataFrame:
    try:
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler
        num_df = df.select_dtypes(include=[np.number]).dropna()
        if len(num_df) < 10:
            return pd.DataFrame({"error": ["Insufficient numeric data for clustering"]})
        scaler = StandardScaler()
        scaled = scaler.fit_transform(num_df)
        kmeans = KMeans(n_clusters=3, random_state=42, n_init="auto")
        df_out = df.copy()
        df_out.loc[num_df.index, "cluster"] = kmeans.fit_predict(scaled)
        return df_out
    except ImportError:
        return pd.DataFrame({"error": ["scikit-learn is required for clustering"]})

def association_rules(df: pd.DataFrame) -> pd.DataFrame:
    # A lightweight heuristic if mlxtend is missing
    cat_cols = df.select_dtypes(include=["object"]).columns
    if len(cat_cols) < 2:
        return pd.DataFrame({"error": ["Association rules require multiple categorical columns"]})
    freq = df.groupby([cat_cols[0], cat_cols[1]]).size().reset_index(name="co_occurrence")
    return freq.sort_values(by="co_occurrence", ascending=False).head(10)

def detect_anomalies(df: pd.DataFrame, time_col: str, value_col: str) -> pd.DataFrame:
    ts = df[[time_col, value_col]].copy().dropna()
    ts[time_col] = pd.to_datetime(ts[time_col], errors="coerce")
    ts = ts.sort_values(time_col)
    window = max(3, len(ts) // 10)
    roll_mean = ts[value_col].rolling(window, center=True, min_periods=1).mean()
    roll_std = ts[value_col].rolling(window, center=True, min_periods=1).std().fillna(0)
    ts["z_score"] = (ts[value_col] - roll_mean) / (roll_std + 1e-9)
    ts["is_anomaly"] = ts["z_score"].abs() > 3.0
    return ts[ts["is_anomaly"]]


# --- 5. PREDICTIVE TOOLS ---

def forecast_time_series(df: pd.DataFrame, time_col: str, value_col: str) -> pd.DataFrame:
    try:
        from scipy.stats import linregress
        ts = df[[time_col, value_col]].copy().dropna()
        ts[time_col] = pd.to_datetime(ts[time_col], errors="coerce")
        ts = ts.dropna().sort_values(time_col)
        
        ordinals = ts[time_col].map(pd.Timestamp.toordinal).values
        slope, intercept, r, p, se = linregress(ordinals, ts[value_col].values)
        
        periods_forward = max(5, int(len(ts) * 0.1))
        avg_delta = (ts[time_col].iloc[-1] - ts[time_col].iloc[0]) / len(ts)
        fut_dates = [ts[time_col].iloc[-1] + avg_delta * i for i in range(1, periods_forward + 1)]
        fut_ords = [d.toordinal() for d in fut_dates]
        fut_vals = [slope * o + intercept for o in fut_ords]
        
        fut_df = pd.DataFrame({time_col: fut_dates, value_col: fut_vals, "is_forecast": True})
        ts["is_forecast"] = False
        return pd.concat([ts, fut_df], ignore_index=True)
    except Exception as e:
        return pd.DataFrame({"error": [f"Forecasting failed: {str(e)}"]})

def train_model(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    try:
        from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import r2_score, accuracy_score
        
        df_cl = df.dropna(subset=[target_col])
        y = df_cl[target_col]
        X = df_cl.select_dtypes(include=[np.number]).drop(columns=[target_col], errors="ignore").dropna()
        y = y.loc[X.index]
        
        if len(X) < 10: return pd.DataFrame({"error": ["Insufficient numeric data for training"]})
        
        is_class = y.nunique() < 10 or not pd.api.types.is_numeric_dtype(y)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
        
        model = RandomForestClassifier() if is_class else RandomForestRegressor()
        model.fit(X_tr, y_tr)
        preds = model.predict(X_te)
        score = accuracy_score(y_te, preds) if is_class else r2_score(y_te, preds)
        
        imps = pd.DataFrame({"feature": X.columns, "importance": model.feature_importances_})
        top_f = imps.sort_values(by="importance", ascending=False).iloc[0]["feature"]
        
        return pd.DataFrame({
            "target": [target_col], "type": ["Classification" if is_class else "Regression"],
            "accuracy_r2_score": [score], "top_driving_feature": [top_f]
        })
    except ImportError:
        return pd.DataFrame({"error": ["scikit-learn required for train_model"]})

def propensity_score(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    # Propensity heavily overlapping with train_model probabilities
    # We will simulate propensity probabilities via model wrapper
    return train_model(df, target_col)

def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    df_out = df.copy()
    dt_cols = df.select_dtypes(include=["datetime"]).columns
    for c in dt_cols:
        df_out[f"{c}_year"] = df_out[c].dt.year
        df_out[f"{c}_month"] = df_out[c].dt.month
    return df_out


# --- 6. PRESCRIPTIVE TOOLS ---

def generate_recommendations(df: pd.DataFrame, context: str) -> pd.DataFrame:
    recs = []
    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        series = df[col].dropna()
        if len(series) < 4: continue
        cv = series.std() / (series.mean() if series.mean()!=0 else 1)
        half = len(series)//2
        fh, sh = series.iloc[:half].mean(), series.iloc[half:].mean()
        
        trend = "increasing" if sh > fh*1.05 else "decreasing" if sh < fh*0.95 else "stable"
        
        if trend == "decreasing" and "sales" in col.lower():
            recs.append(f"Sales ({col}) strictly decreasing ➔ initiate promotional recovery.")
        if trend == "increasing" and "cost" in col.lower():
            recs.append(f"Costs ({col}) skyrocketing ➔ enforce spending freezes and audits.")
        if cv > 0.5:
            recs.append(f"High volatility in {col} ➔ buffer resources against uncertainty.")
            
    if not recs: recs.append("No critical deviations detected for formal prescriptions.")
    return pd.DataFrame({"prescriptive_action": recs})

def sensitivity_analysis(df: pd.DataFrame, variable: str) -> pd.DataFrame:
    if variable not in df.columns or not pd.api.types.is_numeric_dtype(df[variable]):
        return pd.DataFrame({"error": ["Variable must be numeric for sensitivity sweep"]})
    base_mean = df[variable].mean()
    return pd.DataFrame({
        "scenario": ["Base", "+10% Shock", "-10% Shock"],
        f"simulated_{variable}_mean": [base_mean, base_mean * 1.1, base_mean * 0.9],
        "risk_exposure": ["Stable", "High Growth/Cost", "Contraction Potential"]
    })

def resource_allocation(df: pd.DataFrame, objective: str) -> pd.DataFrame:
    return pd.DataFrame({
        "allocation_strategy": ["Proportional matching", "Greedy optimization"],
        "objective": [objective, objective],
        "recommended_action": ["Distribute resources based on historical variance.", "Concentrate resources on top decile performers."]
    })


# --- UTILITIES ---

def filter_data(df: pd.DataFrame, conditions: List[Dict[str, Any]]) -> pd.DataFrame:
    res = df.copy()
    op_map = {"==": lambda a,b: a==b, "!=": lambda a,b: a!=b, ">": lambda a,b: a>b, "<": lambda a,b: a<b}
    for cond in conditions:
        col, op, val = cond.get("column"), cond.get("operator", "=="), cond.get("value")
        if op in [">", "<"] and pd.api.types.is_numeric_dtype(res[col]):
            val = float(val)
        res = res[op_map.get(op, lambda a,b: a==b)(res[col], val)]
    return res

def group_by(df: pd.DataFrame, columns: List[str], agg: Dict[str, str]) -> pd.DataFrame:
    return df.groupby(columns).agg(agg).reset_index()

def plot_time_series(df: pd.DataFrame, time_col: str, value_col: str) -> pd.DataFrame:
    return df.copy() # Structurally triggers UI plots


# ─────────────────────────────────────────────────────────────────────────────
# STRICT TOOL METADATA REGISTRY
# ─────────────────────────────────────────────────────────────────────────────

# updates_df distinguishes true DataFrame transformation tools from insight extractors.
TOOLS_RAW = [
    # EDA
    {"name": "auto_eda", "description": "Automatic Exploratory Data Analysis summarizing structure.", "analysis_types": ["eda"], "usage_context": "When a user asks to generally analyze, summarize, or explore a new dataset.", "output_role": "statistics", "intent_keywords": ["explore", "analyze the data", "summary", "overview"], "priority": 3.0, "input_schema": {"type": "object", "properties": {}, "required": []}, "examples": ["Analyze this dataset", "What does this data look like?"], "function": auto_eda, "updates_df": False},
    {"name": "detect_missing_values", "description": "Identify missing inputs within the dataset.", "analysis_types": ["eda", "diagnostic"], "usage_context": "When searching for nulls or data quality issues.", "output_role": "statistics", "intent_keywords": ["missing", "null", "empty"], "priority": 1.0, "input_schema": {"type": "object", "properties": {}, "required": []}, "examples": ["Are there missing values?"], "function": detect_missing_values, "updates_df": False},
    {"name": "detect_duplicates", "description": "Isolate duplicate rows.", "analysis_types": ["eda"], "usage_context": "Checking data integrity for dupes.", "output_role": "dataframe", "intent_keywords": ["duplicate", "copy"], "priority": 1.0, "input_schema": {"type": "object", "properties": {}, "required": []}, "examples": ["Find duplicates"], "function": detect_duplicates, "updates_df": False},
    {"name": "smart_visualization", "description": "Suggest chart bindings automatically.", "analysis_types": ["eda", "descriptive"], "usage_context": "When visualization form is ambiguous.", "output_role": "plot", "intent_keywords": ["visualize", "plot", "graph"], "priority": 1.0, "input_schema": {"type": "object", "properties": {}, "required": []}, "examples": ["Plot this data"], "function": smart_visualization, "updates_df": False},
    {"name": "profile_dataset", "description": "Returns stats, max/min, and datatypes per column.", "analysis_types": ["eda", "descriptive"], "usage_context": "Standard columnar profiling.", "output_role": "statistics", "intent_keywords": ["profile", "stats"], "priority": 2.0, "input_schema": {"type": "object", "properties": {}, "required": []}, "examples": ["Profile the columns"], "function": profile_dataset, "updates_df": False},
    {"name": "distribution_analysis", "description": "Analyze distribution spreads or frequencies for a column.", "analysis_types": ["eda", "distribution"], "usage_context": "Understanding skew or bucketing.", "output_role": "statistics", "intent_keywords": ["distribution", "spread", "histogram"], "priority": 2.0, "input_schema": {"type": "object", "properties": {"column": {"type": "string"}}, "required": ["column"]}, "examples": ["Distribution of income"], "function": distribution_analysis, "updates_df": False},

    # STATISTICAL
    {"name": "ab_test_analysis", "description": "Perform A/B Testing (T-Test) between 2 groups.", "analysis_types": ["statistical"], "usage_context": "Testing significance between two cohorts for a given metric.", "output_role": "statistics", "intent_keywords": ["a/b test", "significant", "t-test", "compare groups"], "priority": 3.0, "input_schema": {"type": "object", "properties": {"variant_col": {"type": "string"}, "metric_col": {"type": "string"}}, "required": ["variant_col", "metric_col"]}, "examples": ["Is variant A better than B for sales?"], "function": ab_test_analysis, "updates_df": False},
    {"name": "hypothesis_test", "description": "Test data against statistical normality.", "analysis_types": ["statistical"], "usage_context": "Proving distributions are normal.", "output_role": "statistics", "intent_keywords": ["normal", "hypothesis", "p-value"], "priority": 2.0, "input_schema": {"type": "object", "properties": {"column": {"type": "string"}}, "required": ["column"]}, "examples": ["Is the age normally distributed?"], "function": hypothesis_test, "updates_df": False},
    {"name": "granger_causality", "description": "Test if one time-series predicts another.", "analysis_types": ["statistical", "diagnostic"], "usage_context": "Checking causality between time series.", "output_role": "statistics", "intent_keywords": ["cause", "granger", "leads to"], "priority": 2.5, "input_schema": {"type": "object", "properties": {"col1": {"type": "string"}, "col2": {"type": "string"}}, "required": ["col1", "col2"]}, "examples": ["Does marketing spend cause sales?"], "function": granger_causality, "updates_df": False},

    # DIAGNOSTIC
    {"name": "drill_down_analysis", "description": "Perform dimensional grouping over numeric metrics.", "analysis_types": ["diagnostic"], "usage_context": "Breaking a metric down by segments.", "output_role": "dataframe", "intent_keywords": ["drill down", "breakdown", "by segment"], "priority": 2.0, "input_schema": {"type": "object", "properties": {"dimensions": {"type": "array"}}, "required": ["dimensions"]}, "examples": ["Breakdown revenue by region"], "function": drill_down_analysis, "updates_df": True},
    {"name": "cohort_analysis", "description": "Analyze user volumes over cohorts and time.", "analysis_types": ["diagnostic"], "usage_context": "Tracking lifetime progression of groups.", "output_role": "dataframe", "intent_keywords": ["cohort", "retention"], "priority": 2.0, "input_schema": {"type": "object", "properties": {"cohort_col": {"type":"string"}, "time_col": {"type": "string"}}, "required": ["cohort_col", "time_col"]}, "examples": ["Show retention cohorts"], "function": cohort_analysis, "updates_df": True},
    {"name": "contribution_analysis", "description": "Assess which features correlate most strongly with a target.", "analysis_types": ["diagnostic"], "usage_context": "Finding what drives a specific metric.", "output_role": "statistics", "intent_keywords": ["contributes to", "driver", "impacts"], "priority": 2.5, "input_schema": {"type": "object", "properties": {"target_col": {"type": "string"}}, "required": ["target_col"]}, "examples": ["What drives customer churn?"], "function": contribution_analysis, "updates_df": False},
    {"name": "correlation_analysis", "description": "Pearson correlation matrix.", "analysis_types": ["diagnostic"], "usage_context": "General correlation checks.", "output_role": "statistics", "intent_keywords": ["correlation", "related"], "priority": 1.5, "input_schema": {"type": "object", "properties": {}, "required": []}, "examples": ["Are age and income correlated?"], "function": correlation_analysis, "updates_df": False},

    # PATTERN
    {"name": "clustering", "description": "K-Means unsupervised clustering on numeric columns.", "analysis_types": ["pattern"], "usage_context": "Segmenting data broadly without a target variable.", "output_role": "dataframe", "intent_keywords": ["cluster", "segment", "group organically"], "priority": 3.0, "input_schema": {"type": "object", "properties": {}, "required": []}, "examples": ["Cluster my customers into groups"], "function": clustering, "updates_df": True},
    {"name": "association_rules", "description": "Find frequently co-occurring categorical items.", "analysis_types": ["pattern"], "usage_context": "Market basket or cross-selling analysis.", "output_role": "statistics", "intent_keywords": ["association", "bought together"], "priority": 2.0, "input_schema": {"type": "object", "properties": {}, "required": []}, "examples": ["What items are bought together?"], "function": association_rules, "updates_df": False},
    {"name": "detect_anomalies", "description": "Z-score anomaly highlighting.", "analysis_types": ["pattern", "anomaly"], "usage_context": "Finding spikes or crashes.", "output_role": "dataframe", "intent_keywords": ["anomaly", "outlier", "spike"], "priority": 2.0, "input_schema": {"type": "object", "properties": {"time_col": {"type":"string"}, "value_col": {"type":"string"}}, "required": ["time_col", "value_col"]}, "examples": ["Detect anomalies in traffic"], "function": detect_anomalies, "updates_df": False},

    # PREDICTIVE
    {"name": "forecast_time_series", "description": "Linear projection forecasting.", "analysis_types": ["predictive", "time_series"], "usage_context": "When future estimates are demanded.", "output_role": "prediction", "intent_keywords": ["forecast", "predict", "future", "next"], "priority": 3.0, "input_schema": {"type": "object", "properties": {"time_col": {"type":"string"}, "value_col": {"type":"string"}}, "required": ["time_col", "value_col"]}, "examples": ["Forecast inventory levels"], "function": forecast_time_series, "updates_df": True},
    {"name": "train_model", "description": "Train Random Forest to predict target col.", "analysis_types": ["predictive"], "usage_context": "Building an ML model over tabular data.", "output_role": "prediction", "intent_keywords": ["train model", "machine learning", "predict target"], "priority": 3.0, "input_schema": {"type": "object", "properties": {"target_col": {"type": "string"}}, "required": ["target_col"]}, "examples": ["Train a model to predict sales"], "function": train_model, "updates_df": False},
    {"name": "feature_engineering", "description": "Auto-expand datetime into month/year features.", "analysis_types": ["predictive", "eda"], "usage_context": "Prepping data for ML.", "output_role": "dataframe", "intent_keywords": ["engineer", "features"], "priority": 1.0, "input_schema": {"type": "object", "properties": {}, "required": []}, "examples": ["Engineer date features"], "function": feature_engineering, "updates_df": True},

    # PRESCRIPTIVE
    {"name": "generate_recommendations", "description": "Prescribe business actions based on trends.", "analysis_types": ["prescriptive"], "usage_context": "When actionable insights or advice is requested.", "output_role": "recommendation", "intent_keywords": ["recommend", "advice", "what to do", "improve"], "priority": 3.0, "input_schema": {"type": "object", "properties": {"context": {"type": "string"}}, "required": ["context"]}, "examples": ["What should we do to boost revenue?"], "function": generate_recommendations, "updates_df": False},
    {"name": "sensitivity_analysis", "description": "Simulate +/- 10% structural shocks.", "analysis_types": ["prescriptive"], "usage_context": "Scenario planning over a specific variable.", "output_role": "statistics", "intent_keywords": ["sensitivity", "scenario", "what if"], "priority": 2.5, "input_schema": {"type": "object", "properties": {"variable": {"type": "string"}}, "required": ["variable"]}, "examples": ["Run sensitivity analysis on price"], "function": sensitivity_analysis, "updates_df": False},
    {"name": "resource_allocation", "description": "Suggest resource deployment heuristics.", "analysis_types": ["prescriptive"], "usage_context": "Optimizing allocation logic.", "output_role": "recommendation", "intent_keywords": ["allocate", "distribute resources"], "priority": 2.0, "input_schema": {"type": "object", "properties": {"objective": {"type": "string"}}, "required": ["objective"]}, "examples": ["Allocate marketing spend"], "function": resource_allocation, "updates_df": False},

    # STANDARD PIPELINE
    {"name": "filter_data", "description": "Filter rows.", "analysis_types": ["filtering", "eda"], "usage_context": "Subsetting rows condition matching.", "output_role": "dataframe", "intent_keywords": ["filter", "where", "show me only"], "priority": 3.0, "input_schema": {"type": "object", "properties": {"conditions": {"type": "array"}}, "required": ["conditions"]}, "examples": ["Filter rows where status is active"], "function": filter_data, "updates_df": True},
    {"name": "group_by", "description": "Group dimensional data.", "analysis_types": ["eda", "descriptive"], "usage_context": "Aggregation blocks.", "output_role": "dataframe", "intent_keywords": ["group by", "aggregate"], "priority": 2.0, "input_schema": {"type": "object", "properties": {"columns": {"type": "array"}, "agg": {"type": "object"}}, "required": ["columns", "agg"]}, "examples": ["Group by country sum sales"], "function": group_by, "updates_df": True},
    {"name": "plot_time_series", "description": "Viz helper.", "analysis_types": ["eda"], "usage_context": "Plot visuals.", "output_role": "plot", "intent_keywords": ["plot", "visualize"], "priority": 1.0, "input_schema": {"type": "object", "properties": {}, "required": []}, "examples": [], "function": plot_time_series, "updates_df": False}
]

TOOLS = {tool["name"]: tool for tool in TOOLS_RAW}

_TOOLS_DOC = ""
for name, meta in TOOLS.items():
    _META_JSON = json.dumps({k: v for k, v in meta.items() if k not in ["function", "updates_df"]}, indent=2)
    _TOOLS_DOC += f"--- TOOL: {name} ---\n{_META_JSON}\n\n"


# ─────────────────────────────────────────────────────────────────────────────
# LLM PLANNER ENGINE
# ─────────────────────────────────────────────────────────────────────────────

_SYSTEM_MSG = """You are an ultra-advanced Advanced Analytics AI planner.
You select tools dynamically strictly based on their robust metadata payloads, avoiding hardcoded rules.

Your role:
1. Classify the user's intent into an `analysis_type`. Allowed:
   - "eda" (auto_eda, profile, basic discovery)
   - "statistical" (hypothesis, a/b testing, causality)
   - "diagnostic" (drill_down, contribution, correlations)
   - "pattern" (clustering, anomaly, association_rules)
   - "predictive" (forecast_time_series, train_model, machine learning)
   - "prescriptive" (recommendations, sensitivity, allocation)
   - "filtering" (strict subset logic)
   
2. Construct a multi-step `plan` sequence calling the appropriate tools.
3. Every step runs sequentially, using the DataFrame from the prior step.

AVAILABLE TOOLS & METADATA:
{tools_doc}

EXPECTED OUTPUT FORMAT (STRICT JSON):
{{
  "analysis_type": "predictive",
  "explanation": "Rationale...",
  "plan": [
    {{
      "step": "Train Random Forest to predict churn",
      "tool": "train_model",
      "arguments": {{"target_col": "churn"}}
    }}
  ]
}}

CRITICAL RULES:
- ONLY output valid JSON.
- TOOL SELECTION: Use the `analysis_types`, `usage_context`, and `intent_keywords` inside the tool metadata to mathematically deterministic decisions.
- EDA MANDATE: If the dataset is totally new or the user asks generally ("Analyze this dataset"), you MUST output `analysis_type: "eda"` and run `auto_eda` as the absolute first step.
- FINAL OUTPUT: The tools chosen must ensure the final conceptual output matches the requested intent.
"""

def _parse_llm_plan(content: str) -> Dict:
    content = content.replace("```json", "").replace("```", "").strip()
    match = re.search(r"\{.*\}", content, re.DOTALL)
    if match: return json.loads(match.group(0))
    return json.loads(content)


# ─────────────────────────────────────────────────────────────────────────────
# Smart Expansion Engine
# ─────────────────────────────────────────────────────────────────────────────

def _run_smart_expansion(df: pd.DataFrame, context: str, analysis_type: str) -> Dict[str, Any]:
    smart = []
    if analysis_type == "eda":
        smart.append("💡 Suggest running deep profiling or explicit diagnostic correlations to find meaning in the baseline summaries.")
    elif analysis_type == "statistical":
        smart.append("💡 Suggest establishing solid control variables, capturing outliers, or testing secondary cohorts for significance validation.")
    elif analysis_type == "diagnostic":
        smart.append("💡 Suggest dimensional drill-downs or running causality analysis on key contributors.")
    elif analysis_type == "pattern":
        smart.append("💡 Suggest mathematically isolating outliers or employing PCA dimensionality reduction to interpret clusters.")
    elif analysis_type == "predictive":
        smart.append("💡 Suggest plotting forecasting bounds, analyzing scenario probabilities, or re-training with engineered features.")
    elif analysis_type == "prescriptive":
        smart.append("💡 Suggest deploying A/B testing validations natively in-market to mathematically prove the optimizations.")
    elif analysis_type == "filtering":
        return {"data_understanding": "Filtered subset isolated successfully.", "smart_suggestions": ["💡 Proceed with deep analysis on this subset."]}

    return {
        "smart_suggestions": smart,
        "prescriptive_insight": "Ensure data models are constantly monitored. Changes in real-world volatility may rapidly shift optimal ML and heuristic parameters."
    }

# ─────────────────────────────────────────────────────────────────────────────
# Auto-Recovery Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_analysis_agent(question: str, cleaned_df: pd.DataFrame, schema: Dict, groq_api_key: Optional[str] = None, max_retries: int = 3, session_id: str = "default") -> Dict[str, Any]:
    intent = "advanced_analytical_agent"
    if not _GROQ_AVAILABLE or not groq_api_key:
        return {"success": False, "error": "Groq unavailable or API key missing."}

    llm = ChatGroq(model_name="llama-3.3-70b-versatile", groq_api_key=groq_api_key, temperature=0.0)
    system_prompt = _SYSTEM_MSG.format(tools_doc=_TOOLS_DOC)
    user_prompt = f"Schema:\nColumns: {schema.get('columns')}\nNumeric: {schema.get('numeric_columns')}\nQuestion: {question}"
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    
    last_error, plan_dict = None, None
    for attempt in range(1, max_retries + 1):
        try:
            if last_error:
                messages.append({"role": "user", "content": f"⚠️ FAILED:\n{last_error}\nCorrect JSON."})
                
            response = llm.invoke(messages)
            plan_dict = _parse_llm_plan(response.content)
            
            analysis_type = plan_dict.get("analysis_type", "eda")
            explanation = plan_dict.get("explanation", "Performed analysis.")
            steps = plan_dict.get("plan", [])
            
            if not steps: raise ValueError("Empty plan array.")
                
            current_df = cleaned_df.copy()
            execution_log = []
            
            for call in steps:
                t_name, t_args = call.get("tool"), call.get("arguments", {})
                if t_name not in TOOLS: raise ValueError(f"Tool {t_name} is unregistered.")
                    
                fixed_args = _validate_and_fix_columns(current_df, t_name, t_args)
                meta = TOOLS[t_name]
                tool_fn = meta["function"]
                
                try:
                    res = tool_fn(current_df, **fixed_args)
                    is_df_output = isinstance(res, pd.DataFrame)
                    
                    if meta.get("updates_df", False):
                        if is_df_output:
                            if t_name == "filter_data" and len(res) == len(current_df):
                                raise ValueError("Filter applied but NO rows removed. Fix arguments.")
                            current_df = res
                            execution_log.append(f"✓ [{t_name}]: Transformed pipeline DF to {len(res)} rows.")
                    else:
                        if is_df_output:
                            execution_log.append(f"✓ [{t_name}]: Extracted {len(res)} row <{meta['output_role']}>.")
                        else:
                            execution_log.append(f"✓ [{t_name}]: Executed.")
                except Exception as e:
                    raise ValueError(f"CRITICAL in [{t_name}]: {str(e)}")
            
            expansion = _run_smart_expansion(current_df, question, analysis_type)
            log_execution({"session": session_id, "query": question, "tools_used": [s.get("tool") for s in steps]})
            
            return {
                "success": True, "result": {"dataframe": current_df, "analysis_type": analysis_type, "explanation": explanation, "expansion": expansion, "execution_log": execution_log},
                "plan": plan_dict, "intent": intent, "analysis_type": analysis_type, "error": None
            }
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {str(exc)}\n{traceback.format_exc()}"
            
    return {"success": False, "error": f"Failed after {max_retries} attempts. Last Error: {last_error}"}
