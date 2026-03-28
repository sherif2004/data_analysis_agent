"""
agents/viz_agent.py
--------------------
Visualization Intelligence Layer for the analytics platform.

Capabilities:
  - primary chart generation for existing UI/API compatibility
  - multi-chart suggestion with optional LLM assistance
  - chart explanation generation
  - auto dashboard layout generation
  - scalar-safe visualization blocking
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

logger = logging.getLogger(__name__)


try:
    from openai import OpenAI
    _OPENROUTER_AVAILABLE = True
except ImportError:
    _OPENROUTER_AVAILABLE = False


_VIZ_SYSTEM_PROMPT = """\
You are a data visualization expert who reasons carefully about chart selection.

Given:
- user question and intent
- available columns and their data types
- sample data rows
- output type

Your job is to REASON about whether a chart improves understanding, and if so, which chart type best serves the user's goal.

REASONING FRAMEWORK (apply for each suggestion):
1. What data types are involved? (categorical, numerical, temporal)
2. How many variables does the user care about?
3. What is the user trying to understand? (comparison, distribution, trend, relationship, composition)
4. Which chart type maximizes interpretability for this specific question?

Do NOT use fixed mappings like "trend → line chart". Instead, reason about each case.

Rules:
- Suggest up to 3 useful visualizations, ordered by priority
- Prioritize clarity and insight over chart variety
- Avoid redundant charts that show the same information differently
- Use only columns that exist in the data
- Do NOT suggest charts for scalar output (single number)
- Each suggestion MUST include a "reason" that explains WHY this chart was chosen

Return JSON:
{
  "charts": [
    {
      "type": "bar|line|scatter|histogram|box|heatmap",
      "x": "column_name",
      "y": "column_name",
      "priority": 1,
      "reason": "2-sentence justification: what insight does this chart reveal and why this chart type is optimal"
    }
  ]
}
"""

_VIZ_USER_TEMPLATE = """\
Question: {question}
Intent: {intent}
Output type: {output_type}
Columns: {columns}
Dtypes: {dtypes}
Sample rows: {sample_rows}

JSON:
"""

_EXPLAIN_SYSTEM_PROMPT = """\
You are a chart explanation agent for non-technical users.

For the given chart, provide a clear explanation covering:

1. **What the chart shows** — describe the axes, variables, and what is being measured
2. **Why this chart type was selected** — justify the choice based on data types and user intent
3. **Key visible patterns** — describe specific trends, outliers, clusters, or comparisons visible in the data

Rules:
- Keep it concise (3-5 sentences)
- Be factual — only describe patterns supported by the actual data
- Do not mention columns not used in the chart
- Do not invent insights not supported by the data
- Use plain language a business user would understand

Return plain text only.
"""

_EXPLAIN_USER_TEMPLATE = """\
Question: {question}
Intent: {intent}
Chart type: {chart_type}
X: {x}
Y: {y}
Reason selected: {reason}
Preview rows: {preview}
"""


class VizAgent:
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

    def generate(
        self,
        df: pd.DataFrame,
        plan: Dict,
        stats: Dict,
        output_type: str = "chart",
        title: Optional[str] = None,
        question: Optional[str] = None,
        schema: Optional[Dict[str, Any]] = None,
        openrouter_key: Optional[str] = None,
        model: Optional[str] = None,
    ) -> tuple[Optional[go.Figure], Dict]:
        bundle = self.generate_bundle(
            df=df,
            plan=plan,
            stats=stats,
            output_type=output_type,
            title=title,
            question=question,
            schema=schema,
            openrouter_key=openrouter_key,
            model=model,
        )
        return bundle["figure"], bundle["viz_config"]

    def generate_bundle(
        self,
        *,
        df: pd.DataFrame,
        plan: Dict,
        stats: Dict,
        output_type: str = "chart",
        title: Optional[str] = None,
        question: Optional[str] = None,
        schema: Optional[Dict[str, Any]] = None,
        openrouter_key: Optional[str] = None,
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        if df is None or df.empty:
            empty = {"type": "none", "reason": "Empty data"}
            return {
                "figure": None,
                "viz_config": empty,
                "viz_decision": {"charts": [], "summary": "No visualizations generated"},
                "chart_explanations": [],
                "dashboard": None,
            }

        output_type = str(output_type or "chart").lower().strip()
        if output_type == "scalar":
            empty = {"type": "none", "reason": "Scalar output does not require visualization"}
            return {
                "figure": None,
                "viz_config": empty,
                "viz_decision": {"charts": [], "summary": "No visualizations generated for scalar output"},
                "chart_explanations": [],
                "dashboard": None,
            }

        intent = str(plan.get("intent") or plan.get("intent_class") or "general").lower().strip()
        suggestion_specs = self._suggest_charts(
            df=df,
            plan=plan,
            stats=stats,
            output_type=output_type,
            question=question or title or "",
            schema=schema or {},
            openrouter_key=openrouter_key,
            model=model,
        )
        plots = self._build_plots(
            df=df,
            plan=plan,
            stats=stats,
            charts=suggestion_specs,
            title=title,
            question=question or title or "",
            intent=intent,
            openrouter_key=openrouter_key,
            model=model,
        )

        if not plots:
            fallback = {"type": "table", "columns": df.columns.tolist(), "rows": len(df)}
            return {
                "figure": None,
                "viz_config": fallback,
                "viz_decision": {"charts": [], "summary": "No valid charts were generated"},
                "chart_explanations": [],
                "dashboard": None,
            }

        primary = plots[0]
        dashboard = self._build_dashboard(plots, title or "Analysis Dashboard")
        decision = {
            "charts": [self._serialise_chart_entry(plot) for plot in plots],
            "summary": f"Generated {len(plots)} visualization(s) for analysis",
        }
        viz_config = {
            **primary["config"],
            "charts": [self._serialise_chart_entry(plot) for plot in plots],
            "dashboard_layout": dashboard["layout"] if dashboard else "single",
            "summary": decision["summary"],
        }

        return {
            "figure": primary["plot"],
            "viz_config": viz_config,
            "viz_decision": decision,
            "chart_explanations": [plot["explanation"] for plot in plots],
            "dashboard": dashboard if len(plots) > 1 else None,
        }

    def _suggest_charts(
        self,
        *,
        df: pd.DataFrame,
        plan: Dict,
        stats: Dict,
        output_type: str,
        question: str,
        schema: Dict[str, Any],
        openrouter_key: Optional[str],
        model: Optional[str],
    ) -> List[Dict[str, Any]]:
        charts: List[Dict[str, Any]] = []
        if _OPENROUTER_AVAILABLE and (openrouter_key or self.openrouter_key):
            charts = self._suggest_charts_llm(
                df=df,
                plan=plan,
                output_type=output_type,
                question=question,
                schema=schema,
                openrouter_key=openrouter_key,
                model=model,
            )
        if not charts:
            charts = self._fallback_chart_specs(df=df, plan=plan, stats=stats, output_type=output_type)
        return self._validate_and_limit_specs(charts, df)

    def _suggest_charts_llm(
        self,
        *,
        df: pd.DataFrame,
        plan: Dict,
        output_type: str,
        question: str,
        schema: Dict[str, Any],
        openrouter_key: Optional[str],
        model: Optional[str],
    ) -> List[Dict[str, Any]]:
        try:
            client = OpenAI(
                api_key=openrouter_key or self.openrouter_key,
                base_url=self.OPENROUTER_BASE_URL,
            )
            prompt = _VIZ_USER_TEMPLATE.format(
                question=question or "",
                intent=plan.get("intent") or plan.get("intent_class") or "general",
                output_type=output_type,
                columns=json.dumps(df.columns.tolist()),
                dtypes=json.dumps({col: str(dtype) for col, dtype in df.dtypes.astype(str).to_dict().items()}),
                sample_rows=json.dumps(self._sample_rows(df), default=str),
            )
            extra_headers = {}
            if self.site_url:
                extra_headers["HTTP-Referer"] = self.site_url
            if self.site_name:
                extra_headers["X-Title"] = self.site_name

            response = client.chat.completions.create(
                model=model or self.model,
                messages=[
                    {"role": "system", "content": _VIZ_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                response_format={"type": "json_object"},
                extra_headers=extra_headers or None,
            )
            parsed = json.loads((response.choices[0].message.content or "").strip())
            charts = parsed.get("charts", [])
            if isinstance(charts, list):
                return [chart for chart in charts if isinstance(chart, dict)]
        except Exception as exc:
            logger.warning("[VizAgent] LLM chart suggestion failed: %s", exc)
        return []

    def _fallback_chart_specs(
        self,
        *,
        df: pd.DataFrame,
        plan: Dict,
        stats: Dict,
        output_type: str,
    ) -> List[Dict[str, Any]]:
        if output_type == "table":
            return self._fallback_table_specs(df, plan)

        operation = str(plan.get("operation", "")).lower().strip()
        intent = str(plan.get("intent") or plan.get("intent_class") or "").lower().strip()
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
        datetime_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]

        if intent == "timeseries" or operation in {"trend", "timeseries"}:
            return [{
                "type": "line",
                "x": plan.get("date_column") or (datetime_cols[0] if datetime_cols else ""),
                "y": plan.get("value_column") or plan.get("agg_column") or (numeric_cols[0] if numeric_cols else ""),
                "priority": 1,
                "reason": "Line chart best represents change over time.",
            }]

        if operation == "correlation" and len(numeric_cols) >= 2:
            specs = [{
                "type": "scatter",
                "x": numeric_cols[0],
                "y": numeric_cols[1],
                "priority": 1,
                "reason": "Scatter plot shows the relationship between two numeric variables.",
            }]
            if len(numeric_cols) >= 3:
                specs.append({
                    "type": "heatmap",
                    "columns": numeric_cols[: min(6, len(numeric_cols))],
                    "priority": 2,
                    "reason": "Heatmap summarizes pairwise correlation strength.",
                })
            return specs

        if len(categorical_cols) >= 1 and len(numeric_cols) >= 1:
            return [{
                "type": "bar",
                "x": categorical_cols[0],
                "y": numeric_cols[0],
                "priority": 1,
                "reason": "Bar chart compares numeric values across categories clearly.",
            }]

        if len(numeric_cols) >= 1:
            specs = [{
                "type": "histogram",
                "x": numeric_cols[0],
                "priority": 1,
                "reason": "Histogram shows the distribution of the metric.",
            }]
            if len(df) >= 5:
                specs.append({
                    "type": "box",
                    "x": numeric_cols[0],
                    "priority": 2,
                    "reason": "Box plot highlights spread and outliers.",
                })
            return specs

        if len(categorical_cols) >= 1:
            return [{
                "type": "bar",
                "x": categorical_cols[0],
                "priority": 1,
                "reason": "Bar chart summarizes categorical frequency.",
            }]

        return []

    def _fallback_table_specs(self, df: pd.DataFrame, plan: Dict[str, Any]) -> List[Dict[str, Any]]:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
        operation = str(plan.get("operation", "")).lower().strip()
        if operation in {"groupby", "ranking"} and categorical_cols and numeric_cols:
            return [{
                "type": "bar",
                "x": categorical_cols[0],
                "y": numeric_cols[0],
                "priority": 1,
                "reason": "Grouped table results are well summarized by a bar chart.",
            }]
        return []

    def _validate_and_limit_specs(self, charts: List[Dict[str, Any]], df: pd.DataFrame) -> List[Dict[str, Any]]:
        valid_types = {"bar", "line", "scatter", "histogram", "box", "heatmap"}
        deduped: List[Dict[str, Any]] = []
        seen = set()
        for chart in charts:
            chart_type = str(chart.get("type", "")).lower().strip()
            if chart_type not in valid_types:
                continue
            x = chart.get("x")
            y = chart.get("y")
            columns = chart.get("columns") or []
            if chart_type in {"bar", "line", "scatter"}:
                if not isinstance(x, str) or x not in df.columns:
                    continue
                if chart_type != "bar" and (not isinstance(y, str) or y not in df.columns):
                    continue
                if chart_type == "bar" and y is not None and (not isinstance(y, str) or y not in df.columns):
                    continue
            elif chart_type in {"histogram", "box"}:
                if not isinstance(x, str) or x not in df.columns:
                    continue
            elif chart_type == "heatmap":
                if isinstance(columns, list) and columns:
                    columns = [c for c in columns if c in df.columns]
                    if len(columns) < 2:
                        continue
                    chart["columns"] = columns
                else:
                    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                    if len(numeric_cols) < 2:
                        continue
                    chart["columns"] = numeric_cols[: min(6, len(numeric_cols))]

            key = (
                chart_type,
                str(x or ""),
                str(y or ""),
                tuple(chart.get("columns", []) or []),
            )
            if key in seen:
                continue
            seen.add(key)
            chart["priority"] = int(chart.get("priority", len(deduped) + 1) or len(deduped) + 1)
            chart["reason"] = str(chart.get("reason", "")).strip() or "Useful chart for this analysis."
            deduped.append(chart)

        return sorted(deduped, key=lambda item: int(item.get("priority", 99)))[:3]

    def _build_plots(
        self,
        *,
        df: pd.DataFrame,
        plan: Dict,
        stats: Dict,
        charts: List[Dict[str, Any]],
        title: Optional[str],
        question: str,
        intent: str,
        openrouter_key: Optional[str],
        model: Optional[str],
    ) -> List[Dict[str, Any]]:
        plots: List[Dict[str, Any]] = []
        for chart in charts:
            built = self._build_plot(chart_type=chart["type"], df=df, plan=plan, stats=stats, title=title, spec=chart)
            if not built:
                continue
            fig, config = built
            explanation = self._explain_chart(
                df=df,
                chart=chart,
                question=question,
                intent=intent,
                openrouter_key=openrouter_key,
                model=model,
            )
            plots.append({
                "plot": fig,
                "type": chart["type"],
                "reason": chart["reason"],
                "priority": chart.get("priority", len(plots) + 1),
                "config": config,
                "explanation": explanation,
            })
        return plots

    def _build_plot(
        self,
        *,
        chart_type: str,
        df: pd.DataFrame,
        plan: Dict,
        stats: Dict,
        title: Optional[str],
        spec: Dict[str, Any],
    ) -> Optional[Tuple[go.Figure, Dict[str, Any]]]:
        try:
            if chart_type == "line":
                chart_plan = {
                    **plan,
                    "date_column": spec.get("x"),
                    "value_column": spec.get("y"),
                    "agg_column": spec.get("y"),
                }
                return self._line_chart(df, chart_plan, stats, title)
            if chart_type == "bar":
                return self._bar_chart_from_spec(df, spec, title)
            if chart_type == "heatmap":
                return self._heatmap_from_spec(df, spec, title)
            if chart_type == "histogram":
                return self._histogram_from_spec(df, spec, title)
            if chart_type == "box":
                return self._box_chart(df, spec, title)
            if chart_type == "scatter":
                return self._scatter_from_spec(df, spec, title)
        except Exception as exc:
            logger.warning("[VizAgent] Plot build failed for %s: %s", chart_type, exc)
        return None

    def _explain_chart(
        self,
        *,
        df: pd.DataFrame,
        chart: Dict[str, Any],
        question: str,
        intent: str,
        openrouter_key: Optional[str],
        model: Optional[str],
    ) -> str:
        if _OPENROUTER_AVAILABLE and (openrouter_key or self.openrouter_key):
            text = self._explain_chart_llm(
                df=df,
                chart=chart,
                question=question,
                intent=intent,
                openrouter_key=openrouter_key,
                model=model,
            )
            if text:
                return text

        chart_type = str(chart.get("type", "")).lower().strip()
        x = chart.get("x")
        y = chart.get("y")
        reason = str(chart.get("reason", "")).strip()
        if chart_type == "bar":
            return f"Bar chart compares {y or 'the metric'} across {x}. {reason}"
        if chart_type == "line":
            return f"Line chart shows how {y or 'the metric'} changes over {x}. {reason}"
        if chart_type == "histogram":
            return f"Histogram shows the distribution of {x}. {reason}"
        if chart_type == "box":
            return f"Box plot summarizes spread, median, and outliers for {x}. {reason}"
        if chart_type == "scatter":
            return f"Scatter plot shows the relationship between {x} and {y}. {reason}"
        if chart_type == "heatmap":
            return f"Heatmap summarizes pairwise numeric relationships. {reason}"
        return reason or "Chart selected for clarity."

    def _explain_chart_llm(
        self,
        *,
        df: pd.DataFrame,
        chart: Dict[str, Any],
        question: str,
        intent: str,
        openrouter_key: Optional[str],
        model: Optional[str],
    ) -> Optional[str]:
        try:
            client = OpenAI(
                api_key=openrouter_key or self.openrouter_key,
                base_url=self.OPENROUTER_BASE_URL,
            )
            prompt = _EXPLAIN_USER_TEMPLATE.format(
                question=question,
                intent=intent,
                chart_type=chart.get("type"),
                x=chart.get("x"),
                y=chart.get("y"),
                reason=chart.get("reason"),
                preview=json.dumps(self._sample_rows(df), default=str),
            )
            extra_headers = {}
            if self.site_url:
                extra_headers["HTTP-Referer"] = self.site_url
            if self.site_name:
                extra_headers["X-Title"] = self.site_name

            response = client.chat.completions.create(
                model=model or self.model,
                messages=[
                    {"role": "system", "content": _EXPLAIN_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                extra_headers=extra_headers or None,
            )
            text = (response.choices[0].message.content or "").strip()
            return text or None
        except Exception as exc:
            logger.warning("[VizAgent] LLM chart explanation failed: %s", exc)
        return None

    def _build_dashboard(self, plots: List[Dict[str, Any]], title: str) -> Dict[str, Any]:
        if not plots:
            return {}
        layout = "single"
        if len(plots) == 2:
            layout = "side-by-side"
        elif len(plots) > 2:
            layout = "grid"

        return {
            "title": title,
            "layout": layout,
            "charts": plots,
            "summary": f"Generated {len(plots)} visualizations for analysis",
        }

    @staticmethod
    def _serialise_chart_entry(chart: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "type": chart.get("type"),
            "reason": chart.get("reason"),
            "priority": chart.get("priority"),
            "config": chart.get("config", {}),
            "explanation": chart.get("explanation"),
        }

    @staticmethod
    def _sample_rows(df: pd.DataFrame, n: int = 5) -> List[Dict[str, Any]]:
        if df is None or df.empty:
            return []
        sample = df.head(n).copy()
        for column in sample.columns:
            sample[column] = sample[column].apply(
                lambda value: value.item() if hasattr(value, "item") else value
            )
        return sample.to_dict(orient="records")

    def _infer_chart_type(self, df: pd.DataFrame, plan: Dict) -> str:
        operation = plan.get("operation", "sort")
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        dt_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
        if not dt_cols:
            for c in df.columns:
                if df[c].dtype == object:
                    try:
                        pd.to_datetime(df[c].dropna().head(5), errors="raise")
                        dt_cols.append(c)
                        break
                    except Exception:
                        pass

        if dt_cols and num_cols:
            return "line"
        if operation in ("groupby", "ranking", "aggregate") and num_cols:
            return "bar"
        if len(num_cols) >= 2 and len(df) <= 500:
            return "scatter"
        return "table"

    def _line_chart(self, df: pd.DataFrame, plan: Dict, stats: Dict, title: Optional[str]) -> tuple:
        date_col = plan.get("date_column", "")
        value_col = plan.get("value_column") or plan.get("agg_column", "")
        if not date_col or not value_col:
            raise ValueError("Cannot render line chart: no date or value column.")

        ts = df[[date_col, value_col]].copy()
        ts[date_col] = pd.to_datetime(ts[date_col], errors="coerce")
        ts = ts.dropna().sort_values(date_col)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=ts[date_col], y=ts[value_col],
            mode="lines", name=value_col,
            line=dict(color="#2563EB", width=2),
        ))

        anomalies = stats.get("anomalies", {})
        ub = anomalies.get("upper_bound")
        lb = anomalies.get("lower_bound")
        if ub is not None and lb is not None:
            mask = (ts[value_col] > ub) | (ts[value_col] < lb)
            anomaly_df = ts[mask]
            if not anomaly_df.empty:
                fig.add_trace(go.Scatter(
                    x=anomaly_df[date_col], y=anomaly_df[value_col],
                    mode="markers", name="Anomaly",
                    marker=dict(color="#EF4444", size=8, symbol="x"),
                ))

        chart_title = title or f"{value_col} over {date_col}"
        fig.update_layout(
            title=chart_title,
            height=380,
            xaxis_title=date_col,
            yaxis_title=value_col,
            margin=dict(t=60, b=40),
            plot_bgcolor="#FAFAFA",
        )
        return fig, {"type": "line", "x": date_col, "y": value_col, "title": chart_title}

    def _bar_chart_from_spec(self, df: pd.DataFrame, spec: Dict[str, Any], title: Optional[str]) -> tuple:
        x_col = spec.get("x")
        y_col = spec.get("y")
        if not x_col or x_col not in df.columns:
            raise ValueError("Bar chart requires a valid x column.")
        if y_col and y_col not in df.columns:
            raise ValueError("Bar chart requires a valid y column.")

        plot_df = df.copy()
        if y_col and pd.api.types.is_numeric_dtype(plot_df[y_col]) and len(plot_df) > 20:
            plot_df = plot_df.nlargest(20, y_col)

        if y_col:
            fig = px.bar(
                plot_df,
                x=x_col,
                y=y_col,
                title=title or f"{y_col} by {x_col}",
                color=y_col if pd.api.types.is_numeric_dtype(plot_df[y_col]) else None,
                color_continuous_scale="Blues",
            )
        else:
            counts = plot_df[x_col].astype(str).value_counts().head(20).reset_index()
            counts.columns = [x_col, "count"]
            fig = px.bar(
                counts,
                x=x_col,
                y="count",
                title=title or f"Count by {x_col}",
                color="count",
                color_continuous_scale="Blues",
            )
            y_col = "count"

        fig.update_layout(
            height=380,
            showlegend=False,
            coloraxis_showscale=False,
            margin=dict(t=60, b=60),
            plot_bgcolor="#FAFAFA",
        )
        return fig, {"type": "bar", "x": x_col, "y": y_col, "title": title}

    def _heatmap_from_spec(self, df: pd.DataFrame, spec: Dict[str, Any], title: Optional[str]) -> tuple:
        columns = spec.get("columns") or df.select_dtypes(include=[np.number]).columns.tolist()
        corr_df = df[columns].corr()
        fig = px.imshow(
            corr_df,
            text_auto=".2f",
            color_continuous_scale="RdBu",
            zmin=-1,
            zmax=1,
            title=title or "Correlation Matrix",
            aspect="auto",
        )
        fig.update_layout(height=420, margin=dict(t=60, b=20))
        return fig, {"type": "heatmap", "columns": columns, "title": title}

    def _histogram_from_spec(self, df: pd.DataFrame, spec: Dict[str, Any], title: Optional[str]) -> tuple:
        column = spec.get("x")
        if not column or column not in df.columns:
            raise ValueError("Histogram requires a valid column.")
        fig = px.histogram(
            df,
            x=column,
            nbins=40,
            title=title or f"Distribution of {column}",
            color_discrete_sequence=["#2563EB"],
        )
        fig.update_layout(height=320, showlegend=False, plot_bgcolor="#FAFAFA")
        return fig, {"type": "histogram", "column": column}

    def _box_chart(self, df: pd.DataFrame, spec: Dict[str, Any], title: Optional[str]) -> tuple:
        column = spec.get("x")
        if not column or column not in df.columns:
            raise ValueError("Box plot requires a valid column.")
        fig = px.box(
            df,
            y=column,
            title=title or f"Spread of {column}",
            color_discrete_sequence=["#2563EB"],
        )
        fig.update_layout(height=320, showlegend=False, plot_bgcolor="#FAFAFA")
        return fig, {"type": "box", "column": column}

    def _scatter_from_spec(self, df: pd.DataFrame, spec: Dict[str, Any], title: Optional[str]) -> tuple:
        x_col = spec.get("x")
        y_col = spec.get("y")
        if not x_col or x_col not in df.columns or not y_col or y_col not in df.columns:
            raise ValueError("Scatter plot requires valid x and y columns.")
        fig = px.scatter(
            df,
            x=x_col,
            y=y_col,
            title=title or f"{x_col} vs {y_col}",
            color_discrete_sequence=["#2563EB"],
            trendline="ols",
        )
        fig.update_layout(height=350, plot_bgcolor="#FAFAFA")
        return fig, {"type": "scatter", "x": x_col, "y": y_col}
