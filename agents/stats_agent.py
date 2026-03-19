"""
agents/stats_agent.py
----------------------
Performs advanced statistical analysis on query results.

Capabilities:
  - Descriptive statistics (mean, std, percentiles, skewness, kurtosis)
  - Trend detection (linear regression on time series)
  - Anomaly detection (IQR and Z-score based)
  - Correlation analysis (Pearson)
  - Distribution characterisation

Architecture note:
    The Statistics Agent receives the raw QueryResult DataFrame and enriches
    it with computed statistics.  It writes to the "stats" key of the
    workflow state.  The Visualization Agent then uses this enriched info
    to choose the most appropriate chart type.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# StatisticsAgent
# ---------------------------------------------------------------------------

class StatisticsAgent:
    """
    Computes statistical summaries on a DataFrame returned by the QueryEngine.

    The output is a structured dict that flows through the LangGraph state
    to the Visualization Agent and final response formatter.
    """

    def analyse(
        self,
        df: pd.DataFrame,
        plan: Dict,
        schema: Dict,
    ) -> Dict[str, Any]:
        """
        Run statistics appropriate for the plan's intent.

        Parameters
        ----------
        df     : DataFrame from QueryEngine.
        plan   : Plan dict from PlannerAgent.
        schema : Full schema dict from SchemaBuilder.

        Returns
        -------
        dict with keys: intent, descriptive, trend, anomalies, correlation,
                        insights, chart_recommendation
        """
        intent    = plan.get("intent", "general")
        operation = plan.get("operation", "sort")

        result: Dict[str, Any] = {
            "intent":    intent,
            "operation": operation,
            "row_count": len(df),
        }

        if df.empty:
            result["error"] = "Empty result — no data to analyse."
            result["chart_recommendation"] = "none"
            return result

        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

        # Always compute basic descriptive stats
        result["descriptive"] = self._descriptive(df, num_cols)

        # Intent-specific analyses
        if intent == "trend" or operation == "trend":
            date_col  = plan.get("date_column", "")
            value_col = plan.get("value_column") or plan.get("agg_column", "")
            result["trend"]     = self._trend(df, date_col, value_col)
            result["anomalies"] = self._anomalies(df, value_col)
            result["chart_recommendation"] = "line"

        elif intent == "correlation" or operation == "correlation":
            result["correlation"] = self._correlation(df, num_cols)
            result["chart_recommendation"] = "heatmap"

        elif intent in ("ranking", "comparison") or operation in ("ranking", "groupby"):
            result["chart_recommendation"] = "bar"
            if num_cols:
                result["distribution"] = self._distribution_shape(df[num_cols[0]].dropna())

        elif operation == "aggregate":
            result["chart_recommendation"] = "metric"

        else:
            result["chart_recommendation"] = "table"

        # Generate natural-language insights
        result["insights"] = self._generate_insights(df, result, plan)

        return result

    # ------------------------------------------------------------------
    # Descriptive statistics
    # ------------------------------------------------------------------

    def _descriptive(self, df: pd.DataFrame, num_cols: List[str]) -> Dict:
        out = {}
        for col in num_cols[:8]:  # Cap to avoid excessive output
            s = df[col].dropna()
            if len(s) < 2:
                continue
            q1, q3 = float(np.percentile(s, 25)), float(np.percentile(s, 75))
            out[col] = {
                "count":  int(len(s)),
                "mean":   round(float(s.mean()), 4),
                "median": round(float(s.median()), 4),
                "std":    round(float(s.std()), 4),
                "min":    round(float(s.min()), 4),
                "max":    round(float(s.max()), 4),
                "q1":     round(q1, 4),
                "q3":     round(q3, 4),
                "iqr":    round(q3 - q1, 4),
                "skewness": round(float(s.skew()), 4),
                "kurtosis": round(float(s.kurtosis()), 4),
            }
        return out

    # ------------------------------------------------------------------
    # Trend analysis
    # ------------------------------------------------------------------

    def _trend(self, df: pd.DataFrame, date_col: str, value_col: str) -> Dict:
        if not date_col or not value_col:
            return {}
        if date_col not in df.columns or value_col not in df.columns:
            return {}

        try:
            ts = df[[date_col, value_col]].copy()
            ts[date_col] = pd.to_datetime(ts[date_col], errors="coerce")
            ts = ts.dropna().sort_values(date_col)
            if len(ts) < 3:
                return {}

            x = ts[date_col].map(pd.Timestamp.toordinal).values.astype(float)
            x -= x[0]  # Normalise
            y = ts[value_col].values.astype(float)

            slope, intercept, r_val, p_val, _ = scipy_stats.linregress(x, y)

            return {
                "slope_per_day":  round(float(slope), 6),
                "r_squared":      round(float(r_val ** 2), 4),
                "p_value":        round(float(p_val), 6),
                "direction":      "upward" if slope > 1e-10 else ("downward" if slope < -1e-10 else "flat"),
                "is_significant": float(p_val) < 0.05,
                "period_start":   str(ts[date_col].iloc[0])[:10],
                "period_end":     str(ts[date_col].iloc[-1])[:10],
            }
        except Exception as exc:
            logger.warning(f"[StatsAgent] Trend analysis failed: {exc}")
            return {}

    # ------------------------------------------------------------------
    # Anomaly detection
    # ------------------------------------------------------------------

    def _anomalies(self, df: pd.DataFrame, value_col: str) -> Dict:
        if not value_col or value_col not in df.columns:
            return {}

        try:
            s = df[value_col].dropna()
            if len(s) < 10:
                return {}

            # IQR method
            q1, q3 = np.percentile(s, 25), np.percentile(s, 75)
            iqr = q3 - q1
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            iqr_anomalies = ((s < lower) | (s > upper)).sum()

            # Z-score method
            z_scores = np.abs((s - s.mean()) / (s.std() + 1e-12))
            z_anomalies = (z_scores > 3).sum()

            return {
                "iqr_count":   int(iqr_anomalies),
                "zscore_count": int(z_anomalies),
                "lower_bound":  round(float(lower), 4),
                "upper_bound":  round(float(upper), 4),
            }
        except Exception as exc:
            logger.warning(f"[StatsAgent] Anomaly detection failed: {exc}")
            return {}

    # ------------------------------------------------------------------
    # Correlation
    # ------------------------------------------------------------------

    def _correlation(self, df: pd.DataFrame, num_cols: List[str]) -> Dict:
        if len(num_cols) < 2:
            return {}
        try:
            corr = df[num_cols].corr(method="pearson").round(4)
            strong_pairs = []
            for i in range(len(num_cols)):
                for j in range(i + 1, len(num_cols)):
                    r = float(corr.iloc[i, j])
                    if abs(r) > 0.5:
                        strong_pairs.append({
                            "col_a": num_cols[i],
                            "col_b": num_cols[j],
                            "r": round(r, 4),
                            "strength": "strong" if abs(r) > 0.7 else "moderate",
                        })
            return {
                "matrix": corr.to_dict(),
                "strong_pairs": strong_pairs,
            }
        except Exception as exc:
            logger.warning(f"[StatsAgent] Correlation failed: {exc}")
            return {}

    # ------------------------------------------------------------------
    # Distribution shape
    # ------------------------------------------------------------------

    def _distribution_shape(self, series: pd.Series) -> Dict:
        if len(series) < 5:
            return {}
        skew = float(series.skew())
        kurt = float(series.kurtosis())
        return {
            "skewness": round(skew, 3),
            "kurtosis": round(kurt, 3),
            "shape": (
                "right-skewed" if skew > 0.5
                else "left-skewed" if skew < -0.5
                else "approximately symmetric"
            ),
        }

    # ------------------------------------------------------------------
    # Natural-language insights
    # ------------------------------------------------------------------

    def _generate_insights(
        self, df: pd.DataFrame, stats: Dict, plan: Dict
    ) -> List[str]:
        """Generate 2-4 bullet-point insights from the computed statistics."""
        insights = []

        # Trend insights
        trend = stats.get("trend", {})
        if trend:
            direction = trend.get("direction", "flat")
            r2 = trend.get("r_squared", 0)
            sig = trend.get("is_significant", False)
            insights.append(
                f"The series shows a {direction} trajectory (R²={r2:.2f})"
                + (", with statistical support for a persistent signal." if sig else ", suggesting a modest directional signal.")
            )

        # Anomaly insights
        anomalies = stats.get("anomalies", {})
        if anomalies.get("iqr_count", 0) > 0:
            insights.append(
                f"{anomalies['iqr_count']} observations fall outside the expected range, indicating potential exceptional events."
            )

        # Correlation insights
        corr = stats.get("correlation", {})
        strong = corr.get("strong_pairs", [])
        if strong:
            s = strong[0]
            insights.append(
                f"{s['col_a']} and {s['col_b']} move together ({s['strength']} correlation, r={s['r']:.2f}), which may indicate a shared driver."
            )

        # Descriptive insights
        desc = stats.get("descriptive", {})
        for col, s in list(desc.items())[:1]:
            insights.append(
                f"{col} is centered near {s['mean']:.4g} and spans from {s['min']:.4g} to {s['max']:.4g}, showing the practical operating range."
            )

        if not insights:
            insights.append("The result set shows interpretable variation that can be used for targeted follow-up analysis.")

        return insights
