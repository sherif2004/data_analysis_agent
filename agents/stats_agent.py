"""
agents/stats_agent.py
----------------------
Performs advanced statistical analysis on query results.

Capabilities:
  - Descriptive statistics (mean, std, percentiles, skewness, kurtosis)
  - Extended percentiles (p5, p10, p25, p50, p75, p90, p95)
  - Trend detection (linear regression on time series)
  - Anomaly detection (IQR and Z-score based)
  - Correlation analysis (Pearson)
  - Distribution characterisation
  - Growth rates (MoM, YoY, period-over-period)
  - Rolling averages
  - Seasonality detection (FFT-based)
  - Cohort analysis stub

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
from scipy.signal import periodogram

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

        result["descriptive"] = self._descriptive(df, num_cols)

        date_col = plan.get("date_column", "")
        value_col = plan.get("value_column") or plan.get("agg_column", "")

        if intent == "trend" or operation == "trend":
            result["trend"]     = self._trend(df, date_col, value_col)
            result["anomalies"] = self._anomalies(df, value_col)
            result["growth_rates"] = self._growth_rates(df, date_col, value_col)
            result["rolling_stats"] = self._rolling_averages(df, value_col)
            result["seasonality"]  = self._seasonality(df, value_col)
            result["chart_recommendation"] = "line"

        elif intent == "trend_analysis" or (intent == "trend" and not date_col):
            if num_cols:
                result["distribution"] = self._distribution_shape(df[num_cols[0]].dropna())
            result["correlation"] = self._correlation(df, num_cols)
            result["chart_recommendation"] = "histogram"
            result["fallback_note"] = "No datetime column available. Showing distribution and correlation analysis instead of time-based trend."

        elif intent == "correlation" or operation == "correlation":
            target_cols = plan.get("columns") or num_cols
            if isinstance(target_cols, str):
                target_cols = [target_cols]
            target_num = [c for c in target_cols if c in num_cols]
            if len(target_num) < 2:
                target_num = num_cols
            result["correlation"] = self._correlation(df, target_num)
            if len(target_num) == 2:
                result["chart_recommendation"] = "scatter"
                result["scatter_config"] = {
                    "x": target_num[0],
                    "y": target_num[1],
                }
            else:
                result["chart_recommendation"] = "heatmap"

        elif intent in ("ranking", "comparison") or operation in ("ranking", "groupby"):
            result["chart_recommendation"] = "bar"
            if num_cols:
                result["distribution"] = self._distribution_shape(df[num_cols[0]].dropna())
            result["growth_rates"] = self._growth_rates(df, date_col, value_col)

        elif operation == "aggregate":
            result["chart_recommendation"] = "metric"

        else:
            result["chart_recommendation"] = "table"

        if num_cols:
            result["percentiles"] = self._percentiles(df, num_cols)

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
    # Extended percentiles
    # ------------------------------------------------------------------

    def _percentiles(self, df: pd.DataFrame, num_cols: List[str]) -> Dict:
        """Compute extended percentile breakdowns for numeric columns."""
        pct_points = [5, 10, 25, 50, 75, 90, 95]
        out: Dict[str, Dict[str, float]] = {}
        for col in num_cols[:8]:
            s = df[col].dropna()
            if len(s) < 5:
                continue
            vals = np.percentile(s, pct_points)
            out[col] = {f"p{p}": round(float(v), 4) for p, v in zip(pct_points, vals)}
        return out

    # ------------------------------------------------------------------
    # Growth rates
    # ------------------------------------------------------------------

    def _growth_rates(
        self, df: pd.DataFrame, date_col: str, value_col: str
    ) -> Dict:
        """Compute period-over-period, MoM, and YoY growth rates."""
        if not date_col or not value_col:
            return {}
        if date_col not in df.columns or value_col not in df.columns:
            return {}
        try:
            ts = df[[date_col, value_col]].copy()
            ts[date_col] = pd.to_datetime(ts[date_col], errors="coerce")
            ts = ts.dropna().sort_values(date_col)
            if len(ts) < 2:
                return {}

            vals = ts[value_col].values.astype(float)
            result: Dict[str, Any] = {}

            first, last = vals[0], vals[-1]
            if first != 0:
                result["total_growth_pct"] = round(float((last - first) / abs(first) * 100), 2)

            ts = ts.set_index(date_col)
            monthly = ts[value_col].resample("ME").sum()
            if len(monthly) >= 2:
                mom = monthly.pct_change().dropna()
                if len(mom) > 0:
                    result["avg_mom_growth_pct"] = round(float(mom.mean() * 100), 2)
                    result["latest_mom_growth_pct"] = round(float(mom.iloc[-1] * 100), 2)

            yearly = ts[value_col].resample("YE").sum()
            if len(yearly) >= 2:
                yoy = yearly.pct_change().dropna()
                if len(yoy) > 0:
                    result["avg_yoy_growth_pct"] = round(float(yoy.mean() * 100), 2)

            return result
        except Exception as exc:
            logger.warning("[StatsAgent] Growth rate computation failed: %s", exc)
            return {}

    # ------------------------------------------------------------------
    # Rolling averages
    # ------------------------------------------------------------------

    def _rolling_averages(self, df: pd.DataFrame, value_col: str) -> Dict:
        """Compute rolling averages for common window sizes."""
        if not value_col or value_col not in df.columns:
            return {}
        try:
            s = df[value_col].dropna().astype(float)
            if len(s) < 7:
                return {}
            result: Dict[str, Any] = {}
            for window in [7, 14, 30]:
                if len(s) >= window:
                    rolling = s.rolling(window).mean().dropna()
                    if len(rolling) > 0:
                        result[f"rolling_{window}"] = {
                            "current": round(float(rolling.iloc[-1]), 4),
                            "mean": round(float(rolling.mean()), 4),
                            "std": round(float(rolling.std()), 4),
                        }
            return result
        except Exception as exc:
            logger.warning("[StatsAgent] Rolling averages failed: %s", exc)
            return {}

    # ------------------------------------------------------------------
    # Seasonality detection (FFT-based)
    # ------------------------------------------------------------------

    def _seasonality(self, df: pd.DataFrame, value_col: str) -> Dict:
        """Detect dominant seasonal periods using FFT power spectrum."""
        if not value_col or value_col not in df.columns:
            return {}
        try:
            s = df[value_col].dropna().astype(float).values
            if len(s) < 20:
                return {}

            s_detrended = s - np.linspace(s[0], s[-1], len(s))
            freqs, power = periodogram(s_detrended)

            if len(freqs) < 3:
                return {}

            top_indices = np.argsort(power[1:])[::-1][:3] + 1
            dominant_periods = []
            for idx in top_indices:
                if freqs[idx] > 0 and power[idx] > 0:
                    period = 1.0 / freqs[idx]
                    if 2 < period < len(s) / 2:
                        dominant_periods.append({
                            "period": round(float(period), 1),
                            "power": round(float(power[idx]), 4),
                        })

            return {
                "detected": len(dominant_periods) > 0,
                "dominant_periods": dominant_periods[:3],
                "interpretation": (
                    f"Dominant cycle at ~{dominant_periods[0]['period']:.0f} data points"
                    if dominant_periods else "No clear seasonal pattern detected"
                ),
            }
        except Exception as exc:
            logger.warning("[StatsAgent] Seasonality detection failed: %s", exc)
            return {}

    # ------------------------------------------------------------------
    # Cohort analysis (stub — requires date + group columns)
    # ------------------------------------------------------------------

    def _cohort_analysis(
        self,
        df: pd.DataFrame,
        date_col: str,
        group_col: str,
        value_col: str,
    ) -> Dict:
        """
        Basic cohort analysis: group entities by their first-appearance period
        and track metric evolution over subsequent periods.
        """
        if not all([date_col, group_col, value_col]):
            return {}
        for c in [date_col, group_col, value_col]:
            if c not in df.columns:
                return {}
        try:
            tmp = df[[date_col, group_col, value_col]].copy()
            tmp[date_col] = pd.to_datetime(tmp[date_col], errors="coerce")
            tmp = tmp.dropna()
            if len(tmp) < 10:
                return {}

            tmp["period"] = tmp[date_col].dt.to_period("M")
            first_period = tmp.groupby(group_col)["period"].min().rename("cohort")
            tmp = tmp.join(first_period, on=group_col)
            tmp["periods_since"] = (tmp["period"] - tmp["cohort"]).apply(lambda x: x.n if hasattr(x, "n") else 0)

            cohort_data = (
                tmp.groupby(["cohort", "periods_since"])[value_col]
                .agg(["mean", "count"])
                .reset_index()
            )
            cohort_data["cohort"] = cohort_data["cohort"].astype(str)

            return {
                "cohort_count": int(cohort_data["cohort"].nunique()),
                "max_periods": int(cohort_data["periods_since"].max()),
                "preview": cohort_data.head(20).to_dict(orient="records"),
            }
        except Exception as exc:
            logger.warning("[StatsAgent] Cohort analysis failed: %s", exc)
            return {}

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

        corr = stats.get("correlation", {})
        strong = corr.get("strong_pairs", [])
        if strong:
            for pair in strong[:3]:
                direction = "positive" if pair["r"] > 0 else "negative"
                insights.append(
                    f"{pair['col_a']} and {pair['col_b']} have a {pair['strength']} {direction} correlation "
                    f"(r={pair['r']:.2f}). {'They tend to increase together.' if pair['r'] > 0 else 'As one increases, the other decreases.'}"
                )
        elif stats.get("intent") == "correlation" and not strong:
            all_pairs = corr.get("matrix", {})
            if all_pairs:
                insights.append("No strong correlations (|r| > 0.5) were found between the analyzed columns.")
            else:
                insights.append("Correlation analysis was requested but no numeric column pairs were available.")

        desc = stats.get("descriptive", {})
        for col, s in list(desc.items())[:1]:
            insights.append(
                f"{col} is centered near {s['mean']:.4g} and spans from {s['min']:.4g} to {s['max']:.4g}, showing the practical operating range."
            )

        growth = stats.get("growth_rates", {})
        if growth.get("total_growth_pct") is not None:
            g = growth["total_growth_pct"]
            direction = "growth" if g > 0 else "decline"
            insights.append(f"Overall {direction} of {abs(g):.1f}% across the period.")
        if growth.get("avg_mom_growth_pct") is not None:
            insights.append(f"Average month-over-month growth: {growth['avg_mom_growth_pct']:.1f}%.")

        seasonality = stats.get("seasonality", {})
        if seasonality.get("detected"):
            insights.append(seasonality.get("interpretation", "Seasonal pattern detected."))

        fallback_note = stats.get("fallback_note")
        if fallback_note:
            insights.insert(0, fallback_note)

        if not insights:
            insights.append("The result set shows interpretable variation that can be used for targeted follow-up analysis.")

        return insights
