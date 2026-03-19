"""
agents/timeseries_tool.py
--------------------------
TimeSeriesTool — Prophet-first, ARIMA fallback.

Capabilities
------------
1. Trend analysis      — linear + nonlinear trend, direction, R², slope/day
2. Forecasting         — Prophet (primary) or ARIMA (fallback)
3. Anomaly detection   — residual-based (IQR + rolling Z-score)
4. Seasonality report  — weekly / yearly components from Prophet
5. Visualization       — dark-themed Plotly figure with:
                            actual data | forecast band | anomaly markers |
                            trend line | component panels

Performance guards
------------------
- Model is cached per (dataset_hash, value_col, periods) so re-running
  the same question does not retrain.
- Very large series are downsampled before Prophet (default cap: 5 000 pts).
- ARIMA order is selected automatically (p=1, d=1, q=1 fallback).

Compatibility
-------------
Works standalone or as a node inside AnalyticsWorkflow (LangGraph).
Called from the planner when intent is 'forecast' | 'trend' | 'anomaly'.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats as scipy_stats
from scipy.stats import linregress

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional model imports
# ---------------------------------------------------------------------------

try:
    from prophet import Prophet
    _PROPHET = True
except ImportError:
    _PROPHET = False
    logger.warning("[TS] Prophet not installed. Run: pip install prophet")

try:
    from statsmodels.tsa.arima.model import ARIMA
    _ARIMA = True
except ImportError:
    _ARIMA = False
    logger.warning("[TS] statsmodels not installed. Run: pip install statsmodels")


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class TSResult:
    """Unified output from TimeSeriesTool."""
    success:         bool
    model_used:      str                     # 'prophet' | 'arima' | 'trend_only'
    time_col:        str
    value_col:       str
    periods_ahead:   int

    # DataFrames
    history_df:      Optional[pd.DataFrame] = None   # original series (with anomaly col)
    forecast_df:     Optional[pd.DataFrame] = None   # future forecast rows
    full_df:         Optional[pd.DataFrame] = None   # history + forecast combined

    # Statistics
    trend:           Dict[str, Any]  = field(default_factory=dict)
    seasonality:     Dict[str, Any]  = field(default_factory=dict)
    anomalies:       Dict[str, Any]  = field(default_factory=dict)
    accuracy:        Dict[str, Any]  = field(default_factory=dict)

    # UI
    figure:          Optional[go.Figure] = None
    explanation:     str = ""
    error:           Optional[str] = None
    elapsed_ms:      float = 0.0


# ---------------------------------------------------------------------------
# Model cache
# ---------------------------------------------------------------------------

class _ModelCache:
    def __init__(self) -> None:
        self._store: Dict[str, Any] = {}
        self._lock  = threading.Lock()

    def _key(self, df: pd.DataFrame, value_col: str, periods: int) -> str:
        sample = df[value_col].dropna().values[:500]
        h = hashlib.md5(sample.tobytes() + f"{value_col}{periods}".encode()).hexdigest()
        return h

    def get(self, df: pd.DataFrame, value_col: str, periods: int) -> Optional[Any]:
        key = self._key(df, value_col, periods)
        with self._lock:
            return self._store.get(key)

    def set(self, df: pd.DataFrame, value_col: str, periods: int, model: Any) -> None:
        key = self._key(df, value_col, periods)
        with self._lock:
            if len(self._store) > 20:    # evict all when over cap
                self._store.clear()
            self._store[key] = model

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


_model_cache = _ModelCache()

# ---------------------------------------------------------------------------
# TimeSeriesTool
# ---------------------------------------------------------------------------

MAX_PROPHET_ROWS = 5_000   # downsample above this


class TimeSeriesTool:
    """
    Analyser and forecaster for time-series data.

    Usage (standalone)
    ------------------
    >>> tool = TimeSeriesTool()
    >>> result = tool.run(df, time_col="date", value_col="revenue",
    ...                   task="forecast", periods=30)
    >>> result.figure.show()
    >>> print(result.explanation)

    Usage (inside workflow node)
    ----------------------------
    >>> state["ts_result"] = tool.run_from_state(state)
    """

    def __init__(
        self,
        prophet_kwargs:  Optional[Dict] = None,
        arima_order:     Tuple[int, int, int] = (1, 1, 1),
        anomaly_sigma:   float = 2.5,
        dark_mode:       bool  = True,
    ) -> None:
        self.prophet_kwargs = prophet_kwargs or {}
        self.arima_order    = arima_order
        self.anomaly_sigma  = anomaly_sigma
        self.dark_mode      = dark_mode

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(
        self,
        df:         pd.DataFrame,
        time_col:   str,
        value_col:  str,
        task:       str = "forecast",   # 'forecast' | 'trend' | 'anomaly'
        periods:    int = 30,
        freq:       Optional[str] = None,   # e.g. 'D', 'W', 'MS' — auto if None
    ) -> TSResult:
        """
        Run the requested time-series task.

        Parameters
        ----------
        df         : DataFrame (need not be sorted; we sort internally).
        time_col   : Name of the datetime/date column.
        value_col  : Name of the numeric column to analyse/forecast.
        task       : 'forecast' | 'trend' | 'anomaly' | 'full'
        periods    : Number of future steps to forecast.
        freq       : Pandas offset alias for forecast horizon. Auto-detected if None.
        """
        t0 = time.perf_counter()

        # ── Validate ─────────────────────────────────────────────────────────
        for col in [time_col, value_col]:
            if col not in df.columns:
                return TSResult(
                    success=False, model_used="none",
                    time_col=time_col, value_col=value_col, periods_ahead=periods,
                    error=f"Column '{col}' not found in DataFrame.",
                )

        # ── Prepare series ────────────────────────────────────────────────────
        ts = self._prepare(df, time_col, value_col)
        if ts is None or len(ts) < 10:
            return TSResult(
                success=False, model_used="none",
                time_col=time_col, value_col=value_col, periods_ahead=periods,
                error=f"Not enough data in '{value_col}' (need ≥ 10 non-null rows).",
            )

        detected_freq = freq or self._infer_freq(ts[time_col])

        # ── Trend ─────────────────────────────────────────────────────────────
        trend_info = self._analyse_trend(ts, time_col, value_col)

        # ── Anomalies ─────────────────────────────────────────────────────────
        ts, anomaly_info = self._detect_anomalies(ts, value_col)

        # ── Forecast ──────────────────────────────────────────────────────────
        forecast_df    = None
        seasonality    = {}
        accuracy       = {}
        model_used     = "trend_only"

        if task in ("forecast", "full") and periods > 0:
            if _PROPHET:
                forecast_df, seasonality, accuracy, model_used = self._prophet_forecast(
                    ts, time_col, value_col, periods, detected_freq
                )
            if forecast_df is None and _ARIMA:
                forecast_df, accuracy, model_used = self._arima_forecast(
                    ts, time_col, value_col, periods, detected_freq
                )

        # ── Combine ───────────────────────────────────────────────────────────
        full_df = self._combine(ts, forecast_df, time_col, value_col)

        # ── Figure ────────────────────────────────────────────────────────────
        fig = self._build_figure(
            history=ts,
            forecast=forecast_df,
            time_col=time_col,
            value_col=value_col,
            trend_info=trend_info,
            anomaly_info=anomaly_info,
            seasonality=seasonality,
        )

        elapsed = (time.perf_counter() - t0) * 1000

        result = TSResult(
            success=True,
            model_used=model_used,
            time_col=time_col,
            value_col=value_col,
            periods_ahead=periods,
            history_df=ts,
            forecast_df=forecast_df,
            full_df=full_df,
            trend=trend_info,
            seasonality=seasonality,
            anomalies=anomaly_info,
            accuracy=accuracy,
            figure=fig,
            explanation=self._explain(trend_info, anomaly_info, forecast_df,
                                       value_col, periods, model_used),
            elapsed_ms=round(elapsed, 1),
        )

        logger.info(
            f"[TS] {task} on '{value_col}' — model={model_used}, "
            f"{len(ts)} history rows, {periods} ahead, {elapsed:.0f}ms"
        )
        return result

    # ------------------------------------------------------------------
    # Data preparation
    # ------------------------------------------------------------------

    def _prepare(
        self, df: pd.DataFrame, time_col: str, value_col: str
    ) -> Optional[pd.DataFrame]:
        ts = df[[time_col, value_col]].copy()
        ts[time_col] = pd.to_datetime(ts[time_col], errors="coerce")
        ts[value_col] = pd.to_numeric(ts[value_col], errors="coerce")
        ts = ts.dropna().sort_values(time_col).reset_index(drop=True)
        return ts if len(ts) >= 10 else None

    # ------------------------------------------------------------------
    # Trend analysis
    # ------------------------------------------------------------------

    def _analyse_trend(
        self, ts: pd.DataFrame, time_col: str, value_col: str
    ) -> Dict:
        y = ts[value_col].values.astype(float)
        x = ts[time_col].map(pd.Timestamp.toordinal).values.astype(float)
        x -= x[0]   # normalise

        try:
            slope, intercept, r, p, se = linregress(x, y)
            direction = "upward" if slope > 1e-8 else ("downward" if slope < -1e-8 else "flat")
            pct_change = (slope * (x[-1] - x[0])) / (abs(y[0]) + 1e-12) * 100
        except Exception:
            return {}

        return {
            "slope_per_day":    round(float(slope), 6),
            "r_squared":        round(float(r ** 2), 4),
            "p_value":          round(float(p), 6),
            "direction":        direction,
            "is_significant":   float(p) < 0.05,
            "total_pct_change": round(float(pct_change), 2),
            "start_value":      round(float(y[0]), 4),
            "end_value":        round(float(y[-1]), 4),
        }

    # ------------------------------------------------------------------
    # Anomaly detection
    # ------------------------------------------------------------------

    def _detect_anomalies(
        self, ts: pd.DataFrame, value_col: str
    ) -> Tuple[pd.DataFrame, Dict]:
        ts = ts.copy()
        y  = ts[value_col].values.astype(float)

        # Rolling Z-score (window = min(30, n//5))
        window = max(5, min(30, len(y) // 5))
        roll_mean = pd.Series(y).rolling(window, center=True, min_periods=1).mean().values
        roll_std  = pd.Series(y).rolling(window, center=True, min_periods=1).std().values
        roll_std  = np.where(roll_std < 1e-10, 1e-10, roll_std)
        z_scores  = np.abs((y - roll_mean) / roll_std)

        # IQR bounds
        q1, q3 = np.percentile(y, 25), np.percentile(y, 75)
        iqr     = q3 - q1
        lb, ub  = q1 - 1.5 * iqr, q3 + 1.5 * iqr

        ts["is_anomaly"] = (z_scores > self.anomaly_sigma) | (y < lb) | (y > ub)
        ts["z_score"]    = z_scores.round(3)
        n_anomalies      = int(ts["is_anomaly"].sum())

        info = {
            "count":        n_anomalies,
            "pct":          round(n_anomalies / len(ts) * 100, 2),
            "lower_bound":  round(float(lb), 4),
            "upper_bound":  round(float(ub), 4),
            "sigma":        self.anomaly_sigma,
        }
        return ts, info

    # ------------------------------------------------------------------
    # Prophet forecast
    # ------------------------------------------------------------------

    def _prophet_forecast(
        self,
        ts:         pd.DataFrame,
        time_col:   str,
        value_col:  str,
        periods:    int,
        freq:       str,
    ) -> Tuple[Optional[pd.DataFrame], Dict, Dict, str]:
        try:
            # Check model cache
            cached = _model_cache.get(ts, value_col, periods)
            if cached is not None:
                model, future_df = cached
            else:
                # Prepare Prophet input
                prophet_df = ts[[time_col, value_col]].rename(
                    columns={time_col: "ds", value_col: "y"}
                ).copy()
                prophet_df = prophet_df.dropna()

                # Downsample if too large
                if len(prophet_df) > MAX_PROPHET_ROWS:
                    step       = len(prophet_df) // MAX_PROPHET_ROWS
                    prophet_df = prophet_df.iloc[::step].reset_index(drop=True)
                    logger.info(f"[TS] Downsampled to {len(prophet_df)} rows for Prophet.")

                model = Prophet(
                    yearly_seasonality="auto",
                    weekly_seasonality="auto",
                    daily_seasonality="auto",
                    interval_width=0.80,
                    **self.prophet_kwargs,
                )
                # Silence Prophet's verbose output
                import logging as _log
                _log.getLogger("prophet").setLevel(_log.WARNING)
                _log.getLogger("cmdstanpy").setLevel(_log.WARNING)

                model.fit(prophet_df)
                future_df = model.make_future_dataframe(periods=periods, freq=freq or "D")
                _model_cache.set(ts, value_col, periods, (model, future_df))

            raw = model.predict(future_df)

            # Rename to consistent columns
            fcast = raw.rename(columns={
                "ds": time_col, "yhat": "forecast",
                "yhat_lower": "forecast_lower", "yhat_upper": "forecast_upper",
            })

            # Seasonality
            seas = {}
            for comp in ["weekly", "yearly", "daily"]:
                if comp in raw.columns:
                    seas[comp] = {
                        "mean":  round(float(raw[comp].mean()), 4),
                        "std":   round(float(raw[comp].std()), 4),
                        "range": round(float(raw[comp].max() - raw[comp].min()), 4),
                    }

            # In-sample accuracy
            in_sample = fcast[fcast[time_col].isin(ts[time_col])]
            actual    = ts.set_index(time_col)[value_col]
            pred      = in_sample.set_index(time_col)["forecast"]
            aligned   = actual.align(pred, join="inner")
            if len(aligned[0]) > 0:
                mae  = float(np.mean(np.abs(aligned[0].values - aligned[1].values)))
                mape = float(np.mean(np.abs((aligned[0].values - aligned[1].values)
                                           / (np.abs(aligned[0].values) + 1e-12)))) * 100
                accuracy = {"mae": round(mae, 4), "mape": round(mape, 2)}
            else:
                accuracy = {}

            # Return only future rows
            future_only = fcast[~fcast[time_col].isin(ts[time_col])].copy()
            return future_only, seas, accuracy, "prophet"

        except Exception as exc:
            logger.warning(f"[TS] Prophet failed: {exc}")
            return None, {}, {}, "failed"

    # ------------------------------------------------------------------
    # ARIMA fallback
    # ------------------------------------------------------------------

    def _arima_forecast(
        self,
        ts:       pd.DataFrame,
        time_col: str,
        value_col: str,
        periods:  int,
        freq:     str,
    ) -> Tuple[Optional[pd.DataFrame], Dict, str]:
        try:
            y = ts[value_col].dropna().values.astype(float)
            if len(y) < 15:
                return None, {}, "arima_skipped"

            model  = ARIMA(y, order=self.arima_order)
            fitted = model.fit()
            raw    = fitted.forecast(steps=periods)

            # Confidence intervals
            ci  = fitted.get_forecast(steps=periods).conf_int(alpha=0.20)
            lb  = ci.iloc[:, 0].values
            ub  = ci.iloc[:, 1].values

            # Build future datetime index
            last_dt = ts[time_col].max()
            pd_freq = freq or "D"
            future_dates = pd.date_range(
                start=last_dt + pd.tseries.frequencies.to_offset(pd_freq),
                periods=periods,
                freq=pd_freq,
            )

            forecast_df = pd.DataFrame({
                time_col:          future_dates,
                "forecast":        raw,
                "forecast_lower":  lb,
                "forecast_upper":  ub,
            })

            # In-sample accuracy
            in_sample = fitted.fittedvalues
            mae  = float(np.mean(np.abs(y - in_sample)))
            mape = float(np.mean(np.abs((y - in_sample) / (np.abs(y) + 1e-12)))) * 100
            accuracy = {"mae": round(mae, 4), "mape": round(mape, 2)}

            return forecast_df, accuracy, f"arima{self.arima_order}"

        except Exception as exc:
            logger.warning(f"[TS] ARIMA failed: {exc}")
            return None, {}, "failed"

    # ------------------------------------------------------------------
    # Combine history + forecast
    # ------------------------------------------------------------------

    def _combine(
        self,
        history:  pd.DataFrame,
        forecast: Optional[pd.DataFrame],
        time_col:  str,
        value_col: str,
    ) -> pd.DataFrame:
        hist_part = history[[time_col, value_col]].copy()
        hist_part["type"] = "history"
        if forecast is None:
            return hist_part

        fcast_part = forecast[[time_col, "forecast", "forecast_lower", "forecast_upper"]].copy()
        fcast_part[value_col] = fcast_part["forecast"]
        fcast_part["type"] = "forecast"
        return pd.concat([hist_part, fcast_part], ignore_index=True)

    # ------------------------------------------------------------------
    # Frequency inference
    # ------------------------------------------------------------------

    @staticmethod
    def _infer_freq(dt_series: pd.Series) -> str:
        """Infer the most likely pandas offset alias from a datetime series."""
        s = pd.to_datetime(dt_series.dropna()).sort_values()
        if len(s) < 2:
            return "D"
        median_s = s.diff().dropna().median().total_seconds()
        if median_s < 3_600:          return "min"
        if median_s < 86_400:         return "h"
        if median_s < 8 * 86_400:     return "D"
        if median_s < 33 * 86_400:    return "W"
        if median_s < 366 * 86_400:   return "MS"
        return "YS"

    # ------------------------------------------------------------------
    # Visualization — dark Plotly
    # ------------------------------------------------------------------

    def _build_figure(
        self,
        history:     pd.DataFrame,
        forecast:    Optional[pd.DataFrame],
        time_col:    str,
        value_col:   str,
        trend_info:  Dict,
        anomaly_info: Dict,
        seasonality:  Dict,
    ) -> go.Figure:
        """
        Build a multi-panel dark-themed Plotly figure:
          Row 1 (tall): actual + forecast + anomalies + trend line
          Row 2:        weekly seasonality (if available from Prophet)
        """
        has_weekly = "weekly" in seasonality
        rows       = 2 if has_weekly else 1
        row_heights = [0.75, 0.25] if has_weekly else [1.0]

        fig = make_subplots(
            rows=rows, cols=1,
            shared_xaxes=True,
            row_heights=row_heights,
            subplot_titles=[
                f"{value_col} — Actual, Forecast & Anomalies",
                "Weekly Seasonality" if has_weekly else "",
            ],
            vertical_spacing=0.08,
        )

        # ── Actual history ────────────────────────────────────────────────────
        fig.add_trace(go.Scatter(
            x=history[time_col], y=history[value_col],
            mode="lines", name="Actual",
            line=dict(color="#58A6FF", width=1.8),
        ), row=1, col=1)

        # ── Trend line ─────────────────────────────────────────────────────────
        if trend_info.get("slope_per_day") is not None:
            x_ord = history[time_col].map(pd.Timestamp.toordinal).values.astype(float)
            x_ord -= x_ord[0]
            trend_y = trend_info["slope_per_day"] * x_ord + history[value_col].iloc[0]
            fig.add_trace(go.Scatter(
                x=history[time_col], y=trend_y,
                mode="lines", name="Trend",
                line=dict(color="#E3B341", width=1.5, dash="dot"),
                opacity=0.7,
            ), row=1, col=1)

        # ── Forecast band ─────────────────────────────────────────────────────
        if forecast is not None and len(forecast) > 0:
            x_fcast = forecast[time_col].tolist()
            y_lo    = forecast["forecast_lower"].tolist()
            y_hi    = forecast["forecast_upper"].tolist()
            y_mid   = forecast["forecast"].tolist()

            # Confidence band
            fig.add_trace(go.Scatter(
                x=x_fcast + x_fcast[::-1],
                y=y_hi + y_lo[::-1],
                fill="toself",
                fillcolor="rgba(63,185,80,0.12)",
                line=dict(color="rgba(0,0,0,0)"),
                name="80% CI",
                hoverinfo="skip",
            ), row=1, col=1)

            # Forecast line
            fig.add_trace(go.Scatter(
                x=x_fcast, y=y_mid,
                mode="lines", name="Forecast",
                line=dict(color="#3FB950", width=2, dash="dash"),
            ), row=1, col=1)

        # ── Anomalies ──────────────────────────────────────────────────────────
        if "is_anomaly" in history.columns:
            anom = history[history["is_anomaly"]]
            if not anom.empty:
                fig.add_trace(go.Scatter(
                    x=anom[time_col], y=anom[value_col],
                    mode="markers", name=f"Anomaly ({len(anom)})",
                    marker=dict(color="#F85149", size=8, symbol="x-open",
                                line=dict(width=2, color="#F85149")),
                ), row=1, col=1)

        # ── Weekly seasonality ─────────────────────────────────────────────────
        if has_weekly and rows == 2:
            # day-of-week profile from history
            hist_copy = history.copy()
            hist_copy["dow"] = pd.to_datetime(hist_copy[time_col]).dt.day_name()
            dow_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
            dow_avg = (
                hist_copy.groupby("dow")[value_col].mean()
                .reindex(dow_order)
                .dropna()
            )
            fig.add_trace(go.Bar(
                x=dow_avg.index.tolist(),
                y=dow_avg.values.tolist(),
                name="Avg by Weekday",
                marker_color="#BC8CFF",
            ), row=2, col=1)

        # ── Dark layout ─────────────────────────────────────────────────────────
        fig.update_layout(
            paper_bgcolor="#0D1117",
            plot_bgcolor="#161B22",
            font_color="#C9D1D9",
            font_family="Inter, sans-serif",
            height=460 if rows == 1 else 580,
            legend=dict(
                bgcolor="#161B22",
                bordercolor="#30363D",
                borderwidth=1,
                orientation="h",
                yanchor="bottom", y=1.02,
            ),
            margin=dict(t=60, b=40, l=50, r=30),
            hovermode="x unified",
        )
        for axis in ["xaxis", "xaxis2", "yaxis", "yaxis2"]:
            fig.update_layout(**{
                axis: dict(
                    gridcolor="#21262D",
                    zerolinecolor="#30363D",
                    linecolor="#30363D",
                )
            })
        return fig

    # ------------------------------------------------------------------
    # Natural-language explanation
    # ------------------------------------------------------------------

    def _explain(
        self,
        trend:      Dict,
        anomalies:  Dict,
        forecast:   Optional[pd.DataFrame],
        value_col:  str,
        periods:    int,
        model:      str,
    ) -> str:
        parts = []

        # Trend
        d = trend.get("direction", "unknown")
        r2 = trend.get("r_squared", 0)
        sig = trend.get("is_significant", False)
        chg = trend.get("total_pct_change", 0)
        parts.append(
            f"**Trend:** {value_col} shows a **{d}** trend "
            f"(R²={r2:.2f}, {'statistically significant' if sig else 'not significant'}). "
            f"Total change over the observed period: {chg:+.1f}%."
        )

        # Anomalies
        n = anomalies.get("count", 0)
        if n:
            pct = anomalies.get("pct", 0)
            parts.append(
                f"**Anomalies:** {n} anomalous point(s) detected ({pct:.1f}% of data) "
                f"using a {anomalies.get('sigma', 2.5)}σ rolling Z-score threshold."
            )
        else:
            parts.append("**Anomalies:** No significant anomalies detected.")

        # Forecast
        if forecast is not None and len(forecast) > 0:
            last_fcast = forecast["forecast"].iloc[-1]
            first_fcast = forecast["forecast"].iloc[0]
            parts.append(
                f"**Forecast ({model}):** {periods}-step ahead forecast. "
                f"Next step: **{first_fcast:.4g}**. "
                f"End of horizon: **{last_fcast:.4g}**."
            )
        else:
            parts.append("No forecast generated (trend-only analysis).")

        return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Keyword routing helpers — imported by both workflow.py and streamlit_app.py
# ---------------------------------------------------------------------------

TS_KEYWORDS = frozenset({
    "forecast", "predict", "prediction", "future", "next", "upcoming",
    "trend", "trends", "trending", "seasonality", "seasonal",
    "anomaly", "anomalies", "outlier", "outliers", "spike", "spikes",
    "unusual", "over time", "time series", "timeseries", "arima", "prophet",
})


def is_timeseries_question(question: str) -> bool:
    """Return True when the question is about forecasting, trends, or anomalies."""
    q = question.lower()
    return any(kw in q for kw in TS_KEYWORDS)


# ---------------------------------------------------------------------------
# Convenience function — called by workflow node
# ---------------------------------------------------------------------------

def run_timeseries(
    df:         pd.DataFrame,
    time_col:   str,
    value_col:  str,
    question:   str = "",
    periods:    int = 30,
    dark_mode:  bool = True,
) -> TSResult:
    """
    One-line entry point used by the workflow node.
    Infers 'task' from the question string.
    """
    q = question.lower()
    if any(w in q for w in ["forecast", "predict", "future", "next", "upcoming"]):
        task = "forecast"
    elif any(w in q for w in ["anomaly", "anomalies", "outlier", "spike", "unusual"]):
        task = "anomaly"
    else:
        task = "full"   # trend + forecast + anomaly

    tool = TimeSeriesTool(dark_mode=dark_mode)
    return tool.run(df, time_col=time_col, value_col=value_col, task=task, periods=periods)
