"""
analyzer.py
-----------
Core data analysis engine for the autonomous CSV analysis agent (Phase 1).
All computation lives here. No UI logic.
"""

from __future__ import annotations

import logging
import re
import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import periodogram, find_peaks
from scipy.stats import chi2_contingency, entropy as scipy_entropy, linregress
from sklearn.linear_model import LinearRegression

warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# Limits for heavy stats (full data still used for cleaning & Streamlit charts).
_MAX_CORRELATION_ROWS = 50_000
_MAX_TS_ANALYSIS_ROWS = 100_000
_MAX_ROLLING_POINTS_OUT = 500
_MAX_CHANGEPOINT_ROWS = 30_000
_MAX_CHI_SQUARE_PAIRS = 55
_MAX_CHI_UNIQUES = 48
_HURST_MAX_POINTS = 8_192
_NORM_TEST_SAMPLE = 2_000


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# Tokens that represent missing data in raw CSVs (lowercased for comparison).
MISSING_TOKENS: frozenset[str] = frozenset(
    {"", "na", "n/a", "null", "none", "-", "--", "nan", "n.a", "nil", "?"}
)

# Regex that matches a leading currency symbol.
CURRENCY_RE: re.Pattern = re.compile(r"[$€£]")

# Canonical boolean truthy / falsy string sets (lowercased).
BOOL_TRUE: frozenset[str] = frozenset({"true", "t", "yes", "y", "1"})
BOOL_FALSE: frozenset[str] = frozenset({"false", "f", "no", "n", "0"})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_float(value: Any) -> float | None:
    """Convert a value to a plain Python float, or None if not possible."""
    try:
        v = float(value)
        return None if (np.isnan(v) or np.isinf(v)) else v
    except (TypeError, ValueError):
        return None


def _is_string_like(series: pd.Series) -> bool:
    """
    Return True if *series* holds string/text data.

    Handles both the legacy ``np.dtype('object')`` and the newer
    ``pd.StringDtype`` introduced in pandas 2.x (where CSV object columns
    are inferred as StringDtype when ``pd.options.future.infer_string=True``).
    """
    return pd.api.types.is_object_dtype(series) or isinstance(series.dtype, pd.StringDtype)


def _json_safe(obj: Any) -> Any:
    """Recursively convert numpy/pandas scalars to JSON-serialisable types."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(i) for i in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if (np.isnan(v) or np.isinf(v)) else v
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    return obj


def _decimate_list(vals: list, max_points: int) -> list:
    """Keep at most *max_points* values, evenly spaced, for JSON/plots."""
    if len(vals) <= max_points:
        return vals
    step = max(1, len(vals) // max_points)
    return vals[::step][:max_points]


# ---------------------------------------------------------------------------
# DataAnalyzer
# ---------------------------------------------------------------------------

class DataAnalyzer:
    """
    Loads, cleans, and statistically profiles any CSV dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataframe loaded from the uploaded CSV.
    """

    def __init__(self, df: pd.DataFrame) -> None:
        self.raw_df: pd.DataFrame = df.copy()
        self.df: pd.DataFrame = df.copy()
        self.cleaning_report: dict = {}
        self.result: dict = {}

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(self, rolling_window: int = 7) -> dict:
        """
        Execute the full analysis pipeline and return a structured report.

        Parameters
        ----------
        rolling_window : int
            Window size used for all rolling statistics in the time-series
            analysis (rolling mean, rolling std, rolling volatility).
            Default is 7. Must be >= 2.

        Returns
        -------
        dict
            Keys: metadata, cleaning_report, data_quality, numeric_statistics,
                  categorical_statistics, correlations, time_series_analysis.
        """
        rolling_window = max(2, int(rolling_window))
        logger.info("=== Phase 1 Analysis started ===")

        raw_meta = self._compute_metadata(self.raw_df)

        self._clean()

        clean_meta = self._compute_metadata(self.df)
        dq = self._data_quality()
        num_stats = self._numeric_statistics()
        cat_stats = self._categorical_statistics()
        corr = self._correlation_analysis()
        ts = self._time_series_analysis(rolling_window=rolling_window)

        self.result = _json_safe(
            {
                "metadata": {
                    "raw": raw_meta,
                    "cleaned": clean_meta,
                },
                "cleaning_report": self.cleaning_report,
                "data_quality": dq,
                "numeric_statistics": num_stats,
                "categorical_statistics": cat_stats,
                "correlations": corr,
                "time_series_analysis": ts,
            }
        )

        logger.info("=== Phase 1 Analysis complete ===")
        return self.result

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    def _compute_metadata(self, df: pd.DataFrame) -> dict:
        """Compute basic dataset metadata."""
        dup_pct = round(df.duplicated().sum() / max(len(df), 1) * 100, 2)
        return {
            "rows": len(df),
            "columns": len(df.columns),
            "memory_bytes": int(df.memory_usage(deep=True).sum()),
            "duplicate_percentage": dup_pct,
            "column_names": df.columns.tolist(),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        }

    # ------------------------------------------------------------------
    # STEP 2 — Data Cleaning
    # ------------------------------------------------------------------

    def _clean(self) -> None:
        """
        Execute all cleaning stages in order and populate self.cleaning_report.
        """
        logger.info("--- Cleaning stage started ---")
        report: dict = {
            "duplicates_removed": 0,
            "token_replacements": {},
            "imputed_columns": {},
            "type_conversions": {},
            "flagged_columns": [],
            "missing_summary": {},
        }

        # Stage 0: Sentinel token → NaN (must run first, before type detection)
        self._replace_missing_tokens(report)

        # Stage A: Type correction (must come before imputation)
        self._correct_types(report)

        # Stage B: Duplicates
        before = len(self.df)
        self.df = self.df.drop_duplicates()
        removed = before - len(self.df)
        report["duplicates_removed"] = removed
        logger.info(f"Duplicates removed: {removed}")

        # Stage C: Missing values
        report["missing_summary"] = self._missing_summary()
        self._impute_missing(report)

        # Stage D: Column quality flags
        self._flag_columns(report)

        self.cleaning_report = report
        logger.info("--- Cleaning stage complete ---")

    # ------------------------------------------------------------------

    def _replace_missing_tokens(self, report: dict) -> None:
        """
        Stage 0 — Scan every object column and replace sentinel strings that
        represent missingness (MISSING_TOKENS) with ``np.nan``.

        Only object-dtype columns are touched; numeric/datetime columns are
        left alone so their own coercion paths handle NaN natively.

        Logs per-column replacement counts into report['token_replacements'].
        """
        replacements: dict[str, int] = {}

        for col in self.df.columns:
            if not _is_string_like(self.df[col]):
                continue

            # Normalise to lowercase strings for comparison, keep original index
            lowered = self.df[col].astype(str).str.strip().str.lower()
            mask = lowered.isin(MISSING_TOKENS)
            n_replaced = int(mask.sum())

            if n_replaced > 0:
                # Cast to object first so np.nan can be assigned into StringDtype cols
                self.df[col] = self.df[col].astype(object)
                self.df.loc[mask, col] = np.nan
                replacements[col] = n_replaced
                logger.info(
                    f"  [{col}] replaced {n_replaced} sentinel token(s) → NaN"
                )

        report["token_replacements"] = replacements

    # ------------------------------------------------------------------

    def _correct_types(self, report: dict) -> None:
        """
        Attempt type inference for every object column in this order:

        1. **Boolean** — if all non-null values map to BOOL_TRUE / BOOL_FALSE,
           convert to ``bool`` (stored as ``boolean`` nullable dtype).
        2. **Currency → numeric** — strip leading ``$``, ``€``, ``£`` then
           attempt ``pd.to_numeric``.  Accepts column if ≥ 80 % parse cleanly.
        3. **Numeric** — plain ``pd.to_numeric`` coercion (≥ 80 % threshold).
        4. **Datetime** — ``pd.to_datetime`` inference (≥ 80 % threshold).
        5. **Categorical** — strip whitespace + lowercase (always applied to
           remaining object columns).

        All conversions are logged into report['type_conversions'].
        """
        conversions: dict[str, str] = {}

        for col in self.df.columns:
            if not _is_string_like(self.df[col]):
                continue

            # Work on a lowercased, stripped view for comparisons
            lowered = self.df[col].dropna().astype(str).str.strip().str.lower()
            non_null_orig = int(self.df[col].notna().sum())

            # ── 1. Boolean detection ─────────────────────────────────────────
            if non_null_orig > 0:
                all_tokens = set(lowered.unique())
                bool_vocab = BOOL_TRUE | BOOL_FALSE
                if all_tokens and all_tokens.issubset(bool_vocab):
                    bool_map = {**{t: True for t in BOOL_TRUE}, **{t: False for t in BOOL_FALSE}}
                    self.df[col] = (
                        self.df[col]
                        .astype(str)
                        .str.strip()
                        .str.lower()
                        .map(bool_map)
                        .astype("boolean")           # nullable boolean preserves NaN
                    )
                    conversions[col] = "object → boolean (nullable)"
                    logger.info(f"  [{col}] converted object → boolean")
                    continue

            # ── 2. Currency → numeric ────────────────────────────────────────
            if non_null_orig > 0:
                stripped = self.df[col].astype(str).str.strip()
                has_currency = stripped.str.contains(CURRENCY_RE, regex=True, na=False).any()
                if has_currency:
                    cleaned = stripped.str.replace(CURRENCY_RE, "", regex=True).str.replace(",", "", regex=False)
                    converted = pd.to_numeric(cleaned, errors="coerce")
                    non_null_conv = int(converted.notna().sum())
                    if non_null_conv / non_null_orig >= 0.8:
                        self.df[col] = converted
                        symbol = CURRENCY_RE.search(stripped.dropna().iloc[0]).group() if not stripped.dropna().empty else "?"
                        conversions[col] = f"object → numeric (currency strip '{symbol}')"
                        logger.info(f"  [{col}] stripped currency symbol → numeric")
                        continue

            # ── 3. Plain numeric coercion ────────────────────────────────────
            if non_null_orig > 0:
                converted = pd.to_numeric(self.df[col], errors="coerce")
                non_null_conv = int(converted.notna().sum())
                if non_null_conv / non_null_orig >= 0.8:
                    self.df[col] = converted
                    conversions[col] = "object → numeric (float64)"
                    logger.info(f"  [{col}] converted object → numeric")
                    continue

            # ── 4. Datetime parsing ──────────────────────────────────────────
            try:
                dt_col = pd.to_datetime(self.df[col], infer_datetime_format=True, errors="coerce")
                non_null_dt = int(dt_col.notna().sum())
                if non_null_orig > 0 and (non_null_dt / non_null_orig) >= 0.8:
                    self.df[col] = dt_col
                    conversions[col] = "object → datetime64"
                    logger.info(f"  [{col}] converted object → datetime")
                    continue
            except Exception:
                pass

            # ── 5. Categorical normalisation (fallback) ──────────────────────
            # Apply strip/lower ONLY to non-null cells.
            # Using astype(str) on the whole column converts pd.NA / np.nan to
            # the literal strings "<NA>" or "nan" on some pandas builds, which
            # makes isna() return False and silently kills the NaN so imputation
            # never fires.
            not_null = self.df[col].notna()
            self.df.loc[not_null, col] = (
                self.df.loc[not_null, col]
                .astype(str)
                .str.strip()
                .str.lower()
            )
            conversions[col] = "object → normalised categorical (strip/lower)"
            logger.info(f"  [{col}] normalised categorical text")

        report["type_conversions"] = conversions

    # ------------------------------------------------------------------

    def _missing_summary(self) -> dict:
        """Return per-column missing count and percentage."""
        total = len(self.df)
        summary = {}
        for col in self.df.columns:
            n_missing = int(self.df[col].isna().sum())
            pct = round(n_missing / max(total, 1) * 100, 2)
            summary[col] = {"missing_count": n_missing, "missing_pct": pct}
        return summary

    # ------------------------------------------------------------------

    def _impute_missing(self, report: dict) -> None:
        """
        Apply per-column imputation strategy and log decisions.

        Rules
        -----
        Numeric   : fill NaN with the column **mean**.
                    Columns with > 40 % missing are flagged and skipped.
        Categorical / boolean : fill NaN with the column **mode** (most
                    frequent value).  If the mode cannot be determined
                    (empty column) fall back to the string ``"unknown"``.
        Datetime  : drop rows where the datetime is missing/invalid.
        """
        imputed: dict[str, str] = {}
        total = len(self.df)

        for col in self.df.columns:
            n_missing = int(self.df[col].isna().sum())
            if n_missing == 0:
                continue

            pct_missing = n_missing / max(total, 1)

            # ── Numeric → mean ───────────────────────────────────────────────
            if pd.api.types.is_numeric_dtype(self.df[col]) and not (
                pd.api.types.is_bool_dtype(self.df[col])
                or isinstance(self.df[col].dtype, pd.BooleanDtype)
            ):
                if pct_missing > 0.40:
                    imputed[col] = f"FLAGGED — {pct_missing*100:.1f}% missing, not imputed"
                    logger.warning(f"  [{col}] >40% missing — flagged, not imputed")
                    if col not in report["flagged_columns"]:
                        report["flagged_columns"].append(col)
                else:
                    fill = self.df[col].mean()
                    self.df[col] = self.df[col].fillna(fill)
                    imputed[col] = f"mean ({fill:.4g})"
                    logger.info(f"  [{col}] imputed with mean = {fill:.4g}")

            # ── Datetime → drop rows ─────────────────────────────────────────
            elif pd.api.types.is_datetime64_any_dtype(self.df[col]):
                before_len = len(self.df)
                self.df = self.df.dropna(subset=[col])
                dropped = before_len - len(self.df)
                imputed[col] = f"datetime — dropped {dropped} rows with invalid/missing dates"
                logger.info(f"  [{col}] dropped {dropped} rows with missing datetime")

            # ── Categorical / boolean → mode ─────────────────────────────────
            else:
                mode_series = self.df[col].mode(dropna=True)
                if len(mode_series) > 0:
                    # Cast to plain str so fillna works regardless of whether
                    # the column is object, StringDtype, or BooleanDtype.
                    fill = str(mode_series.iloc[0])
                    # Primary fill
                    self.df[col] = self.df[col].fillna(fill)
                    # Hard fallback: .where() catches any NA that fillna missed
                    # due to dtype mismatches (pd.NA vs np.nan)
                    still_null = self.df[col].isna()
                    if still_null.any():
                        self.df[col] = self.df[col].where(~still_null, other=fill)
                    imputed[col] = f"mode ('{fill}')"
                    logger.info(f"  [{col}] imputed with mode = '{fill}'")
                else:
                    # Edge case: column is entirely NaN
                    self.df[col] = self.df[col].fillna("unknown")
                    imputed[col] = "mode fallback → 'unknown' (no non-null values)"
                    logger.warning(f"  [{col}] no non-null values — filled with 'unknown'")

        report["imputed_columns"] = imputed

    # ------------------------------------------------------------------

    def _flag_columns(self, report: dict) -> None:
        """
        Detect and flag constant, near-zero variance, and high-cardinality columns.
        Does NOT drop any columns.
        """
        flags: list[dict] = []

        for col in self.df.columns:
            col_flags: list[str] = []

            if pd.api.types.is_numeric_dtype(self.df[col]):
                unique_vals = self.df[col].nunique()
                if unique_vals == 1:
                    col_flags.append("constant")
                else:
                    std = self.df[col].std()
                    mean = abs(self.df[col].mean())
                    cv = std / mean if mean != 0 else np.inf
                    if cv < 0.01:
                        col_flags.append("near-zero-variance")

            elif self.df[col].dtype == object or str(self.df[col].dtype) == "category":
                n_unique = self.df[col].nunique()
                if n_unique == 1:
                    col_flags.append("constant")
                elif n_unique / max(len(self.df), 1) > 0.9:
                    col_flags.append("high-cardinality")

            if col_flags:
                entry = {"column": col, "flags": col_flags}
                flags.append(entry)
                if col not in report["flagged_columns"]:
                    report["flagged_columns"].append(col)
                logger.info(f"  [{col}] quality flags: {col_flags}")

        report["column_quality_flags"] = flags

    # ------------------------------------------------------------------
    # Column-type selectors (single source of truth)
    # ------------------------------------------------------------------

    def _bool_cols(self) -> list[str]:
        """Columns with boolean dtype (nullable or plain)."""
        return [
            c for c in self.df.columns
            if pd.api.types.is_bool_dtype(self.df[c])
            or isinstance(self.df[c].dtype, pd.BooleanDtype)
        ]

    def _numeric_cols(self) -> list[str]:
        """Numeric columns, explicitly excluding booleans."""
        bool_set = set(self._bool_cols())
        return [
            c for c in self.df.columns
            if pd.api.types.is_numeric_dtype(self.df[c]) and c not in bool_set
        ]

    def _categorical_cols(self) -> list[str]:
        """Non-numeric, non-datetime, non-boolean text columns."""
        exclude = set(self._bool_cols())
        return [
            c for c in self.df.columns
            if not pd.api.types.is_numeric_dtype(self.df[c])
            and not pd.api.types.is_datetime64_any_dtype(self.df[c])
            and c not in exclude
        ]

    def _datetime_cols(self) -> list[str]:
        return [c for c in self.df.columns if pd.api.types.is_datetime64_any_dtype(self.df[c])]

    # ------------------------------------------------------------------
    # Time-series helpers (private, no UI logic)
    # ------------------------------------------------------------------

    @staticmethod
    def _ts_granularity(dt_series: pd.Series) -> str:
        """
        Infer the dominant time granularity from the median gap between
        consecutive timestamps.

        Returns one of: ``'sub-hourly'``, ``'hourly'``, ``'daily'``,
        ``'weekly'``, ``'monthly'``, ``'yearly'``, ``'irregular'``.
        """
        sorted_ts = dt_series.dropna().sort_values()
        if len(sorted_ts) < 2:
            return "irregular"
        deltas = sorted_ts.diff().dropna()
        median_delta = deltas.median()
        seconds = median_delta.total_seconds()

        if seconds < 3600:
            return "sub-hourly"
        if seconds < 86_400:
            return "hourly"
        if seconds < 7 * 86_400:
            return "daily"
        if seconds < 32 * 86_400:
            return "weekly"
        if seconds < 366 * 86_400:
            return "monthly"
        return "yearly"

    @staticmethod
    def _hurst_exponent(series: np.ndarray) -> float | None:
        """
        Estimate the Hurst exponent via the Rescaled Range (R/S) method.

        H < 0.5  → mean-reverting (anti-persistent)
        H ≈ 0.5  → random walk (no memory)
        H > 0.5  → trending (persistent)

        Returns None when the series is too short (< 20 observations).
        """
        n = len(series)
        if n < 20:
            return None
        try:
            lags = range(2, min(n // 2, 100))
            rs_vals = []
            for lag in lags:
                chunks = [series[i: i + lag] for i in range(0, n - lag, lag)]
                rs_chunk = []
                for chunk in chunks:
                    mean_c = np.mean(chunk)
                    deviation = np.cumsum(chunk - mean_c)
                    r = np.max(deviation) - np.min(deviation)
                    s = np.std(chunk, ddof=1)
                    if s > 0:
                        rs_chunk.append(r / s)
                if rs_chunk:
                    rs_vals.append(np.mean(rs_chunk))

            if len(rs_vals) < 2:
                return None
            log_lags = np.log(list(range(2, 2 + len(rs_vals))))
            log_rs = np.log(rs_vals)
            slope, *_ = linregress(log_lags, log_rs)
            return _safe_float(float(slope))
        except Exception:
            return None

    @staticmethod
    def _pacf_yule_walker(series: np.ndarray, n_lags: int = 20) -> list[float]:
        """
        Compute Partial Autocorrelation Function via Yule-Walker equations.

        Returns a list of PACF values for lags 1 … n_lags.
        Values for lags where the system is ill-conditioned are set to 0.
        """
        n = len(series)
        n_lags = min(n_lags, n // 2)
        x = series - series.mean()
        # Full autocorrelation vector r[0..n_lags]
        acf_full = np.array(
            [np.dot(x[: n - k], x[k:]) / (np.dot(x, x) + 1e-12) for k in range(n_lags + 1)]
        )
        pacf_vals: list[float] = []
        for k in range(1, n_lags + 1):
            R = np.array([[acf_full[abs(i - j)] for j in range(k)] for i in range(k)])
            r = acf_full[1: k + 1]
            try:
                phi = np.linalg.solve(R, r)
                pacf_vals.append(float(phi[-1]))
            except np.linalg.LinAlgError:
                pacf_vals.append(0.0)
        return pacf_vals

    @staticmethod
    def _detect_change_points(series: np.ndarray, min_size: int = 10) -> list[int]:
        """
        CUSUM-based change-point detection on the **detrended** series.

        Linear trend is removed first so trending datasets do not suppress
        structural breaks.  Returns indices where the between-segment
        variance z-score exceeds 1.5 (≈ 93rd percentile).
        Returns at most 5 change points.
        """
        n = len(series)
        if n < min_size * 2:
            return []

        # Detrend via linear regression residuals
        try:
            t = np.arange(n, dtype=float)
            slope, intercept, *_ = linregress(t, series)
            residuals = series - (slope * t + intercept)
        except Exception:
            residuals = series.copy()

        total_var = np.var(residuals)
        if total_var == 0:
            return []

        scores = []
        for i in range(min_size, n - min_size):
            left, right = residuals[:i], residuals[i:]
            within = (np.var(left) * len(left) + np.var(right) * len(right)) / n
            between = total_var - within
            scores.append((i, between / (total_var + 1e-12)))

        if not scores:
            return []

        score_arr = np.array([s[1] for s in scores])
        mean_s, std_s = np.mean(score_arr), np.std(score_arr)
        if std_s == 0:
            return []

        z_scores = (score_arr - mean_s) / std_s
        peaks, _ = find_peaks(z_scores, height=1.5, distance=min_size)
        change_points = sorted(
            [scores[p][0] for p in peaks],
            key=lambda i: scores[i - min_size][1],
            reverse=True,
        )
        return change_points[:5]

    @staticmethod
    def _dominant_seasonality(series: np.ndarray, fs: float = 1.0) -> dict:
        """
        Use a periodogram (FFT-based) to find the dominant seasonal period.

        Parameters
        ----------
        series : array of values (evenly spaced assumed)
        fs     : sampling frequency (cycles per observation), default 1.0

        Returns
        -------
        dict with keys: ``dominant_period_obs``, ``dominant_frequency``,
        ``spectral_strength`` (fraction of total power at dominant freq).
        Returns ``None`` values when the series is too short (< 8).
        """
        if len(series) < 8:
            return {"dominant_period_obs": None, "dominant_frequency": None, "spectral_strength": None}

        try:
            freqs, power = periodogram(series - np.mean(series), fs=fs)
            # Ignore the DC component (freq=0)
            if len(freqs) < 2:
                return {"dominant_period_obs": None, "dominant_frequency": None, "spectral_strength": None}
            freqs, power = freqs[1:], power[1:]
            idx = int(np.argmax(power))
            dom_freq = float(freqs[idx])
            dom_period = round(1.0 / dom_freq) if dom_freq > 0 else None
            strength = float(power[idx] / (np.sum(power) + 1e-12))
            return {
                "dominant_period_obs": dom_period,
                "dominant_frequency": round(dom_freq, 6),
                "spectral_strength": round(strength, 4),
            }
        except Exception:
            return {"dominant_period_obs": None, "dominant_frequency": None, "spectral_strength": None}

    @staticmethod
    def _period_stats(ts_df: pd.DataFrame, dt_col: str, val_col: str) -> dict:
        """
        Compute mean/std aggregations grouped by calendar period.

        Only groups that have >= 2 observations are included.
        Groups returned: by_year, by_month, by_dayofweek (when enough data).
        """
        result: dict = {}
        dt = ts_df[dt_col]
        val = ts_df[val_col]

        for period, key in [
            (dt.dt.year,        "by_year"),
            (dt.dt.month,       "by_month"),
            (dt.dt.dayofweek,   "by_dayofweek"),
        ]:
            grp = val.groupby(period)
            summary = {}
            for name, g in grp:
                if len(g) >= 2:
                    summary[str(name)] = {
                        "mean": _safe_float(float(g.mean())),
                        "std":  _safe_float(float(g.std())),
                        "count": int(len(g)),
                    }
            if summary:
                result[key] = summary

        return result

    # ------------------------------------------------------------------
    # STEP 3 — Statistical Intelligence
    # ------------------------------------------------------------------

    def _data_quality(self) -> dict:
        """High-level data quality summary after cleaning."""
        total_cells = self.df.shape[0] * self.df.shape[1]
        missing_cells = int(self.df.isna().sum().sum())
        return {
            "total_cells": total_cells,
            "missing_cells": missing_cells,
            "completeness_pct": round((1 - missing_cells / max(total_cells, 1)) * 100, 2),
            "numeric_columns": self._numeric_cols(),
            "boolean_columns": self._bool_cols(),
            "categorical_columns": self._categorical_cols(),
            "datetime_columns": self._datetime_cols(),
        }

    # ------------------------------------------------------------------

    def _numeric_statistics(self) -> dict[str, dict]:
        """
        Compute full statistical profile for every numeric column.
        """
        result: dict[str, dict] = {}
        num_cols = self._numeric_cols()

        for col in num_cols:
            series = self.df[col].dropna()
            if len(series) < 2:
                result[col] = {"error": "insufficient data"}
                continue

            q1 = float(np.percentile(series, 25))
            q3 = float(np.percentile(series, 75))
            iqr = q3 - q1
            mean_val = float(series.mean())
            std_val = float(series.std())

            # Outlier %
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            outlier_pct = round(float(((series < lower) | (series > upper)).sum()) / len(series) * 100, 2)

            # Normality test (subsample Shapiro — full series is slow on wide tails)
            if len(series) <= 5000:
                try:
                    s_sub = (
                        series
                        if len(series) <= _NORM_TEST_SAMPLE
                        else series.sample(_NORM_TEST_SAMPLE, random_state=0)
                    )
                    stat, p_norm = stats.shapiro(s_sub)
                    norm_test = {"test": "shapiro-wilk", "statistic": float(stat), "p_value": float(p_norm)}
                except Exception:
                    norm_test = {"test": "shapiro-wilk", "error": "failed"}
            else:
                try:
                    s_nt = (
                        series
                        if len(series) <= _MAX_CORRELATION_ROWS
                        else series.sample(_MAX_CORRELATION_ROWS, random_state=0)
                    )
                    stat, p_norm = stats.normaltest(s_nt)
                    norm_test = {"test": "dagostino-pearson", "statistic": float(stat), "p_value": float(p_norm)}
                except Exception:
                    norm_test = {"test": "dagostino-pearson", "error": "failed"}

            # Lag-1 autocorrelation
            try:
                autocorr = _safe_float(series.autocorr(lag=1))
            except Exception:
                autocorr = None

            result[col] = {
                "count": int(len(series)),
                "mean": _safe_float(mean_val),
                "median": _safe_float(float(series.median())),
                "std": _safe_float(std_val),
                "variance": _safe_float(float(series.var())),
                "min": _safe_float(float(series.min())),
                "max": _safe_float(float(series.max())),
                "range": _safe_float(float(series.max() - series.min())),
                "q1": _safe_float(q1),
                "q3": _safe_float(q3),
                "iqr": _safe_float(iqr),
                "coefficient_of_variation": _safe_float(std_val / abs(mean_val)) if mean_val != 0 else None,
                "mad": _safe_float(float(np.median(np.abs(series - series.median())))),
                "skewness": _safe_float(float(series.skew())),
                "kurtosis": _safe_float(float(series.kurtosis())),
                "normality_test": norm_test,
                "outlier_pct_iqr": outlier_pct,
                "lag1_autocorrelation": autocorr,
            }

        return result

    # ------------------------------------------------------------------

    def _categorical_statistics(self) -> dict[str, dict]:
        """
        Compute profile for every non-numeric, non-datetime column.
        """
        result: dict[str, dict] = {}
        cat_cols = self._categorical_cols()

        for col in cat_cols:
            series = self.df[col].dropna().astype(str)
            if len(series) == 0:
                result[col] = {"error": "no data"}
                continue

            vc = series.value_counts()
            top5 = vc.head(5)
            top5_info = [
                {
                    "category": str(k),
                    "count": int(v),
                    "pct": round(v / len(series) * 100, 2),
                }
                for k, v in top5.items()
            ]

            # Entropy
            probs = vc / vc.sum()
            ent = _safe_float(float(scipy_entropy(probs)))

            result[col] = {
                "count": int(len(series)),
                "unique": int(series.nunique()),
                "top_5": top5_info,
                "entropy": ent,
            }

        return result

    # ------------------------------------------------------------------

    def _correlation_analysis(self) -> dict:
        """
        Pearson & Spearman correlation matrices, strong pairs, chi-square for categoricals.
        """
        num_cols = self._numeric_cols()
        cat_cols = self._categorical_cols()

        result: dict = {
            "pearson": {},
            "spearman": {},
            "strong_pairs": [],
            "chi_square": [],
        }

        if len(num_cols) >= 2:
            num_df = self.df[num_cols].dropna()
            if len(num_df) > _MAX_CORRELATION_ROWS:
                num_df = num_df.sample(_MAX_CORRELATION_ROWS, random_state=42)

            # Pearson
            pearson = num_df.corr(method="pearson")
            result["pearson"] = pearson.round(4).to_dict()

            # Spearman
            spearman = num_df.corr(method="spearman")
            result["spearman"] = spearman.round(4).to_dict()

            # Strong pairs (|r| > 0.7, upper triangle)
            strong: list[dict] = []
            cols = pearson.columns.tolist()
            for i in range(len(cols)):
                for j in range(i + 1, len(cols)):
                    r = pearson.iloc[i, j]
                    if abs(r) > 0.7:
                        strong.append(
                            {
                                "col_a": cols[i],
                                "col_b": cols[j],
                                "pearson_r": round(float(r), 4),
                                "spearman_r": round(float(spearman.iloc[i, j]), 4),
                            }
                        )
            result["strong_pairs"] = strong

        # Chi-square for categorical pairs (skip huge tables; cap pair count)
        chi_results: list[dict] = []
        for i in range(len(cat_cols)):
            if len(chi_results) >= _MAX_CHI_SQUARE_PAIRS:
                break
            for j in range(i + 1, len(cat_cols)):
                if len(chi_results) >= _MAX_CHI_SQUARE_PAIRS:
                    break
                col_a, col_b = cat_cols[i], cat_cols[j]
                try:
                    if (
                        self.df[col_a].nunique() > _MAX_CHI_UNIQUES
                        or self.df[col_b].nunique() > _MAX_CHI_UNIQUES
                    ):
                        continue
                    ct = pd.crosstab(self.df[col_a], self.df[col_b])
                    if ct.shape[0] < 2 or ct.shape[1] < 2:
                        continue
                    if ct.size > 2_500:  # avoid pathological sparse wide tables
                        continue
                    chi2, p, dof, _ = chi2_contingency(ct)
                    chi_results.append(
                        {
                            "col_a": col_a,
                            "col_b": col_b,
                            "chi2": round(float(chi2), 4),
                            "p_value": round(float(p), 6),
                            "dof": int(dof),
                        }
                    )
                except Exception:
                    continue

        result["chi_square"] = chi_results
        return result

    # ------------------------------------------------------------------

    def _time_series_analysis(self, rolling_window: int = 7) -> dict:
        """
        Full time-series analysis on the first detected datetime column.

        Parameters
        ----------
        rolling_window : int
            Window size for rolling mean, rolling std, and rolling volatility.
            Passed through from ``run(rolling_window=...)``.

        Computed per numeric column
        ---------------------------
        trend           : slope (per day), intercept, R², p-value, direction
        rolling         : mean, std, min, max using ``rolling_window``
        stationarity    : Hurst exponent + interpretation, variance ratio
        autocorrelation : ACF values for lags 1–20 + 95 % confidence bounds
        pacf            : PACF values for lags 1–20 (Yule-Walker)
        seasonality     : dominant period & spectral strength (FFT periodogram)
        volatility      : pct-change returns stats + rolling volatility
        change_points   : up to 5 structural break indices (CUSUM)
        period_stats    : mean/std grouped by year / month / day-of-week
        """
        dt_cols = self._datetime_cols()
        if not dt_cols:
            return {"available": False}

        dt_col = dt_cols[0]
        num_cols = self._numeric_cols()

        ts_df = (
            self.df[[dt_col] + num_cols]
            .dropna(subset=[dt_col])
            .sort_values(dt_col)
            .reset_index(drop=True)
        )

        if len(ts_df) > _MAX_TS_ANALYSIS_ROWS:
            step = max(1, len(ts_df) // _MAX_TS_ANALYSIS_ROWS)
            ts_df = ts_df.iloc[::step].copy().reset_index(drop=True)

        if len(ts_df) < 2:
            return {"available": False, "reason": "fewer than 2 valid timestamps"}

        min_date = ts_df[dt_col].min()
        max_date = ts_df[dt_col].max()
        span_days = int((max_date - min_date).days)

        # Detect gaps (timestamps expected vs present)
        granularity = self._ts_granularity(ts_df[dt_col])
        freq_map = {"daily": "D", "weekly": "W", "monthly": "MS", "hourly": "h"}
        expected_freq = freq_map.get(granularity)
        missing_timestamps = 0
        if expected_freq:
            try:
                expected_idx = pd.date_range(min_date, max_date, freq=expected_freq)
                actual_idx = pd.DatetimeIndex(ts_df[dt_col].values)
                missing_timestamps = int(len(expected_idx) - len(actual_idx.intersection(expected_idx)))
            except Exception:
                missing_timestamps = 0

        result: dict = {
            "available": True,
            "datetime_column": dt_col,
            "granularity": granularity,
            "rolling_window": rolling_window,
            "min_date": min_date.isoformat(),
            "max_date": max_date.isoformat(),
            "time_span": {
                "days":   span_days,
                "weeks":  round(span_days / 7, 2),
                "months": round(span_days / 30.44, 2),
                "years":  round(span_days / 365.25, 2),
            },
            "n_observations": int(len(ts_df)),
            "missing_timestamps": missing_timestamps,
            "numeric_trends": {},
        }

        for col in num_cols:
            col_series = ts_df[col].dropna()
            if len(col_series) < 3:
                result["numeric_trends"][col] = {"error": "insufficient data (< 3 non-null)"}
                continue

            idx = col_series.index
            y = col_series.values.astype(float)

            # ── Ordinal timestamps aligned to this column's valid rows ────────
            x_ord = (
                ts_df.loc[idx, dt_col]
                .map(pd.Timestamp.toordinal)
                .values
                .astype(float)
            )
            x_norm = x_ord - x_ord[0]   # start from 0 for numerical stability

            # ── Trend (linear regression) ─────────────────────────────────────
            try:
                lr = linregress(x_norm, y)
                slope_per_day   = _safe_float(float(lr.slope))
                intercept       = _safe_float(float(lr.intercept))
                r_squared       = _safe_float(float(lr.rvalue ** 2))
                p_value_trend   = _safe_float(float(lr.pvalue))
                if slope_per_day is None or abs(slope_per_day) < 1e-10:
                    direction = "flat"
                elif slope_per_day > 0:
                    direction = "upward"
                else:
                    direction = "downward"
            except Exception:
                slope_per_day = intercept = r_squared = p_value_trend = None
                direction = "unknown"

            # ── Rolling statistics ────────────────────────────────────────────
            s = col_series.reset_index(drop=True)
            w = min(rolling_window, len(s))

            def _roll_list(s: pd.Series, fn: str) -> list:
                raw = getattr(s.rolling(window=w, min_periods=1), fn)().round(4).tolist()
                return _decimate_list(raw, _MAX_ROLLING_POINTS_OUT)

            rolling_stats = {
                "window": w,
                "mean":   _roll_list(s, "mean"),
                "std":    _roll_list(s, "std"),
                "min":    _roll_list(s, "min"),
                "max":    _roll_list(s, "max"),
            }

            # ── Stationarity: Hurst exponent + Variance Ratio ─────────────────
            if len(y) <= _HURST_MAX_POINTS:
                y_hurst = y.astype(float)
            else:
                _st = max(1, int(np.ceil(len(y) / _HURST_MAX_POINTS)))
                y_hurst = y[::_st].astype(float)
            hurst = self._hurst_exponent(y_hurst)
            if hurst is not None:
                if hurst < 0.45:
                    hurst_interp = "mean-reverting"
                elif hurst > 0.55:
                    hurst_interp = "trending"
                else:
                    hurst_interp = "random-walk"
            else:
                hurst_interp = None

            # Variance Ratio (Lo-MacKinlay): VR ≈ 1 → random walk
            try:
                diff1 = np.diff(y)
                diff2 = y[2:] - y[:-2]
                vr = (np.var(diff2, ddof=1) / (2 * np.var(diff1, ddof=1))) if np.var(diff1) > 0 else None
            except Exception:
                vr = None

            stationarity = {
                "hurst_exponent":   hurst,
                "hurst_interpretation": hurst_interp,
                "variance_ratio":   _safe_float(float(vr)) if vr is not None else None,
                "variance_ratio_interpretation": (
                    "random-walk" if vr is not None and 0.8 < vr < 1.2
                    else ("trending" if vr is not None and vr >= 1.2 else
                          ("mean-reverting" if vr is not None else None))
                ),
            }

            # ── Autocorrelation (ACF) ─────────────────────────────────────────
            n_acf_lags = min(20, len(y) // 2)
            try:
                y_demeaned = y - np.mean(y)
                var_y = np.dot(y_demeaned, y_demeaned)
                acf_vals = [
                    _safe_float(float(np.dot(y_demeaned[: len(y) - k], y_demeaned[k:]) / (var_y + 1e-12)))
                    for k in range(1, n_acf_lags + 1)
                ]
                conf_bound = round(1.96 / (len(y) ** 0.5), 4)   # 95 % Bartlett
            except Exception:
                acf_vals = []
                conf_bound = None

            autocorrelation = {
                "lags":         list(range(1, len(acf_vals) + 1)),
                "acf_values":   acf_vals,
                "confidence_bound_95": conf_bound,
                "significant_lags": (
                    [i + 1 for i, v in enumerate(acf_vals) if v is not None and abs(v) > (conf_bound or 0)]
                    if conf_bound else []
                ),
            }

            # ── PACF (Yule-Walker) ────────────────────────────────────────────
            pacf_lags = min(20, len(y) // 2)
            try:
                pacf_vals = self._pacf_yule_walker(y, n_lags=pacf_lags)
            except Exception:
                pacf_vals = []

            pacf = {
                "lags":       list(range(1, len(pacf_vals) + 1)),
                "pacf_values": [_safe_float(v) for v in pacf_vals],
            }

            # ── Seasonality (FFT periodogram) ─────────────────────────────────
            seasonality = self._dominant_seasonality(y)

            # ── Volatility ────────────────────────────────────────────────────
            try:
                pct_change = pd.Series(y).pct_change().dropna()
                vol_rolling = _decimate_list(
                    pct_change.rolling(window=w, min_periods=1).std().round(6).tolist(),
                    _MAX_ROLLING_POINTS_OUT,
                )
                volatility = {
                    "returns_mean":     _safe_float(float(pct_change.mean())),
                    "returns_std":      _safe_float(float(pct_change.std())),
                    "returns_min":      _safe_float(float(pct_change.min())),
                    "returns_max":      _safe_float(float(pct_change.max())),
                    "rolling_volatility": vol_rolling,
                }
            except Exception:
                volatility = {}

            # ── Change points (O(n) scan — subsample long series) ────────────
            if len(y) <= _MAX_CHANGEPOINT_ROWS:
                y_cp = y.astype(float)
            else:
                _st = max(1, int(np.ceil(len(y) / _MAX_CHANGEPOINT_ROWS)))
                y_cp = y[::_st].astype(float)
            change_points = self._detect_change_points(y_cp)

            # ── Period stats ──────────────────────────────────────────────────
            col_ts_df = ts_df.loc[idx, [dt_col, col]].copy()
            col_ts_df.columns = [dt_col, col]
            period_stats = self._period_stats(col_ts_df, dt_col, col)

            result["numeric_trends"][col] = {
                "trend": {
                    "slope_per_day": slope_per_day,
                    "intercept":     intercept,
                    "r_squared":     r_squared,
                    "p_value":       p_value_trend,
                    "direction":     direction,
                },
                "rolling":          rolling_stats,
                "stationarity":     stationarity,
                "autocorrelation":  autocorrelation,
                "pacf":             pacf,
                "seasonality":      seasonality,
                "volatility":       volatility,
                "change_points":    change_points,
                "period_stats":     period_stats,
            }

        return result

    # ------------------------------------------------------------------
    # Convenience accessors (for Streamlit)
    # ------------------------------------------------------------------

    @property
    def cleaned_df(self) -> pd.DataFrame:
        """The cleaned dataframe."""
        return self.df

    def get_numeric_columns(self) -> list[str]:
        """Return list of numeric (non-boolean) column names in cleaned df."""
        return self._numeric_cols()

    def get_categorical_columns(self) -> list[str]:
        """Return list of categorical column names in cleaned df."""
        return self._categorical_cols()

    def get_datetime_columns(self) -> list[str]:
        """Return list of datetime column names in cleaned df."""
        return self._datetime_cols()
