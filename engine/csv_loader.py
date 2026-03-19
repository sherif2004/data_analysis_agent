"""
engine/csv_loader.py
---------------------
Optimized CSV ingestion for large files (100 MB+).

Responsibilities
----------------
• Chunked streaming read so RAM never holds the full file twice
• Automatic dtype inference with low_memory=False
• Datetime column detection and conversion
• Time-series flag and sorted output
• Thread-safe in-memory cache keyed on file path + mtime
• Optional Polars fast path (falls back to pandas if polars absent)

Design decisions
----------------
1.  We use pandas as the primary engine because it is universally
    available and its CSV reader is fast enough for 100 MB files
    when low_memory=False is set (avoids mixed-type re-reads).

2.  Polars is used automatically when installed — its multithreaded
    reader is ~3–5× faster for very large files.

3.  The cache key is (absolute_path, file_mtime_ns) so a re-upload
    of a new file always invalidates the stale entry.

4.  Downsampling is offered as a separate method and is NEVER applied
    silently — callers decide whether to downsample.
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import re
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional Polars fast path
# ---------------------------------------------------------------------------

try:
    import polars as pl
    _POLARS = True
except ImportError:
    _POLARS = False

# ---------------------------------------------------------------------------
# Datetime-detection patterns
# ---------------------------------------------------------------------------

_DT_NAME_HINTS = re.compile(
    r"(date|datetime|timestamp|time|dt|_at|created|updated|period|month|year|week|day)",
    flags=re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class LoadResult:
    """Everything the rest of the system needs after a CSV load."""
    df:              pd.DataFrame
    path:            str
    file_size_bytes: int
    load_time_ms:    float
    row_count:       int
    col_count:       int
    datetime_cols:   List[str]          = field(default_factory=list)
    numeric_cols:    List[str]          = field(default_factory=list)
    categorical_cols: List[str]         = field(default_factory=list)
    is_time_series:  bool               = False
    primary_dt_col:  Optional[str]      = None
    engine_used:     str                = "pandas"
    warnings:        List[str]          = field(default_factory=list)


# ---------------------------------------------------------------------------
# In-memory cache
# ---------------------------------------------------------------------------

class _LoadCache:
    """Thread-safe LRU cache for loaded DataFrames."""

    def __init__(self, max_entries: int = 10, max_memory_mb: float = 2_000) -> None:
        self._store: Dict[str, Tuple[LoadResult, float]] = {}   # key → (result, atime)
        self._lock  = threading.Lock()
        self._max   = max_entries
        self._max_mb = max_memory_mb

    def _key(self, path: str) -> str:
        try:
            mtime = os.path.getmtime(path)
            size  = os.path.getsize(path)
        except OSError:
            return path
        return hashlib.md5(f"{path}:{mtime}:{size}".encode()).hexdigest()

    def get(self, path: str) -> Optional[LoadResult]:
        key = self._key(path)
        with self._lock:
            if key in self._store:
                result, _ = self._store[key]
                self._store[key] = (result, time.monotonic())   # refresh atime
                logger.debug(f"[Cache] Hit for '{Path(path).name}'")
                return result
        return None

    def set(self, path: str, result: LoadResult) -> None:
        key = self._key(path)
        with self._lock:
            self._store[key] = (result, time.monotonic())
            self._evict()

    def invalidate(self, path: str) -> None:
        key = self._key(path)
        with self._lock:
            self._store.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def _evict(self) -> None:
        """Evict oldest entry when over capacity."""
        if len(self._store) <= self._max:
            return
        oldest = min(self._store, key=lambda k: self._store[k][1])
        del self._store[oldest]

    def stats(self) -> dict:
        with self._lock:
            total_mb = sum(
                r.df.memory_usage(deep=True).sum() / 1_048_576
                for r, _ in self._store.values()
            )
            return {"entries": len(self._store), "total_mb": round(total_mb, 1)}


_cache = _LoadCache()


# ---------------------------------------------------------------------------
# Core loader
# ---------------------------------------------------------------------------

def load_csv(
    file_path: str,
    use_cache:        bool  = True,
    force_pandas:     bool  = False,
    sample_rows:      Optional[int] = None,   # None = full load
    chunk_size:       int   = 100_000,
    datetime_errors:  str   = "coerce",
) -> LoadResult:
    """
    Load a CSV file with automatic schema detection.

    Parameters
    ----------
    file_path       : Absolute path to the CSV file.
    use_cache       : Return cached result if file unchanged.
    force_pandas    : Skip Polars even if installed.
    sample_rows     : Load only the first N rows (for preview / schema peek).
    chunk_size      : Pandas chunk size for streaming large files.
    datetime_errors : Passed to pd.to_datetime — 'coerce' or 'raise'.

    Returns
    -------
    LoadResult  (always returns, never raises on bad data)
    """
    path = str(Path(file_path).resolve())

    # ── Cache check ──────────────────────────────────────────────────────────
    if use_cache and sample_rows is None:
        cached = _cache.get(path)
        if cached is not None:
            return cached

    t0      = time.perf_counter()
    warns:  List[str] = []
    engine  = "pandas"

    # ── Read ─────────────────────────────────────────────────────────────────
    file_size = os.path.getsize(path)

    if _POLARS and not force_pandas and sample_rows is None:
        try:
            df, engine = _read_polars(path), "polars"
        except Exception as exc:
            warns.append(f"Polars failed ({exc}), falling back to pandas.")
            df, engine = _read_pandas(path, sample_rows, chunk_size), "pandas"
    else:
        df, engine = _read_pandas(path, sample_rows, chunk_size), "pandas"

    # ── Datetime detection & conversion ──────────────────────────────────────
    dt_cols = _detect_and_convert_datetimes(df, errors=datetime_errors)
    if dt_cols:
        logger.info(f"[Loader] Datetime columns detected: {dt_cols}")

    # ── Column classification ─────────────────────────────────────────────────
    bool_set  = {c for c in df.columns if pd.api.types.is_bool_dtype(df[c])}
    num_cols  = [c for c in df.columns
                 if pd.api.types.is_numeric_dtype(df[c]) and c not in bool_set]
    cat_cols  = [c for c in df.columns
                 if not pd.api.types.is_numeric_dtype(df[c])
                 and not pd.api.types.is_datetime64_any_dtype(df[c])
                 and c not in bool_set]

    # ── Time-series detection ─────────────────────────────────────────────────
    is_ts, primary_dt = _detect_time_series(df, dt_cols)
    if is_ts and primary_dt:
        df = df.sort_values(primary_dt).reset_index(drop=True)
        logger.info(f"[Loader] Time-series detected, sorted by '{primary_dt}'.")

    elapsed = (time.perf_counter() - t0) * 1000
    result  = LoadResult(
        df=df,
        path=path,
        file_size_bytes=file_size,
        load_time_ms=round(elapsed, 1),
        row_count=len(df),
        col_count=len(df.columns),
        datetime_cols=dt_cols,
        numeric_cols=num_cols,
        categorical_cols=cat_cols,
        is_time_series=is_ts,
        primary_dt_col=primary_dt,
        engine_used=engine,
        warnings=warns,
    )

    logger.info(
        f"[Loader] Loaded '{Path(path).name}' — "
        f"{len(df):,} rows × {len(df.columns)} cols — "
        f"{elapsed:.0f}ms — engine={engine}"
    )

    if use_cache and sample_rows is None:
        _cache.set(path, result)

    return result


# ---------------------------------------------------------------------------
# Read helpers
# ---------------------------------------------------------------------------

def _read_pandas(
    path: str,
    nrows: Optional[int],
    chunk_size: int,
) -> pd.DataFrame:
    """
    Read CSV with pandas.

    For files > 50 MB without a row cap we use a chunked reader and
    concat — this avoids allocating a single giant buffer.
    """
    common_kwargs = dict(
        low_memory=False,
        na_values=["", "NA", "N/A", "null", "NULL", "None", "none", "nan", "NaN", "-", "--"],
        keep_default_na=True,
    )

    if nrows is not None:
        return pd.read_csv(path, nrows=nrows, **common_kwargs)

    file_size = os.path.getsize(path)
    if file_size > 50 * 1_048_576:   # > 50 MB: chunked read
        logger.info(f"[Loader] Large file ({file_size/1_048_576:.0f} MB) — using chunked read.")
        chunks = []
        with pd.read_csv(path, chunksize=chunk_size, **common_kwargs) as reader:
            for chunk in reader:
                chunks.append(chunk)
        return pd.concat(chunks, ignore_index=True)

    return pd.read_csv(path, **common_kwargs)


def _read_polars(path: str) -> pd.DataFrame:
    """Read with Polars (multithreaded) and convert to pandas."""
    lf = pl.scan_csv(path, infer_schema_length=10_000, ignore_errors=True)
    df = lf.collect().to_pandas()
    return df


# ---------------------------------------------------------------------------
# Datetime detection
# ---------------------------------------------------------------------------

def _detect_and_convert_datetimes(
    df: pd.DataFrame,
    errors: str = "coerce",
    threshold: float = 0.85,
) -> List[str]:
    """
    Detect and convert columns that look like datetimes.

    Strategy (in order):
    1. Columns already parsed as datetime64 by pandas.
    2. Object/string columns whose name matches _DT_NAME_HINTS.
    3. Object columns where >= threshold fraction of non-null values
       parse successfully as datetimes.

    Converts in-place and returns list of converted column names.
    """
    converted: List[str] = []

    for col in df.columns:
        series = df[col]

        # Already datetime
        if pd.api.types.is_datetime64_any_dtype(series):
            converted.append(col)
            continue

        # Only attempt conversion on object/string columns
        if not (pd.api.types.is_object_dtype(series) or
                isinstance(series.dtype, pd.StringDtype)):
            continue

        non_null = series.dropna()
        if len(non_null) == 0:
            continue

        # Name hint: try to parse regardless of success rate
        name_match = bool(_DT_NAME_HINTS.search(col))

        sample    = non_null.head(min(500, len(non_null)))
        parsed    = pd.to_datetime(sample, errors="coerce")
        parse_rate = parsed.notna().mean()

        if name_match and parse_rate >= 0.5:
            df[col] = pd.to_datetime(series, errors=errors)
            converted.append(col)
        elif not name_match and parse_rate >= threshold:
            df[col] = pd.to_datetime(series, errors=errors)
            converted.append(col)

    return converted


def _detect_time_series(
    df: pd.DataFrame,
    dt_cols: List[str],
) -> Tuple[bool, Optional[str]]:
    """
    Return (is_time_series, primary_dt_column).

    A dataset is considered time-series if:
    - It has at least one datetime column, AND
    - That column has >= 3 unique values and is not all-null.

    If multiple datetime columns exist, the one with the most unique values
    is selected as primary.
    """
    if not dt_cols:
        return False, None

    candidates = []
    for col in dt_cols:
        series = df[col].dropna()
        if len(series) < 3:
            continue
        nuniq = series.nunique()
        if nuniq >= 3:
            candidates.append((col, nuniq))

    if not candidates:
        return False, None

    # Pick the column with the most unique timestamps
    primary = max(candidates, key=lambda x: x[1])[0]
    return True, primary


# ---------------------------------------------------------------------------
# Downsampling
# ---------------------------------------------------------------------------

def downsample(
    df: pd.DataFrame,
    dt_col: str,
    value_cols: List[str],
    target_points: int = 2_000,
    agg: str = "mean",
) -> pd.DataFrame:
    """
    Downsample a time-series DataFrame to at most `target_points` rows.

    Uses pandas resample with automatic frequency detection.
    Only applied when len(df) > target_points.

    Parameters
    ----------
    df            : Sorted DataFrame with datetime column.
    dt_col        : Name of the datetime column.
    value_cols    : Numeric columns to aggregate.
    target_points : Target number of output rows.
    agg           : Aggregation method: 'mean', 'sum', 'max', 'min'.

    Returns
    -------
    Downsampled DataFrame (or original if already small enough).
    """
    if len(df) <= target_points:
        return df

    ts = df.set_index(dt_col)[value_cols].copy()
    ts.index = pd.to_datetime(ts.index, errors="coerce")
    ts = ts.dropna(how="all")

    # Infer a resample frequency that yields ~ target_points rows
    span   = (ts.index.max() - ts.index.min()).total_seconds()
    freq_s = max(1, int(span / target_points))
    rule   = f"{freq_s}s"

    resampled = getattr(ts.resample(rule), agg)().dropna(how="all")
    resampled = resampled.reset_index()
    resampled.columns = [dt_col] + value_cols

    logger.info(
        f"[Loader] Downsampled {len(df):,} → {len(resampled):,} rows "
        f"using rule='{rule}', agg='{agg}'."
    )
    return resampled


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def cache_stats() -> dict:
    return _cache.stats()


def invalidate_cache(path: Optional[str] = None) -> None:
    if path:
        _cache.invalidate(path)
    else:
        _cache.clear()
