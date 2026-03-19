"""
memory/cache.py
---------------
Query result cache using SQL hash as the key.

Architecture note:
    Caching is implemented as an in-memory LRU cache with optional
    disk persistence.  This prevents redundant DuckDB scans for the
    same query during a session, which is especially valuable for
    time-series aggregations on large CSV files.
"""

from __future__ import annotations

import hashlib
import json
import logging
import pickle
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional

import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Cache entry
# ---------------------------------------------------------------------------

class CacheEntry:
    def __init__(self, df: pd.DataFrame, sql: str, created_at: Optional[float] = None) -> None:
        self.df = df
        self.sql = sql
        self.created_at = created_at or time.time()
        self.hit_count = 0

    def is_expired(self, ttl_seconds: float) -> bool:
        return (time.time() - self.created_at) > ttl_seconds


# ---------------------------------------------------------------------------
# QueryCache
# ---------------------------------------------------------------------------

class QueryCache:
    """
    LRU in-memory cache for DuckDB query results.

    Keys are MD5 hashes of the normalised SQL string.
    Results are stored as pandas DataFrames.

    Parameters
    ----------
    max_size     : Maximum number of entries to keep in memory.
    ttl_seconds  : Time-to-live per entry (default 3600 = 1 hour).
    cache_dir    : Optional directory for persistent disk cache.
                   If None, only in-memory caching is used.
    """

    def __init__(
        self,
        max_size: int = 200,
        ttl_seconds: float = 3600.0,
        cache_dir: Optional[str] = None,
    ) -> None:
        self.max_size = max_size
        self.ttl = ttl_seconds
        self._store: OrderedDict[str, CacheEntry] = OrderedDict()
        self._hits = 0
        self._misses = 0

        self._disk_dir: Optional[Path] = None
        if cache_dir:
            self._disk_dir = Path(cache_dir)
            self._disk_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"[Cache] Disk cache enabled at {self._disk_dir}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, sql: str) -> Optional[pd.DataFrame]:
        """Return cached DataFrame for sql, or None if not cached / expired."""
        key = self._hash(sql)

        # Check memory first
        if key in self._store:
            entry = self._store[key]
            if entry.is_expired(self.ttl):
                del self._store[key]
                logger.debug(f"[Cache] MISS (expired): {key[:8]}")
            else:
                # Move to end (LRU update)
                self._store.move_to_end(key)
                entry.hit_count += 1
                self._hits += 1
                logger.debug(f"[Cache] HIT (memory): {key[:8]}")
                return entry.df.copy()

        # Check disk
        if self._disk_dir:
            df = self._load_from_disk(key)
            if df is not None:
                # Promote to memory
                self._set_memory(key, df, sql)
                self._hits += 1
                logger.debug(f"[Cache] HIT (disk): {key[:8]}")
                return df.copy()

        self._misses += 1
        logger.debug(f"[Cache] MISS: {key[:8]}")
        return None

    def set(self, sql: str, df: pd.DataFrame) -> None:
        """Cache a query result."""
        key = self._hash(sql)
        self._set_memory(key, df, sql)
        if self._disk_dir:
            self._save_to_disk(key, df, sql)

    def invalidate(self, sql: str) -> bool:
        """Remove a specific entry. Returns True if it existed."""
        key = self._hash(sql)
        removed = False
        if key in self._store:
            del self._store[key]
            removed = True
        if self._disk_dir:
            p = self._disk_dir / f"{key}.pkl"
            if p.exists():
                p.unlink()
                removed = True
        return removed

    def clear(self) -> None:
        """Clear all cached entries from memory and disk."""
        self._store.clear()
        if self._disk_dir:
            for f in self._disk_dir.glob("*.pkl"):
                f.unlink()
        logger.info("[Cache] Cleared all entries.")

    def stats(self) -> dict:
        """Return cache performance statistics."""
        total = self._hits + self._misses
        hit_rate = self._hits / total if total > 0 else 0.0
        return {
            "entries_in_memory": len(self._store),
            "max_size": self.max_size,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(hit_rate * 100, 1),
            "ttl_seconds": self.ttl,
        }

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _hash(sql: str) -> str:
        """MD5 of normalised SQL (lowercased, collapsed whitespace)."""
        normalised = " ".join(sql.lower().split())
        return hashlib.md5(normalised.encode()).hexdigest()

    def _set_memory(self, key: str, df: pd.DataFrame, sql: str) -> None:
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = CacheEntry(df=df.copy(), sql=sql)
        # Evict oldest entry if over capacity
        if len(self._store) > self.max_size:
            evicted_key, _ = self._store.popitem(last=False)
            logger.debug(f"[Cache] Evicted LRU entry: {evicted_key[:8]}")

    def _save_to_disk(self, key: str, df: pd.DataFrame, sql: str) -> None:
        try:
            path = self._disk_dir / f"{key}.pkl"
            with open(path, "wb") as f:
                pickle.dump({"df": df, "sql": sql, "ts": time.time()}, f)
        except Exception as exc:
            logger.warning(f"[Cache] Disk write failed: {exc}")

    def _load_from_disk(self, key: str) -> Optional[pd.DataFrame]:
        try:
            path = self._disk_dir / f"{key}.pkl"
            if not path.exists():
                return None
            with open(path, "rb") as f:
                data = pickle.load(f)
            age = time.time() - data.get("ts", 0)
            if age > self.ttl:
                path.unlink()
                return None
            return data["df"]
        except Exception as exc:
            logger.warning(f"[Cache] Disk read failed: {exc}")
            return None
