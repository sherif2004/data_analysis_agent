"""
engine/dataset_manager.py
--------------------------
Manages dataset registration, metadata storage, and discovery.

Architecture note:
    This module is the single source of truth for which datasets the platform
    knows about. It is intentionally decoupled from the query engines so that
    new data-source adapters (CSV, JSON, Parquet, databases) can be plugged in
    later without changing the rest of the system.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from engine.document_utils import flatten_documents, load_json_documents

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class DatasetMeta:
    """Lightweight metadata record stored per registered dataset."""
    name: str                          # Human-friendly identifier (no extension)
    path: str                          # Absolute path to the dataset file
    file_size_bytes: int
    row_count: int
    column_count: int
    columns: List[str]
    column_dtypes: Dict[str, str]      # col → pandas dtype string
    registered_at: float               # Unix timestamp
    checksum: str                      # MD5 of first 64KB for change detection
    source_type: str = "csv"           # Extensible: 'csv', 'json', 'parquet', etc.
    collection_name: Optional[str] = None
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# DatasetManager
# ---------------------------------------------------------------------------

class DatasetManager:
    """
    Registers and manages datasets on disk.

    Usage
    -----
    >>> dm = DatasetManager("datasets/")
    >>> dm.register("datasets/sales.csv")
    >>> meta = dm.get("sales")
    >>> dm.list_all()

    Design
    ------
    Metadata is stored in a JSON registry file alongside the datasets.
    This makes the registry portable and human-inspectable without a database.
    """

    _REGISTRY_FILENAME = ".registry.json"

    def __init__(self, datasets_dir: str = "datasets") -> None:
        self.datasets_dir = Path(datasets_dir)
        self.datasets_dir.mkdir(parents=True, exist_ok=True)
        self._registry_path = self.datasets_dir / self._REGISTRY_FILENAME
        self._registry: Dict[str, DatasetMeta] = {}
        self._load_registry()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def register(self, path: str, tags: Optional[List[str]] = None) -> DatasetMeta:
        """
        Register a dataset file. If the file is already registered and unchanged,
        returns the cached metadata.  If the file changed (different checksum),
        re-indexes it.

        Parameters
        ----------
        path : str   Absolute or relative path to the dataset file.
        tags : list  Optional list of string tags for categorisation.

        Returns
        -------
        DatasetMeta
        """
        p = Path(path).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Dataset file not found: {p}")

        suffix = p.suffix.lower()
        if suffix not in {".csv", ".json"}:
            raise ValueError(f"Only CSV and JSON files are supported. Got: {p.suffix}")

        name = p.stem  # filename without extension
        checksum = self._checksum(p)
        source_type = "json" if suffix == ".json" else "csv"

        # Return cached if unchanged
        if name in self._registry and self._registry[name].checksum == checksum:
            logger.info(f"[DatasetManager] '{name}' already registered (unchanged).")
            return self._registry[name]

        # Build metadata by reading the file
        logger.info(f"[DatasetManager] Indexing '{name}' ({source_type}) …")
        if source_type == "csv":
            df = pd.read_csv(p, nrows=10_000)
            row_count = sum(1 for _ in open(p, "r", encoding="utf-8", errors="ignore")) - 1
        else:
            documents = load_json_documents(p)
            df = flatten_documents(documents, max_docs=10_000)
            row_count = len(documents)

        meta = DatasetMeta(
            name=name,
            path=str(p),
            file_size_bytes=p.stat().st_size,
            row_count=max(row_count, len(df)),
            column_count=len(df.columns),
            columns=df.columns.tolist(),
            column_dtypes={col: str(df[col].dtype) for col in df.columns},
            registered_at=time.time(),
            checksum=checksum,
            source_type=source_type,
            collection_name=name if source_type == "json" else None,
            tags=tags or [],
        )

        self._registry[name] = meta
        self._save_registry()
        logger.info(
            f"[DatasetManager] Registered '{name}' ({source_type}): "
            f"{meta.row_count:,} rows × {meta.column_count} cols"
        )
        return meta

    def auto_discover(self) -> List[DatasetMeta]:
        """Scan the datasets directory and register all supported dataset files found."""
        registered = []
        supported_files = sorted(self.datasets_dir.glob("*.csv")) + sorted(self.datasets_dir.glob("*.json"))
        for dataset_file in supported_files:
            try:
                meta = self.register(str(dataset_file))
                registered.append(meta)
            except Exception as exc:
                logger.warning(f"[DatasetManager] Failed to register {dataset_file}: {exc}")
        return registered

    def get(self, name: str) -> Optional[DatasetMeta]:
        """Return metadata for a dataset by name, or None if not registered."""
        return self._registry.get(name)

    def require(self, name: str) -> DatasetMeta:
        """Like get() but raises KeyError if the dataset is not found."""
        meta = self.get(name)
        if meta is None:
            available = list(self._registry.keys())
            raise KeyError(
                f"Dataset '{name}' is not registered. "
                f"Available: {available}"
            )
        return meta

    def list_all(self) -> List[DatasetMeta]:
        """Return all registered dataset metadata records."""
        return list(self._registry.values())

    def unregister(self, name: str) -> bool:
        """Remove a dataset from the registry (does NOT delete the file)."""
        if name in self._registry:
            del self._registry[name]
            self._save_registry()
            return True
        return False

    def summary(self) -> dict:
        """Return a high-level summary of all registered datasets."""
        return {
            "total_datasets": len(self._registry),
            "datasets": [
                {
                    "name": m.name,
                    "rows": m.row_count,
                    "columns": m.column_count,
                    "size_mb": round(m.file_size_bytes / 1_048_576, 2),
                    "tags": m.tags,
                }
                for m in self._registry.values()
            ],
        }

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _checksum(self, path: Path, chunk_size: int = 65_536) -> str:
        """MD5 of the first 64KB — fast, good enough for change detection."""
        h = hashlib.md5()
        with open(path, "rb") as f:
            h.update(f.read(chunk_size))
        return h.hexdigest()

    def _load_registry(self) -> None:
        if self._registry_path.exists():
            try:
                raw = json.loads(self._registry_path.read_text(encoding="utf-8"))
                self._registry = {
                    name: DatasetMeta(**data)
                    for name, data in raw.items()
                }
                logger.info(f"[DatasetManager] Loaded {len(self._registry)} dataset(s) from registry.")
            except Exception as exc:
                logger.warning(f"[DatasetManager] Could not load registry: {exc}. Starting fresh.")
                self._registry = {}

    def _save_registry(self) -> None:
        data = {name: meta.to_dict() for name, meta in self._registry.items()}
        self._registry_path.write_text(
            json.dumps(data, indent=2, default=str),
            encoding="utf-8",
        )
