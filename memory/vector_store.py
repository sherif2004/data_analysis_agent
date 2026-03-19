"""
memory/vector_store.py
-----------------------
Conversational memory using ChromaDB for follow-up question support.

Architecture note:
    The vector store stores past (question, answer_summary) pairs so that
    follow-up questions like "now only for Europe" can be resolved by
    retrieving the context of the previous question.

    This uses sentence-transformers for local embeddings (no API calls needed).
    Falls back to TF-IDF style keyword matching when sentence-transformers
    is not available.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Optional imports
# ---------------------------------------------------------------------------

try:
    import chromadb
    from chromadb.config import Settings
    _CHROMA_AVAILABLE = True
except ImportError:
    _CHROMA_AVAILABLE = False
    logger.warning("[VectorStore] chromadb not installed — memory disabled.")

try:
    from sentence_transformers import SentenceTransformer
    _ST_AVAILABLE = True
except ImportError:
    _ST_AVAILABLE = False


# ---------------------------------------------------------------------------
# MemoryEntry
# ---------------------------------------------------------------------------

class MemoryEntry:
    """A single memory item stored in the vector store."""

    def __init__(
        self,
        question: str,
        answer_summary: str,
        dataset: str,
        plan: Dict,
        sql: Optional[str] = None,
        timestamp: Optional[float] = None,
    ) -> None:
        self.question = question
        self.answer_summary = answer_summary
        self.dataset = dataset
        self.plan = plan
        self.sql = sql
        self.timestamp = timestamp or time.time()
        self.id = hashlib.md5(
            f"{question}{self.timestamp}".encode()
        ).hexdigest()[:16]

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "question": self.question,
            "answer_summary": self.answer_summary,
            "dataset": self.dataset,
            "plan": json.dumps(self.plan),
            "sql": self.sql or "",
            "timestamp": str(self.timestamp),
        }


# ---------------------------------------------------------------------------
# FallbackMemory (no Chroma)
# ---------------------------------------------------------------------------

class FallbackMemory:
    """
    Simple in-memory list when ChromaDB is not available.
    Retrieval is keyword-overlap similarity (no vectors).
    """

    def __init__(self) -> None:
        self._entries: List[MemoryEntry] = []

    def store(self, entry: MemoryEntry) -> None:
        self._entries.append(entry)
        if len(self._entries) > 100:
            self._entries = self._entries[-100:]

    def retrieve(self, question: str, n: int = 3) -> List[MemoryEntry]:
        if not self._entries:
            return []
        q_words = set(question.lower().split())
        scored = []
        for e in self._entries:
            e_words = set(e.question.lower().split())
            score = len(q_words & e_words) / max(len(q_words | e_words), 1)
            scored.append((score, e))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [e for _, e in scored[:n] if _ > 0]

    def clear(self) -> None:
        self._entries = []

    def count(self) -> int:
        return len(self._entries)


# ---------------------------------------------------------------------------
# VectorMemory
# ---------------------------------------------------------------------------

class VectorMemory:
    """
    Conversational memory backed by ChromaDB + sentence-transformers.

    When ChromaDB or sentence-transformers are not installed, falls back to
    the simple keyword-overlap FallbackMemory.

    Usage
    -----
    >>> mem = VectorMemory()
    >>> mem.store(MemoryEntry(...))
    >>> results = mem.retrieve("revenue by region", n=3)
    """

    def __init__(
        self,
        collection_name: str = "analytics_memory",
        persist_dir: Optional[str] = None,
    ) -> None:
        self._backend: Any  # ChromaDB collection or FallbackMemory

        if _CHROMA_AVAILABLE:
            try:
                settings = Settings(anonymized_telemetry=False)
                if persist_dir:
                    client = chromadb.PersistentClient(path=persist_dir, settings=settings)
                else:
                    client = chromadb.EphemeralClient(settings=settings)

                # Use sentence-transformers if available, else Chroma's default
                if _ST_AVAILABLE:
                    from chromadb.utils.embedding_functions import (
                        SentenceTransformerEmbeddingFunction,
                    )
                    ef = SentenceTransformerEmbeddingFunction(
                        model_name="all-MiniLM-L6-v2"
                    )
                    self._backend = client.get_or_create_collection(
                        collection_name, embedding_function=ef
                    )
                else:
                    self._backend = client.get_or_create_collection(collection_name)

                self._use_chroma = True
                logger.info("[VectorStore] ChromaDB backend initialised.")
            except Exception as exc:
                logger.warning(f"[VectorStore] ChromaDB init failed ({exc}). Using fallback.")
                self._backend = FallbackMemory()
                self._use_chroma = False
        else:
            self._backend = FallbackMemory()
            self._use_chroma = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def store(self, entry: MemoryEntry) -> None:
        """Persist a memory entry."""
        if self._use_chroma:
            self._chroma_upsert(entry)
        else:
            self._backend.store(entry)

    def retrieve(self, question: str, dataset: Optional[str] = None, n: int = 3) -> List[MemoryEntry]:
        """
        Find the n most relevant past memories for a question.

        Parameters
        ----------
        question : Natural language question.
        dataset  : Optional dataset name to filter by.
        n        : Number of results.

        Returns
        -------
        List of MemoryEntry sorted by relevance descending.
        """
        if self._use_chroma:
            return self._chroma_query(question, dataset=dataset, n=n)
        return self._backend.retrieve(question, n=n)

    def clear(self, dataset: Optional[str] = None) -> None:
        """Clear all memories (or only those for a specific dataset)."""
        if self._use_chroma:
            try:
                if dataset:
                    results = self._backend.get(where={"dataset": dataset})
                    ids = results.get("ids", [])
                    if ids:
                        self._backend.delete(ids=ids)
                else:
                    # Re-create the collection
                    self._backend.delete(where={})
            except Exception as exc:
                logger.warning(f"[VectorStore] Clear failed: {exc}")
        else:
            self._backend.clear()

    def count(self) -> int:
        if self._use_chroma:
            try:
                return self._backend.count()
            except Exception:
                return 0
        return self._backend.count()

    def build_context(self, question: str, dataset: Optional[str] = None) -> str:
        """
        Build a context string for LLM prompt injection from past memories.

        Example output
        --------------
        Past context (use for follow-up resolution):
          [1] Q: "Show revenue by country"
              Plan: groupby country on revenue (SUM)
          [2] Q: "Now only for Europe"
              Plan: filter country IN europe, groupby ...
        """
        memories = self.retrieve(question, dataset=dataset, n=3)
        if not memories:
            return ""

        lines = ["Past conversation context (use for follow-up resolution):"]
        for i, m in enumerate(memories, 1):
            lines.append(f"  [{i}] Q: \"{m.question}\"")
            lines.append(f"      Answer: {m.answer_summary}")
            if m.sql:
                lines.append(f"      SQL: {m.sql[:200]}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Chroma internals
    # ------------------------------------------------------------------

    def _chroma_upsert(self, entry: MemoryEntry) -> None:
        try:
            d = entry.to_dict()
            self._backend.upsert(
                ids=[entry.id],
                documents=[entry.question],
                metadatas=[{k: v for k, v in d.items() if k != "id"}],
            )
        except Exception as exc:
            logger.warning(f"[VectorStore] Upsert failed: {exc}")

    def _chroma_query(
        self, question: str, dataset: Optional[str], n: int
    ) -> List[MemoryEntry]:
        try:
            where = {"dataset": dataset} if dataset else None
            kwargs = {"query_texts": [question], "n_results": min(n, self.count())}
            if where:
                kwargs["where"] = where

            results = self._backend.query(**kwargs)
            entries = []
            for meta in results.get("metadatas", [[]])[0]:
                try:
                    plan = json.loads(meta.get("plan", "{}"))
                    entries.append(MemoryEntry(
                        question=meta.get("question", ""),
                        answer_summary=meta.get("answer_summary", ""),
                        dataset=meta.get("dataset", ""),
                        plan=plan,
                        sql=meta.get("sql"),
                        timestamp=float(meta.get("timestamp", 0)),
                    ))
                except Exception:
                    continue
            return entries
        except Exception as exc:
            logger.warning(f"[VectorStore] Query failed: {exc}")
            return []
