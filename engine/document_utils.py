from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import pandas as pd


def load_json_documents(path: str | Path) -> List[Dict[str, Any]]:
    """
    Load JSON documents from a JSON array, a single object, or JSON Lines.
    """
    file_path = Path(path).resolve()
    raw_text = file_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []

    try:
        payload = json.loads(raw_text)
        return _coerce_json_payload(payload)
    except json.JSONDecodeError:
        docs: List[Dict[str, Any]] = []
        for line in raw_text.splitlines():
            line = line.strip()
            if not line:
                continue
            docs.extend(_coerce_json_payload(json.loads(line)))
        return docs


def flatten_documents(
    documents: Iterable[Dict[str, Any]],
    *,
    max_docs: int | None = None,
    sep: str = ".",
) -> pd.DataFrame:
    docs = list(documents)
    if max_docs is not None:
        docs = docs[:max_docs]
    if not docs:
        return pd.DataFrame()
    df = pd.json_normalize(docs, sep=sep)
    return normalize_document_dataframe(df)


def detect_document_paths(
    documents: Iterable[Dict[str, Any]],
    *,
    max_docs: int = 200,
) -> Tuple[List[str], List[str]]:
    nested_fields: set[str] = set()
    array_fields: set[str] = set()

    for doc in list(documents)[:max_docs]:
        _walk_document(doc, nested_fields, array_fields)

    return sorted(nested_fields), sorted(array_fields)


def build_document_profile(
    documents: Iterable[Dict[str, Any]],
    *,
    max_docs: int = 500,
) -> Dict[str, Any]:
    docs = list(documents)[:max_docs]
    nested_fields, array_fields = detect_document_paths(docs, max_docs=max_docs)
    flat_df = flatten_documents(docs, max_docs=max_docs)
    return {
        "nested_fields": nested_fields,
        "array_fields": array_fields,
        "flat_df": flat_df,
    }


def normalize_document_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert list/dict cells into stable JSON strings so downstream profiling,
    hashing, and value-count operations can treat them as categorical values.
    """
    if df.empty:
        return df

    normalized = df.copy()
    for column in normalized.columns:
        normalized[column] = normalized[column].apply(
            lambda value: json.dumps(value, ensure_ascii=True, default=str, sort_keys=True)
            if isinstance(value, (list, dict))
            else value
        )
    return normalized


def _coerce_json_payload(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        list_values = [value for value in payload.values() if isinstance(value, list)]
        if len(payload) == 1 and list_values:
            return [item for item in list_values[0] if isinstance(item, dict)]
        return [payload]
    raise ValueError("JSON dataset must contain an object, an array of objects, or JSON Lines.")


def _walk_document(
    value: Any,
    nested_fields: set[str],
    array_fields: set[str],
    *,
    prefix: str = "",
) -> None:
    if isinstance(value, dict):
        for key, inner_value in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(inner_value, dict):
                nested_fields.add(path)
                _walk_document(inner_value, nested_fields, array_fields, prefix=path)
            elif isinstance(inner_value, list):
                array_fields.add(path)
                for item in inner_value[:10]:
                    if isinstance(item, dict):
                        _walk_document(item, nested_fields, array_fields, prefix=path)
