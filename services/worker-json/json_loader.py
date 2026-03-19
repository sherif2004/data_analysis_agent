from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Tuple

import pandas as pd

from mongo_client import get_collection, get_database, sanitize_collection_name


REGISTRY_COLLECTION = "_dataset_registry"


def load_json_documents(raw_json: str) -> List[Dict[str, Any]]:
    payload_text = (raw_json or "").strip()
    if not payload_text:
        return []

    try:
        payload = json.loads(payload_text)
        return _coerce_payload(payload)
    except json.JSONDecodeError:
        documents: List[Dict[str, Any]] = []
        for line in payload_text.splitlines():
            line = line.strip()
            if not line:
                continue
            documents.extend(_coerce_payload(json.loads(line)))
        return documents


def flatten_documents(documents: Iterable[Dict[str, Any]], max_docs: int = 500) -> pd.DataFrame:
    docs = list(documents)[:max_docs]
    if not docs:
        return pd.DataFrame()
    return pd.json_normalize(docs, sep=".")


def detect_nested_objects(documents: Iterable[Dict[str, Any]], max_docs: int = 200) -> Tuple[List[str], List[str]]:
    nested_fields: set[str] = set()
    array_fields: set[str] = set()
    for document in list(documents)[:max_docs]:
        _walk(document, nested_fields, array_fields)
    return sorted(nested_fields), sorted(array_fields)


def insert_documents(
    dataset_name: str,
    raw_json: str,
    checksum: str,
    *,
    force: bool = False,
) -> Dict[str, Any]:
    collection_name = sanitize_collection_name(dataset_name)
    registry = get_database()[REGISTRY_COLLECTION]
    current = registry.find_one({"dataset_name": dataset_name})
    if current and current.get("checksum") == checksum and not force:
        return {
            "collection": collection_name,
            "dataset_name": dataset_name,
            "document_count": int(current.get("document_count", 0)),
            "ingested": False,
        }

    documents = [_sanitize_document(document) for document in load_json_documents(raw_json)]
    if not documents:
        raise ValueError("No JSON documents were found in the payload.")

    if force or current:
        get_database().drop_collection(collection_name)

    collection = get_collection(collection_name)
    collection.insert_many(documents, ordered=False)

    nested_fields, array_fields = detect_nested_objects(documents)
    flat_df = flatten_documents(documents)
    registry.update_one(
        {"dataset_name": dataset_name},
        {
            "$set": {
                "dataset_name": dataset_name,
                "collection": collection_name,
                "checksum": checksum,
                "document_count": len(documents),
                "columns": list(flat_df.columns),
                "nested_fields": nested_fields,
                "array_fields": array_fields,
            }
        },
        upsert=True,
    )

    return {
        "collection": collection_name,
        "dataset_name": dataset_name,
        "document_count": len(documents),
        "columns": list(flat_df.columns),
        "nested_fields": nested_fields,
        "array_fields": array_fields,
        "ingested": True,
    }


def _coerce_payload(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        list_values = [value for value in payload.values() if isinstance(value, list)]
        if len(payload) == 1 and list_values:
            return [item for item in list_values[0] if isinstance(item, dict)]
        return [payload]
    raise ValueError("JSON payload must be an object, an array of objects, or JSON lines.")


def _sanitize_document(value: Any) -> Any:
    if isinstance(value, dict):
        sanitized: Dict[str, Any] = {}
        for key, inner_value in value.items():
            safe_key = str(key).replace(".", "__")
            if safe_key.startswith("$"):
                safe_key = f"field_{safe_key[1:]}"
            sanitized[safe_key] = _sanitize_document(inner_value)
        return sanitized
    if isinstance(value, list):
        return [_sanitize_document(item) for item in value]
    return value


def _walk(value: Any, nested_fields: set[str], array_fields: set[str], prefix: str = "") -> None:
    if isinstance(value, dict):
        for key, inner_value in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(inner_value, dict):
                nested_fields.add(path)
                _walk(inner_value, nested_fields, array_fields, prefix=path)
            elif isinstance(inner_value, list):
                array_fields.add(path)
                for item in inner_value[:10]:
                    if isinstance(item, dict):
                        _walk(item, nested_fields, array_fields, prefix=path)
