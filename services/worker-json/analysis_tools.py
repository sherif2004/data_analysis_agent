from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

import pandas as pd
from bson import ObjectId
from pymongo.collection import Collection

from json_loader import detect_nested_objects, flatten_documents


AGGREGATION_MAP = {
    "sum": "$sum",
    "mean": "$avg",
    "avg": "$avg",
    "count": "$sum",
    "max": "$max",
    "min": "$min",
}


def query_collection(
    collection: Collection,
    filter_query: Dict[str, Any],
    *,
    projection: Optional[Dict[str, Any]] = None,
    limit: int = 1000,
    sort: Optional[List[tuple[str, int]]] = None,
) -> List[Dict[str, Any]]:
    cursor = collection.find(filter_query, projection=projection).limit(limit)
    if sort:
        cursor = cursor.sort(sort)
    return [_serialize_document(document) for document in cursor]


def aggregate_collection(collection: Collection, pipeline: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [_serialize_document(document) for document in collection.aggregate(pipeline, allowDiskUse=True)]


def sample_schema(collection: Collection, sample_size: int = 200) -> Dict[str, Any]:
    estimated_count = max(1, min(sample_size, collection.estimated_document_count() or sample_size))
    documents = list(collection.aggregate([{"$sample": {"size": estimated_count}}]))
    normalized_docs = [_serialize_document(document) for document in documents]
    nested_fields, array_fields = detect_nested_objects(normalized_docs, max_docs=sample_size)
    flat_df = flatten_documents(normalized_docs, max_docs=sample_size)
    flat_df = _infer_dataframe_types(flat_df)
    classification = _classify_columns(flat_df)

    return {
        "columns": list(flat_df.columns),
        "numeric_fields": classification["numeric"],
        "categorical_fields": classification["categorical"],
        "datetime_fields": classification["datetime"],
        "boolean_fields": classification["boolean"],
        "array_fields": array_fields,
        "nested_fields": nested_fields,
    }


def detect_numeric_fields(collection: Collection, sample_size: int = 200) -> List[str]:
    return sample_schema(collection, sample_size=sample_size)["numeric_fields"]


def build_pipeline_from_plan(plan: Dict[str, Any], limit: int = 1000) -> List[Dict[str, Any]]:
    operation = str(plan.get("operation", "sort")).lower().strip()

    if operation in {"groupby", "ranking"}:
        return _groupby_pipeline(plan, limit=limit)
    if operation == "filter":
        return _filter_pipeline(plan, limit=limit)
    if operation == "aggregate":
        return _aggregate_pipeline(plan)
    if operation == "correlation":
        return _projection_pipeline(plan, limit=5000)
    if operation in {"trend", "timeseries"}:
        return _timeseries_pipeline(plan, limit=10_000)
    return _sort_pipeline(plan, limit=limit)


def to_table_rows(documents: Iterable[Dict[str, Any]], max_rows: int = 500) -> List[Dict[str, Any]]:
    flat_df = flatten_documents(list(documents), max_docs=max_rows)
    if flat_df.empty:
        return []
    return flat_df.where(pd.notna(flat_df), None).to_dict(orient="records")


def _groupby_pipeline(plan: Dict[str, Any], limit: int) -> List[Dict[str, Any]]:
    group_by = plan.get("group_by") or []
    if isinstance(group_by, str):
        group_by = [group_by]

    agg_column = str(plan.get("agg_column", "")).strip()
    agg_function = str(plan.get("agg_function", "sum")).lower().strip()
    top_n = int(plan.get("top_n", limit))
    sort_order = -1 if str(plan.get("sort_order", "desc")).lower() != "asc" else 1
    metric_name = f"{agg_function}_{agg_column}" if agg_column else "count"

    group_id: Any
    if len(group_by) == 1:
        group_id = f"${group_by[0]}"
    else:
        group_id = {field.replace(".", "__"): f"${field}" for field in group_by}

    group_doc: Dict[str, Any] = {"_id": group_id}
    if agg_function == "count":
        group_doc[metric_name] = {"$sum": 1}
    else:
        group_doc[metric_name] = {AGGREGATION_MAP.get(agg_function, "$sum"): f"${agg_column}"}

    project_doc: Dict[str, Any] = {"_id": 0, metric_name: 1}
    if len(group_by) == 1:
        project_doc[group_by[0]] = "$_id"
    else:
        for field in group_by:
            project_doc[field] = f"$_id.{field.replace('.', '__')}"

    return [
        {"$match": _match_document(plan)},
        {"$group": group_doc},
        {"$project": project_doc},
        {"$sort": {metric_name: sort_order}},
        {"$limit": top_n},
    ]


def _filter_pipeline(plan: Dict[str, Any], limit: int) -> List[Dict[str, Any]]:
    pipeline: List[Dict[str, Any]] = [{"$match": _match_document(plan)}]
    sort_by = str(plan.get("sort_by", "")).strip()
    if sort_by:
        direction = 1 if str(plan.get("sort_order", "desc")).lower() == "asc" else -1
        pipeline.append({"$sort": {sort_by: direction}})
    pipeline.append({"$limit": int(plan.get("top_n", limit))})
    return pipeline


def _aggregate_pipeline(plan: Dict[str, Any]) -> List[Dict[str, Any]]:
    agg_column = str(plan.get("agg_column", "")).strip()
    agg_function = str(plan.get("agg_function", "sum")).lower().strip()
    metric_name = f"{agg_function}_{agg_column}" if agg_column else "count"
    group_doc: Dict[str, Any] = {"_id": None}
    if agg_function == "count":
        group_doc[metric_name] = {"$sum": 1}
    else:
        group_doc[metric_name] = {AGGREGATION_MAP.get(agg_function, "$sum"): f"${agg_column}"}
    return [
        {"$match": _match_document(plan)},
        {"$group": group_doc},
        {"$project": {"_id": 0, metric_name: 1}},
    ]


def _projection_pipeline(plan: Dict[str, Any], limit: int) -> List[Dict[str, Any]]:
    columns = plan.get("columns") or []
    if isinstance(columns, str):
        columns = [columns]
    project_doc = {column: 1 for column in columns if column}
    project_doc["_id"] = 0
    return [
        {"$match": _match_document(plan)},
        {"$project": project_doc},
        {"$limit": int(plan.get("top_n", limit))},
    ]


def _timeseries_pipeline(plan: Dict[str, Any], limit: int) -> List[Dict[str, Any]]:
    date_column = str(plan.get("date_column", "")).strip()
    value_column = str(plan.get("value_column") or plan.get("agg_column", "")).strip()
    project_doc = {"_id": 0}
    if date_column:
        project_doc[date_column] = 1
    if value_column:
        project_doc[value_column] = 1
    return [
        {"$match": _match_document(plan, include_non_null=[date_column, value_column])},
        {"$project": project_doc},
        {"$sort": {date_column: 1}},
        {"$limit": int(plan.get("top_n", limit))},
    ]


def _sort_pipeline(plan: Dict[str, Any], limit: int) -> List[Dict[str, Any]]:
    sort_by = str(plan.get("sort_by") or plan.get("agg_column", "")).strip()
    direction = 1 if str(plan.get("sort_order", "desc")).lower() == "asc" else -1
    pipeline: List[Dict[str, Any]] = [{"$match": _match_document(plan)}]
    if sort_by:
        pipeline.append({"$sort": {sort_by: direction}})
    pipeline.append({"$limit": int(plan.get("top_n", limit))})
    return pipeline


def _match_document(
    plan: Dict[str, Any],
    *,
    include_non_null: Optional[List[str]] = None,
) -> Dict[str, Any]:
    match_doc: Dict[str, Any] = {}
    for condition in plan.get("filter_conditions", []) or []:
        column = str(condition.get("column", "")).strip()
        operator = str(condition.get("operator", "==")).strip()
        value = _coerce_value(condition.get("value"))
        if not column:
            continue

        if operator in {"=", "=="}:
            match_doc[column] = value
        elif operator == "!=":
            match_doc[column] = {"$ne": value}
        elif operator == ">":
            match_doc[column] = {"$gt": value}
        elif operator == ">=":
            match_doc[column] = {"$gte": value}
        elif operator == "<":
            match_doc[column] = {"$lt": value}
        elif operator == "<=":
            match_doc[column] = {"$lte": value}

    for field in include_non_null or []:
        if not field:
            continue
        current = match_doc.get(field)
        if isinstance(current, dict):
            current["$ne"] = None
        elif current is None:
            match_doc[field] = {"$ne": None}

    return match_doc


def _coerce_value(value: Any) -> Any:
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "false"}:
            return lowered == "true"
        try:
            parsed = float(value)
            return int(parsed) if parsed.is_integer() else parsed
        except ValueError:
            return value
    return value


def _serialize_document(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _serialize_document(inner) for key, inner in value.items()}
    if isinstance(value, list):
        return [_serialize_document(item) for item in value]
    if isinstance(value, ObjectId):
        return str(value)
    return value


def _infer_dataframe_types(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for column in df.columns:
        if not pd.api.types.is_object_dtype(df[column]):
            continue
        non_null = df[column].notna().sum()
        if non_null == 0:
            continue

        numeric = pd.to_numeric(df[column], errors="coerce")
        if numeric.notna().sum() / non_null >= 0.8:
            df[column] = numeric
            continue

        dt = pd.to_datetime(df[column], errors="coerce")
        if dt.notna().sum() / non_null >= 0.8:
            df[column] = dt

    return df


def _classify_columns(df: pd.DataFrame) -> Dict[str, List[str]]:
    bool_cols = [column for column in df.columns if pd.api.types.is_bool_dtype(df[column])]
    bool_set = set(bool_cols)
    return {
        "numeric": [column for column in df.columns if pd.api.types.is_numeric_dtype(df[column]) and column not in bool_set],
        "categorical": [
            column
            for column in df.columns
            if not pd.api.types.is_numeric_dtype(df[column])
            and not pd.api.types.is_datetime64_any_dtype(df[column])
            and column not in bool_set
        ],
        "datetime": [column for column in df.columns if pd.api.types.is_datetime64_any_dtype(df[column])],
        "boolean": bool_cols,
    }
