from __future__ import annotations

from typing import Any, Dict, List


AGGREGATION_MAP = {
    "sum": "$sum",
    "mean": "$avg",
    "avg": "$avg",
    "count": "$sum",
    "max": "$max",
    "min": "$min",
}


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


def _groupby_pipeline(plan: Dict[str, Any], limit: int) -> List[Dict[str, Any]]:
    group_by = plan.get("group_by") or []
    if isinstance(group_by, str):
        group_by = [group_by]

    agg_column = str(plan.get("agg_column", "")).strip()
    agg_function = str(plan.get("agg_function", "sum")).lower().strip()
    sort_order = -1 if str(plan.get("sort_order", "desc")).lower() != "asc" else 1
    top_n = int(plan.get("top_n", limit))
    metric_name = f"{agg_function}_{agg_column}" if agg_column else "count"

    group_doc = {
        "_id": {field.replace(".", "__"): f"${field}" for field in group_by} if len(group_by) > 1 else f"${group_by[0]}",
    }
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
    top_n = int(plan.get("top_n", limit))
    pipeline: List[Dict[str, Any]] = [{"$match": _match_document(plan)}]

    sort_by = str(plan.get("sort_by", "")).strip()
    if sort_by:
        direction = 1 if str(plan.get("sort_order", "desc")).lower() == "asc" else -1
        pipeline.append({"$sort": {sort_by: direction}})

    pipeline.append({"$limit": top_n})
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
    if not project_doc:
        project_doc = {"_id": 0}
    else:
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
    top_n = int(plan.get("top_n", limit))
    pipeline: List[Dict[str, Any]] = [{"$match": _match_document(plan)}]
    if sort_by:
        pipeline.append({"$sort": {sort_by: direction}})
    pipeline.append({"$limit": top_n})
    return pipeline


def _match_document(
    plan: Dict[str, Any],
    *,
    include_non_null: List[str] | None = None,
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

    for column in include_non_null or []:
        if not column:
            continue
        existing = match_doc.get(column)
        if isinstance(existing, dict):
            existing["$ne"] = None
        elif existing is None:
            match_doc[column] = {"$ne": None}
    return match_doc


def _coerce_value(value: Any) -> Any:
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "false"}:
            return lowered == "true"
        try:
            number = float(value)
            return int(number) if number.is_integer() else number
        except ValueError:
            return value
    return value
