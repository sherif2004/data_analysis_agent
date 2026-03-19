from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

import httpx

logger = logging.getLogger(__name__)


class JSONWorkerClient:
    def __init__(
        self,
        base_url: Optional[str] = None,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.base_url = (base_url or os.getenv("JSON_WORKER_URL") or "http://worker-json:8001").rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._ingested_checksums: Dict[str, str] = {}

    def health(self) -> Dict[str, Any]:
        return self._request("GET", "/health")

    def ensure_ingested(
        self,
        *,
        dataset_name: str,
        dataset_path: str,
        checksum: str,
        force: bool = False,
    ) -> Dict[str, Any]:
        if not force and self._ingested_checksums.get(dataset_name) == checksum:
            return {
                "success": True,
                "collection": dataset_name,
                "ingested": False,
                "cached": True,
            }

        payload = {
            "dataset_name": dataset_name,
            "checksum": checksum,
            "raw_json": Path(dataset_path).read_text(encoding="utf-8"),
            "force": force,
        }
        response = self._request("POST", "/datasets/ingest", json_body=payload)
        self._ingested_checksums[dataset_name] = checksum
        return response

    def execute_plan(
        self,
        *,
        dataset_name: str,
        dataset_path: str,
        checksum: str,
        question: str,
        plan: Dict[str, Any],
        schema: Dict[str, Any],
        pipeline: Optional[list[dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        self.ensure_ingested(
            dataset_name=dataset_name,
            dataset_path=dataset_path,
            checksum=checksum,
        )
        payload = {
            "dataset_name": dataset_name,
            "question": question,
            "plan": plan,
            "schema": schema,
            "pipeline": pipeline,
        }
        return self._request("POST", "/query", json_body=payload)

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                response = client.request(method, url, json=json_body)
            response.raise_for_status()
            return response.json()
        except Exception as exc:
            logger.warning(f"[JSONWorkerClient] Request failed ({method} {url}): {exc}")
            raise RuntimeError(f"JSON worker unavailable: {exc}") from exc
