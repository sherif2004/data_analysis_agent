from __future__ import annotations

import os
import re
from functools import lru_cache

from pymongo import MongoClient
from pymongo.collection import Collection
from pymongo.database import Database


MONGO_URI = os.getenv("MONGO_URI", "mongodb://mongodb:27017")
MONGO_DB = os.getenv("MONGO_DB", "analysis_db")
MONGO_MIN_POOL_SIZE = int(os.getenv("MONGO_MIN_POOL_SIZE", "1"))
MONGO_MAX_POOL_SIZE = int(os.getenv("MONGO_MAX_POOL_SIZE", "25"))


def sanitize_collection_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", (name or "").strip())
    return cleaned.strip("_") or "documents"


@lru_cache(maxsize=1)
def get_mongo_client() -> MongoClient:
    return MongoClient(
        MONGO_URI,
        minPoolSize=MONGO_MIN_POOL_SIZE,
        maxPoolSize=MONGO_MAX_POOL_SIZE,
        serverSelectionTimeoutMS=5000,
        retryWrites=True,
    )


def get_database() -> Database:
    return get_mongo_client()[MONGO_DB]


def get_collection(name: str) -> Collection:
    return get_database()[sanitize_collection_name(name)]
