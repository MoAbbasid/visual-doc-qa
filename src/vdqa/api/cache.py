"""Answer cache. Key = collection version + normalized question + pipeline version (exact match only)."""
import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Protocol


def normalize(question: str) -> str:
    return " ".join(question.lower().split())


def cache_key(collection_version: str, question: str, pipeline_version: str) -> str:
    return hashlib.sha256(f"{collection_version}\x1f{normalize(question)}\x1f{pipeline_version}".encode()).hexdigest()


class AnswerCache(Protocol):
    def get(self, key: str) -> dict | None: ...
    def put(self, key: str, result: dict) -> None: ...


class SqliteAnswerCache:
    def __init__(self, path: Path):
        self.db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self.lock = threading.Lock()
        with self.lock:
            self.db.execute("CREATE TABLE IF NOT EXISTS cache(key TEXT PRIMARY KEY, result_json TEXT, created_at REAL)")

    def get(self, key: str) -> dict | None:
        with self.lock:
            row = self.db.execute("SELECT result_json FROM cache WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, result: dict) -> None:
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?)", (key, json.dumps(result), time.time()))
