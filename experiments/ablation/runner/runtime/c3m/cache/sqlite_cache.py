"""Small thread-safe SQLite cache for expensive, deterministic API calls."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Mapping


def canonical_digest(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True)
class CacheRecord:
    namespace: str
    key: str
    value: Any
    metadata: Mapping[str, Any]


class SQLiteCache:
    """A process-local connection guarded for concurrent worker access.

    Cache keys are content hashes. Prompts and image bytes are stored only in
    provider-specific cache values when strictly needed; the event log never
    receives either. Every write commits immediately so interrupted runs can
    resume without replaying completed API calls.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(
            self.path,
            timeout=60.0,
            check_same_thread=False,
        )
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute("PRAGMA synchronous=FULL")
        self._connection.execute(
            """
            CREATE TABLE IF NOT EXISTS api_cache (
                namespace TEXT NOT NULL,
                cache_key TEXT NOT NULL,
                value_json TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                created_unix REAL NOT NULL,
                PRIMARY KEY(namespace, cache_key)
            )
            """
        )
        self._connection.commit()
        self._lock = threading.RLock()
        self._closed = False

    def get(self, namespace: str, key: str) -> CacheRecord | None:
        if not namespace or not key:
            raise ValueError("namespace and key must be non-empty")
        with self._lock:
            self._ensure_open()
            row = self._connection.execute(
                "SELECT value_json, metadata_json FROM api_cache "
                "WHERE namespace=? AND cache_key=?",
                (namespace, key),
            ).fetchone()
        if row is None:
            return None
        return CacheRecord(
            namespace=namespace,
            key=key,
            value=json.loads(row[0]),
            metadata=json.loads(row[1]),
        )

    def put(
        self,
        namespace: str,
        key: str,
        value: Any,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> CacheRecord:
        if not namespace or not key:
            raise ValueError("namespace and key must be non-empty")
        value_json = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        metadata_dict = dict(metadata or {})
        metadata_json = json.dumps(
            metadata_dict,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        with self._lock:
            self._ensure_open()
            self._connection.execute(
                "INSERT OR IGNORE INTO api_cache "
                "(namespace, cache_key, value_json, metadata_json, created_unix) "
                "VALUES (?, ?, ?, ?, ?)",
                (namespace, key, value_json, metadata_json, time.time()),
            )
            self._connection.commit()
        record = self.get(namespace, key)
        if record is None:
            raise RuntimeError("cache write did not become visible")
        return record

    def count(self, namespace: str | None = None) -> int:
        with self._lock:
            self._ensure_open()
            if namespace is None:
                row = self._connection.execute(
                    "SELECT COUNT(*) FROM api_cache"
                ).fetchone()
            else:
                row = self._connection.execute(
                    "SELECT COUNT(*) FROM api_cache WHERE namespace=?",
                    (namespace,),
                ).fetchone()
        return int(row[0])

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("cache is closed")

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._connection.close()
            self._closed = True

    def __enter__(self) -> "SQLiteCache":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
