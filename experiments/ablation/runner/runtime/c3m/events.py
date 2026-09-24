"""Thread-safe, durable, content-free JSONL events for long API runs."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Mapping, TextIO


EVENT_SCHEMA_VERSION = "memlens-run-event-v0.1"


class EventLogError(ValueError):
    """An event is unsafe, not JSON serializable, or cannot be persisted."""


_FORBIDDEN_EVENT_KEYS = frozenset(
    {
        "api_key",
        "authorization",
        "secret",
        "password",
        "access_token",
        "bearer",
        "prompt",
        "messages",
        "content",
        "payload",
        "image_bytes",
        "raw_request",
        "raw_response",
        "model_output",
        "source_excerpt",
        "description",
        "error_message",
        "validation_errors",
    }
)


def _validate_safe_event(node: Any, pointer: str = "$") -> None:
    if isinstance(node, Mapping):
        for key, value in node.items():
            if not isinstance(key, str):
                raise EventLogError(f"event key must be a string at {pointer}")
            lowered = key.casefold()
            if lowered in _FORBIDDEN_EVENT_KEYS or lowered.endswith("_api_key"):
                raise EventLogError(f"unsafe event field at {pointer}/{key}")
            _validate_safe_event(value, f"{pointer}/{key}")
        return
    if isinstance(node, (list, tuple)):
        for index, value in enumerate(node):
            _validate_safe_event(value, f"{pointer}/{index}")
        return
    if node is None or isinstance(node, (str, int, float, bool)):
        return
    raise EventLogError(
        f"event value is not a JSON scalar/container at {pointer}: "
        f"{type(node).__name__}"
    )


class JsonlEventLogger:
    """Append one fsynced JSON object per event, safely across worker threads.

    Events deliberately contain operational metadata only. Callers must use
    hashes, lengths, error classes/codes, and opaque IDs instead of prompts,
    source text, image bytes, raw model output, or exception messages.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        run_id: str,
        mirror_to_stderr: bool = True,
        stream: TextIO | None = None,
        durable: bool = True,
    ):
        if not isinstance(run_id, str) or not run_id:
            raise EventLogError("run_id must be a non-empty string")
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            descriptor = os.open(
                self.path,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o600,
            )
        except OSError as exc:
            raise EventLogError(f"cannot create event log: {self.path}") from exc
        self._handle = os.fdopen(descriptor, "w", encoding="utf-8")
        self._run_id = run_id
        self._mirror = mirror_to_stderr
        self._stream = sys.stderr if stream is None else stream
        self._durable = durable
        self._lock = threading.Lock()
        self._sequence = 0
        self._started = time.monotonic()
        self._closed = False

    def emit(self, event: Mapping[str, Any]) -> None:
        if not isinstance(event, Mapping):
            raise EventLogError("event must be an object")
        event_name = event.get("event")
        if not isinstance(event_name, str) or not event_name:
            raise EventLogError("event must contain a non-empty event name")
        material = dict(event)
        _validate_safe_event(material)
        with self._lock:
            if self._closed:
                raise EventLogError("event log is closed")
            next_sequence = self._sequence + 1
            envelope = {
                "event_schema_version": EVENT_SCHEMA_VERSION,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(
                    timespec="milliseconds"
                ),
                "elapsed_seconds": round(
                    max(0.0, time.monotonic() - self._started), 6
                ),
                "run_id": self._run_id,
                "sequence": next_sequence,
                **material,
            }
            try:
                line = json.dumps(
                    envelope,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
            except (TypeError, ValueError) as exc:
                raise EventLogError("event is not canonical JSON") from exc
            self._sequence = next_sequence
            self._handle.write(line + "\n")
            self._handle.flush()
            if self._durable:
                os.fsync(self._handle.fileno())
            if self._mirror:
                self._stream.write(line + "\n")
                self._stream.flush()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._handle.flush()
            # Even high-throughput mode becomes durable on orderly shutdown;
            # ``durable=True`` additionally fsyncs after every event.
            os.fsync(self._handle.fileno())
            self._handle.close()
            self._closed = True

    def __enter__(self) -> "JsonlEventLogger":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
