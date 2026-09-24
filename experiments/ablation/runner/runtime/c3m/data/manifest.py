"""Official-subset loading and atomic experiment manifest utilities."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable, Mapping, Sequence

from .adapter import AdapterError, SanitizedEpisode


HORIZON_FILES = {
    "32k": "dataset_32k.json",
    "64k": "dataset_64k.json",
    "128k": "dataset_128k.json",
    "256k": "dataset_256k.json",
}


def load_official_question_ids(index_path: str | Path) -> tuple[str, ...]:
    path = Path(index_path).expanduser().resolve()
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    ids = payload.get("question_ids") if isinstance(payload, Mapping) else None
    if not isinstance(ids, Sequence) or isinstance(ids, (str, bytes)):
        raise AdapterError("official subset index has no question_ids array")
    normalized = tuple(str(value) for value in ids)
    if len(normalized) != len(set(normalized)):
        raise AdapterError("official subset contains duplicate question IDs")
    declared = payload.get("n_questions")
    if declared is not None and declared != len(normalized):
        raise AdapterError("official subset count does not match question_ids")
    return normalized


def load_official_subset(
    dataset_root: str | Path,
    horizon: str,
) -> list[dict[str, Any]]:
    root = Path(dataset_root).expanduser().resolve()
    horizon_norm = str(horizon).casefold().replace(" ", "")
    try:
        filename = HORIZON_FILES[horizon_norm]
    except KeyError as exc:
        raise AdapterError(f"unsupported horizon: {horizon!r}") from exc
    ids = load_official_question_ids(root / "agent_subset_195.json")
    with (root / filename).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise AdapterError(f"{filename} must contain a JSON array")
    by_id: dict[str, dict[str, Any]] = {}
    for item in data:
        if not isinstance(item, dict):
            raise AdapterError(f"{filename} contains a non-object item")
        question_id = item.get("question_id")
        if question_id in by_id:
            raise AdapterError(f"duplicate question_id in {filename}: {question_id}")
        if isinstance(question_id, str):
            by_id[question_id] = item
    missing = [question_id for question_id in ids if question_id not in by_id]
    if missing:
        raise AdapterError(
            f"{filename} is missing {len(missing)} official IDs; first={missing[0]}"
        )
    return [by_id[question_id] for question_id in ids]


def write_json_atomic(path: str | Path, value: Any, *, private: bool = False) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    mode = 0o600 if private else 0o644
    fd, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temp_path = Path(temporary)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temp_path, mode)
        os.replace(temp_path, destination)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise
    return destination


def write_query_free_manifest(
    path: str | Path, episodes: Iterable[SanitizedEpisode]
) -> Path:
    """Write only builder-visible data; evaluator labels cannot enter this file."""

    return write_json_atomic(
        path,
        {
            "manifest_version": "memlens-query-free-v0.1",
            "episodes": [episode.to_dict() for episode in episodes],
        },
        private=False,
    )

