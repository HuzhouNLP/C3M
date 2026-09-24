"""Hash-locked manifests for dev-only experiment artifacts.

A freeze manifest does not duplicate evaluator-private artifacts.  It records
their paths, byte sizes, and SHA-256 digests so that later development can
detect an accidental baseline overwrite without exposing their contents.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from c3m.cache import canonical_digest
from c3m.data.manifest import write_json_atomic


BASELINE_METHODS = (
    "moviechat-inspired-index",
    "resum-mm",
    "c3m-prospective-index",
    "memrefine-index",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_paths(output_root: Path) -> tuple[Path, ...]:
    latest = output_root / "latest_judge_summary.json"
    if not latest.is_file():
        raise FileNotFoundError(latest)
    summary = json.loads(latest.read_text(encoding="utf-8"))
    prediction_hash = str(summary["prediction_sha256"])
    judge_root = output_root / "judge" / prediction_hash[:16]
    paths = [
        output_root / "run_config.json",
        output_root / "raw_nodes.json",
        output_root / "node_embeddings.json",
        output_root / "query_embeddings.private.json",
        latest,
        judge_root / "summary.json",
        judge_root / "judge.jsonl",
    ]
    for method in BASELINE_METHODS:
        paths.extend(
            (
                output_root / "indexes" / f"{method}.json",
                output_root / "predictions" / f"{method}.json",
                output_root / "retrieval" / f"{method}.private.json",
                judge_root / f"{method}.details.json",
            )
        )
    return tuple(paths)


def _source_paths(repository_root: Path) -> tuple[Path, ...]:
    relative = (
        "scripts/run_dev24_baselines.py",
        "llm_judge.py",
        "c3m/baselines/common.py",
        "c3m/baselines/moviechat.py",
        "c3m/baselines/resum.py",
        "c3m/baselines/c3m.py",
        "c3m/baselines/memrefine.py",
        "c3m/data/adapter.py",
        "c3m/data/raw_nodes.py",
        "c3m/index/model.py",
        "c3m/index/routing.py",
    )
    return tuple(repository_root / value for value in relative)


def _records(paths: Iterable[Path], *, repository_root: Path) -> list[dict[str, Any]]:
    records = []
    for path in sorted(paths):
        if not path.is_file():
            raise FileNotFoundError(path)
        records.append(
            {
                "path": str(path.relative_to(repository_root)),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return records


def create_dev24_baseline_freeze(
    *,
    repository_root: Path,
    output_root: Path,
    destination: Path,
) -> Mapping[str, Any]:
    """Validate the completed four-baseline run and write a hash lock."""

    run_config = json.loads((output_root / "run_config.json").read_text(encoding="utf-8"))
    summary = json.loads(
        (output_root / "latest_judge_summary.json").read_text(encoding="utf-8")
    )
    if tuple(run_config.get("methods", ())) != BASELINE_METHODS:
        raise ValueError("run_config does not contain the frozen four baseline order")
    if set(summary.get("methods", {})) != set(BASELINE_METHODS):
        raise ValueError("judge summary is not the complete four-baseline result")
    totals = {
        method: int(summary["methods"][method]["overall"]["total"])
        for method in BASELINE_METHODS
    }
    if set(totals.values()) != {24}:
        raise ValueError("every frozen baseline must contain exactly 24 dev questions")

    artifacts = _records(
        _artifact_paths(output_root), repository_root=repository_root
    )
    sources = _records(_source_paths(repository_root), repository_root=repository_root)
    stable = {
        "schema_version": "memlens-dev24-baseline-freeze-v0.1",
        "scope": "development-only; not official195",
        "run_config_sha256": run_config["canonical_sha256"],
        "prediction_sha256": summary["prediction_sha256"],
        "methods": list(BASELINE_METHODS),
        "scores": {
            method: dict(summary["methods"][method]["overall"])
            for method in BASELINE_METHODS
        },
        "artifacts": artifacts,
        "source_files": sources,
    }
    payload = {
        **stable,
        "freeze_id": canonical_digest(stable),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    write_json_atomic(destination, payload)
    return payload


def verify_freeze(
    manifest_path: Path,
    *,
    repository_root: Path,
) -> tuple[str, ...]:
    """Return mismatch descriptions; an empty tuple means the freeze is intact."""

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    mismatches: list[str] = []
    stable = {
        key: value
        for key, value in payload.items()
        if key not in {"freeze_id", "created_utc"}
    }
    if canonical_digest(stable) != payload.get("freeze_id"):
        mismatches.append("freeze manifest payload digest changed")
    for section in ("artifacts", "source_files"):
        for record in payload.get(section, ()):
            path = repository_root / str(record["path"])
            if not path.is_file():
                mismatches.append(f"missing: {record['path']}")
                continue
            if path.stat().st_size != int(record["bytes"]):
                mismatches.append(f"size changed: {record['path']}")
                continue
            if sha256_file(path) != str(record["sha256"]):
                mismatches.append(f"sha256 changed: {record['path']}")
    return tuple(mismatches)
