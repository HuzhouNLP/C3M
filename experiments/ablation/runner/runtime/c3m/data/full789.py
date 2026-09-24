"""Evaluator-private Full-789 manifests and development-overlap audits.

The functions in this module are deliberately outside the writer-facing data
adapter.  They inspect raw MemLens rows, gold provenance, and development
membership only to freeze the evaluator-side scope of an ``all789`` run.
Nothing returned here is a valid Card Builder input.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from c3m.budget import approximate_token_count

from .adapter import AdapterError, adapt_item, assert_query_free
from .manifest import HORIZON_FILES, write_json_atomic
from .raw_nodes import RAW_NODE_SCHEMA_VERSION, build_raw_episode, user_only_evidence_audit
from .splits import SOURCE_GROUP_VERSION, build_source_groups


FULL789_MANIFEST_VERSION = "memlens-full789-manifest-v0.1"
STRICT_NO_DEV_SOURCE_VERSION = "memlens-strict-no-dev-source-v0.1"

EXPECTED_FULL789_QUESTION_COUNT = 789
EXPECTED_FULL789_TYPE_COUNTS: dict[str, int] = {
    "information_extraction": 246,
    "multi_session_reasoning": 143,
    "temporal_reasoning": 194,
    "knowledge_update": 116,
    "answer_refusal": 90,
}


def canonical_sha256(value: Any) -> str:
    """Return a deterministic digest for JSON-compatible evaluator metadata."""

    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Hash a local input without depending on its absolute path."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalize_horizon(horizon: str) -> str:
    normalized = str(horizon).casefold().replace(" ", "")
    if normalized not in HORIZON_FILES:
        raise AdapterError(f"unsupported horizon: {horizon!r}")
    return normalized


def _require_json_array(path: Path) -> list[dict[str, Any]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise AdapterError(f"unable to read dataset file: {path}") from exc
    except json.JSONDecodeError as exc:
        raise AdapterError(f"invalid dataset JSON: {path}") from exc
    if not isinstance(payload, list):
        raise AdapterError(f"{path.name} must contain a JSON array")
    if any(not isinstance(item, dict) for item in payload):
        raise AdapterError(f"{path.name} contains a non-object item")
    return payload


def _normalized_expected_counts(
    expected_question_count: int,
    expected_type_counts: Mapping[str, int],
) -> dict[str, int]:
    if isinstance(expected_question_count, bool) or expected_question_count < 0:
        raise ValueError("expected_question_count must be a non-negative integer")
    normalized: dict[str, int] = {}
    for raw_type, raw_count in expected_type_counts.items():
        question_type = str(raw_type)
        if not question_type:
            raise ValueError("expected type names must be non-empty")
        if isinstance(raw_count, bool) or not isinstance(raw_count, int) or raw_count < 0:
            raise ValueError("expected type counts must be non-negative integers")
        normalized[question_type] = raw_count
    if sum(normalized.values()) != expected_question_count:
        raise ValueError("expected type counts must sum to expected_question_count")
    return dict(sorted(normalized.items()))


def question_ids_and_type_counts(
    items: Sequence[Mapping[str, Any]],
    *,
    expected_question_count: int = EXPECTED_FULL789_QUESTION_COUNT,
    expected_type_counts: Mapping[str, int] = EXPECTED_FULL789_TYPE_COUNTS,
) -> tuple[tuple[str, ...], dict[str, int]]:
    """Validate the full dataset contract and return its serialized ID order."""

    expected = _normalized_expected_counts(
        expected_question_count, expected_type_counts
    )
    if isinstance(items, (str, bytes)) or not isinstance(items, Sequence):
        raise AdapterError("dataset items must be a sequence")
    if len(items) != expected_question_count:
        raise AdapterError(
            f"expected {expected_question_count} questions, found {len(items)}"
        )

    ids: list[str] = []
    types: Counter[str] = Counter()
    for index, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise AdapterError(f"dataset item {index} is not an object")
        question_id = item.get("question_id")
        if not isinstance(question_id, str) or not question_id:
            raise AdapterError(f"dataset item {index} has no question_id")
        question_type = item.get("question_type")
        if not isinstance(question_type, str) or not question_type:
            raise AdapterError(f"dataset item {question_id} has no question_type")
        ids.append(question_id)
        types[question_type] += 1
    if len(ids) != len(set(ids)):
        duplicates = sorted(
            question_id for question_id, count in Counter(ids).items() if count > 1
        )
        raise AdapterError(f"dataset has duplicate question_id: {duplicates[0]}")
    actual = dict(sorted(types.items()))
    if actual != expected:
        raise AdapterError(
            "question-type distribution mismatch: "
            f"expected {expected}, found {actual}"
        )
    return tuple(ids), actual


def _horizon_metadata(
    path: Path,
    items: Sequence[Mapping[str, Any]],
    *,
    expected_question_count: int,
    expected_type_counts: Mapping[str, int],
) -> dict[str, Any]:
    ids, type_counts = question_ids_and_type_counts(
        items,
        expected_question_count=expected_question_count,
        expected_type_counts=expected_type_counts,
    )
    return {
        "file": path.name,
        "byte_count": path.stat().st_size,
        "sha256": sha256_file(path),
        "question_count": len(ids),
        "unique_question_count": len(set(ids)),
        "question_ids_ordered_sha256": canonical_sha256(list(ids)),
        "question_ids_set_sha256": canonical_sha256(sorted(ids)),
        "question_type_counts": type_counts,
        # This stays evaluator-side and makes a future ordering change visible.
        "question_ids": list(ids),
    }


def load_full789_horizon_with_cross_horizon_audit(
    dataset_root: str | Path,
    *,
    horizon: str = "32k",
    expected_question_count: int = EXPECTED_FULL789_QUESTION_COUNT,
    expected_type_counts: Mapping[str, int] = EXPECTED_FULL789_TYPE_COUNTS,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load one horizon while fail-closing on all four horizon contracts.

    Other horizon payloads are released after their ID/type audit, so P0 does
    not retain all four large JSON arrays in memory at once.
    """

    target_horizon = _normalize_horizon(horizon)
    root = Path(dataset_root).expanduser().resolve()
    metadata_by_horizon: dict[str, dict[str, Any]] = {}
    target_items: list[dict[str, Any]] | None = None
    for current_horizon, filename in HORIZON_FILES.items():
        path = root / filename
        items = _require_json_array(path)
        metadata_by_horizon[current_horizon] = _horizon_metadata(
            path,
            items,
            expected_question_count=expected_question_count,
            expected_type_counts=expected_type_counts,
        )
        if current_horizon == target_horizon:
            target_items = items

    if target_items is None:  # Defensive; HORIZON_FILES already validates this.
        raise AssertionError(f"target horizon was not loaded: {target_horizon}")
    reference = metadata_by_horizon["32k"]
    id_sets_identical = all(
        value["question_ids_set_sha256"] == reference["question_ids_set_sha256"]
        for value in metadata_by_horizon.values()
    )
    ordered_ids_identical = all(
        value["question_ids_ordered_sha256"]
        == reference["question_ids_ordered_sha256"]
        for value in metadata_by_horizon.values()
    )
    if not id_sets_identical:
        raise AdapterError("MemLens horizon question-ID sets are not identical")
    if not ordered_ids_identical:
        raise AdapterError("MemLens horizon question-ID order is not identical")
    return target_items, {
        "checked_horizons": list(HORIZON_FILES),
        "id_sets_identical": True,
        "ordered_question_ids_identical": True,
        "horizons": metadata_by_horizon,
    }


def _original_session_ids(item: Mapping[str, Any]) -> tuple[str, ...]:
    raw_sessions = item.get("haystack_sessions")
    session_ids = item.get("haystack_session_ids")
    if not isinstance(raw_sessions, Sequence) or isinstance(raw_sessions, (str, bytes)):
        raise AdapterError("haystack_sessions must be a sequence")
    if not isinstance(session_ids, Sequence) or isinstance(session_ids, (str, bytes)):
        raise AdapterError("haystack_session_ids must be a sequence")
    if len(session_ids) != len(raw_sessions):
        raise AdapterError("haystack_session_ids length does not match haystack_sessions")
    result = tuple(str(value) for value in session_ids)
    if any(not value or value == "None" for value in result):
        raise AdapterError("haystack_session_ids contains an empty ID")
    return result


def _image_binding_records(private_manifest: Any) -> list[dict[str, Any]]:
    """Return private, reproducible bindings without writing source paths out."""

    records = []
    for occurrence_ref, source in sorted(private_manifest.media_by_occurrence.items()):
        records.append(
            {
                "occurrence_ref": occurrence_ref,
                "source_session_id": source.original_session_id,
                "source_path_sha256": hashlib.sha256(
                    source.source_path.encode("utf-8")
                ).hexdigest(),
                "raw_sha256": source.raw_sha256,
            }
        )
    return records


def _adapter_source_audit() -> dict[str, Any]:
    directory = Path(__file__).resolve().parent
    files = {
        "adapter.py": sha256_file(directory / "adapter.py"),
        "raw_nodes.py": sha256_file(directory / "raw_nodes.py"),
    }
    return {
        "raw_node_schema_version": RAW_NODE_SCHEMA_VERSION,
        "source_files": files,
        "implementation_sha256": canonical_sha256(files),
    }


def build_full789_manifest(
    items: Sequence[Mapping[str, Any]],
    *,
    dataset_root: str | Path,
    horizon: str,
    cross_horizon_audit: Mapping[str, Any],
    expected_question_count: int = EXPECTED_FULL789_QUESTION_COUNT,
    expected_type_counts: Mapping[str, int] = EXPECTED_FULL789_TYPE_COUNTS,
) -> dict[str, Any]:
    """Build the immutable evaluator-side input manifest for one full horizon."""

    horizon_norm = _normalize_horizon(horizon)
    root = Path(dataset_root).expanduser().resolve()
    ids, type_counts = question_ids_and_type_counts(
        items,
        expected_question_count=expected_question_count,
        expected_type_counts=expected_type_counts,
    )
    if not cross_horizon_audit.get("id_sets_identical"):
        raise AdapterError("full789 manifest requires a successful horizon ID-set audit")
    if not cross_horizon_audit.get("ordered_question_ids_identical"):
        raise AdapterError("full789 manifest requires a successful horizon order audit")
    horizon_metadata = cross_horizon_audit.get("horizons", {}).get(horizon_norm)
    if not isinstance(horizon_metadata, Mapping):
        raise AdapterError(f"cross-horizon audit lacks {horizon_norm} metadata")
    if horizon_metadata.get("question_ids_ordered_sha256") != canonical_sha256(list(ids)):
        raise AdapterError("full789 items do not match cross-horizon audit order")

    records: list[dict[str, Any]] = []
    total_nodes = total_media = total_marked = total_marked_user = total_marked_assistant = 0
    longest_node_characters = longest_node_approx_tokens = 0
    nodes_over_12000_approx_tokens = 0
    for item, question_id in zip(items, ids, strict=True):
        source_session_ids = _original_session_ids(item)
        episode, private = adapt_item(
            item,
            dataset_root=root,
            horizon=horizon_norm,
            namespace=RAW_NODE_SCHEMA_VERSION,
        )
        raw_episode = build_raw_episode(episode)
        sanitized_payload = episode.to_dict()
        raw_payload = raw_episode.to_dict()
        # These assertions are intentionally repeated here as a preflight audit.
        assert_query_free(sanitized_payload)
        assert_query_free(raw_payload)

        nodes = raw_episode.nodes
        node_tokens = [approximate_token_count(node.text) for node in nodes]
        node_characters = [len(node.text) for node in nodes]
        image_bindings = _image_binding_records(private)
        evidence = user_only_evidence_audit(item)
        total_nodes += len(nodes)
        total_media += len(image_bindings)
        total_marked += evidence["marked"]
        total_marked_user += evidence["user"]
        total_marked_assistant += evidence["assistant"]
        longest_node_characters = max(longest_node_characters, max(node_characters, default=0))
        longest_node_approx_tokens = max(
            longest_node_approx_tokens, max(node_tokens, default=0)
        )
        nodes_over_12000_approx_tokens += sum(
            count > 12_000 for count in node_tokens
        )
        records.append(
            {
                "question_id": question_id,
                "question_type": item["question_type"],
                "question_subtype": item.get("question_subtype"),
                "original_session_ids_in_order": list(source_session_ids),
                "original_session_ids_sha256": canonical_sha256(list(source_session_ids)),
                "raw_node_adapter": {
                    "episode_ref": raw_episode.episode_ref,
                    "raw_node_count": len(nodes),
                    "raw_node_sha256": canonical_sha256(raw_payload),
                    "adapter_output_sha256": canonical_sha256(
                        {
                            "sanitized_episode": sanitized_payload,
                            "raw_episode": raw_payload,
                        }
                    ),
                },
                "image_binding_audit": {
                    "all_paths_within_release_images": True,
                    "media_occurrence_count": len(image_bindings),
                    "unique_media_asset_count": len(
                        {binding["raw_sha256"] for binding in image_bindings}
                    ),
                    "bindings_sha256": canonical_sha256(image_bindings),
                    "bindings": image_bindings,
                },
                "user_only_evidence_audit": evidence,
                "payload_audit": {
                    "longest_raw_node_characters": max(node_characters, default=0),
                    "longest_raw_node_approx_tokens": max(node_tokens, default=0),
                    "raw_nodes_over_12000_approx_tokens": sum(
                        count > 12_000 for count in node_tokens
                    ),
                },
                "private_field_isolation_audit": {
                    "sanitized_episode_query_free": True,
                    "raw_episode_query_free": True,
                    "private_manifest_excluded_from_builder_payload": True,
                    "sanitized_episode_sha256": canonical_sha256(sanitized_payload),
                    "raw_episode_sha256": canonical_sha256(raw_payload),
                },
            }
        )

    if len(records) != expected_question_count:
        raise AssertionError("full789 record coverage drifted")
    return {
        "private_manifest": True,
        "schema_version": FULL789_MANIFEST_VERSION,
        "scope": "MemLens all789 evaluator-side main-table input; includes development questions",
        "horizon": horizon_norm,
        "selector": "all serialized dataset rows in canonical dataset order",
        "not_constructed_from_agent_subset_195": True,
        "dataset": dict(horizon_metadata),
        "cross_horizon_id_audit": dict(cross_horizon_audit),
        "question_count": len(ids),
        "unique_question_count": len(set(ids)),
        "question_ids": list(ids),
        "question_ids_ordered_sha256": canonical_sha256(list(ids)),
        "question_ids_set_sha256": canonical_sha256(sorted(ids)),
        "question_type_counts": type_counts,
        "raw_node_adapter": _adapter_source_audit(),
        "aggregate_preflight_audit": {
            "raw_node_count": total_nodes,
            "image_occurrence_count": total_media,
            "gold_marked_turns": total_marked,
            "gold_marked_user_turns": total_marked_user,
            "gold_marked_assistant_turns": total_marked_assistant,
            "longest_raw_node_characters": longest_node_characters,
            "longest_raw_node_approx_tokens": longest_node_approx_tokens,
            "raw_nodes_over_12000_approx_tokens": nodes_over_12000_approx_tokens,
            "private_field_isolation_passed": True,
        },
        "questions": records,
    }


def _development_records(payload: Mapping[str, Any], *, horizon: str) -> list[Mapping[str, Any]]:
    if payload.get("private_manifest") is not True:
        raise AdapterError("development manifest must be evaluator-private")
    if _normalize_horizon(str(payload.get("horizon"))) != horizon:
        raise AdapterError("development manifest horizon does not match full789 horizon")
    records = payload.get("development_questions")
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        raise AdapterError("development manifest lacks development_questions")
    if any(not isinstance(record, Mapping) for record in records):
        raise AdapterError("development manifest contains a non-object question record")
    return list(records)


def build_strict_no_dev_source_audit(
    items: Sequence[Mapping[str, Any]],
    *,
    dataset_root: str | Path,
    horizon: str,
    development_manifest: Mapping[str, Any],
    development_manifest_sha256: str,
    full789_manifest_sha256: str,
    expected_question_count: int = EXPECTED_FULL789_QUESTION_COUNT,
    expected_type_counts: Mapping[str, int] = EXPECTED_FULL789_TYPE_COUNTS,
) -> dict[str, Any]:
    """Exclude dev IDs and all transitive gold-source neighbours from all789."""

    horizon_norm = _normalize_horizon(horizon)
    ids, _ = question_ids_and_type_counts(
        items,
        expected_question_count=expected_question_count,
        expected_type_counts=expected_type_counts,
    )
    records = _development_records(development_manifest, horizon=horizon_norm)
    dev_ids = tuple(str(record.get("question_id")) for record in records)
    if any(not question_id or question_id == "None" for question_id in dev_ids):
        raise AdapterError("development manifest has an empty question_id")
    if len(dev_ids) != len(set(dev_ids)):
        raise AdapterError("development manifest has duplicate question IDs")
    full_id_set = set(ids)
    missing = sorted(set(dev_ids) - full_id_set)
    if missing:
        raise AdapterError(f"development question is absent from all789: {missing[0]}")

    groups = build_source_groups(items, dataset_root=dataset_root)
    by_id = {str(item["question_id"]): item for item in items}
    for record, question_id in zip(records, dev_ids, strict=True):
        recorded_group = record.get("source_group")
        if recorded_group != groups.group_by_question[question_id]:
            raise AdapterError(
                f"development source-group drift for question_id {question_id}"
            )
        recorded_digest = record.get("source_token_digest")
        if recorded_digest != groups.token_digest_by_question[question_id]:
            raise AdapterError(
                f"development source-token drift for question_id {question_id}"
            )

    dev_id_set = set(dev_ids)
    dev_groups = {groups.group_by_question[question_id] for question_id in dev_ids}
    excluded_ids = tuple(
        question_id
        for question_id in ids
        if question_id in dev_id_set or groups.group_by_question[question_id] in dev_groups
    )
    strict_ids = tuple(question_id for question_id in ids if question_id not in set(excluded_ids))
    if set(excluded_ids) & set(strict_ids):
        raise AssertionError("strict audit split is not disjoint")
    if set(excluded_ids) | set(strict_ids) != full_id_set:
        raise AssertionError("strict audit split does not cover all789")

    def record_for(question_id: str, *, membership: str | None = None) -> dict[str, Any]:
        item = by_id[question_id]
        value = {
            "question_id": question_id,
            "question_type": item["question_type"],
            "question_subtype": item.get("question_subtype"),
            "source_group": groups.group_by_question[question_id],
            "source_token_digest": groups.token_digest_by_question[question_id],
        }
        if membership is not None:
            value["exclusion_reason"] = membership
        return value

    excluded_records = [
        record_for(
            question_id,
            membership=(
                "dev34_question" if question_id in dev_id_set else "shared_dev34_source"
            ),
        )
        for question_id in excluded_ids
    ]
    strict_records = [record_for(question_id) for question_id in strict_ids]
    strict_type_counts = dict(
        sorted(Counter(record["question_type"] for record in strict_records).items())
    )
    excluded_type_counts = dict(
        sorted(Counter(record["question_type"] for record in excluded_records).items())
    )
    strict_groups = sorted({record["source_group"] for record in strict_records})
    excluded_groups = sorted({record["source_group"] for record in excluded_records})
    return {
        "private_manifest": True,
        "schema_version": STRICT_NO_DEV_SOURCE_VERSION,
        "scope": "evaluator-only selection-independence audit; never writer input",
        "horizon": horizon_norm,
        "source_group_version": SOURCE_GROUP_VERSION,
        "full789_manifest_sha256": full789_manifest_sha256,
        "development_manifest": {
            "split_version": development_manifest.get("split_version"),
            "sha256": development_manifest_sha256,
            "question_count": len(dev_ids),
            "question_ids": list(dev_ids),
            "question_ids_ordered_sha256": canonical_sha256(list(dev_ids)),
            "source_group_ids": sorted(dev_groups),
            "source_group_ids_sha256": canonical_sha256(sorted(dev_groups)),
        },
        "all789": {
            "question_count": len(ids),
            "question_ids_ordered_sha256": canonical_sha256(list(ids)),
            "source_group_count": len(groups.members_by_group),
        },
        "dev34_overlap": {
            "question_count": len(excluded_records),
            "additional_shared_source_questions": len(excluded_records) - len(dev_ids),
            "question_ids": list(excluded_ids),
            "question_ids_ordered_sha256": canonical_sha256(list(excluded_ids)),
            "source_group_ids": excluded_groups,
            "source_group_ids_sha256": canonical_sha256(excluded_groups),
            "question_type_counts": excluded_type_counts,
            "questions": excluded_records,
        },
        "strict_no_dev_source": {
            "question_count": len(strict_records),
            "question_ids": list(strict_ids),
            "question_ids_ordered_sha256": canonical_sha256(list(strict_ids)),
            "source_group_ids": strict_groups,
            "source_group_ids_sha256": canonical_sha256(strict_groups),
            "question_type_counts": strict_type_counts,
            "questions": strict_records,
        },
    }


def write_immutable_json(path: str | Path, value: Any, *, private: bool = True) -> Path:
    """Create an immutable artifact, accepting only byte-semantic reruns."""

    destination = Path(path).expanduser().resolve()
    if destination.exists():
        try:
            existing = json.loads(destination.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise AdapterError(f"cannot validate existing immutable manifest: {destination}") from exc
        if canonical_sha256(existing) != canonical_sha256(value):
            raise AdapterError(f"refusing to overwrite immutable manifest: {destination}")
        return destination
    return write_json_atomic(destination, value, private=private)


def load_full789_manifest_question_ids(
    manifest_path: str | Path,
    *,
    horizon: str = "32k",
    expected_question_count: int = EXPECTED_FULL789_QUESTION_COUNT,
) -> tuple[str, ...]:
    """Read a full789 manifest order and reject subset-shaped replacements."""

    path = Path(manifest_path).expanduser().resolve()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AdapterError(f"cannot read full789 manifest: {path}") from exc
    if payload.get("schema_version") != FULL789_MANIFEST_VERSION:
        raise AdapterError("not a full789 manifest")
    if payload.get("private_manifest") is not True:
        raise AdapterError("full789 manifest must remain evaluator-private")
    horizon_norm = _normalize_horizon(horizon)
    if payload.get("horizon") != horizon_norm:
        raise AdapterError("full789 manifest horizon mismatch")
    values = payload.get("question_ids")
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise AdapterError("full789 manifest has no question_ids array")
    ids = tuple(str(value) for value in values)
    if len(ids) != expected_question_count or len(ids) != len(set(ids)):
        raise AdapterError("full789 manifest does not contain the expected unique IDs")
    if payload.get("question_count") != len(ids):
        raise AdapterError("full789 manifest question count mismatch")
    if payload.get("question_ids_ordered_sha256") != canonical_sha256(list(ids)):
        raise AdapterError("full789 manifest question-ID digest mismatch")
    records = payload.get("questions")
    if not isinstance(records, Sequence) or len(records) != len(ids):
        raise AdapterError("full789 manifest question records mismatch")
    record_ids = tuple(
        str(record.get("question_id")) if isinstance(record, Mapping) else ""
        for record in records
    )
    if record_ids != ids:
        raise AdapterError("full789 manifest question record order mismatch")
    return ids


def load_full789_subset(
    dataset_root: str | Path,
    horizon: str,
    manifest_path: str | Path,
    *,
    expected_question_count: int = EXPECTED_FULL789_QUESTION_COUNT,
) -> list[dict[str, Any]]:
    """Load exactly the immutable full789 manifest order for a future runner."""

    horizon_norm = _normalize_horizon(horizon)
    ids = load_full789_manifest_question_ids(
        manifest_path,
        horizon=horizon_norm,
        expected_question_count=expected_question_count,
    )
    root = Path(dataset_root).expanduser().resolve()
    dataset_path = root / HORIZON_FILES[horizon_norm]
    items = _require_json_array(dataset_path)
    payload = json.loads(Path(manifest_path).expanduser().resolve().read_text(encoding="utf-8"))
    dataset = payload.get("dataset")
    if not isinstance(dataset, Mapping):
        raise AdapterError("full789 manifest has no dataset provenance")
    if dataset.get("file") != dataset_path.name:
        raise AdapterError("full789 manifest dataset filename mismatch")
    if dataset.get("sha256") != sha256_file(dataset_path):
        raise AdapterError("full789 manifest dataset SHA-256 mismatch")
    by_id = {str(item.get("question_id")): item for item in items}
    if len(by_id) != len(items):
        raise AdapterError("dataset contains duplicate question IDs")
    if set(by_id) != set(ids):
        raise AdapterError("dataset IDs do not exactly match the full789 manifest")
    return [by_id[question_id] for question_id in ids]
