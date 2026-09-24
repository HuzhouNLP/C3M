"""Benchmark-native, query-blind Raw Memory Nodes for the 2.x protocol."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .adapter import (
    PrivateEpisodeManifest,
    SanitizedEpisode,
    adapt_item,
    assert_query_free,
)


RAW_NODE_SCHEMA_VERSION = "memlens-raw-node-v2.1"


def _stable_id(prefix: str, value: Any, *, size: int = 24) -> str:
    material = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return f"{prefix}_{hashlib.sha256(material).hexdigest()[:size]}"


@dataclass(frozen=True, slots=True)
class RawMemoryNode:
    node_id: str
    episode_ref: str
    session_ref: str
    ingestion_index: int
    session_time: Mapping[str, Any]
    turn_ref: str
    turn_position: int
    text: str
    media_occurrence_refs: tuple[str, ...]
    previous_node_id: str | None
    next_node_id: str | None

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["media_occurrence_refs"] = list(self.media_occurrence_refs)
        assert_query_free(value)
        return value


@dataclass(frozen=True, slots=True)
class RawEpisode:
    episode_ref: str
    horizon: str
    nodes: tuple[RawMemoryNode, ...]

    def to_dict(self) -> dict[str, Any]:
        value = {
            "schema_version": RAW_NODE_SCHEMA_VERSION,
            "episode_ref": self.episode_ref,
            "horizon": self.horizon,
            "nodes": [node.to_dict() for node in self.nodes],
        }
        assert_query_free(value)
        return value


@dataclass(frozen=True, slots=True)
class EpisodeBundle:
    """In-memory boundary joining safe nodes with evaluator-private metadata."""

    raw_episode: RawEpisode
    private_manifest: PrivateEpisodeManifest
    raw_item: Mapping[str, Any]


def build_raw_episode(episode: SanitizedEpisode) -> RawEpisode:
    """Create one node for every non-empty user turn; assistant turns stay absent."""

    drafts: list[dict[str, Any]] = []
    for session in episode.sessions:
        for turn_position, turn in enumerate(session.turns, start=1):
            if turn.role != "user":
                continue
            media = tuple(item.occurrence_ref for item in turn.media_occurrences)
            if not turn.text.strip() and not media:
                continue
            node_id = _stable_id(
                "rn",
                [
                    RAW_NODE_SCHEMA_VERSION,
                    episode.episode_ref,
                    session.session_ref,
                    turn.turn_ref,
                    turn.text,
                    media,
                ],
            )
            drafts.append(
                {
                    "node_id": node_id,
                    "episode_ref": episode.episode_ref,
                    "session_ref": session.session_ref,
                    "ingestion_index": session.ingestion_index,
                    "session_time": dict(session.session_time),
                    "turn_ref": turn.turn_ref,
                    "turn_position": turn_position,
                    "text": turn.text,
                    "media_occurrence_refs": media,
                }
            )
    positions_by_session: dict[str, list[int]] = {}
    for index, draft in enumerate(drafts):
        positions_by_session.setdefault(draft["session_ref"], []).append(index)
    neighbors: dict[int, tuple[str | None, str | None]] = {}
    for positions in positions_by_session.values():
        for offset, index in enumerate(positions):
            previous = drafts[positions[offset - 1]]["node_id"] if offset else None
            following = (
                drafts[positions[offset + 1]]["node_id"]
                if offset + 1 < len(positions)
                else None
            )
            neighbors[index] = (previous, following)

    nodes: list[RawMemoryNode] = []
    for index, draft in enumerate(drafts):
        previous, following = neighbors[index]
        nodes.append(
            RawMemoryNode(
                **draft,
                previous_node_id=previous,
                next_node_id=following,
            )
        )
    raw = RawEpisode(
        episode_ref=episode.episode_ref,
        horizon=episode.horizon,
        nodes=tuple(nodes),
    )
    assert_query_free(raw.to_dict())
    return raw


def _manifest_question_ids(split: Mapping[str, Any]) -> tuple[str, ...]:
    """Extract ordered development IDs from either supported private manifest.

    Historical dev24/dev34 manifests store a ``development_questions`` list.
    The later cross-horizon dev34 input audit instead stores the same ordered
    IDs under ``question_ids`` and keeps evaluator diagnostics in ``questions``.
    Both are evaluator-private manifests; only opaque IDs are used here to load
    the query-free history from the official dataset.
    """

    specs = split.get("development_questions")
    if isinstance(specs, Sequence) and not isinstance(specs, (str, bytes)):
        ids = tuple(
            str(spec.get("question_id", ""))
            for spec in specs
            if isinstance(spec, Mapping)
        )
        if len(ids) != len(specs):
            raise ValueError("split manifest development_questions has a non-object record")
    else:
        raw_ids = split.get("question_ids")
        if not isinstance(raw_ids, Sequence) or isinstance(raw_ids, (str, bytes)):
            raise ValueError("split manifest has no development_questions or question_ids list")
        ids = tuple(str(value) for value in raw_ids)
    if not ids or any(not value or value == "None" for value in ids):
        raise ValueError("split manifest has an empty question ID")
    if len(ids) != len(set(ids)):
        raise ValueError("split manifest has duplicate question IDs")
    declared = split.get("question_count")
    if declared is not None and declared != len(ids):
        raise ValueError("split manifest question_count does not match question IDs")
    return ids


def load_manifest_bundles(
    *,
    dataset_root: str | Path,
    split_manifest_path: str | Path,
    horizon: str = "32k",
) -> tuple[EpisodeBundle, ...]:
    """Load a private manifest's episodes in frozen ID order.

    The returned writer-facing ``RawEpisode`` contains no question, answer,
    gold evidence, task type, original session ID, or filesystem image path.
    Those evaluator-only fields remain inside each ``PrivateEpisodeManifest``.
    """

    root = Path(dataset_root).expanduser().resolve()
    split_path = Path(split_manifest_path).expanduser().resolve()
    split = json.loads(split_path.read_text(encoding="utf-8"))
    if not isinstance(split, Mapping):
        raise ValueError("split manifest must contain a JSON object")
    manifest_horizon = split.get("horizon")
    if manifest_horizon is not None and str(manifest_horizon).casefold() != horizon.casefold():
        raise ValueError("split manifest horizon does not match requested horizon")
    dev_ids = _manifest_question_ids(split)
    data_path = root / f"dataset_{horizon.casefold()}.json"
    raw_data = json.loads(data_path.read_text(encoding="utf-8"))
    by_id = {str(item.get("question_id")): item for item in raw_data}
    missing = [question_id for question_id in dev_ids if question_id not in by_id]
    if missing:
        raise ValueError(f"development question missing from dataset: {missing[0]}")

    bundles: list[EpisodeBundle] = []
    for question_id in dev_ids:
        item = by_id[question_id]
        sanitized, private = adapt_item(
            item,
            dataset_root=root,
            horizon=horizon,
            namespace=RAW_NODE_SCHEMA_VERSION,
        )
        raw_episode = build_raw_episode(sanitized)
        bundles.append(
            EpisodeBundle(
                raw_episode=raw_episode,
                private_manifest=private,
                raw_item=item,
            )
        )
    return tuple(bundles)


def load_dev24_bundles(
    *,
    dataset_root: str | Path,
    split_manifest_path: str | Path,
    horizon: str = "32k",
) -> tuple[EpisodeBundle, ...]:
    """Backward-compatible name for loading a development manifest's bundles."""

    return load_manifest_bundles(
        dataset_root=dataset_root,
        split_manifest_path=split_manifest_path,
        horizon=horizon,
    )


def user_only_evidence_audit(item: Mapping[str, Any]) -> dict[str, int]:
    """Count gold-marked evidence turns by role without exposing their content."""

    gold = {str(value) for value in item.get("answer_session_ids", ())}
    user = assistant = marked = 0
    for session_id, session in zip(
        item.get("haystack_session_ids", ()),
        item.get("haystack_sessions", ()),
        strict=True,
    ):
        if str(session_id) not in gold:
            continue
        turns = (
            session.get("session", session.get("turns", ()))
            if isinstance(session, Mapping)
            else session
        )
        for turn in turns:
            if not isinstance(turn, Mapping) or not turn.get("has_answer"):
                continue
            marked += 1
            role = str(turn.get("role", "")).strip().casefold()
            if role == "user":
                user += 1
            elif role in {"assistant", "ai assistant"}:
                assistant += 1
    return {"marked": marked, "user": user, "assistant": assistant}
