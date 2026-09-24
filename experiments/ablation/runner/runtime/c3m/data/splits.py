"""Evaluator-only source grouping and deterministic development splits.

Nothing returned by this module is a Card-Builder input.  It intentionally
reads gold session identifiers and original media provenance solely to keep
development evidence sources disjoint from the official 195-question set.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import urlsplit, urlunsplit

from .adapter import AdapterError


SOURCE_GROUP_VERSION = "memlens-gold-source-groups-v0.1"
DEV_SPLIT_VERSION = "memlens-p1-dev-split-v0.1"


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return _sha256_bytes(payload)


def _normalize_url(value: str) -> str:
    parts = urlsplit(value.strip())
    if parts.scheme.casefold() not in {"http", "https"} or not parts.netloc:
        return ""
    return urlunsplit(
        (
            parts.scheme.casefold(),
            parts.netloc.casefold(),
            parts.path,
            parts.query,
            "",  # fragments do not identify a different source asset
        )
    )


def _raw_session(item: Mapping[str, Any], index: int) -> Sequence[Mapping[str, Any]]:
    sessions = item.get("haystack_sessions")
    if not isinstance(sessions, Sequence) or isinstance(sessions, (str, bytes)):
        raise AdapterError("haystack_sessions must be a sequence")
    session = sessions[index]
    if isinstance(session, Mapping):
        session = session.get("session", session.get("turns", []))
    if not isinstance(session, Sequence) or isinstance(session, (str, bytes)):
        raise AdapterError("gold session must contain a turn sequence")
    return session


def _image_file(image: Any) -> str | None:
    if isinstance(image, str) and image:
        return image
    if isinstance(image, Mapping):
        for name in ("file", "path", "file_path", "img_file"):
            value = image.get(name)
            if isinstance(value, str) and value:
                return value
    return None


def _image_path(dataset_root: Path, raw: str) -> Path | None:
    path = Path(raw)
    if not path.is_absolute():
        path = dataset_root / "release_images" / path
    path = path.resolve()
    allowed = (dataset_root / "release_images").resolve()
    try:
        path.relative_to(allowed)
    except ValueError:
        return None
    return path if path.is_file() else None


def gold_source_tokens(
    item: Mapping[str, Any], *, dataset_root: str | Path
) -> frozenset[str]:
    """Return private provenance tokens for all gold sessions in one item.

    The union uses original session IDs, release media identities, and
    non-empty source URLs.  Exact media bytes are deliberately *not* an extra
    grouping key: the preregistered split rule is provenance-based, and adding
    pixel hashes changes the documented 24/570 boundary.  Transitive sharing
    is handled later by :func:`build_source_groups`.
    """

    root = Path(dataset_root).expanduser().resolve()
    session_ids = item.get("haystack_session_ids")
    answer_ids = item.get("answer_session_ids")
    if not isinstance(session_ids, Sequence) or isinstance(session_ids, (str, bytes)):
        raise AdapterError("haystack_session_ids must be a sequence")
    if not isinstance(answer_ids, Sequence) or isinstance(answer_ids, (str, bytes)):
        raise AdapterError("answer_session_ids must be a sequence")
    gold_ids = {str(value) for value in answer_ids}
    tokens: set[str] = set()
    for index, raw_session_id in enumerate(session_ids):
        session_id = str(raw_session_id)
        if session_id not in gold_ids:
            continue
        tokens.add("session:" + session_id)
        for turn in _raw_session(item, index):
            if not isinstance(turn, Mapping):
                continue
            images = turn.get("images", []) or []
            if not isinstance(images, Sequence) or isinstance(images, (str, bytes)):
                continue
            for image in images:
                raw_file = _image_file(image)
                if raw_file:
                    # Release image names are stable source identities.  Do not
                    # silently broaden this to perceptual/exact-pixel grouping;
                    # doing so would define a different split.
                    tokens.add("media-file:" + raw_file)
                    # Validate that the declared local source exists even
                    # though the path itself, rather than its bytes, is the key.
                    _image_path(root, raw_file)
                if isinstance(image, Mapping):
                    for name, value in image.items():
                        if "url" not in str(name).casefold():
                            continue
                        if isinstance(value, str):
                            normalized = _normalize_url(value)
                            if normalized:
                                tokens.add("source-url:" + normalized)
    if not tokens:
        # Do not accidentally connect unrelated no-source questions.  This
        # isolated token is evaluator-only and deterministic.
        question_id = item.get("question_id")
        tokens.add("isolated-question:" + str(question_id))
    return frozenset(tokens)


@dataclass(frozen=True, slots=True)
class SourceGroups:
    group_by_question: Mapping[str, str]
    members_by_group: Mapping[str, tuple[str, ...]]
    token_digest_by_question: Mapping[str, str]


class _UnionFind:
    def __init__(self, values: Iterable[str]):
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        a, b = self.find(left), self.find(right)
        if a == b:
            return
        # Stable root independent of iteration order.
        small, large = sorted((a, b))
        self.parent[large] = small


def build_source_groups(
    items: Sequence[Mapping[str, Any]], *, dataset_root: str | Path
) -> SourceGroups:
    """Build transitive gold-evidence source components."""

    ids = [str(item.get("question_id")) for item in items]
    if any(value in {"", "None"} for value in ids) or len(ids) != len(set(ids)):
        raise AdapterError("question IDs must be present and unique")
    union = _UnionFind(ids)
    owner_by_token: dict[str, str] = {}
    tokens_by_question: dict[str, frozenset[str]] = {}
    for item, question_id in zip(items, ids, strict=True):
        tokens = gold_source_tokens(item, dataset_root=dataset_root)
        tokens_by_question[question_id] = tokens
        for token in tokens:
            previous = owner_by_token.setdefault(token, question_id)
            union.union(question_id, previous)

    raw_members: dict[str, list[str]] = {}
    for question_id in ids:
        raw_members.setdefault(union.find(question_id), []).append(question_id)
    group_by_question: dict[str, str] = {}
    members_by_group: dict[str, tuple[str, ...]] = {}
    for members in raw_members.values():
        ordered = tuple(sorted(members))
        group_id = "sg_" + _canonical_hash(ordered)[:20]
        members_by_group[group_id] = ordered
        for question_id in ordered:
            group_by_question[question_id] = group_id
    return SourceGroups(
        group_by_question=group_by_question,
        members_by_group=dict(sorted(members_by_group.items())),
        token_digest_by_question={
            question_id: _canonical_hash(sorted(tokens))
            for question_id, tokens in tokens_by_question.items()
        },
    )


def source_disjoint_candidates(
    items: Sequence[Mapping[str, Any]],
    *,
    official_question_ids: Iterable[str],
    groups: SourceGroups,
) -> tuple[str, ...]:
    official = {str(value) for value in official_question_ids}
    all_ids = {str(item.get("question_id")) for item in items}
    missing = official - all_ids
    if missing:
        raise AdapterError(f"official IDs missing from data: {sorted(missing)[0]}")
    official_groups = {groups.group_by_question[value] for value in official}
    return tuple(
        sorted(
            question_id
            for question_id in all_ids - official
            if groups.group_by_question[question_id] not in official_groups
        )
    )


def stratified_question_split(
    items: Sequence[Mapping[str, Any]],
    *,
    candidate_ids: Iterable[str],
    groups: SourceGroups,
    counts: Mapping[str, int],
    seed: int = 42,
    required_ids: Iterable[str] = (),
) -> tuple[str, ...]:
    """Select a reproducible type-stratified split with one item per source group."""

    by_id = {str(item.get("question_id")): item for item in items}
    candidates = set(candidate_ids)
    required = tuple(str(value) for value in required_ids)
    if not set(required) <= candidates:
        raise AdapterError("required split IDs must be source-disjoint candidates")
    selected: list[str] = []
    used_groups: set[str] = set()
    selected_counts = {name: 0 for name in counts}
    for question_id in required:
        question_type = str(by_id[question_id].get("question_type"))
        if question_type not in counts:
            raise AdapterError(f"required ID has unsupported type: {question_type}")
        group = groups.group_by_question[question_id]
        if group in used_groups:
            raise AdapterError("required IDs share a gold source group")
        selected.append(question_id)
        used_groups.add(group)
        selected_counts[question_type] += 1
    if any(selected_counts[name] > count for name, count in counts.items()):
        raise AdapterError("required IDs exceed requested type counts")

    rng = random.Random(seed)
    for question_type, target in counts.items():
        pool = [
            question_id
            for question_id in candidates
            if str(by_id[question_id].get("question_type")) == question_type
            and question_id not in selected
        ]
        pool.sort()
        rng.shuffle(pool)
        for question_id in pool:
            if selected_counts[question_type] >= target:
                break
            group = groups.group_by_question[question_id]
            if group in used_groups:
                continue
            selected.append(question_id)
            used_groups.add(group)
            selected_counts[question_type] += 1
        if selected_counts[question_type] != target:
            raise AdapterError(f"not enough source-disjoint items for {question_type}")
    return tuple(selected)
