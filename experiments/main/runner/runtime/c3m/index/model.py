"""Serializable, query-blind two-level index objects used by every policy."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from c3m.budget import approximate_token_count


def _stable_id(prefix: str, value: Any, *, size: int = 24) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return f"{prefix}_{hashlib.sha256(encoded).hexdigest()[:size]}"


def normalized(vector: Sequence[float]) -> tuple[float, ...]:
    array = np.asarray(vector, dtype=np.float64)
    if array.ndim != 1 or not array.size or not np.all(np.isfinite(array)):
        raise ValueError("embedding must be a finite one-dimensional vector")
    norm = float(np.linalg.norm(array))
    if norm <= 0:
        raise ValueError("embedding norm must be positive")
    # ``to_dict()`` writes IEEE-754 floats that already round-trip exactly
    # through JSON.  Dividing those unit vectors by a numerically equivalent
    # ``0.9999999999999999`` norm during ``from_dict()`` changes a few decimal
    # spellings and, in turn, byte-accounting.  Preserve an already-unit vector
    # within a tight floating-point tolerance so snapshot serialization is
    # idempotent; non-unit encoder/centroid vectors still take the normal path.
    if abs(norm - 1.0) <= 1e-12:
        return tuple(float(value) for value in array)
    return tuple(float(value) for value in array / norm)


def centroid(vectors: Iterable[Sequence[float]]) -> tuple[float, ...]:
    material = [np.asarray(value, dtype=np.float64) for value in vectors]
    if not material:
        raise ValueError("cannot compute an empty centroid")
    return normalized(np.mean(np.stack(material), axis=0))


def cosine(left: Sequence[float], right: Sequence[float]) -> float:
    return float(np.dot(np.asarray(left), np.asarray(right)))


@dataclass(frozen=True, slots=True)
class IndexConfig:
    max_entries: int = 24
    leaf_capacity: int = 4
    max_active_text_tokens: int = 4096
    max_active_index_bytes: int = 262_144
    embedding_dimension: int = 256

    def __post_init__(self) -> None:
        for name in (
            "max_entries",
            "leaf_capacity",
            "max_active_text_tokens",
            "max_active_index_bytes",
            "embedding_dimension",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")

    @property
    def max_pages(self) -> int:
        return (self.max_entries + self.leaf_capacity - 1) // self.leaf_capacity

    def to_dict(self) -> dict[str, int]:
        return {
            "max_entries": self.max_entries,
            "leaf_capacity": self.leaf_capacity,
            "max_active_text_tokens": self.max_active_text_tokens,
            "max_active_index_bytes": self.max_active_index_bytes,
            "embedding_dimension": self.embedding_dimension,
        }


@dataclass(frozen=True, slots=True)
class IndexEntry:
    entry_id: str
    member_node_ids: tuple[str, ...]
    vector: tuple[float, ...]
    route_text: str
    kind: str
    fetch_mode: str
    created_step: int
    updated_step: int
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.entry_id or not self.member_node_ids:
            raise ValueError("entry id and member nodes cannot be empty")
        if len(self.member_node_ids) != len(set(self.member_node_ids)):
            raise ValueError("entry contains duplicate member node IDs")
        if self.kind not in {"raw_group", "summary"}:
            raise ValueError("entry kind must be raw_group or summary")
        if self.fetch_mode not in {"raw", "summary"}:
            raise ValueError("entry fetch_mode must be raw or summary")
        if not self.route_text.strip():
            raise ValueError("entry route text cannot be empty")
        object.__setattr__(self, "vector", normalized(self.vector))
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def weight(self) -> int:
        return len(self.member_node_ids)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "member_node_ids": list(self.member_node_ids),
            "vector": list(self.vector),
            "route_text": self.route_text,
            "kind": self.kind,
            "fetch_mode": self.fetch_mode,
            "created_step": self.created_step,
            "updated_step": self.updated_step,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "IndexEntry":
        return cls(
            entry_id=str(value["entry_id"]),
            member_node_ids=tuple(str(item) for item in value["member_node_ids"]),
            vector=tuple(float(item) for item in value["vector"]),
            route_text=str(value["route_text"]),
            kind=str(value["kind"]),
            fetch_mode=str(value["fetch_mode"]),
            created_step=int(value["created_step"]),
            updated_step=int(value["updated_step"]),
            metadata=dict(value.get("metadata", {})),
        )


@dataclass(frozen=True, slots=True)
class IndexPage:
    page_id: str
    entries: tuple[IndexEntry, ...]
    vector: tuple[float, ...]
    route_text: str

    def __post_init__(self) -> None:
        if not self.page_id or not self.entries:
            raise ValueError("page id and entries cannot be empty")
        if len({entry.entry_id for entry in self.entries}) != len(self.entries):
            raise ValueError("page contains duplicate entries")
        object.__setattr__(self, "vector", normalized(self.vector))

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_id": self.page_id,
            "entries": [entry.to_dict() for entry in self.entries],
            "vector": list(self.vector),
            "route_text": self.route_text,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "IndexPage":
        return cls(
            page_id=str(value["page_id"]),
            entries=tuple(IndexEntry.from_dict(item) for item in value["entries"]),
            vector=tuple(float(item) for item in value["vector"]),
            route_text=str(value["route_text"]),
        )


@dataclass(frozen=True, slots=True)
class IndexSnapshot:
    schema_version: str
    method: str
    episode_ref: str
    pages: tuple[IndexPage, ...]
    config: IndexConfig
    writer_stats: Mapping[str, Any]
    query_blind: bool = True

    @property
    def entries(self) -> tuple[IndexEntry, ...]:
        return tuple(entry for page in self.pages for entry in page.entries)

    def validate(self) -> None:
        entries = self.entries
        if not self.query_blind:
            raise ValueError("writer snapshot is not marked query-blind")
        if len(entries) > self.config.max_entries:
            raise ValueError("snapshot exceeds max_entries")
        if len(self.pages) > self.config.max_pages:
            raise ValueError("snapshot exceeds max_pages")
        if any(len(page.entries) > self.config.leaf_capacity for page in self.pages):
            raise ValueError("snapshot exceeds leaf capacity")
        if entries and any(
            len(entry.vector) != self.config.embedding_dimension for entry in entries
        ):
            raise ValueError("snapshot embedding dimension mismatch")
        if len({entry.entry_id for entry in entries}) != len(entries):
            raise ValueError("snapshot contains duplicate entry IDs")
        usage = self.active_usage()
        if usage["text_tokens"] > self.config.max_active_text_tokens:
            raise ValueError("snapshot exceeds active routing-text budget")
        if usage["index_bytes"] > self.config.max_active_index_bytes:
            raise ValueError("snapshot exceeds active index-byte budget")

    def active_usage(self) -> dict[str, int]:
        route_texts = [page.route_text for page in self.pages]
        route_texts.extend(entry.route_text for entry in self.entries)
        text_tokens = sum(approximate_token_count(text) for text in route_texts)
        index_payload = {
            "root": [
                {"page_id": page.page_id, "vector": list(page.vector)}
                for page in self.pages
            ],
            "leaves": [
                {
                    "page_id": page.page_id,
                    "entries": [
                        {
                            "entry_id": entry.entry_id,
                            "members": list(entry.member_node_ids),
                            "vector": list(entry.vector),
                            "kind": entry.kind,
                            "fetch_mode": entry.fetch_mode,
                        }
                        for entry in page.entries
                    ],
                }
                for page in self.pages
            ],
        }
        index_bytes = len(
            json.dumps(
                index_payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        return {
            "text_tokens": text_tokens,
            "index_bytes": index_bytes,
            "entries": len(self.entries),
            "pages": len(self.pages),
            "pointers": sum(len(entry.member_node_ids) for entry in self.entries),
        }

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": self.schema_version,
            "method": self.method,
            "episode_ref": self.episode_ref,
            "pages": [page.to_dict() for page in self.pages],
            "config": self.config.to_dict(),
            "writer_stats": dict(self.writer_stats),
            "query_blind": self.query_blind,
            "active_usage": self.active_usage(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "IndexSnapshot":
        config = IndexConfig(**dict(value["config"]))
        snapshot = cls(
            schema_version=str(value["schema_version"]),
            method=str(value["method"]),
            episode_ref=str(value["episode_ref"]),
            pages=tuple(IndexPage.from_dict(page) for page in value["pages"]),
            config=config,
            writer_stats=dict(value.get("writer_stats", {})),
            query_blind=bool(value.get("query_blind", False)),
        )
        snapshot.validate()
        return snapshot


def make_entry(
    *,
    method: str,
    member_node_ids: Sequence[str],
    vector: Sequence[float],
    route_text: str,
    kind: str = "raw_group",
    fetch_mode: str = "raw",
    created_step: int,
    updated_step: int | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> IndexEntry:
    members = tuple(dict.fromkeys(str(value) for value in member_node_ids))
    entry_id = _stable_id(
        "ie",
        [method, kind, fetch_mode, members, route_text, updated_step or created_step],
    )
    return IndexEntry(
        entry_id=entry_id,
        member_node_ids=members,
        vector=tuple(vector),
        route_text=route_text.strip(),
        kind=kind,
        fetch_mode=fetch_mode,
        created_step=created_step,
        updated_step=updated_step if updated_step is not None else created_step,
        metadata=dict(metadata or {}),
    )


def merge_entries(
    left: IndexEntry,
    right: IndexEntry,
    *,
    method: str,
    step: int,
    route_text: str | None = None,
    kind: str = "raw_group",
    fetch_mode: str = "raw",
    metadata: Mapping[str, Any] | None = None,
) -> IndexEntry:
    ordered = sorted((left, right), key=lambda value: (value.created_step, value.entry_id))
    members = tuple(
        dict.fromkeys(node_id for entry in ordered for node_id in entry.member_node_ids)
    )
    weighted = (
        np.asarray(left.vector) * left.weight
        + np.asarray(right.vector) * right.weight
    ) / (left.weight + right.weight)
    merged_text = route_text or (
        f"{ordered[0].route_text[:240]}\n---\n{ordered[1].route_text[:240]}"
    )
    combined_metadata = {"parents": [left.entry_id, right.entry_id]}
    combined_metadata.update(dict(metadata or {}))
    return make_entry(
        method=method,
        member_node_ids=members,
        vector=weighted,
        route_text=merged_text,
        kind=kind,
        fetch_mode=fetch_mode,
        created_step=min(left.created_step, right.created_step),
        updated_step=step,
        metadata=combined_metadata,
    )


def _page(entries: Sequence[IndexEntry], method: str, page_index: int) -> IndexPage:
    material = tuple(entries)
    route_text = " | ".join(entry.route_text[:120] for entry in material)
    return IndexPage(
        page_id=_stable_id(
            "lp",
            [method, page_index, [entry.entry_id for entry in material]],
            size=20,
        ),
        entries=material,
        vector=centroid(entry.vector for entry in material),
        route_text=route_text,
    )


def build_pages(
    entries: Sequence[IndexEntry],
    *,
    method: str,
    leaf_capacity: int,
    placement: str,
) -> tuple[IndexPage, ...]:
    """Pack entries chronologically or by query-blind semantic cohesion."""

    remaining = list(entries)
    if not remaining:
        return ()
    if placement == "chronological":
        remaining.sort(key=lambda value: (value.created_step, value.entry_id))
        groups = [
            remaining[index : index + leaf_capacity]
            for index in range(0, len(remaining), leaf_capacity)
        ]
    elif placement == "semantic":
        remaining.sort(key=lambda value: (value.created_step, value.entry_id))
        groups: list[list[IndexEntry]] = []
        while remaining:
            seed = remaining.pop(0)
            group = [seed]
            while remaining and len(group) < leaf_capacity:
                group_vector = centroid(entry.vector for entry in group)
                best = max(
                    range(len(remaining)),
                    key=lambda index: (
                        cosine(group_vector, remaining[index].vector),
                        -remaining[index].created_step,
                    ),
                )
                group.append(remaining.pop(best))
            groups.append(group)
    else:
        raise ValueError("placement must be chronological or semantic")
    return tuple(_page(group, method, index) for index, group in enumerate(groups))
