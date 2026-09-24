"""Bounded root-to-leaf routing and raw-node/summary evidence fetching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from c3m.budget import approximate_token_count
from c3m.data import RawMemoryNode

from .model import IndexSnapshot, cosine


@dataclass(frozen=True, slots=True)
class FetchConfig:
    page_beam: int = 3
    max_raw_nodes: int = 12
    max_summaries: int = 6
    max_images: int = 8
    max_text_tokens: int = 12_000

    def __post_init__(self) -> None:
        for name in (
            "page_beam",
            "max_raw_nodes",
            "max_summaries",
            "max_images",
            "max_text_tokens",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")

    def to_dict(self) -> dict[str, int]:
        return {
            "page_beam": self.page_beam,
            "max_raw_nodes": self.max_raw_nodes,
            "max_summaries": self.max_summaries,
            "max_images": self.max_images,
            "max_text_tokens": self.max_text_tokens,
        }


@dataclass(frozen=True, slots=True)
class EvidenceItem:
    evidence_id: str
    kind: str
    text: str
    node_ids: tuple[str, ...]
    media_occurrence_refs: tuple[str, ...]
    session_refs: tuple[str, ...]
    score: float
    chronology: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "kind": self.kind,
            "text": self.text,
            "node_ids": list(self.node_ids),
            "media_occurrence_refs": list(self.media_occurrence_refs),
            "session_refs": list(self.session_refs),
            "score": self.score,
            "chronology": self.chronology,
        }


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    page_ids: tuple[str, ...]
    evidence: tuple[EvidenceItem, ...]
    usage: Mapping[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_ids": list(self.page_ids),
            "evidence": [item.to_dict() for item in self.evidence],
            "usage": dict(self.usage),
        }


def route_and_fetch(
    snapshot: IndexSnapshot,
    *,
    query_vector: Sequence[float],
    nodes_by_id: Mapping[str, RawMemoryNode],
    node_vectors: Mapping[str, Sequence[float]],
    config: FetchConfig,
) -> RetrievalResult:
    """Route through root descriptors, page in a finite beam, then fetch."""

    snapshot.validate()
    ranked_pages = sorted(
        snapshot.pages,
        key=lambda page: (-cosine(query_vector, page.vector), page.page_id),
    )
    selected_pages = ranked_pages[: config.page_beam]
    return fetch_from_pages(snapshot, selected_pages=selected_pages,
                            query_vector=query_vector, nodes_by_id=nodes_by_id,
                            node_vectors=node_vectors, config=config)


def fetch_from_pages(
    snapshot: IndexSnapshot, *, selected_pages, query_vector,
    nodes_by_id, node_vectors, config: FetchConfig,
) -> RetrievalResult:
    """Shared post-routing fetch: same candidates, budgets and formatting for all policies."""
    snapshot.validate()
    selected_pages = tuple(selected_pages)
    valid = {p.page_id: p for p in snapshot.pages}
    if (len(selected_pages) > config.page_beam
        or len({p.page_id for p in selected_pages}) != len(selected_pages)
        or any(p.page_id not in valid or p != valid[p.page_id] for p in selected_pages)):
        raise ValueError("invalid or over-budget selected pages")
    entry_candidates = sorted(
        (entry for page in selected_pages for entry in page.entries),
        key=lambda entry: (-cosine(query_vector, entry.vector), entry.entry_id),
    )

    summary_candidates: list[EvidenceItem] = []
    raw_ids: set[str] = set()
    for entry in entry_candidates:
        entry_score = cosine(query_vector, entry.vector)
        if entry.fetch_mode == "summary":
            session_refs = tuple(
                dict.fromkeys(
                    nodes_by_id[node_id].session_ref
                    for node_id in entry.member_node_ids
                    if node_id in nodes_by_id
                )
            )
            summary_candidates.append(
                EvidenceItem(
                    evidence_id=entry.entry_id,
                    kind="summary",
                    text=entry.route_text,
                    node_ids=entry.member_node_ids,
                    media_occurrence_refs=(),
                    session_refs=session_refs,
                    score=entry_score,
                    chronology=entry.created_step,
                )
            )
        else:
            raw_ids.update(entry.member_node_ids)

    raw_candidates = sorted(
        (nodes_by_id[node_id] for node_id in raw_ids if node_id in nodes_by_id),
        key=lambda node: (
            -cosine(query_vector, node_vectors[node.node_id]),
            node.ingestion_index,
            node.turn_position,
        ),
    )
    combined: list[EvidenceItem] = summary_candidates[: config.max_summaries]
    combined.extend(
        EvidenceItem(
            evidence_id=node.node_id,
            kind="raw",
            text=node.text,
            node_ids=(node.node_id,),
            media_occurrence_refs=node.media_occurrence_refs,
            session_refs=(node.session_ref,),
            score=cosine(query_vector, node_vectors[node.node_id]),
            chronology=node.ingestion_index * 10_000 + node.turn_position,
        )
        for node in raw_candidates[: config.max_raw_nodes * 3]
    )
    combined.sort(key=lambda item: (-item.score, item.evidence_id))

    selected: list[EvidenceItem] = []
    raw_count = summary_count = image_count = text_tokens = 0
    for item in combined:
        item_tokens = approximate_token_count(item.text)
        item_images = len(item.media_occurrence_refs)
        if text_tokens + item_tokens > config.max_text_tokens:
            continue
        if image_count + item_images > config.max_images:
            continue
        if item.kind == "raw" and raw_count >= config.max_raw_nodes:
            continue
        if item.kind == "summary" and summary_count >= config.max_summaries:
            continue
        selected.append(item)
        text_tokens += item_tokens
        image_count += item_images
        if item.kind == "raw":
            raw_count += 1
        else:
            summary_count += 1

    selected.sort(key=lambda item: (item.chronology, item.evidence_id))
    return RetrievalResult(
        page_ids=tuple(page.page_id for page in selected_pages),
        evidence=tuple(selected),
        usage={
            "pages": len(selected_pages),
            "raw_nodes": raw_count,
            "summaries": summary_count,
            "text_tokens": text_tokens,
            "images": image_count,
        },
    )
