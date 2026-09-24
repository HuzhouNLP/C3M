"""Shared policy context, prompts, and deterministic repair operations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from c3m.api import (
    CachedPoixeChat,
    ChatInput,
    multimodal_user_content,
    parse_json_object,
)
from c3m.data import RawEpisode, RawMemoryNode
from c3m.index.model import (
    IndexConfig,
    IndexEntry,
    IndexSnapshot,
    build_pages,
    cosine,
    make_entry,
    merge_entries,
)


# Includes both reasoning and visible output for the GPT-5.6 gateway.
DEFAULT_WRITER_MAX_COMPLETION_TOKENS = 2048


@dataclass(frozen=True, slots=True)
class BaselineConfig:
    index: IndexConfig = IndexConfig()
    moviechat_short_buffer: int = 8
    resum_summary_entries: int = 8
    c3m_top_k: int = 3
    memrefine_max_decisions: int = 64
    decision_max_images: int = 4
    route_text_max_characters: int = 360
    decision_context_max_characters: int = 2800
    decision_parse_attempts: int = 3

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index.to_dict(),
            "moviechat_short_buffer": self.moviechat_short_buffer,
            "resum_summary_entries": self.resum_summary_entries,
            "c3m_top_k": self.c3m_top_k,
            "memrefine_max_decisions": self.memrefine_max_decisions,
            "decision_max_images": self.decision_max_images,
            "route_text_max_characters": self.route_text_max_characters,
            "decision_context_max_characters": self.decision_context_max_characters,
            "decision_parse_attempts": self.decision_parse_attempts,
        }


@dataclass(frozen=True, slots=True)
class PolicyContext:
    episode: RawEpisode
    node_vectors: Mapping[str, Sequence[float]]
    resolve_media: Callable[[str], bytes]

    @property
    def nodes_by_id(self) -> dict[str, RawMemoryNode]:
        return {node.node_id: node for node in self.episode.nodes}


@dataclass(frozen=True, slots=True)
class DecisionResult:
    value: Mapping[str, Any]
    physical_calls: int
    cache_hits: int


def compact_text(text: str, limit: int) -> str:
    value = " ".join(text.split())
    if len(value) <= limit:
        return value
    return value[: max(1, limit - 1)].rstrip() + "…"


def node_route_text(node: RawMemoryNode, limit: int = 360) -> str:
    raw_time = str(node.session_time.get("raw", "unknown"))
    media = f" [images={len(node.media_occurrence_refs)}]" if node.media_occurrence_refs else ""
    return compact_text(f"[{raw_time}] {node.text}{media}", limit)


def raw_entry(
    node: RawMemoryNode,
    vector: Sequence[float],
    *,
    method: str,
    step: int,
    route_limit: int,
) -> IndexEntry:
    return make_entry(
        method=method,
        member_node_ids=(node.node_id,),
        vector=vector,
        route_text=node_route_text(node, route_limit),
        created_step=step,
        metadata={
            "source": "raw_node",
            "session_ref": node.session_ref,
            "ingestion_index": node.ingestion_index,
            "turn_position": node.turn_position,
        },
    )


def make_raw_entries(context: PolicyContext, *, method: str, route_limit: int) -> list[IndexEntry]:
    return [
        raw_entry(
            node,
            context.node_vectors[node.node_id],
            method=method,
            step=step,
            route_limit=route_limit,
        )
        for step, node in enumerate(context.episode.nodes, start=1)
    ]


def most_similar_pair(
    entries: Sequence[IndexEntry],
    *,
    adjacent_only: bool = False,
    excluded: set[tuple[str, str]] | None = None,
) -> tuple[int, int, float] | None:
    blocked = excluded or set()
    candidates: list[tuple[float, int, int]] = []
    for left in range(len(entries)):
        right_range = (left + 1,) if adjacent_only else range(left + 1, len(entries))
        for right in right_range:
            if right >= len(entries):
                continue
            key = tuple(sorted((entries[left].entry_id, entries[right].entry_id)))
            if key in blocked:
                continue
            candidates.append((cosine(entries[left].vector, entries[right].vector), left, right))
    if not candidates:
        return None
    score, left, right = max(
        candidates,
        key=lambda value: (
            value[0],
            -entries[value[1]].created_step,
            -entries[value[2]].created_step,
        ),
    )
    return left, right, score


def replace_pair(
    entries: list[IndexEntry],
    left: int,
    right: int,
    replacement: IndexEntry,
) -> None:
    for index in sorted((left, right), reverse=True):
        entries.pop(index)
    entries.append(replacement)
    entries.sort(key=lambda value: (value.created_step, value.entry_id))


def entry_context(
    entry: IndexEntry,
    context: PolicyContext,
    *,
    max_characters: int,
    max_images: int,
) -> tuple[str, tuple[bytes, ...]]:
    nodes = context.nodes_by_id
    lines = [
        f"route: {entry.route_text}",
        f"source_node_count: {len(entry.member_node_ids)}",
    ]
    images: list[bytes] = []
    remaining = max_characters - sum(len(line) for line in lines)
    member_ids = entry.member_node_ids
    if len(member_ids) > 4:
        member_ids = (member_ids[0], member_ids[1], member_ids[-2], member_ids[-1])
    for node_id in member_ids:
        node = nodes.get(node_id)
        if node is None or remaining <= 0:
            continue
        excerpt = compact_text(node.text, min(700, remaining))
        lines.append(
            f"- time={node.session_time.get('raw', 'unknown')}; text={excerpt}"
        )
        remaining -= len(excerpt)
        for occurrence_ref in node.media_occurrence_refs:
            if len(images) >= max_images:
                break
            images.append(context.resolve_media(occurrence_ref))
    return "\n".join(lines), tuple(images)


class DecisionEngine:
    """Query-blind structured decisions with bounded automatic parse repair."""

    SYSTEM = (
        "You maintain a long-term memory index before any future question is known. "
        "Never infer a future query. Preserve exact entities, dates, quantities, state "
        "changes, sources, and image-text bindings. Return only the requested JSON."
    )

    def __init__(
        self,
        chat: CachedPoixeChat,
        *,
        parse_attempts: int = 3,
        temperature: float | None = None,
    ):
        self.chat = chat
        self.parse_attempts = parse_attempts
        self.temperature = temperature

    def decide_json(
        self,
        *,
        request_id: str,
        prompt: str,
        image_payloads: Sequence[bytes] = (),
        max_tokens: int = DEFAULT_WRITER_MAX_COMPLETION_TOKENS,
        stage: str,
    ) -> DecisionResult:
        calls = hits = 0
        last_error: Exception | None = None
        for attempt in range(1, self.parse_attempts + 1):
            suffix = ""
            if attempt > 1:
                suffix = (
                    "\nYour previous output was not a valid JSON object. "
                    "Return exactly one valid JSON object and no Markdown."
                )
            messages = (
                {"role": "system", "content": self.SYSTEM},
                {
                    "role": "user",
                    "content": multimodal_user_content(prompt + suffix, image_payloads),
                },
            )
            result = self.chat.complete_one(
                ChatInput(
                    request_id=f"{request_id}_parse{attempt}",
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=self.temperature,
                ),
                stage=stage,
            )
            calls += 0 if result.cache_hit else 1
            hits += int(result.cache_hit)
            try:
                return DecisionResult(
                    value=parse_json_object(result.text),
                    physical_calls=calls,
                    cache_hits=hits,
                )
            except (ValueError, TypeError) as error:
                last_error = error
        raise RuntimeError("model did not return valid JSON after parse repair") from last_error


def deterministic_overflow_repair(
    entries: list[IndexEntry],
    *,
    method: str,
    max_entries: int,
    step: int,
) -> int:
    repairs = 0
    while len(entries) > max_entries:
        candidate = most_similar_pair(entries)
        if candidate is None:
            raise RuntimeError("overflow repair has no merge candidate")
        left, right, _ = candidate
        merged = merge_entries(
            entries[left],
            entries[right],
            method=method,
            step=step,
            metadata={"operation": "deterministic_overflow_repair"},
        )
        replace_pair(entries, left, right, merged)
        repairs += 1
    return repairs


def finalize_snapshot(
    context: PolicyContext,
    *,
    method: str,
    entries: Sequence[IndexEntry],
    config: BaselineConfig,
    placement: str,
    stats: Mapping[str, Any],
) -> IndexSnapshot:
    snapshot = IndexSnapshot(
        schema_version="memlens-linked-index-v2.1",
        method=method,
        episode_ref=context.episode.episode_ref,
        pages=build_pages(
            entries,
            method=method,
            leaf_capacity=config.index.leaf_capacity,
            placement=placement,
        ),
        config=config.index,
        writer_stats={**dict(stats), "policy_config": config.to_dict()},
        query_blind=True,
    )
    snapshot.validate()
    return snapshot
