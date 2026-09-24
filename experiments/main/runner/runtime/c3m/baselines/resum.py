"""ReSum adaptation: query-blind multimodal summaries plus recent raw nodes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from c3m.api import ChatInput, ConcurrencyConfig, multimodal_user_content, parse_json_object
from c3m.index.model import centroid, make_entry

from .common import (
    BaselineConfig,
    DEFAULT_WRITER_MAX_COMPLETION_TOKENS,
    DecisionEngine,
    PolicyContext,
    compact_text,
    finalize_snapshot,
    raw_entry,
)


METHOD = "resum-mm"


@dataclass(frozen=True, slots=True)
class _SummarySpec:
    context_index: int
    chunk_index: int
    node_ids: tuple[str, ...]
    request_id: str
    prompt: str
    images: tuple[bytes, ...]


def _balanced_chunks(values: Sequence[Any], count: int) -> list[Sequence[Any]]:
    count = max(1, min(count, len(values)))
    base, extra = divmod(len(values), count)
    chunks: list[Sequence[Any]] = []
    cursor = 0
    for index in range(count):
        size = base + int(index < extra)
        chunks.append(values[cursor : cursor + size])
        cursor += size
    return chunks


def _summary_spec(
    context: PolicyContext,
    *,
    context_index: int,
    chunk_index: int,
    nodes: Sequence[Any],
    config: BaselineConfig,
) -> _SummarySpec:
    lines = [
        "Compress the following chronological multimodal history into one query-blind "
        "memory summary. Preserve exact people/entities, dates, quantities, decisions, "
        "state changes, negation, source distinctions, and visible image details. Do not "
        "guess missing facts. Return JSON: {\"summary\": \"...\"}.",
        "HISTORY:",
    ]
    images: list[bytes] = []
    budget = config.decision_context_max_characters
    for node in nodes:
        excerpt = compact_text(node.text, min(700, max(80, budget)))
        lines.append(f"[{node.session_time.get('raw', 'unknown')}] {excerpt}")
        budget -= len(excerpt)
        for occurrence_ref in node.media_occurrence_refs:
            if len(images) >= config.decision_max_images:
                break
            images.append(context.resolve_media(occurrence_ref))
    return _SummarySpec(
        context_index=context_index,
        chunk_index=chunk_index,
        node_ids=tuple(node.node_id for node in nodes),
        request_id=f"resum_{context.episode.episode_ref}_{chunk_index:02d}",
        prompt="\n".join(lines),
        images=tuple(images),
    )


def build_resum_indexes(
    contexts: Sequence[PolicyContext],
    *,
    config: BaselineConfig,
    decisions: DecisionEngine,
    concurrency: ConcurrencyConfig,
    temperature: float | None = None,
) -> tuple[Any, ...]:
    specs: list[_SummarySpec] = []
    specs_by_context: dict[int, list[_SummarySpec]] = {}
    for context_index, context in enumerate(contexts):
        nodes = context.episode.nodes
        if len(nodes) <= config.index.max_entries:
            continue
        recent_count = min(config.moviechat_short_buffer, config.index.max_entries - 1)
        older = nodes[:-recent_count]
        summary_slots = min(
            config.resum_summary_entries,
            config.index.max_entries - recent_count,
        )
        for chunk_index, chunk in enumerate(_balanced_chunks(older, summary_slots)):
            spec = _summary_spec(
                context,
                context_index=context_index,
                chunk_index=chunk_index,
                nodes=chunk,
                config=config,
            )
            specs.append(spec)
            specs_by_context.setdefault(context_index, []).append(spec)

    jobs = tuple(
        ChatInput(
            request_id=spec.request_id,
            messages=(
                {"role": "system", "content": DecisionEngine.SYSTEM},
                {
                    "role": "user",
                    "content": multimodal_user_content(spec.prompt, spec.images),
                },
            ),
            max_tokens=DEFAULT_WRITER_MAX_COMPLETION_TOKENS,
            temperature=temperature,
        )
        for spec in specs
    )
    initial = decisions.chat.complete_many(
        jobs,
        concurrency=concurrency,
        stage="resum_summary",
    )
    responses: dict[str, str] = {}
    physical_calls: dict[int, int] = {}
    cache_hits: dict[int, int] = {}
    spec_by_id = {spec.request_id: spec for spec in specs}
    for result in initial:
        spec = spec_by_id[result.request_id]
        physical_calls[spec.context_index] = physical_calls.get(spec.context_index, 0) + int(
            not result.cache_hit
        )
        cache_hits[spec.context_index] = cache_hits.get(spec.context_index, 0) + int(
            result.cache_hit
        )
        try:
            parsed = parse_json_object(result.text)
            summary = str(parsed["summary"])
        except (KeyError, TypeError, ValueError):
            repaired = decisions.decide_json(
                request_id=f"{spec.request_id}_repair",
                prompt=spec.prompt,
                image_payloads=spec.images,
                max_tokens=DEFAULT_WRITER_MAX_COMPLETION_TOKENS,
                stage="resum_summary_repair",
            )
            summary = str(repaired.value.get("summary", ""))
            physical_calls[spec.context_index] += repaired.physical_calls
            cache_hits[spec.context_index] += repaired.cache_hits
        if not summary.strip():
            raise RuntimeError("ReSum produced an empty summary")
        responses[spec.request_id] = compact_text(
            summary,
            config.route_text_max_characters,
        )

    snapshots = []
    for context_index, context in enumerate(contexts):
        nodes = context.episode.nodes
        entries = []
        if len(nodes) <= config.index.max_entries:
            entries = [
                raw_entry(
                    node,
                    context.node_vectors[node.node_id],
                    method=METHOD,
                    step=step,
                    route_limit=config.route_text_max_characters,
                )
                for step, node in enumerate(nodes, start=1)
            ]
            summary_count = 0
            recent_count = len(nodes)
        else:
            context_specs = specs_by_context[context_index]
            for spec in context_specs:
                entries.append(
                    make_entry(
                        method=METHOD,
                        member_node_ids=spec.node_ids,
                        vector=centroid(context.node_vectors[node_id] for node_id in spec.node_ids),
                        route_text=responses[spec.request_id],
                        kind="summary",
                        fetch_mode="summary",
                        created_step=min(
                            index + 1
                            for index, node in enumerate(nodes)
                            if node.node_id in set(spec.node_ids)
                        ),
                        updated_step=len(nodes),
                        metadata={
                            "operation": "multimodal_context_summary",
                            "chunk_index": spec.chunk_index,
                        },
                    )
                )
            recent_count = min(config.moviechat_short_buffer, config.index.max_entries - 1)
            for step, node in enumerate(nodes[-recent_count:], start=len(nodes) - recent_count + 1):
                entries.append(
                    raw_entry(
                        node,
                        context.node_vectors[node.node_id],
                        method=METHOD,
                        step=step,
                        route_limit=config.route_text_max_characters,
                    )
                )
            summary_count = len(context_specs)
        snapshots.append(
            finalize_snapshot(
                context,
                method=METHOD,
                entries=entries,
                config=config,
                placement="chronological",
                stats={
                    "input_nodes": len(nodes),
                    "summary_entries": summary_count,
                    "recent_raw_entries": recent_count,
                    "api_calls": physical_calls.get(context_index, 0),
                    "cache_hits": cache_hits.get(context_index, 0),
                    "paper_adaptation": "ReSum, 2025 arXiv (2026 revision)",
                },
            )
        )
    return tuple(snapshots)
