"""MovieChat-inspired temporal short/long index consolidation."""

from __future__ import annotations

from c3m.index.model import merge_entries

from .common import (
    BaselineConfig,
    PolicyContext,
    finalize_snapshot,
    most_similar_pair,
    raw_entry,
    replace_pair,
)


METHOD = "moviechat-inspired-index"


def build_moviechat_index(
    context: PolicyContext,
    *,
    config: BaselineConfig,
):
    entries = []
    merges = consolidation_events = 0
    for step, node in enumerate(context.episode.nodes, start=1):
        entries.append(
            raw_entry(
                node,
                context.node_vectors[node.node_id],
                method=METHOD,
                step=step,
                route_limit=config.route_text_max_characters,
            )
        )
        while len(entries) > config.index.max_entries:
            long_count = max(0, len(entries) - config.moviechat_short_buffer)
            long_entries = entries[:long_count]
            candidate = most_similar_pair(long_entries, adjacent_only=True)
            if candidate is None:
                candidate = most_similar_pair(entries, adjacent_only=True)
            if candidate is None:
                raise RuntimeError("MovieChat consolidation has no temporal pair")
            left, right, similarity = candidate
            merged = merge_entries(
                entries[left],
                entries[right],
                method=METHOD,
                step=step,
                metadata={
                    "operation": "temporal_adjacent_merge",
                    "similarity": similarity,
                },
            )
            replace_pair(entries, left, right, merged)
            merges += 1
            consolidation_events += 1
    return finalize_snapshot(
        context,
        method=METHOD,
        entries=entries,
        config=config,
        placement="chronological",
        stats={
            "input_nodes": len(context.episode.nodes),
            "temporal_adjacent_merges": merges,
            "consolidation_events": consolidation_events,
            "short_buffer_size": config.moviechat_short_buffer,
            "paper_adaptation": "MovieChat, CVPR 2024",
        },
    )
