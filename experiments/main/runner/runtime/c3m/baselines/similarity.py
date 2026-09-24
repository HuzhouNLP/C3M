"""Similarity-only fixed-budget control over multimodal Raw Nodes."""

from __future__ import annotations

from .common import (
    BaselineConfig,
    PolicyContext,
    deterministic_overflow_repair,
    finalize_snapshot,
    make_raw_entries,
)


METHOD = "similarity-merge-index"


def build_similarity_merge_index(
    context: PolicyContext,
    *,
    config: BaselineConfig,
):
    """Apply exactly the deterministic projector used by MemRefine fallback.

    There are no semantic decisions: every compression operation selects the
    currently most-similar pair, merges their index entries, and leaves the
    immutable Raw Nodes and media payloads untouched.
    """

    entries = make_raw_entries(
        context,
        method=METHOD,
        route_limit=config.route_text_max_characters,
    )
    merge_count = deterministic_overflow_repair(
        entries,
        method=METHOD,
        max_entries=config.index.max_entries,
        step=len(context.episode.nodes) + 1,
    )
    return finalize_snapshot(
        context,
        method=METHOD,
        entries=entries,
        config=config,
        placement="semantic",
        stats={
            "input_nodes": len(context.episode.nodes),
            "similarity_merges": merge_count,
            "model_decisions": 0,
            "api_calls": 0,
            "overflow_repairs": 0,
            "control_role": "exact MemRefine deterministic projector without MemRefine decisions",
        },
    )
