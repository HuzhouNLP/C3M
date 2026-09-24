"""MemRefine adaptation over multimodal Raw Node index entries."""

from __future__ import annotations

from .common import (
    BaselineConfig,
    DecisionEngine,
    PolicyContext,
    compact_text,
    deterministic_overflow_repair,
    entry_context,
    finalize_snapshot,
    make_raw_entries,
    most_similar_pair,
    replace_pair,
)
from c3m.index.model import merge_entries


METHOD = "memrefine-index"


def build_memrefine_index(
    context: PolicyContext,
    *,
    config: BaselineConfig,
    decisions: DecisionEngine,
):
    entries = make_raw_entries(
        context,
        method=METHOD,
        route_limit=config.route_text_max_characters,
    )
    preserved: set[tuple[str, str]] = set()
    api_calls = cache_hits = 0
    action_counts = {"merge": 0, "delete": 0, "preserve": 0}
    decision_index = 0
    while len(entries) > config.index.max_entries and decision_index < config.memrefine_max_decisions:
        candidate = most_similar_pair(entries, excluded=preserved)
        if candidate is None:
            break
        left, right, similarity = candidate
        first, first_images = entry_context(
            entries[left],
            context,
            max_characters=config.decision_context_max_characters // 2,
            max_images=max(1, config.decision_max_images // 2),
        )
        second, second_images = entry_context(
            entries[right],
            context,
            max_characters=config.decision_context_max_characters // 2,
            max_images=max(1, config.decision_max_images // 2),
        )
        prompt = (
            "These are the currently most-similar unjudged memory-index entries. Decide "
            "DELETE only if one entry is redundant or invalid, MERGE only if a shared "
            "address preserves all exact facts and image bindings, and PRESERVE if they "
            "are similar but must remain distinguishable. For DELETE, delete_side must be "
            "A or B. Return JSON {\"action\":\"DELETE|MERGE|PRESERVE\","
            "\"delete_side\":\"A|B\",\"memory\":\"merged routing memory\","
            "\"reason_code\":\"...\"}.\n"
            f"COSINE_SIMILARITY={similarity:.6f}\nENTRY A:\n{first}\nENTRY B:\n{second}"
        )
        decision_index += 1
        result = decisions.decide_json(
            request_id=(
                f"memrefine_{context.episode.episode_ref}_{decision_index:04d}_"
                f"{entries[left].entry_id[-8:]}_{entries[right].entry_id[-8:]}"
            ),
            prompt=prompt,
            image_payloads=(first_images + second_images)[: config.decision_max_images],
            stage="memrefine_pair",
        )
        api_calls += result.physical_calls
        cache_hits += result.cache_hits
        action = str(result.value.get("action", "PRESERVE")).strip().upper()
        if action == "MERGE":
            route_text = compact_text(
                str(result.value.get("memory", ""))
                or f"{entries[left].route_text}; {entries[right].route_text}",
                config.route_text_max_characters,
            )
            merged = merge_entries(
                entries[left],
                entries[right],
                method=METHOD,
                step=len(context.episode.nodes) + decision_index,
                route_text=route_text,
                metadata={
                    "operation": "model_merge",
                    "similarity": similarity,
                    "reason_code": compact_text(
                        str(result.value.get("reason_code", "unspecified")), 80
                    ),
                },
            )
            replace_pair(entries, left, right, merged)
            action_counts["merge"] += 1
        elif action == "DELETE":
            side = str(result.value.get("delete_side", "B")).strip().upper()
            delete_index = left if side == "A" else right
            entries.pop(delete_index)
            action_counts["delete"] += 1
        else:
            preserved.add(tuple(sorted((entries[left].entry_id, entries[right].entry_id))))
            action_counts["preserve"] += 1

    repair_count = deterministic_overflow_repair(
        entries,
        method=METHOD,
        max_entries=config.index.max_entries,
        step=len(context.episode.nodes) + decision_index + 1,
    )
    return finalize_snapshot(
        context,
        method=METHOD,
        entries=entries,
        config=config,
        placement="semantic",
        stats={
            "input_nodes": len(context.episode.nodes),
            "api_calls": api_calls,
            "cache_hits": cache_hits,
            "model_decisions": decision_index,
            "action_counts": action_counts,
            "overflow_repairs": repair_count,
            "repair_triggered": repair_count > 0,
            "paper_adaptation": "MemRefine, 2026 arXiv",
        },
    )
