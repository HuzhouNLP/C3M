"""C3M Prospective Reflection adapted to a fixed-budget multimodal index."""

from __future__ import annotations

from collections import OrderedDict

from c3m.index.model import centroid, cosine, make_entry, merge_entries

from .common import (
    BaselineConfig,
    DecisionEngine,
    PolicyContext,
    compact_text,
    deterministic_overflow_repair,
    entry_context,
    finalize_snapshot,
)


METHOD = "c3m-prospective-index"


def _session_groups(context: PolicyContext):
    groups = OrderedDict()
    for node in context.episode.nodes:
        groups.setdefault(node.session_ref, []).append(node)
    return tuple(tuple(nodes) for nodes in groups.values())


def _incoming_session_entry(
    context: PolicyContext,
    nodes,
    *,
    step: int,
    route_text: str,
):
    return make_entry(
        method=METHOD,
        member_node_ids=tuple(node.node_id for node in nodes),
        vector=centroid(context.node_vectors[node.node_id] for node in nodes),
        route_text=route_text,
        created_step=step,
        updated_step=step,
        metadata={
            "source": "session_raw_nodes",
            "session_ref": nodes[0].session_ref,
            "session_node_count": len(nodes),
        },
    )


def build_c3m_index(
    context: PolicyContext,
    *,
    config: BaselineConfig,
    decisions: DecisionEngine,
):
    """Run one query-blind Prospective Reflection per arriving session."""

    entries = []
    api_calls = cache_hits = model_merges = model_adds = repairs = 0
    session_groups = _session_groups(context)
    for step, nodes in enumerate(session_groups, start=1):
        raw_route = compact_text(
            " ".join(
                f"[{node.session_time.get('raw', 'unknown')}] {node.text}"
                for node in nodes
            ),
            config.route_text_max_characters,
        )
        incoming = _incoming_session_entry(
            context,
            nodes,
            step=step,
            route_text=raw_route,
        )
        ranked = sorted(
            range(len(entries)),
            key=lambda index: (
                -cosine(incoming.vector, entries[index].vector),
                entries[index].entry_id,
            ),
        )[: config.c3m_top_k]
        incoming_text, incoming_images = entry_context(
            incoming,
            context,
            max_characters=config.decision_context_max_characters // 2,
            max_images=max(1, config.decision_max_images // 2),
        )
        candidate_parts = []
        images = list(incoming_images)
        for rank, index in enumerate(ranked):
            text, candidate_images = entry_context(
                entries[index],
                context,
                max_characters=config.decision_context_max_characters
                // max(2, len(ranked)),
                max_images=max(0, config.decision_max_images - len(images)),
            )
            candidate_parts.append(f"CANDIDATE {rank}:\n{text}")
            remaining = config.decision_max_images - len(images)
            images.extend(candidate_images[:remaining])
        prompt = (
            "Apply query-blind Prospective Reflection to one newly completed session. "
            "Write a concise routing memory that preserves exact entities, dates, "
            "quantities, preferences, state changes, and image bindings. Use ADD when the "
            "new session needs its own address. Use MERGE or UPDATE only when one retrieved "
            "candidate represents the same enduring fact/state and the rewritten memory "
            "preserves every distinction. If there is no candidate, use ADD and candidate "
            "0. Return JSON {\"action\":\"ADD|MERGE|UPDATE\",\"candidate\":0,"
            "\"memory\":\"query-blind routing memory\",\"reason_code\":\"...\"}.\n"
            f"INCOMING SESSION:\n{incoming_text}\n"
            + ("\n".join(candidate_parts) if candidate_parts else "NO OLD CANDIDATES")
        )
        result = decisions.decide_json(
            request_id=f"c3m_{context.episode.episode_ref}_{step:04d}",
            prompt=prompt,
            image_payloads=tuple(images),
            stage="c3m_prospective",
        )
        api_calls += result.physical_calls
        cache_hits += result.cache_hits
        route_text = compact_text(
            str(result.value.get("memory", "")) or raw_route,
            config.route_text_max_characters,
        )
        incoming = _incoming_session_entry(
            context,
            nodes,
            step=step,
            route_text=route_text,
        )
        action = str(result.value.get("action", "ADD")).strip().upper()
        candidate_rank = result.value.get("candidate", 0)
        try:
            candidate_rank = int(candidate_rank)
        except (TypeError, ValueError):
            candidate_rank = -1
        if action in {"MERGE", "UPDATE"} and 0 <= candidate_rank < len(ranked):
            index = ranked[candidate_rank]
            merged = merge_entries(
                entries[index],
                incoming,
                method=METHOD,
                step=step,
                route_text=route_text,
                metadata={
                    "operation": action.casefold(),
                    "candidate_rank": candidate_rank,
                    "reason_code": compact_text(
                        str(result.value.get("reason_code", "unspecified")), 80
                    ),
                },
            )
            entries[index] = merged
            entries.sort(key=lambda value: (value.created_step, value.entry_id))
            model_merges += 1
        else:
            entries.append(incoming)
            model_adds += 1
            repairs += deterministic_overflow_repair(
                entries,
                method=METHOD,
                max_entries=config.index.max_entries,
                step=step,
            )
    return finalize_snapshot(
        context,
        method=METHOD,
        entries=entries,
        config=config,
        placement="semantic",
        stats={
            "input_nodes": len(context.episode.nodes),
            "input_sessions": len(session_groups),
            "api_calls": api_calls,
            "cache_hits": cache_hits,
            "model_merge_or_update": model_merges,
            "model_add": model_adds,
            "overflow_repairs": repairs,
            "top_k": config.c3m_top_k,
            "paper_adaptation": "In Prospect and Retrospect, ACL 2025 Long",
        },
    )
