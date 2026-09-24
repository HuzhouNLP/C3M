"""C3M-backed, query-blind COLLISION-HSPv2 writer and bounded reader.

This policy is deliberately a *strict refinement* of the C3M Prospective
writer rather than another global repartitioning policy.  It keeps C3M's
session-arrival / top-k / ADD-MERGE-UPDATE loop intact, and adds two narrow
COLLISION mechanisms:

* a high-precision multimodal guard before an C3M MERGE or UPDATE; and
* query-blind ``contrast_entry_ids`` for a small number of audited,
  semantically-near final addresses.

The reader retains C3M's semantic page routing and all shared read budgets.
It may follow at most one pre-written contrast pointer from the best routed
address.  Thus neither the writer nor the link construction sees a final
question, answer, or evaluator-side support label.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from c3m.baselines.common import (
    BaselineConfig,
    DecisionEngine,
    PolicyContext,
    compact_text,
    entry_context,
)
from c3m.budget import approximate_token_count
from c3m.data import RawMemoryNode
from c3m.index import EvidenceItem, FetchConfig, RetrievalResult
from c3m.index.model import (
    IndexEntry,
    IndexSnapshot,
    build_pages,
    centroid,
    cosine,
    make_entry,
    merge_entries,
)


METHOD = "collision-hsp-v2"
_HARD_DIMENSIONS = frozenset(
    {"entity", "quantity", "state", "spatial", "visual_binding"}
)


@dataclass(frozen=True, slots=True)
class CollisionHSPv2Config:
    """Frozen semantic choices for a single versioned COLLISION-HSPv2 run."""

    hard_collision_confidence: float = 0.80
    max_page_pair_audits: int = 3
    page_audit_min_similarity: float = 0.45
    max_contrast_links: int = 2
    linked_entries_per_query: int = 1
    linked_node_score_boost: float = 0.035

    def __post_init__(self) -> None:
        if not 0.0 <= self.hard_collision_confidence <= 1.0:
            raise ValueError("hard_collision_confidence must be in [0, 1]")
        if not 0.0 <= self.page_audit_min_similarity <= 1.0:
            raise ValueError("page_audit_min_similarity must be in [0, 1]")
        for name in ("max_page_pair_audits", "max_contrast_links", "linked_entries_per_query"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.linked_node_score_boost < 0.0:
            raise ValueError("linked_node_score_boost must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "hard_collision_confidence": self.hard_collision_confidence,
            "max_page_pair_audits": self.max_page_pair_audits,
            "page_audit_min_similarity": self.page_audit_min_similarity,
            "max_contrast_links": self.max_contrast_links,
            "linked_entries_per_query": self.linked_entries_per_query,
            "linked_node_score_boost": self.linked_node_score_boost,
        }


@dataclass(frozen=True, slots=True)
class _Audit:
    hard_collision: bool
    confidence: float
    dimensions: tuple[str, ...]
    physical_calls: int
    cache_hits: int


def _session_groups(context: PolicyContext) -> tuple[tuple[RawMemoryNode, ...], ...]:
    groups: OrderedDict[str, list[RawMemoryNode]] = OrderedDict()
    for node in context.episode.nodes:
        groups.setdefault(node.session_ref, []).append(node)
    return tuple(tuple(nodes) for nodes in groups.values())


def _incoming_session_entry(
    context: PolicyContext,
    nodes: Sequence[RawMemoryNode],
    *,
    step: int,
    route_text: str,
) -> IndexEntry:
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


def _node_pair_key(left: str, right: str) -> tuple[str, str]:
    return tuple(sorted((left, right)))  # type: ignore[return-value]


def _mark_forbidden_pairs(
    left: IndexEntry,
    right: IndexEntry,
    destination: set[tuple[str, str]],
) -> None:
    for left_node in left.member_node_ids:
        for right_node in right.member_node_ids:
            if left_node != right_node:
                destination.add(_node_pair_key(left_node, right_node))


def _entry_pair_is_forbidden(
    left: IndexEntry,
    right: IndexEntry,
    forbidden: set[tuple[str, str]],
) -> bool:
    return any(
        _node_pair_key(left_node, right_node) in forbidden
        for left_node in left.member_node_ids
        for right_node in right.member_node_ids
        if left_node != right_node
    )


def _truthy(value: Any) -> bool:
    return value is True or str(value).strip().casefold() in {"1", "true", "yes"}


def _audit_pair(
    context: PolicyContext,
    *,
    left: IndexEntry,
    right: IndexEntry,
    decisions: DecisionEngine,
    config: BaselineConfig,
    collision_config: CollisionHSPv2Config,
    request_id: str,
    stage: str,
) -> _Audit:
    """Ask a narrow, high-precision, query-blind collision question."""

    per_side_images = max(1, config.decision_max_images // 2)
    left_text, left_images = entry_context(
        left,
        context,
        max_characters=config.decision_context_max_characters // 2,
        max_images=per_side_images,
    )
    right_text, right_images = entry_context(
        right,
        context,
        max_characters=config.decision_context_max_characters // 2,
        max_images=per_side_images,
    )
    images = tuple((list(left_images) + list(right_images))[: config.decision_max_images])
    prompt = (
        "Audit whether two query-blind multimodal memory addresses may be merged. "
        "A HARD_COLLISION exists only when they share one broad semantic anchor but "
        "future retrieval must preserve an incompatible or alternative exact entity, "
        "quantity/value, state, spatial relation, or visual binding. Do NOT call a "
        "collision merely because times, sessions, wording, or complementary details "
        "differ. Return JSON exactly as "
        "{\"label\":\"SAFE|HARD_COLLISION|UNCERTAIN\","
        "\"shared_semantic_anchor\":true|false,"
        "\"dimensions\":[\"entity|quantity|state|time|spatial|visual_binding\"],"
        "\"confidence\":0.0}.\n"
        f"MEMORY A:\n{left_text}\n"
        f"MEMORY B:\n{right_text}"
    )
    result = decisions.decide_json(
        request_id=request_id,
        prompt=prompt,
        image_payloads=images,
        stage=stage,
    )
    value = result.value
    label = str(value.get("label", "UNCERTAIN")).strip().upper()
    raw_dimensions = value.get("dimensions", ())
    if not isinstance(raw_dimensions, Sequence) or isinstance(raw_dimensions, (str, bytes)):
        raw_dimensions = ()
    dimensions = tuple(
        str(item).strip().casefold()
        for item in raw_dimensions
        if str(item).strip()
    )
    try:
        confidence = float(value.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    hard = (
        label == "HARD_COLLISION"
        and _truthy(value.get("shared_semantic_anchor", False))
        and confidence >= collision_config.hard_collision_confidence
        and bool(set(dimensions) & _HARD_DIMENSIONS)
    )
    return _Audit(
        hard_collision=hard,
        confidence=confidence,
        dimensions=dimensions,
        physical_calls=result.physical_calls,
        cache_hits=result.cache_hits,
    )


def _repair_overflow_safely(
    entries: list[IndexEntry],
    *,
    forbidden_pairs: set[tuple[str, str]],
    max_entries: int,
    step: int,
) -> tuple[int, int]:
    """Merge a safe semantic pair first; only then use a marked fallback."""

    safe_repairs = fallback_repairs = 0
    while len(entries) > max_entries:
        candidates = sorted(
            (
                (cosine(left.vector, right.vector), left_index, right_index)
                for left_index, left in enumerate(entries)
                for right_index, right in enumerate(entries[left_index + 1 :], start=left_index + 1)
            ),
            key=lambda value: (
                -value[0],
                entries[value[1]].created_step,
                entries[value[2]].created_step,
                entries[value[1]].entry_id,
                entries[value[2]].entry_id,
            ),
        )
        if not candidates:
            raise RuntimeError("overflow repair has no merge candidate")
        selected = next(
            (
                value
                for value in candidates
                if not _entry_pair_is_forbidden(
                    entries[value[1]], entries[value[2]], forbidden_pairs
                )
            ),
            None,
        )
        fallback = selected is None
        _, left_index, right_index = selected or candidates[0]
        operation = "collision_safe_overflow_repair" if not fallback else "collision_forced_fallback_repair"
        merged = merge_entries(
            entries[left_index],
            entries[right_index],
            method=METHOD,
            step=step,
            metadata={"operation": operation},
        )
        for index in sorted((left_index, right_index), reverse=True):
            entries.pop(index)
        entries.append(merged)
        entries.sort(key=lambda item: (item.created_step, item.entry_id))
        if fallback:
            fallback_repairs += 1
        else:
            safe_repairs += 1
    return safe_repairs, fallback_repairs


def _top_semantic_pairs(
    entries: Sequence[IndexEntry], *, max_pairs: int, minimum_similarity: float
) -> tuple[tuple[IndexEntry, IndexEntry], ...]:
    candidates = [
        (cosine(left.vector, right.vector), left, right)
        for left_index, left in enumerate(entries)
        for right in entries[left_index + 1 :]
    ]
    candidates.sort(key=lambda value: (-value[0], value[1].entry_id, value[2].entry_id))
    return tuple(
        (left, right)
        for similarity, left, right in candidates
        if similarity >= minimum_similarity
    )[:max_pairs]


def _entry_containing(
    entries: Iterable[IndexEntry], member_ids: frozenset[str]
) -> IndexEntry | None:
    return next(
        (
            entry
            for entry in entries
            if member_ids.issubset(set(entry.member_node_ids))
        ),
        None,
    )


def _attach_contrast_links(
    entries: Sequence[IndexEntry],
    *,
    pairs: Iterable[tuple[str, str]],
    max_links: int,
) -> tuple[IndexEntry, ...]:
    links: dict[str, set[str]] = {entry.entry_id: set() for entry in entries}
    for left_id, right_id in pairs:
        if left_id in links and right_id in links and left_id != right_id:
            links[left_id].add(right_id)
            links[right_id].add(left_id)
    rebuilt = []
    for entry in entries:
        metadata = dict(entry.metadata)
        values = sorted(links[entry.entry_id])[:max_links]
        metadata["contrast_entry_ids"] = values
        metadata["contrast_degree"] = len(links[entry.entry_id])
        rebuilt.append(
            make_entry(
                method=METHOD,
                member_node_ids=entry.member_node_ids,
                vector=entry.vector,
                route_text=entry.route_text,
                kind=entry.kind,
                fetch_mode=entry.fetch_mode,
                created_step=entry.created_step,
                updated_step=entry.updated_step,
                metadata=metadata,
            )
        )
    return tuple(rebuilt)


def build_collision_hsp_v2_index(
    context: PolicyContext,
    *,
    config: BaselineConfig,
    decisions: DecisionEngine,
    collision_config: CollisionHSPv2Config = CollisionHSPv2Config(),
) -> IndexSnapshot:
    """Build COLLISION-HSPv2 with C3M as the unchanged prospective backbone."""

    entries: list[IndexEntry] = []
    forbidden_pairs: set[tuple[str, str]] = set()
    hard_member_pairs: list[tuple[frozenset[str], frozenset[str]]] = []
    api_calls = cache_hits = 0
    model_merges = model_adds = 0
    action_audits = action_hard_overrides = 0
    safe_repairs = fallback_repairs = 0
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
            context, nodes, step=step, route_text=raw_route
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
        candidate_parts: list[str] = []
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

        # This prompt is intentionally byte-for-byte the C3M adaptation's
        # prompt.  Existing cached C3M decisions can therefore be reused until
        # a valid COLLISION hard-collision override changes the later writer state.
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
            context, nodes, step=step, route_text=route_text
        )
        action = str(result.value.get("action", "ADD")).strip().upper()
        candidate_rank = result.value.get("candidate", 0)
        try:
            candidate_rank = int(candidate_rank)
        except (TypeError, ValueError):
            candidate_rank = -1

        guarded_hard = False
        if action in {"MERGE", "UPDATE"} and 0 <= candidate_rank < len(ranked):
            action_audits += 1
            candidate = entries[ranked[candidate_rank]]
            audit = _audit_pair(
                context,
                left=candidate,
                right=incoming,
                decisions=decisions,
                config=config,
                collision_config=collision_config,
                request_id=(
                    f"collision_hsp_v2_action_{context.episode.episode_ref}_{step:04d}"
                ),
                stage="collision_hsp_v2_action_guard",
            )
            api_calls += audit.physical_calls
            cache_hits += audit.cache_hits
            if audit.hard_collision:
                guarded_hard = True
                action_hard_overrides += 1
                _mark_forbidden_pairs(candidate, incoming, forbidden_pairs)
                hard_member_pairs.append(
                    (
                        frozenset(candidate.member_node_ids),
                        frozenset(incoming.member_node_ids),
                    )
                )

        if (
            not guarded_hard
            and action in {"MERGE", "UPDATE"}
            and 0 <= candidate_rank < len(ranked)
        ):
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
            safe, fallback = _repair_overflow_safely(
                entries,
                forbidden_pairs=forbidden_pairs,
                max_entries=config.index.max_entries,
                step=step,
            )
            safe_repairs += safe
            fallback_repairs += fallback

    contrast_pairs: set[tuple[str, str]] = set()
    for left_members, right_members in hard_member_pairs:
        left = _entry_containing(entries, left_members)
        right = _entry_containing(entries, right_members)
        if left is not None and right is not None and left.entry_id != right.entry_id:
            contrast_pairs.add(tuple(sorted((left.entry_id, right.entry_id))))

    page_audits = page_hard_links = 0
    for pair_index, (left, right) in enumerate(
        _top_semantic_pairs(
            entries,
            max_pairs=collision_config.max_page_pair_audits,
            minimum_similarity=collision_config.page_audit_min_similarity,
        ),
        start=1,
    ):
        page_audits += 1
        audit = _audit_pair(
            context,
            left=left,
            right=right,
            decisions=decisions,
            config=config,
            collision_config=collision_config,
            request_id=f"collision_hsp_v2_page_{context.episode.episode_ref}_{pair_index:02d}",
            stage="collision_hsp_v2_page_audit",
        )
        api_calls += audit.physical_calls
        cache_hits += audit.cache_hits
        if audit.hard_collision:
            page_hard_links += 1
            _mark_forbidden_pairs(left, right, forbidden_pairs)
            contrast_pairs.add(tuple(sorted((left.entry_id, right.entry_id))))

    linked_entries = _attach_contrast_links(
        entries,
        pairs=contrast_pairs,
        max_links=collision_config.max_contrast_links,
    )
    pages = build_pages(
        linked_entries,
        method=METHOD,
        leaf_capacity=config.index.leaf_capacity,
        placement="semantic",
    )
    snapshot = IndexSnapshot(
        schema_version="memlens-linked-index-v2.2",
        method=METHOD,
        episode_ref=context.episode.episode_ref,
        pages=pages,
        config=config.index,
        writer_stats={
            "input_nodes": len(context.episode.nodes),
            "input_sessions": len(session_groups),
            "api_calls": api_calls,
            "cache_hits": cache_hits,
            "c3m_model_merge_or_update": model_merges,
            "c3m_model_add": model_adds,
            "collision_action_audits": action_audits,
            "collision_hard_collision_overrides": action_hard_overrides,
            "page_pair_audits": page_audits,
            "page_hard_collision_links": page_hard_links,
            "contrast_links": len(contrast_pairs),
            "collision_safe_overflow_repairs": safe_repairs,
            "collision_fallback_overflow_repairs": fallback_repairs,
            "forbidden_raw_pairs": len(forbidden_pairs),
            "query_blind": True,
            "collision_hsp_v2_config": collision_config.to_dict(),
            "policy_config": config.to_dict(),
            "backbone": "C3M Prospective Reflection (ACL 2025 Long; adapted)",
        },
        query_blind=True,
    )
    snapshot.validate()
    return snapshot


def route_and_fetch_collision_hsp_v2(
    snapshot: IndexSnapshot,
    *,
    query_vector: Sequence[float],
    nodes_by_id: Mapping[str, RawMemoryNode],
    node_vectors: Mapping[str, Sequence[float]],
    config: FetchConfig,
    collision_config: CollisionHSPv2Config = CollisionHSPv2Config(),
) -> RetrievalResult:
    """Use C3M semantic routing, plus at most one query-blind contrast pointer."""

    snapshot.validate()
    ranked_pages = sorted(
        snapshot.pages,
        key=lambda page: (-cosine(query_vector, page.vector), page.page_id),
    )
    selected_pages = ranked_pages[: config.page_beam]
    selected_entries = sorted(
        (entry for page in selected_pages for entry in page.entries),
        key=lambda entry: (-cosine(query_vector, entry.vector), entry.entry_id),
    )
    by_id = {entry.entry_id: entry for entry in snapshot.entries}
    linked_entries: list[IndexEntry] = []
    selected_ids = {entry.entry_id for entry in selected_entries}
    for entry in selected_entries:
        links = entry.metadata.get("contrast_entry_ids", ())
        if not isinstance(links, Sequence) or isinstance(links, (str, bytes)):
            continue
        for linked_id in links:
            candidate = by_id.get(str(linked_id))
            if candidate is None or candidate.entry_id in selected_ids:
                continue
            linked_entries.append(candidate)
            selected_ids.add(candidate.entry_id)
            if len(linked_entries) >= collision_config.linked_entries_per_query:
                break
        if len(linked_entries) >= collision_config.linked_entries_per_query:
            break

    entry_candidates = [*selected_entries, *linked_entries]
    linked_node_ids = {
        node_id for entry in linked_entries for node_id in entry.member_node_ids
    }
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

    def raw_score(node: RawMemoryNode) -> float:
        return cosine(query_vector, node_vectors[node.node_id]) + (
            collision_config.linked_node_score_boost
            if node.node_id in linked_node_ids
            else 0.0
        )

    raw_candidates = sorted(
        (nodes_by_id[node_id] for node_id in raw_ids if node_id in nodes_by_id),
        key=lambda node: (
            -raw_score(node),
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
            score=raw_score(node),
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
            "contrast_linked_entries": len(linked_entries),
        },
    )
