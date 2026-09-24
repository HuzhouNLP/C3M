"""Minimal query-blind COLLISION-aware Hierarchical Semantic Paging policy."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import re
from typing import Any, Mapping, Sequence

from c3m.baselines import BaselineConfig, PolicyContext
from c3m.baselines.common import compact_text
from c3m.data import RawMemoryNode
from c3m.index.model import (
    IndexEntry,
    IndexPage,
    IndexSnapshot,
    centroid,
    cosine,
    make_entry,
)

from .diagnostics import heuristic_collision_risk, pair_features


METHOD = "collision-hsp"
_DISCRIMINATIVE_CUE_PATTERNS = (
    # A generic number often occurs before the actual memory fact (for example,
    # a breathing ratio before a purchase price).  Prefer the highest-value cue
    # anywhere in the record rather than the first regex match.
    re.compile(r"[$€£]\s*\d+(?:\.\d+)?", re.IGNORECASE),
    re.compile(
        r"\b(?:favorite|favourite|currently|lately|prefer(?:red)?)\b",
        re.IGNORECASE,
    ),
    re.compile(r"<image>", re.IGNORECASE),
    re.compile(r"\b\d+(?:\.\d+)?\b", re.IGNORECASE),
)


def _best_discriminative_cue(text: str) -> re.Match[str] | None:
    for pattern in _DISCRIMINATIVE_CUE_PATTERNS:
        match = pattern.search(text)
        if match is not None:
            return match
    return None


@dataclass(frozen=True, slots=True)
class CollisionConfig:
    contrast_threshold: float = 0.30
    max_contrast_links: int = 3
    page_contrast_weight: float = 0.72
    page_semantic_weight: float = 0.28
    split_diversity_weight: float = 0.22
    route_max_characters: int = 360

    def __post_init__(self) -> None:
        if not 0.0 <= self.contrast_threshold <= 1.0:
            raise ValueError("contrast_threshold must be in [0, 1]")
        if self.max_contrast_links < 0 or self.route_max_characters <= 0:
            raise ValueError("invalid COLLISION config")
        if not math.isclose(
            self.page_contrast_weight + self.page_semantic_weight,
            1.0,
            rel_tol=1e-9,
        ):
            raise ValueError("page placement weights must sum to one")

    def to_dict(self) -> dict[str, Any]:
        return {
            "contrast_threshold": self.contrast_threshold,
            "max_contrast_links": self.max_contrast_links,
            "page_contrast_weight": self.page_contrast_weight,
            "page_semantic_weight": self.page_semantic_weight,
            "split_diversity_weight": self.split_diversity_weight,
            "route_max_characters": self.route_max_characters,
        }


def calibrate_contrast_threshold(
    diagnostic_records: Sequence[Mapping[str, Any]],
    *,
    default: float = 0.30,
) -> tuple[float, dict[str, Any]]:
    """Pick a dev-only threshold using balanced accuracy on known silver labels."""

    known = [
        (
            float(record["features"]["heuristic_risk"]),
            str(record["consensus"]["label"]) == "CANNOT_MERGE",
        )
        for record in diagnostic_records
        if str(record["consensus"]["label"]) in {"SAFE_MERGE", "CANNOT_MERGE"}
    ]
    positives = sum(int(label) for _, label in known)
    negatives = len(known) - positives
    if not known or not positives or not negatives:
        return default, {
            "calibrated": False,
            "reason": "diagnostic labels contain fewer than two known classes",
            "known": len(known),
            "positives": positives,
            "negatives": negatives,
        }
    scores = sorted({score for score, _ in known})
    candidates = [scores[0]]
    candidates.extend((left + right) / 2 for left, right in zip(scores, scores[1:]))
    candidates.append(scores[-1] + 1e-9)
    ranked = []
    for threshold in candidates:
        tp = sum(int(score >= threshold and label) for score, label in known)
        tn = sum(int(score < threshold and not label) for score, label in known)
        fp = negatives - tn
        fn = positives - tp
        tpr = tp / positives
        tnr = tn / negatives
        balanced = (tpr + tnr) / 2
        precision = tp / (tp + fp) if tp + fp else 0.0
        f1 = 2 * precision * tpr / (precision + tpr) if precision + tpr else 0.0
        ranked.append((balanced, f1, precision, threshold, tp, tn, fp, fn))
    balanced, f1, precision, threshold, tp, tn, fp, fn = max(
        ranked,
        key=lambda value: (value[0], value[1], value[2], value[3]),
    )
    threshold = round(min(0.75, max(0.05, threshold)), 6)
    return threshold, {
        "calibrated": True,
        "known": len(known),
        "positives": positives,
        "negatives": negatives,
        "balanced_accuracy": balanced,
        "f1": f1,
        "precision": precision,
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }


def _pair_key(left: str, right: str) -> tuple[str, str]:
    return tuple(sorted((left, right)))  # type: ignore[return-value]


def _raw_pair_tables(
    context: PolicyContext,
) -> tuple[dict[tuple[str, str], float], dict[tuple[str, str], float]]:
    risks: dict[tuple[str, str], float] = {}
    similarities: dict[tuple[str, str], float] = {}
    nodes = context.episode.nodes
    for left_index in range(len(nodes)):
        for right_index in range(left_index + 1, len(nodes)):
            left = nodes[left_index]
            right = nodes[right_index]
            key = _pair_key(left.node_id, right.node_id)
            features = pair_features(
                left,
                right,
                left_vector=context.node_vectors[left.node_id],
                right_vector=context.node_vectors[right.node_id],
            )
            risks[key] = heuristic_collision_risk(features)
            similarities[key] = float(features["similarity"])
    return risks, similarities


def _between(
    left: Sequence[str],
    right: Sequence[str],
    table: Mapping[tuple[str, str], float],
    *,
    reducer: str,
) -> float:
    values = [table[_pair_key(a, b)] for a in left for b in right if a != b]
    if not values:
        return 0.0
    if reducer == "max":
        return max(values)
    if reducer == "mean":
        return sum(values) / len(values)
    raise ValueError(reducer)


def _split_group(
    group: Sequence[str],
    *,
    risks: Mapping[tuple[str, str], float],
    similarities: Mapping[tuple[str, str], float],
    order: Mapping[str, int],
    diversity_weight: float,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    material = tuple(group)
    if len(material) < 2:
        raise ValueError("cannot split a singleton")
    seed_candidates = []
    for i, left in enumerate(material):
        for right in material[i + 1 :]:
            key = _pair_key(left, right)
            objective = risks[key] + diversity_weight * (1.0 - similarities[key])
            seed_candidates.append((objective, left, right))
    _, left_seed, right_seed = max(
        seed_candidates,
        key=lambda value: (value[0], -order[value[1]], -order[value[2]]),
    )
    left_group = [left_seed]
    right_group = [right_seed]
    for node_id in sorted(
        (value for value in material if value not in {left_seed, right_seed}),
        key=lambda value: order[value],
    ):
        left_fit = sum(
            similarities[_pair_key(node_id, other)]
            - risks[_pair_key(node_id, other)]
            for other in left_group
        ) / len(left_group)
        right_fit = sum(
            similarities[_pair_key(node_id, other)]
            - risks[_pair_key(node_id, other)]
            for other in right_group
        ) / len(right_group)
        if left_fit > right_fit or (
            math.isclose(left_fit, right_fit) and len(left_group) <= len(right_group)
        ):
            left_group.append(node_id)
        else:
            right_group.append(node_id)
    return (
        tuple(sorted(left_group, key=lambda value: order[value])),
        tuple(sorted(right_group, key=lambda value: order[value])),
    )


def _allocate_groups(
    nodes: Sequence[RawMemoryNode],
    *,
    max_entries: int,
    risks: Mapping[tuple[str, str], float],
    similarities: Mapping[tuple[str, str], float],
    config: CollisionConfig,
) -> tuple[tuple[str, ...], ...]:
    order = {node.node_id: index for index, node in enumerate(nodes)}
    by_session: dict[str, list[str]] = {}
    session_order: list[str] = []
    for node in nodes:
        if node.session_ref not in by_session:
            by_session[node.session_ref] = []
            session_order.append(node.session_ref)
        by_session[node.session_ref].append(node.node_id)
    groups = [tuple(by_session[session]) for session in session_order]

    # Dev24 has fewer sessions than addresses.  The fallback below keeps the
    # policy defined for future episodes with more sessions without peeking at
    # any query: merge the least risky/most coherent session pair first.
    while len(groups) > max_entries:
        candidates = []
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                risk = _between(groups[i], groups[j], risks, reducer="max")
                similarity = _between(groups[i], groups[j], similarities, reducer="mean")
                candidates.append((risk - similarity, i, j))
        _, left, right = min(candidates)
        merged = tuple(sorted((*groups[left], *groups[right]), key=lambda value: order[value]))
        groups = [value for index, value in enumerate(groups) if index not in {left, right}]
        groups.append(merged)
        groups.sort(key=lambda value: min(order[item] for item in value))

    target = min(max_entries, len(nodes))
    while len(groups) < target:
        candidates = []
        for index, group in enumerate(groups):
            if len(group) < 2:
                continue
            internal_pairs = [
                _pair_key(group[i], group[j])
                for i in range(len(group))
                for j in range(i + 1, len(group))
            ]
            max_risk = max(risks[key] for key in internal_pairs)
            min_similarity = min(similarities[key] for key in internal_pairs)
            pressure = (
                max_risk
                + config.split_diversity_weight * (1.0 - min_similarity)
                + 0.01 * len(group)
            )
            candidates.append((pressure, -min(order[item] for item in group), index))
        if not candidates:
            break
        _, _, split_index = max(candidates)
        left, right = _split_group(
            groups[split_index],
            risks=risks,
            similarities=similarities,
            order=order,
            diversity_weight=config.split_diversity_weight,
        )
        groups[split_index : split_index + 1] = [left, right]
        groups.sort(key=lambda value: min(order[item] for item in value))
    return tuple(groups)


def _route_text(
    members: Sequence[RawMemoryNode],
    *,
    limit: int,
) -> str:
    dates = list(dict.fromkeys(str(node.session_time.get("raw", "unknown")) for node in members))
    header = (
        f"[dates={','.join(dates[:3])}; records={len(members)}; "
        f"images={sum(len(node.media_occurrence_refs) for node in members)}]"
    )
    remaining = max(32, limit - len(header) - 1)
    snippets = []
    per_node = max(48, remaining // max(1, min(len(members), 5)))
    representatives = list(members)
    if len(representatives) > 5:
        positions = (0, 1, len(representatives) // 2, len(representatives) - 2, len(representatives) - 1)
        representatives = [representatives[index] for index in dict.fromkeys(positions)]
    for node in representatives:
        normalized_text = " ".join(node.text.split())
        cue = _best_discriminative_cue(normalized_text)
        if cue is None:
            snippet = compact_text(normalized_text, per_node)
        else:
            left = max(0, cue.start() - per_node // 2)
            right = min(len(normalized_text), left + per_node)
            left = max(0, right - per_node)
            snippet = normalized_text[left:right].strip()
            if left:
                snippet = "…" + snippet
            if right < len(normalized_text):
                snippet += "…"
        snippets.append(snippet)
    return compact_text(header + " " + " | ".join(snippets), limit)


def _entry_pair_values(
    left: IndexEntry,
    right: IndexEntry,
    *,
    risks: Mapping[tuple[str, str], float],
) -> tuple[float, float]:
    return (
        _between(left.member_node_ids, right.member_node_ids, risks, reducer="max"),
        cosine(left.vector, right.vector),
    )


def _with_contrast_links(
    entries: Sequence[IndexEntry],
    *,
    risks: Mapping[tuple[str, str], float],
    config: CollisionConfig,
) -> tuple[IndexEntry, ...]:
    links: dict[str, list[tuple[float, str]]] = {entry.entry_id: [] for entry in entries}
    for index, left in enumerate(entries):
        for right in entries[index + 1 :]:
            risk, similarity = _entry_pair_values(left, right, risks=risks)
            if risk < config.contrast_threshold:
                continue
            links[left.entry_id].append((risk + 0.05 * similarity, right.entry_id))
            links[right.entry_id].append((risk + 0.05 * similarity, left.entry_id))
    rebuilt = []
    for entry in entries:
        ranked = sorted(links[entry.entry_id], key=lambda value: (-value[0], value[1]))
        metadata = dict(entry.metadata)
        metadata["contrast_entry_ids"] = [
            entry_id for _, entry_id in ranked[: config.max_contrast_links]
        ]
        metadata["contrast_degree"] = len(ranked)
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


def _stable_page_id(method: str, index: int, entries: Sequence[IndexEntry]) -> str:
    payload = json.dumps(
        [method, index, [entry.entry_id for entry in entries]],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"lp_{hashlib.sha256(payload).hexdigest()[:20]}"


def _build_contrast_pages(
    entries: Sequence[IndexEntry],
    *,
    leaf_capacity: int,
    risks: Mapping[tuple[str, str], float],
    config: CollisionConfig,
) -> tuple[IndexPage, ...]:
    remaining = list(entries)
    pages: list[IndexPage] = []
    while remaining:
        seed_index = max(
            range(len(remaining)),
            key=lambda index: (
                int(remaining[index].metadata.get("contrast_degree", 0)),
                -remaining[index].created_step,
                remaining[index].entry_id,
            ),
        )
        group = [remaining.pop(seed_index)]
        while remaining and len(group) < leaf_capacity:
            def placement_score(candidate: IndexEntry) -> tuple[float, int, str]:
                pair_values = [
                    _entry_pair_values(member, candidate, risks=risks)
                    for member in group
                ]
                contrast = max(value[0] for value in pair_values)
                semantic = sum(value[1] for value in pair_values) / len(pair_values)
                score = (
                    config.page_contrast_weight * contrast
                    + config.page_semantic_weight * semantic
                )
                return score, -candidate.created_step, candidate.entry_id

            best = max(range(len(remaining)), key=lambda index: placement_score(remaining[index]))
            group.append(remaining.pop(best))
        page_index = len(pages)
        pages.append(
            IndexPage(
                page_id=_stable_page_id(METHOD, page_index, group),
                entries=tuple(group),
                vector=centroid(entry.vector for entry in group),
                route_text=" | ".join(entry.route_text[:120] for entry in group),
            )
        )
    return tuple(pages)


def build_collision_hsp_index(
    context: PolicyContext,
    *,
    baseline_config: BaselineConfig,
    collision_config: CollisionConfig,
) -> IndexSnapshot:
    """Build the minimal session-arrival COLLISION-HSP index without any final query."""

    risks, similarities = _raw_pair_tables(context)
    nodes_by_id = context.nodes_by_id
    session_refs = list(dict.fromkeys(node.session_ref for node in context.episode.nodes))
    final_groups: tuple[tuple[str, ...], ...] = ()
    prefix_nodes: list[RawMemoryNode] = []
    reallocations = 0
    previous_groups: set[frozenset[str]] = set()
    for session_ref in session_refs:
        prefix_nodes.extend(
            node for node in context.episode.nodes if node.session_ref == session_ref
        )
        groups = _allocate_groups(
            prefix_nodes,
            max_entries=baseline_config.index.max_entries,
            risks=risks,
            similarities=similarities,
            config=collision_config,
        )
        current = {frozenset(group) for group in groups}
        if previous_groups:
            reallocations += len(previous_groups - current)
        previous_groups = current
        final_groups = groups

    entries = []
    internal_risks = []
    for group in final_groups:
        members = tuple(nodes_by_id[node_id] for node_id in group)
        pair_keys = [
            _pair_key(group[i], group[j])
            for i in range(len(group))
            for j in range(i + 1, len(group))
        ]
        max_internal = max((risks[key] for key in pair_keys), default=0.0)
        internal_risks.append(max_internal)
        entries.append(
            make_entry(
                method=METHOD,
                member_node_ids=group,
                vector=centroid(context.node_vectors[node_id] for node_id in group),
                route_text=_route_text(members, limit=collision_config.route_max_characters),
                created_step=min(
                    node.ingestion_index * 10_000 + node.turn_position for node in members
                ),
                updated_step=len(context.episode.nodes),
                metadata={
                    "operation": "collision_hierarchical_group",
                    "session_refs": list(dict.fromkeys(node.session_ref for node in members)),
                    "max_internal_collision_risk": max_internal,
                    "member_count": len(group),
                },
            )
        )
    linked_entries = _with_contrast_links(entries, risks=risks, config=collision_config)
    pages = _build_contrast_pages(
        linked_entries,
        leaf_capacity=baseline_config.index.leaf_capacity,
        risks=risks,
        config=collision_config,
    )
    contrast_pairs = sum(
        int(
            _entry_pair_values(left, right, risks=risks)[0]
            >= collision_config.contrast_threshold
        )
        for index, left in enumerate(linked_entries)
        for right in linked_entries[index + 1 :]
    )
    snapshot = IndexSnapshot(
        schema_version="memlens-linked-index-v2.1",
        method=METHOD,
        episode_ref=context.episode.episode_ref,
        pages=pages,
        config=baseline_config.index,
        writer_stats={
            "input_nodes": len(context.episode.nodes),
            "session_arrivals": len(session_refs),
            "final_entries": len(linked_entries),
            "address_collapses": len(context.episode.nodes) - len(linked_entries),
            "residual_collision_entries": sum(
                int(value >= collision_config.contrast_threshold)
                for value in internal_risks
            ),
            "hierarchical_reallocations": reallocations,
            "contrast_pairs": contrast_pairs,
            "mean_internal_collision_risk": sum(internal_risks) / len(internal_risks),
            "max_internal_collision_risk": max(internal_risks, default=0.0),
            "api_calls": 0,
            "query_blind": True,
            "collision_config": collision_config.to_dict(),
            "policy_config": baseline_config.to_dict(),
        },
        query_blind=True,
    )
    snapshot.validate()
    return snapshot
