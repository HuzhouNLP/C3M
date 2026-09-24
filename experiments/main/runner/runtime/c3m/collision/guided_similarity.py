"""COLLISION-guided, query-blind refinement of deterministic similarity merging.

The control policy always merges the currently most similar pair when the
index exceeds its entry budget.  This module preserves that policy as the
default and intervenes only when its top pair has high *non-mergeable memory
collision* (COLLISION) pressure and an almost-as-similar safe alternative exists.

All information is available at memory-write time: multimodal node embeddings,
raw text, timestamps, media bindings, and the fixed index budget.  No final
question, answer, gold session, or evaluator field is read.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

from c3m.baselines import BaselineConfig, PolicyContext
from c3m.baselines.common import (
    finalize_snapshot,
    make_raw_entries,
    replace_pair,
)
from c3m.index.model import IndexEntry, IndexSnapshot, cosine, make_entry, merge_entries

from .diagnostics import heuristic_collision_risk, pair_features


METHOD = "collision-guided-similarity-merge-index"


@dataclass(frozen=True, slots=True)
class CollisionGuidedSimilarityConfig:
    """Fixed, query-blind guard around a similarity merge projector.

    ``similarity_margin`` bounds how much ordinary semantic similarity may be
    sacrificed to avoid a high-pressure collision.  It makes the policy a
    conservative refinement rather than a different global clustering method.
    Setting ``risk_weight`` to zero recovers the deterministic
    Similarity-merge pairing exactly (up to the method's serialized IDs).
    """

    collision_threshold: float = 0.36587
    risk_weight: float = 0.65
    similarity_margin: float = 0.075
    candidate_limit: int = 8
    max_contrast_links: int = 3

    def __post_init__(self) -> None:
        for name in ("collision_threshold", "risk_weight", "similarity_margin"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.candidate_limit <= 0 or self.max_contrast_links < 0:
            raise ValueError("candidate_limit must be positive and max_contrast_links non-negative")

    def to_dict(self) -> dict[str, float | int]:
        return {
            "collision_threshold": self.collision_threshold,
            "risk_weight": self.risk_weight,
            "similarity_margin": self.similarity_margin,
            "candidate_limit": self.candidate_limit,
            "max_contrast_links": self.max_contrast_links,
        }


def _pair_key(left: str, right: str) -> tuple[str, str]:
    return tuple(sorted((left, right)))  # type: ignore[return-value]


def _raw_risk_table(context: PolicyContext) -> dict[tuple[str, str], float]:
    """Compute the existing multimodal COLLISION proxy for every raw-node pair."""

    risks: dict[tuple[str, str], float] = {}
    nodes = context.episode.nodes
    for left_index, left in enumerate(nodes):
        for right in nodes[left_index + 1 :]:
            features = pair_features(
                left,
                right,
                left_vector=context.node_vectors[left.node_id],
                right_vector=context.node_vectors[right.node_id],
            )
            risks[_pair_key(left.node_id, right.node_id)] = heuristic_collision_risk(features)
    return risks


def _entry_collision_risk(
    left: IndexEntry,
    right: IndexEntry,
    risks: Mapping[tuple[str, str], float],
) -> float:
    values = [
        risks[_pair_key(left_id, right_id)]
        for left_id in left.member_node_ids
        for right_id in right.member_node_ids
        if left_id != right_id
    ]
    return max(values, default=0.0)


@dataclass(frozen=True, slots=True)
class _Candidate:
    left: int
    right: int
    similarity: float
    risk: float


def _candidates(
    entries: Sequence[IndexEntry], risks: Mapping[tuple[str, str], float]
) -> list[_Candidate]:
    values = [
        _Candidate(
            left=left_index,
            right=right_index,
            similarity=cosine(left.vector, right.vector),
            risk=_entry_collision_risk(left, right, risks),
        )
        for left_index, left in enumerate(entries)
        for right_index, right in enumerate(entries[left_index + 1 :], start=left_index + 1)
    ]
    values.sort(
        key=lambda value: (
            -value.similarity,
            entries[value.left].created_step,
            entries[value.right].created_step,
            entries[value.left].entry_id,
            entries[value.right].entry_id,
        )
    )
    return values


def _select_merge(
    entries: Sequence[IndexEntry],
    *,
    risks: Mapping[tuple[str, str], float],
    config: CollisionGuidedSimilarityConfig,
) -> tuple[_Candidate, str]:
    """Return a safe near-neighbor substitute only when the guard is active."""

    values = _candidates(entries, risks)
    if not values:
        raise RuntimeError("overflow repair has no merge candidate")
    top = values[0]
    # This exact branch is deliberately retained as a unit-testable bridge to
    # Similarity-merge.  It makes the proposed method's no-COLLISION ablation exact.
    if config.risk_weight == 0.0 or top.risk < config.collision_threshold:
        return top, "similarity_top"
    near_neighbors = [
        value
        for value in values[: config.candidate_limit]
        if value.similarity >= top.similarity - config.similarity_margin
    ]
    safe = [value for value in near_neighbors if value.risk < config.collision_threshold]
    if not safe:
        # Capacity must still be respected.  When there is no nearly-equivalent
        # safe pair, preserve ordinary Similarity-merge rather than silently
        # making an unrelated low-similarity merge.
        return top, "forced_high_collision"
    selected = min(
        safe,
        key=lambda value: (
            -(value.similarity - config.risk_weight * value.risk),
            entries[value.left].created_step,
            entries[value.right].created_step,
            entries[value.left].entry_id,
            entries[value.right].entry_id,
        ),
    )
    return selected, "collision_safe_substitute"


def _attach_contrast_links(
    entries: Sequence[IndexEntry],
    *,
    risks: Mapping[tuple[str, str], float],
    config: CollisionGuidedSimilarityConfig,
) -> tuple[IndexEntry, ...]:
    """Preserve high-pressure alternatives as query-blind index metadata."""

    links: dict[str, list[tuple[float, str]]] = {entry.entry_id: [] for entry in entries}
    for left_index, left in enumerate(entries):
        for right in entries[left_index + 1 :]:
            risk = _entry_collision_risk(left, right, risks)
            if risk < config.collision_threshold:
                continue
            strength = risk + 0.05 * cosine(left.vector, right.vector)
            links[left.entry_id].append((strength, right.entry_id))
            links[right.entry_id].append((strength, left.entry_id))
    rebuilt: list[IndexEntry] = []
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


def build_collision_guided_similarity_merge_index(
    context: PolicyContext,
    *,
    baseline_config: BaselineConfig,
    collision_config: CollisionGuidedSimilarityConfig,
) -> IndexSnapshot:
    """Build a same-budget similarity index with conservative COLLISION merge gates."""

    entries = make_raw_entries(
        context,
        method=METHOD,
        route_limit=baseline_config.route_text_max_characters,
    )
    risks = _raw_risk_table(context)
    operations: list[dict[str, Any]] = []
    step = len(context.episode.nodes) + 1
    while len(entries) > baseline_config.index.max_entries:
        candidate, operation = _select_merge(entries, risks=risks, config=collision_config)
        left, right = entries[candidate.left], entries[candidate.right]
        merged = merge_entries(
            left,
            right,
            method=METHOD,
            step=step,
            metadata={
                "operation": operation,
                "merge_similarity": round(candidate.similarity, 8),
                "merge_collision_risk": round(candidate.risk, 8),
            },
        )
        replace_pair(entries, candidate.left, candidate.right, merged)
        operations.append(
            {
                "operation": operation,
                "similarity": candidate.similarity,
                "risk": candidate.risk,
            }
        )
        step += 1
    linked_entries = _attach_contrast_links(entries, risks=risks, config=collision_config)
    merge_risks = [float(value["risk"]) for value in operations]
    contrast_pairs = sum(
        int(_entry_collision_risk(left, right, risks) >= collision_config.collision_threshold)
        for left_index, left in enumerate(linked_entries)
        for right in linked_entries[left_index + 1 :]
    )
    snapshot = finalize_snapshot(
        context,
        method=METHOD,
        entries=linked_entries,
        config=baseline_config,
        placement="semantic",
        stats={
            "input_nodes": len(context.episode.nodes),
            "similarity_merges": len(operations),
            "collision_gate_activations": sum(
                int(value["operation"] != "similarity_top") for value in operations
            ),
            "collision_safe_substitutions": sum(
                int(value["operation"] == "collision_safe_substitute") for value in operations
            ),
            "forced_high_collision_merges": sum(
                int(value["operation"] == "forced_high_collision") for value in operations
            ),
            "mean_merged_collision_risk": sum(merge_risks) / len(merge_risks) if merge_risks else 0.0,
            "max_merged_collision_risk": max(merge_risks, default=0.0),
            "contrast_pairs": contrast_pairs,
            "model_decisions": 0,
            "api_calls": 0,
            "overflow_repairs": 0,
            "writer_query_blind": True,
            "collision_guided_similarity_config": collision_config.to_dict(),
            "control_role": "similarity merge with an COLLISION-safe near-neighbor substitute",
        },
    )
    snapshot.validate()
    return snapshot
