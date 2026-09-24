"""Frozen dev34 v0.3 development cells for VERSIONED-C3M's length and capacity tests.

This module is intentionally local-only: it defines the *contract* for two
development axes, but it never reads evaluator targets or calls a model.

The two axes share one 128K/24-entry anchor cell:

* hold the active-index capacity fixed while changing the official MemLens
  history horizon; and
* hold a sufficiently long (128K) history fixed while sweeping the active
  index through the historical lower tiers and three new higher tiers.

Using 128K for the second axis is deliberate.  In dev34, a 32K episode has
only 11--23 sessions, so a 24-entry writer would not experience an entry
capacity event.  At 128K every dev34 episode has more than 24 sessions.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Mapping

from c3m.baselines import BaselineConfig
from c3m.index import FetchConfig, IndexConfig
from c3m.versioned_c3m import VersionedC3MConfig


# v0.3 is deliberately a separate registry from the seven-cell v0.2 matrix.
# The earlier registry and all of its artifacts remain readable through
# ``c3m.versioned_matrix``.  Do not change this string without creating a
# new registry/artifact root: it scopes writer-decision caches as well as the
# serialized matrix contract.
SCHEMA_VERSION = "memlens-dev34-versioned-c3m-matrix-v0.3"
HORIZONS = ("32k", "64k", "128k", "256k")
FIXED_CAPACITY_AXIS = "fixed_capacity_across_horizons"
FIXED_LENGTH_AXIS = "fixed_horizon_capacity_sweep"
FIXED_LENGTH_HORIZON = "128k"


def _sha256(value: Mapping[str, Any]) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _baseline_config(
    *,
    max_entries: int,
    leaf_capacity: int,
    max_active_text_tokens: int,
    max_active_index_bytes: int,
) -> BaselineConfig:
    """Return the shared C3M-compatible writer configuration for one cell."""

    return BaselineConfig(
        index=IndexConfig(
            max_entries=max_entries,
            leaf_capacity=leaf_capacity,
            max_active_text_tokens=max_active_text_tokens,
            max_active_index_bytes=max_active_index_bytes,
            embedding_dimension=256,
        ),
        moviechat_short_buffer=8,
        resum_summary_entries=8,
        c3m_top_k=3,
        memrefine_max_decisions=32,
        decision_max_images=4,
        route_text_max_characters=360,
        decision_context_max_characters=2800,
        decision_parse_attempts=3,
    )


FROZEN_FETCH = FetchConfig(
    page_beam=3,
    max_raw_nodes=12,
    max_summaries=6,
    max_images=8,
    max_text_tokens=12_000,
)


@dataclass(frozen=True, slots=True)
class VERSIONEDMatrixCell:
    """One unique horizon/capacity execution cell.

    ``axes`` lets the 128K/24-entry run be reported in both requested plots
    without building or answering it twice.  ``writer_cache_namespace`` is
    horizon- and capacity-specific, so no decision cache may leak across cells.
    """

    cell_id: str
    horizon: str
    axes: tuple[str, ...]
    capacity_label: str
    baseline: BaselineConfig
    versioned: VersionedC3MConfig
    fetch: FetchConfig = FROZEN_FETCH

    def __post_init__(self) -> None:
        if not self.cell_id:
            raise ValueError("cell_id cannot be empty")
        if self.horizon not in HORIZONS:
            raise ValueError(f"unsupported horizon: {self.horizon}")
        if not self.axes or any(
            axis not in {FIXED_CAPACITY_AXIS, FIXED_LENGTH_AXIS}
            for axis in self.axes
        ):
            raise ValueError("cell must belong to one or both declared axes")
        if len(self.axes) != len(set(self.axes)):
            raise ValueError("cell axes must be unique")
        if not self.capacity_label:
            raise ValueError("capacity_label cannot be empty")
        self.validate()

    @property
    def max_pages(self) -> int:
        return self.baseline.index.max_pages

    @property
    def page_coverage(self) -> float:
        return self.fetch.page_beam / self.max_pages

    def writer_config_payload(self) -> dict[str, Any]:
        """Only writer-visible configuration, suitable for cache scoping."""

        return {
            "baseline": self.baseline.to_dict(),
            "versioned": self.versioned.to_dict(),
            "schema_version": SCHEMA_VERSION,
        }

    @property
    def writer_config_sha256(self) -> str:
        return _sha256(self.writer_config_payload())

    def run_config_payload(self) -> dict[str, Any]:
        return {
            "cell_id": self.cell_id,
            "horizon": self.horizon,
            "axes": list(self.axes),
            "capacity_label": self.capacity_label,
            "writer": self.writer_config_payload(),
            "fetch": self.fetch.to_dict(),
        }

    @property
    def run_config_sha256(self) -> str:
        return _sha256(self.run_config_payload())

    @property
    def writer_cache_namespace(self) -> str:
        return (
            f"{SCHEMA_VERSION}/{self.horizon}/{self.capacity_label}/"
            f"{self.writer_config_sha256}"
        )

    def validate(self) -> None:
        index = self.baseline.index
        if self.fetch.page_beam != 3:
            raise ValueError("the development matrix fixes page_beam at 3")
        if self.max_pages != 6:
            raise ValueError("each capacity cell must expose exactly six max pages")
        if self.fetch.page_beam * 2 != self.max_pages:
            raise ValueError("each capacity cell must retain the same 50% page coverage")
        if self.versioned.max_relation_edges_per_entry != 2:
            raise ValueError("the development matrix fixes two relation edges per entry")
        if self.versioned.relation_link_budget_bytes * 32 != index.max_active_index_bytes:
            raise ValueError("relation-link bytes must remain a 1/32 sub-budget")
        if self.versioned.relation_link_budget_bytes >= index.max_active_index_bytes:
            raise ValueError("relation links cannot consume the full active-index budget")

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell_id": self.cell_id,
            "horizon": self.horizon,
            "axes": list(self.axes),
            "capacity_label": self.capacity_label,
            "baseline": self.baseline.to_dict(),
            "versioned": self.versioned.to_dict(),
            "fetch": self.fetch.to_dict(),
            "max_pages": self.max_pages,
            "page_coverage": self.page_coverage,
            "writer_config_sha256": self.writer_config_sha256,
            "run_config_sha256": self.run_config_sha256,
            "writer_cache_namespace": self.writer_cache_namespace,
        }


def _make_cell(
    *,
    cell_id: str,
    horizon: str,
    axes: tuple[str, ...],
    capacity_label: str,
    max_entries: int,
    leaf_capacity: int,
    max_active_text_tokens: int,
    max_active_index_bytes: int,
    relation_link_budget_bytes: int,
) -> VERSIONEDMatrixCell:
    return VERSIONEDMatrixCell(
        cell_id=cell_id,
        horizon=horizon,
        axes=axes,
        capacity_label=capacity_label,
        baseline=_baseline_config(
            max_entries=max_entries,
            leaf_capacity=leaf_capacity,
            max_active_text_tokens=max_active_text_tokens,
            max_active_index_bytes=max_active_index_bytes,
        ),
        versioned=VersionedC3MConfig(
            max_relation_edges_per_entry=2,
            relation_link_budget_bytes=relation_link_budget_bytes,
        ),
    )


def development_cells() -> tuple[VERSIONEDMatrixCell, ...]:
    """Return ten unique v0.3 cells for the two dev34 diagnostic axes.

    Four C1 horizon cells serve the fixed-capacity curve.  The 128K/C1 anchor
    is shared with a seven-tier fixed-horizon capacity sweep: the three frozen
    lower tiers from v0.2 plus C1.25, C1.5, and C1.75.  The latter retain six
    pages by scaling entry and leaf capacities together.
    """

    base = {
        "max_entries": 24,
        "leaf_capacity": 4,
        "max_active_text_tokens": 4096,
        "max_active_index_bytes": 262_144,
        "relation_link_budget_bytes": 8_192,
    }
    cells = [
        _make_cell(
            cell_id=f"h{horizon}-c1",
            horizon=horizon,
            axes=(
                (FIXED_CAPACITY_AXIS, FIXED_LENGTH_AXIS)
                if horizon == FIXED_LENGTH_HORIZON
                else (FIXED_CAPACITY_AXIS,)
            ),
            capacity_label="C1",
            **base,
        )
        for horizon in HORIZONS
    ]
    for label, entries, leaf, tokens, index_bytes, relation_bytes in (
        ("C0.75", 18, 3, 3_072, 196_608, 6_144),
        ("C0.5", 12, 2, 2_048, 131_072, 4_096),
        ("C0.25", 6, 1, 1_024, 65_536, 2_048),
        ("C1.25", 30, 5, 5_120, 327_680, 10_240),
        ("C1.5", 36, 6, 6_144, 393_216, 12_288),
        ("C1.75", 42, 7, 7_168, 458_752, 14_336),
    ):
        cells.append(
            _make_cell(
                cell_id=f"h{FIXED_LENGTH_HORIZON}-{label.casefold()}",
                horizon=FIXED_LENGTH_HORIZON,
                axes=(FIXED_LENGTH_AXIS,),
                capacity_label=label,
                max_entries=entries,
                leaf_capacity=leaf,
                max_active_text_tokens=tokens,
                max_active_index_bytes=index_bytes,
                relation_link_budget_bytes=relation_bytes,
            )
    )
    result = tuple(cells)
    validate_development_cells(result)
    validate_v02_shared_cells(result)
    return result


def cells_for_axis(axis: str) -> tuple[VERSIONEDMatrixCell, ...]:
    if axis not in {FIXED_CAPACITY_AXIS, FIXED_LENGTH_AXIS}:
        raise ValueError(f"unknown development axis: {axis}")
    return tuple(cell for cell in development_cells() if axis in cell.axes)


def validate_development_cells(cells: tuple[VERSIONEDMatrixCell, ...]) -> None:
    """Fail closed on confounds that would invalidate either development curve."""

    if len(cells) != 10 or len({cell.cell_id for cell in cells}) != len(cells):
        raise ValueError("v0.3 development matrix must contain ten unique cells")
    fixed_horizon = tuple(cell for cell in cells if FIXED_CAPACITY_AXIS in cell.axes)
    if tuple(cell.horizon for cell in fixed_horizon) != HORIZONS:
        raise ValueError("fixed-capacity axis must cover the four official horizons")
    if any(cell.baseline.index.max_entries != 24 for cell in fixed_horizon):
        raise ValueError("fixed-capacity axis must hold max_entries at 24")
    capacity_sweep = tuple(cell for cell in cells if FIXED_LENGTH_AXIS in cell.axes)
    if any(cell.horizon != FIXED_LENGTH_HORIZON for cell in capacity_sweep):
        raise ValueError("capacity sweep must use one fixed horizon")
    if tuple(cell.baseline.index.max_entries for cell in capacity_sweep) != (
        24,
        18,
        12,
        6,
        30,
        36,
        42,
    ):
        raise ValueError("v0.3 capacity sweep tiers must be 24, 18, 12, 6, 30, 36, 42")
    if tuple(cell.baseline.index.leaf_capacity for cell in capacity_sweep) != (
        4,
        3,
        2,
        1,
        5,
        6,
        7,
    ):
        raise ValueError("capacity sweep leaf capacities must preserve six pages")
    if tuple(cell.baseline.index.max_active_text_tokens for cell in capacity_sweep) != (
        4_096,
        3_072,
        2_048,
        1_024,
        5_120,
        6_144,
        7_168,
    ):
        raise ValueError("capacity sweep route-text budgets do not match the frozen linear rule")
    if tuple(cell.baseline.index.max_active_index_bytes for cell in capacity_sweep) != (
        262_144,
        196_608,
        131_072,
        65_536,
        327_680,
        393_216,
        458_752,
    ):
        raise ValueError("capacity sweep index-byte budgets do not match the frozen linear rule")
    if tuple(cell.versioned.relation_link_budget_bytes for cell in capacity_sweep) != (
        8_192,
        6_144,
        4_096,
        2_048,
        10_240,
        12_288,
        14_336,
    ):
        raise ValueError("capacity sweep relation-byte budgets do not match the frozen linear rule")
    common_fetch = capacity_sweep[0].fetch.to_dict()
    if any(cell.fetch.to_dict() != common_fetch for cell in cells):
        raise ValueError("fetch policy must stay fixed across all development cells")


def validate_v02_shared_cells(cells: tuple[VERSIONEDMatrixCell, ...]) -> None:
    """Prove the four historical 128K capacity points retain v0.2 semantics.

    The v0.3 protocol intentionally receives a new schema/cache namespace, so
    its run hashes must differ from v0.2.  This check compares only the
    writer-visible budgets, VERSIONED relation limits, fetch controls, horizon, and
    axis membership for the four points already completed under v0.2.  It is
    the guard that permits their results to be placed on the same diagnostic
    curve without silently changing the method.
    """

    from c3m.versioned_matrix import development_cells as v02_development_cells

    shared_ids = ("h128k-c1", "h128k-c0.75", "h128k-c0.5", "h128k-c0.25")
    v02_by_id = {cell.cell_id: cell for cell in v02_development_cells()}
    v03_by_id = {cell.cell_id: cell for cell in cells}
    if not set(shared_ids) <= set(v02_by_id) or not set(shared_ids) <= set(v03_by_id):
        raise ValueError("v0.3 must retain all historical 128K capacity cells")
    for cell_id in shared_ids:
        legacy = v02_by_id[cell_id]
        current = v03_by_id[cell_id]
        if (
            legacy.horizon != current.horizon
            or legacy.axes != current.axes
            or legacy.capacity_label != current.capacity_label
            or legacy.baseline.to_dict() != current.baseline.to_dict()
            or legacy.versioned.to_dict() != current.versioned.to_dict()
            or legacy.fetch.to_dict() != current.fetch.to_dict()
        ):
            raise ValueError(f"v0.3 changed the frozen v0.2 semantics for {cell_id}")


def matrix_payload() -> dict[str, Any]:
    """Serialize the pre-registered development protocol without API results."""

    cells = development_cells()
    by_id = {cell.cell_id: cell for cell in cells}
    fixed_capacity = cells_for_axis(FIXED_CAPACITY_AXIS)
    capacity_sweep = cells_for_axis(FIXED_LENGTH_AXIS)
    return {
        "private_manifest": True,
        "schema_version": SCHEMA_VERSION,
        "scope": "dev34 VERSIONED-C3M development protocol; no benchmark results",
        "api_calls": 0,
        "input_protocol": {
            "canonical_horizon_manifests": {
                horizon: f"dev34_{horizon}_horizon_v0.1.json" for horizon in HORIZONS
            },
            "canonical_raw_store_root": "artifacts/p1/dev34_horizons_v0.1",
            "question_count": 34,
            "same_ordered_question_ids_required": True,
            "horizon_history_is_not_prefix_nested": True,
            "writer_must_rebuild_from_each_horizon_raw_store": True,
        },
        "fixed_capacity_axis": {
            "name": FIXED_CAPACITY_AXIS,
            "description": "hold active-index capacity fixed and vary MemLens horizon",
            "cells": [cell.cell_id for cell in fixed_capacity],
            "fixed_max_entries": 24,
            "horizons": list(HORIZONS),
        },
        "fixed_length_capacity_axis": {
            "name": FIXED_LENGTH_AXIS,
            "description": (
                "hold 128K history fixed and sweep active-index budgets "
                "below and above the C1 anchor while retaining six pages"
            ),
            "horizon": FIXED_LENGTH_HORIZON,
            "cells": [cell.cell_id for cell in capacity_sweep],
            "max_entries_values": [cell.baseline.index.max_entries for cell in capacity_sweep],
            "shared_anchor_cell": "h128k-c1",
            "v02_semantic_compatibility_cells": [
                "h128k-c1",
                "h128k-c0.75",
                "h128k-c0.5",
                "h128k-c0.25",
            ],
            "why_not_32k": (
                "dev34/32K has 11--23 sessions per episode, so its 24-entry "
                "condition does not create an entry-capacity event"
            ),
        },
        "controls": {
            "encoder": "qwen3-vl-embedding, 256 dimensions",
            "writer_prompt_relation_schema_top_k": "fixed",
            "answerer_and_judge": "fixed within a frozen VERSIONED-C3M comparison",
            "fetch_policy": FROZEN_FETCH.to_dict(),
            "page_coverage": "page_beam=3 / max_pages=6 = 50% in every capacity cell",
            "relation_link_accounting": "sub-budget within max_active_index_bytes; not free extra memory",
            "writer_cache_rule": "never reuse a decision cache across horizon or capacity label",
        },
        "cells": [by_id[cell.cell_id].to_dict() for cell in cells],
    }


__all__ = [
    "FIXED_CAPACITY_AXIS",
    "FIXED_LENGTH_AXIS",
    "FIXED_LENGTH_HORIZON",
    "FROZEN_FETCH",
    "HORIZONS",
    "VERSIONEDMatrixCell",
    "SCHEMA_VERSION",
    "cells_for_axis",
    "development_cells",
    "matrix_payload",
    "validate_development_cells",
    "validate_v02_shared_cells",
]
