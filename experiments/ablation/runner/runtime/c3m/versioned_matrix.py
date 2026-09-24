"""Frozen dev34 development cells for VERSIONED-C3M's length and capacity tests.

This module is intentionally local-only: it defines the *contract* for two
development axes, but it never reads evaluator targets or calls a model.

The two axes share one 128K/24-entry anchor cell:

* hold the active-index capacity fixed while changing the official MemLens
  history horizon; and
* hold a sufficiently long (128K) history fixed while reducing the active
  index through four proportional capacity tiers.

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


SCHEMA_VERSION = "memlens-dev34-versioned-c3m-matrix-v0.2"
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
    """Return seven unique cells covering the two requested four-cell plots."""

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
    return result


def cells_for_axis(axis: str) -> tuple[VERSIONEDMatrixCell, ...]:
    if axis not in {FIXED_CAPACITY_AXIS, FIXED_LENGTH_AXIS}:
        raise ValueError(f"unknown development axis: {axis}")
    return tuple(cell for cell in development_cells() if axis in cell.axes)


def validate_development_cells(cells: tuple[VERSIONEDMatrixCell, ...]) -> None:
    """Fail closed on confounds that would invalidate either development curve."""

    if len(cells) != 7 or len({cell.cell_id for cell in cells}) != len(cells):
        raise ValueError("development matrix must contain seven unique cells")
    fixed_horizon = tuple(cell for cell in cells if FIXED_CAPACITY_AXIS in cell.axes)
    if tuple(cell.horizon for cell in fixed_horizon) != HORIZONS:
        raise ValueError("fixed-capacity axis must cover the four official horizons")
    if any(cell.baseline.index.max_entries != 24 for cell in fixed_horizon):
        raise ValueError("fixed-capacity axis must hold max_entries at 24")
    capacity_sweep = tuple(cell for cell in cells if FIXED_LENGTH_AXIS in cell.axes)
    if any(cell.horizon != FIXED_LENGTH_HORIZON for cell in capacity_sweep):
        raise ValueError("capacity sweep must use one fixed horizon")
    if tuple(cell.baseline.index.max_entries for cell in capacity_sweep) != (24, 18, 12, 6):
        raise ValueError("capacity sweep tiers must be 24, 18, 12, 6")
    common_fetch = capacity_sweep[0].fetch.to_dict()
    if any(cell.fetch.to_dict() != common_fetch for cell in cells):
        raise ValueError("fetch policy must stay fixed across all development cells")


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
            "description": "hold 128K history fixed and reduce all active-index budgets proportionally",
            "horizon": FIXED_LENGTH_HORIZON,
            "cells": [cell.cell_id for cell in capacity_sweep],
            "max_entries_values": [cell.baseline.index.max_entries for cell in capacity_sweep],
            "shared_anchor_cell": "h128k-c1",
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
]
