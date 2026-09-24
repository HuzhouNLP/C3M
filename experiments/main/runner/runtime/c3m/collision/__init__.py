"""COLLISION diagnostics and the query-blind COLLISION-HSP index policy."""

from .diagnostics import (
    DIAGNOSTIC_STRATA,
    COLLISION_LABELS,
    build_diagnostic_candidates,
    heuristic_collision_risk,
    label_diagnostic_candidates,
    pair_features,
    summarize_diagnostics,
)
from .hsp import CollisionConfig, build_collision_hsp_index, calibrate_contrast_threshold
from .hsp_v2 import (
    CollisionHSPv2Config,
    build_collision_hsp_v2_index,
    route_and_fetch_collision_hsp_v2,
)
from .guided_similarity import (
    CollisionGuidedSimilarityConfig,
    build_collision_guided_similarity_merge_index,
)
from .routing import (
    CollisionReadConfig,
    is_aggregation_query,
    is_state_update_query,
    route_and_fetch_collision,
    state_salience,
)

__all__ = [
    "DIAGNOSTIC_STRATA",
    "COLLISION_LABELS",
    "CollisionConfig",
    "CollisionHSPv2Config",
    "CollisionGuidedSimilarityConfig",
    "CollisionReadConfig",
    "build_diagnostic_candidates",
    "build_collision_hsp_index",
    "build_collision_hsp_v2_index",
    "build_collision_guided_similarity_merge_index",
    "calibrate_contrast_threshold",
    "heuristic_collision_risk",
    "is_aggregation_query",
    "is_state_update_query",
    "label_diagnostic_candidates",
    "pair_features",
    "route_and_fetch_collision",
    "route_and_fetch_collision_hsp_v2",
    "state_salience",
    "summarize_diagnostics",
]
