"""Pure, query-blind contracts for Multimodal Versioned C3M (VERSIONED-C3M).

This module deliberately contains no API client and does not change the frozen
C3M baseline.  It is the local contract used before wiring a new Ours writer:

* a reflection must classify a proposed C3M interaction as duplicate,
  supersedes, contrast, or unrelated;
* non-duplicate relations retain independently addressable evidence;
* the reader may only reorder already routed addresses/nodes within its fixed
  budget.  It may not search the Cold Store or add a new candidate.

The contract lets the eventual writer and reader be tested independently of a
particular VLM route or prompt.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum
import json
import re
from typing import Any, Mapping, Sequence

from c3m.budget import approximate_token_count
from c3m.baselines.common import (
    BaselineConfig,
    DecisionEngine,
    PolicyContext,
    compact_text,
    entry_context,
    finalize_snapshot,
)
from c3m.data import RawMemoryNode
from c3m.index import (
    EvidenceItem,
    FetchConfig,
    IndexSnapshot,
    RetrievalResult,
    build_pages,
    route_and_fetch,
)
from c3m.index.model import IndexEntry, centroid, cosine, make_entry, merge_entries


METHOD = "versioned-c3m"
READER_PROTOCOL = "versioned-c3m-address-balanced-one-hop-v0.1"


class Relation(str, Enum):
    """A query-blind relationship between an incoming and a retrieved address."""

    DUPLICATE = "DUPLICATE"
    SUPERSEDES = "SUPERSEDES"
    CONTRAST = "CONTRAST"
    UNRELATED = "UNRELATED"


DISTINGUISHING_DIMENSIONS = frozenset(
    {
        "entity",
        "quantity",
        "state",
        "temporal",
        "spatial",
        "visual_binding",
    }
)


def _clean_dimensions(values: object) -> tuple[str, ...]:
    if values is None:
        return ()
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError("distinguishing_dimensions must be a JSON array")
    normalized = tuple(dict.fromkeys(str(value).strip().casefold() for value in values))
    if any(not value for value in normalized):
        raise ValueError("distinguishing_dimensions cannot contain an empty value")
    unsupported = sorted(set(normalized) - DISTINGUISHING_DIMENSIONS)
    if unsupported:
        raise ValueError(f"unsupported distinguishing dimension: {unsupported[0]}")
    return normalized


@dataclass(frozen=True, slots=True)
class RelationDecision:
    """Validated result of VERSIONED-C3M's one prospective reflection call.

    ``candidate_rank`` refers only to the already proposed C3M top-k list.  It
    is never a global node/address identifier and therefore cannot expand the
    writer's candidate set.
    """

    relation: Relation
    candidate_rank: int | None
    memory: str
    reason_code: str
    distinguishing_dimensions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.memory.strip():
            raise ValueError("memory cannot be empty")
        if not self.reason_code.strip():
            raise ValueError("reason_code cannot be empty")
        if self.relation is Relation.UNRELATED:
            if self.candidate_rank is not None:
                raise ValueError("UNRELATED must not choose a candidate")
            if self.distinguishing_dimensions:
                raise ValueError("UNRELATED must not claim a pair distinction")
        else:
            if self.candidate_rank is None or self.candidate_rank < 0:
                raise ValueError("a non-UNRELATED relation needs a candidate rank")
        if self.relation in {Relation.SUPERSEDES, Relation.CONTRAST} and not self.distinguishing_dimensions:
            raise ValueError(f"{self.relation.value} needs a distinguishing dimension")
        if any(value not in DISTINGUISHING_DIMENSIONS for value in self.distinguishing_dimensions):
            raise ValueError("unsupported distinguishing dimension")

    @property
    def legacy_action(self) -> str:
        """The action corresponding to the relation without flattening its meaning."""

        if self.relation is Relation.DUPLICATE:
            return "MERGE"
        if self.relation is Relation.SUPERSEDES:
            return "UPDATE"
        return "ADD"

    @property
    def creates_edge(self) -> bool:
        return self.relation in {Relation.SUPERSEDES, Relation.CONTRAST}

    @classmethod
    def from_mapping(
        cls, value: Mapping[str, Any], *, candidate_count: int
    ) -> "RelationDecision":
        if candidate_count < 0:
            raise ValueError("candidate_count must be non-negative")
        try:
            relation = Relation(str(value.get("relation", "")).strip().upper())
        except ValueError as error:
            raise ValueError("relation must be DUPLICATE, SUPERSEDES, CONTRAST, or UNRELATED") from error
        raw_rank = value.get("candidate")
        if raw_rank is None:
            rank = None
        elif isinstance(raw_rank, bool):
            raise ValueError("candidate rank must be an integer")
        elif isinstance(raw_rank, int):
            rank = raw_rank
        elif isinstance(raw_rank, str) and re.fullmatch(r"-?[0-9]+", raw_rank.strip()):
            rank = int(raw_rank)
        else:
            # JSON's ``0.0`` and a malformed string must not silently become
            # candidate 0.  A writer action must name one of the already
            # proposed discrete top-k ranks exactly.
            raise ValueError("candidate rank must be an integer")
        decision = cls(
            relation=relation,
            candidate_rank=rank,
            memory=str(value.get("memory", "")).strip(),
            reason_code=str(value.get("reason_code", "")).strip(),
            distinguishing_dimensions=_clean_dimensions(
                value.get("distinguishing_dimensions", ())
            ),
        )
        if rank is not None and rank >= candidate_count:
            raise ValueError("candidate rank is outside the proposed top-k list")
        return decision

    def to_dict(self) -> dict[str, Any]:
        return {
            "relation": self.relation.value,
            "candidate": self.candidate_rank,
            "memory": self.memory,
            "reason_code": self.reason_code,
            "distinguishing_dimensions": list(self.distinguishing_dimensions),
            "legacy_action": self.legacy_action,
        }


@dataclass(frozen=True, slots=True)
class RelationEdge:
    """An immutable pre-written relationship between two active addresses.

    For ``SUPERSEDES``, ``source_entry_id`` is the newer version and
    ``target_entry_id`` is the older version.  For ``CONTRAST`` the endpoints
    are canonicalized, making an undirected pair serializable exactly once.
    """

    source_entry_id: str
    target_entry_id: str
    relation: Relation
    distinguishing_dimensions: tuple[str, ...]
    created_step: int

    def __post_init__(self) -> None:
        if self.relation not in {Relation.SUPERSEDES, Relation.CONTRAST}:
            raise ValueError("only SUPERSEDES and CONTRAST create relation edges")
        if not self.source_entry_id or not self.target_entry_id:
            raise ValueError("relation edge endpoints cannot be empty")
        if self.source_entry_id == self.target_entry_id:
            raise ValueError("relation edge cannot point to itself")
        if self.created_step <= 0:
            raise ValueError("relation edge created_step must be positive")
        if not self.distinguishing_dimensions:
            raise ValueError("relation edge requires a distinguishing dimension")
        if any(value not in DISTINGUISHING_DIMENSIONS for value in self.distinguishing_dimensions):
            raise ValueError("unsupported distinguishing dimension")
        if self.relation is Relation.CONTRAST and self.source_entry_id > self.target_entry_id:
            raise ValueError("contrast endpoints must use canonical order")

    @classmethod
    def create(
        cls,
        *,
        source_entry_id: str,
        target_entry_id: str,
        relation: Relation,
        distinguishing_dimensions: Sequence[str],
        created_step: int,
    ) -> "RelationEdge":
        if relation is Relation.CONTRAST:
            source_entry_id, target_entry_id = sorted((source_entry_id, target_entry_id))
        return cls(
            source_entry_id=source_entry_id,
            target_entry_id=target_entry_id,
            relation=relation,
            distinguishing_dimensions=_clean_dimensions(distinguishing_dimensions),
            created_step=created_step,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_entry_id": self.source_entry_id,
            "target_entry_id": self.target_entry_id,
            "relation": self.relation.value,
            "distinguishing_dimensions": list(self.distinguishing_dimensions),
            "created_step": self.created_step,
        }


@dataclass(frozen=True, slots=True)
class RoutedAddress:
    """An already routed address and its already eligible Raw Nodes.

    ``node_scores`` contains only nodes from pages selected by the normal C3M
    router.  The helper below cannot manufacture a new node or page.
    """

    entry_id: str
    node_scores: tuple[tuple[str, float], ...]
    score: float
    chronology: int

    def __post_init__(self) -> None:
        if not self.entry_id:
            raise ValueError("address entry_id cannot be empty")
        if not self.node_scores:
            raise ValueError("routed address must have at least one eligible node")
        node_ids = tuple(node_id for node_id, _ in self.node_scores)
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("routed address has duplicate eligible nodes")
        if any(not node_id for node_id in node_ids):
            raise ValueError("eligible node ID cannot be empty")

    def ranked_node_ids(self) -> tuple[str, ...]:
        return tuple(
            node_id
            for node_id, _ in sorted(
                self.node_scores, key=lambda item: (-item[1], item[0])
            )
        )


def address_balanced_node_order(
    addresses: Sequence[RoutedAddress],
    *,
    max_raw_nodes: int,
    address_order: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Choose existing nodes with one-address-first coverage.

    First take the best eligible node from each routed address in normal address
    rank order.  Then fill remaining slots by the original node relevance
    ranking.  The output is a subset of input nodes and never exceeds the
    existing reader budget.
    """

    if max_raw_nodes < 0:
        raise ValueError("max_raw_nodes must be non-negative")
    if len({address.entry_id for address in addresses}) != len(addresses):
        raise ValueError("routed address IDs must be unique")
    by_id = {address.entry_id: address for address in addresses}
    if address_order is None:
        ranked_addresses = sorted(
            addresses, key=lambda item: (-item.score, item.chronology, item.entry_id)
        )
    else:
        normalized_order = tuple(str(entry_id) for entry_id in address_order)
        if len(normalized_order) != len(addresses) or set(normalized_order) != set(by_id):
            raise ValueError("address_order must be a permutation of routed address IDs")
        ranked_addresses = [by_id[entry_id] for entry_id in normalized_order]
    output: list[str] = []
    seen: set[str] = set()
    for address in ranked_addresses:
        if len(output) >= max_raw_nodes:
            break
        node_id = address.ranked_node_ids()[0]
        if node_id not in seen:
            output.append(node_id)
            seen.add(node_id)
    all_candidates = sorted(
        (
            (node_id, score, address.entry_id)
            for address in ranked_addresses
            for node_id, score in address.node_scores
        ),
        key=lambda item: (-item[1], item[2], item[0]),
    )
    for node_id, _score, _entry_id in all_candidates:
        if len(output) >= max_raw_nodes:
            break
        if node_id not in seen:
            output.append(node_id)
            seen.add(node_id)
    return tuple(output)


def _relation_edge_for_query(
    addresses: Sequence[RoutedAddress],
    edges: Sequence[RelationEdge],
    *,
    query_mode: str,
    max_relation_hops: int = 1,
) -> RelationEdge | None:
    """Return the one pre-written relation eligible for a routed query.

    This is deliberately a private helper shared by the reader order and its
    audit.  Both endpoints must already be present in the standard routed
    address set.  It never follows an edge to fetch a new address or page.
    """

    if query_mode not in {"ordinary", "state", "temporal", "comparison"}:
        raise ValueError("unsupported VERSIONED reader query mode")
    if isinstance(max_relation_hops, bool) or max_relation_hops not in {0, 1}:
        raise ValueError("VERSIONED reader supports only zero or one relation hop")
    available = {address.entry_id for address in addresses}
    if len(available) != len(addresses):
        raise ValueError("routed address IDs must be unique")
    if query_mode == "ordinary" or max_relation_hops == 0:
        return None

    required_relation = (
        Relation.SUPERSEDES
        if query_mode in {"state", "temporal"}
        else Relation.CONTRAST
    )
    eligible = [
        edge
        for edge in edges
        if edge.relation is required_relation
        and edge.source_entry_id in available
        and edge.target_entry_id in available
    ]
    if not eligible:
        return None
    # Newest relation first provides a deterministic bounded relation cache.
    return max(
        eligible,
        key=lambda item: (
            item.created_step,
            item.source_entry_id,
            item.target_entry_id,
        ),
    )


def relation_aware_address_order(
    addresses: Sequence[RoutedAddress],
    edges: Sequence[RelationEdge],
    *,
    query_mode: str,
    max_relation_hops: int = 1,
) -> tuple[str, ...]:
    """Reorder only already routed addresses using one-hop pre-written links.

    ``query_mode`` is derived only from final-question wording: ``ordinary``,
    ``state``, ``temporal``, or ``comparison``.  It never receives an
    evaluator type or label.  A relation can influence order only when both
    endpoints are already routed, so it cannot enlarge a page, address, Raw
    Node, image, or text candidate set.
    """

    ordered = [
        item.entry_id
        for item in sorted(
            addresses, key=lambda item: (-item.score, item.chronology, item.entry_id)
        )
    ]
    edge = _relation_edge_for_query(
        addresses,
        edges,
        query_mode=query_mode,
        max_relation_hops=max_relation_hops,
    )
    if edge is None:
        return tuple(ordered)
    if query_mode == "state":
        ordered.remove(edge.source_entry_id)
        ordered.insert(0, edge.source_entry_id)
    elif query_mode == "temporal":
        # Keep the newest and previous version adjacent without adding either.
        ordered.remove(edge.target_entry_id)
        newest = ordered.index(edge.source_entry_id)
        ordered.insert(newest + 1, edge.target_entry_id)
    else:
        # A contrast pair is merely made adjacent; it cannot outrank an
        # unrelated higher-scoring address by itself.
        left = min(ordered.index(edge.source_entry_id), ordered.index(edge.target_entry_id))
        first = edge.source_entry_id if ordered.index(edge.source_entry_id) <= ordered.index(edge.target_entry_id) else edge.target_entry_id
        second = edge.target_entry_id if first == edge.source_entry_id else edge.source_entry_id
        ordered.remove(first)
        ordered.remove(second)
        ordered[left:left] = [first, second]
    return tuple(ordered)


def infer_versioned_query_mode(question: str) -> str:
    """Classify reader intent from question wording alone.

    This heuristic is intentionally small and deterministic.  It consumes no
    benchmark metadata, answer, support session, or writer-side information.
    ``comparison`` has precedence because a question can ask for a comparison
    of two current states; that case must retain a contrast pair rather than
    silently privilege only the newer address.
    """

    normalized = " ".join(str(question).casefold().split())
    comparison_markers = (
        "difference",
        "different",
        "compare",
        "comparison",
        "versus",
        " vs ",
        "between",
        "rather than",
        "which one",
    )
    state_markers = (
        "current",
        "currently",
        "now",
        "latest",
        "preference",
        "prefer",
        "favorite",
        "favourite",
        "status",
    )
    temporal_markers = (
        "before",
        "after",
        "earlier",
        "later",
        "previous",
        "changed",
        "change",
        "first",
        "last",
        "when did",
        "timeline",
    )
    if any(marker in normalized for marker in comparison_markers):
        return "comparison"
    if any(marker in normalized for marker in state_markers):
        return "state"
    if any(marker in normalized for marker in temporal_markers):
        return "temporal"
    return "ordinary"


@dataclass(frozen=True, slots=True)
class VERSIONEDRetrievalAudit:
    """Private trace proving that the VERSIONED reader stays within normal routing."""

    query_mode: str
    page_ids: tuple[str, ...]
    routed_entry_ids: tuple[str, ...]
    address_order: tuple[str, ...]
    base_selected_node_ids: tuple[str, ...]
    standard_candidate_node_ids: tuple[str, ...]
    candidate_node_ids: tuple[str, ...]
    selected_node_ids: tuple[str, ...]
    relation_edge_used: RelationEdge | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol": READER_PROTOCOL,
            "query_mode": self.query_mode,
            "page_ids": list(self.page_ids),
            "routed_entry_ids": list(self.routed_entry_ids),
            "address_order": list(self.address_order),
            "base_selected_node_ids": list(self.base_selected_node_ids),
            "standard_candidate_node_ids": list(self.standard_candidate_node_ids),
            "candidate_node_ids": list(self.candidate_node_ids),
            "selected_node_ids": list(self.selected_node_ids),
            "candidate_scope": "standard_router_pre_budget_raw_candidates_only",
            "page_set_changed": False,
            "cold_store_search": False,
            "relation_hops": int(self.relation_edge_used is not None),
            "relation_edge_used": (
                self.relation_edge_used.to_dict()
                if self.relation_edge_used is not None
                else None
            ),
        }


def _standard_raw_candidate_node_ids(
    entries: Sequence[IndexEntry],
    *,
    query_vector: Sequence[float],
    nodes_by_id: Mapping[str, RawMemoryNode],
    node_vectors: Mapping[str, Sequence[float]],
    max_raw_nodes: int,
) -> tuple[str, ...]:
    """Reconstruct exactly the generic reader's pre-budget Raw-Node pool.

    The generic reader first ranks Raw Nodes from the already selected pages
    and keeps ``3 * max_raw_nodes`` candidates.  VERSIONED-C3M may only reorder this
    existing pool for address coverage; it must not rescue a lower-ranked node
    which the standard reader already excluded.
    """

    raw_ids: set[str] = set()
    for entry in entries:
        if entry.fetch_mode == "raw":
            raw_ids.update(entry.member_node_ids)
    ranked = sorted(
        (nodes_by_id[node_id] for node_id in raw_ids if node_id in nodes_by_id),
        key=lambda node: (
            -cosine(query_vector, node_vectors[node.node_id]),
            node.ingestion_index,
            node.turn_position,
        ),
    )
    return tuple(node.node_id for node in ranked[: max_raw_nodes * 3])


def route_and_fetch_versioned_c3m(
    snapshot: IndexSnapshot,
    *,
    versioned_config: "VersionedC3MConfig",
    question: str,
    query_vector: Sequence[float],
    nodes_by_id: Mapping[str, RawMemoryNode],
    node_vectors: Mapping[str, Sequence[float]],
    config: FetchConfig,
) -> tuple[RetrievalResult, VERSIONEDRetrievalAudit]:
    """Read an VERSIONED-C3M snapshot without widening the standard route.

    The normal two-level router first freezes its page beam.  VERSIONED then sees
    only raw members of entries in those pages, balances their address
    coverage, and may use a single relation whose two endpoints are already in
    that page beam.  It cannot issue a second search, traverse a Cold Store, or
    add an image/text candidate from elsewhere in history.
    """

    # The reader must validate against the exact writer cell configuration.
    # In particular, lower-capacity development tiers carry smaller relation
    # link budgets and may not silently inherit the v0.1 default.
    validate_versioned_c3m_snapshot(snapshot, versioned_config=versioned_config)
    base = route_and_fetch(
        snapshot,
        query_vector=query_vector,
        nodes_by_id=nodes_by_id,
        node_vectors=node_vectors,
        config=config,
    )
    page_by_id = {page.page_id: page for page in snapshot.pages}
    selected_pages = tuple(
        page_by_id[page_id]
        for page_id in base.page_ids
        if page_id in page_by_id
    )
    if len(selected_pages) != len(base.page_ids):
        raise RuntimeError("standard router returned an unknown VERSIONED page")
    entries = tuple(entry for page in selected_pages for entry in page.entries)
    if any(entry.fetch_mode != "raw" for entry in entries):
        raise RuntimeError("VERSIONED-C3M v0.1 supports raw-address entries only")

    # Freeze the generic reader's pre-budget Raw-Node pool *before* VERSIONED sees
    # addresses.  Address balancing may rearrange this pool but can never
    # recover a lower-ranked member from a routed page that the standard
    # reader had already excluded.
    standard_candidate_node_ids = _standard_raw_candidate_node_ids(
        entries,
        query_vector=query_vector,
        nodes_by_id=nodes_by_id,
        node_vectors=node_vectors,
        max_raw_nodes=config.max_raw_nodes,
    )
    standard_candidate_set = set(standard_candidate_node_ids)
    addresses: list[RoutedAddress] = []
    for entry in entries:
        node_scores = tuple(
            (node_id, cosine(query_vector, node_vectors[node_id]))
            for node_id in entry.member_node_ids
            if (
                node_id in standard_candidate_set
                and node_id in nodes_by_id
                and node_id in node_vectors
            )
        )
        if node_scores:
            addresses.append(
                RoutedAddress(
                    entry_id=entry.entry_id,
                    node_scores=node_scores,
                    score=cosine(query_vector, entry.vector),
                    chronology=entry.created_step,
                )
            )
    query_mode = infer_versioned_query_mode(question)
    all_edges = active_relation_edges(snapshot.entries)
    relation_edge = _relation_edge_for_query(
        addresses,
        all_edges,
        query_mode=query_mode,
    )
    address_order = relation_aware_address_order(
        addresses,
        all_edges,
        query_mode=query_mode,
    )
    # The generic reader materializes up to 3x the final Raw-Node capacity
    # before text/image budget filtering.  VERSIONED uses the same finite multiplier,
    # but reserves the first slot for each already routed address.
    candidate_node_ids = address_balanced_node_order(
        addresses,
        max_raw_nodes=config.max_raw_nodes * 3,
        address_order=address_order,
    )
    allowed_node_ids = {
        node_id for address in addresses for node_id, _score in address.node_scores
    }
    if not set(candidate_node_ids) <= allowed_node_ids:
        raise RuntimeError("VERSIONED reader expanded beyond standard routed pages")

    selected: list[EvidenceItem] = []
    raw_count = image_count = text_tokens = 0
    for node_id in candidate_node_ids:
        if raw_count >= config.max_raw_nodes:
            break
        node = nodes_by_id[node_id]
        item_tokens = approximate_token_count(node.text)
        item_images = len(node.media_occurrence_refs)
        if text_tokens + item_tokens > config.max_text_tokens:
            continue
        if image_count + item_images > config.max_images:
            continue
        selected.append(
            EvidenceItem(
                evidence_id=node.node_id,
                kind="raw",
                text=node.text,
                node_ids=(node.node_id,),
                media_occurrence_refs=node.media_occurrence_refs,
                session_refs=(node.session_ref,),
                score=cosine(query_vector, node_vectors[node.node_id]),
                chronology=node.ingestion_index * 10_000 + node.turn_position,
            )
        )
        raw_count += 1
        image_count += item_images
        text_tokens += item_tokens
    result = RetrievalResult(
        page_ids=base.page_ids,
        evidence=tuple(selected),
        usage={
            "pages": len(base.page_ids),
            "raw_nodes": raw_count,
            "summaries": 0,
            "text_tokens": text_tokens,
            "images": image_count,
        },
    )
    base_raw_node_ids = tuple(
        item.evidence_id for item in base.evidence if item.kind == "raw"
    )
    audit = VERSIONEDRetrievalAudit(
        query_mode=query_mode,
        page_ids=base.page_ids,
        routed_entry_ids=tuple(entry.entry_id for entry in entries),
        address_order=address_order,
        base_selected_node_ids=base_raw_node_ids,
        standard_candidate_node_ids=standard_candidate_node_ids,
        candidate_node_ids=candidate_node_ids,
        selected_node_ids=tuple(item.evidence_id for item in result.evidence),
        relation_edge_used=relation_edge,
    )
    if not set(audit.candidate_node_ids) <= set(audit.standard_candidate_node_ids):
        raise RuntimeError("VERSIONED reader expanded beyond the standard pre-budget Raw-Node pool")
    if result.usage["pages"] > config.page_beam:
        raise RuntimeError("VERSIONED reader exceeded page beam")
    if result.usage["raw_nodes"] > config.max_raw_nodes:
        raise RuntimeError("VERSIONED reader exceeded Raw-Node budget")
    if result.usage["images"] > config.max_images:
        raise RuntimeError("VERSIONED reader exceeded image budget")
    if result.usage["text_tokens"] > config.max_text_tokens:
        raise RuntimeError("VERSIONED reader exceeded text budget")
    return result, audit


@dataclass(frozen=True, slots=True)
class VersionedC3MConfig:
    """VERSIONED-C3M v0.1 writer/reader choices under the shared index budget.

    Relation records occupy part of the *same* active-index byte budget as
    entries and pages.  ``relation_link_budget_bytes`` is an explicit cap on
    their serialized footprint; the writer additionally verifies that base
    index bytes plus those records remain within ``IndexConfig``'s cap.
    """

    max_relation_edges_per_entry: int = 2
    relation_link_budget_bytes: int = 8_192

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_relation_edges_per_entry, bool)
            or not isinstance(self.max_relation_edges_per_entry, int)
            or self.max_relation_edges_per_entry < 1
        ):
            raise ValueError("max_relation_edges_per_entry must be a positive integer")
        if (
            isinstance(self.relation_link_budget_bytes, bool)
            or not isinstance(self.relation_link_budget_bytes, int)
            or self.relation_link_budget_bytes <= 0
        ):
            raise ValueError("relation_link_budget_bytes must be a positive integer")

    def to_dict(self) -> dict[str, int]:
        return {
            "max_relation_edges_per_entry": self.max_relation_edges_per_entry,
            "relation_link_budget_bytes": self.relation_link_budget_bytes,
        }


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
            "versioned_relation_edges": [],
        },
    )


def _entry_edges(entry: IndexEntry) -> tuple[RelationEdge, ...]:
    raw_edges = entry.metadata.get("versioned_relation_edges", ())
    if isinstance(raw_edges, (str, bytes)) or not isinstance(raw_edges, Sequence):
        raise ValueError("versioned_relation_edges must be a sequence")
    edges: list[RelationEdge] = []
    for value in raw_edges:
        if not isinstance(value, Mapping):
            raise ValueError("versioned relation edge must be an object")
        edges.append(
            RelationEdge(
                source_entry_id=str(value["source_entry_id"]),
                target_entry_id=str(value["target_entry_id"]),
                relation=Relation(str(value["relation"])),
                distinguishing_dimensions=_clean_dimensions(
                    value.get("distinguishing_dimensions", ())
                ),
                created_step=int(value["created_step"]),
            )
        )
    return tuple(edges)


def _with_edge(entry: IndexEntry, edge: RelationEdge) -> IndexEntry:
    edges = list(_entry_edges(entry))
    if edge not in edges:
        edges.append(edge)
    metadata = dict(entry.metadata)
    metadata["versioned_relation_edges"] = [value.to_dict() for value in edges]
    # Relation metadata is intentionally kept out of route text in the local
    # prototype.  The formal Ours runner will account for its serialized link
    # footprint explicitly before it is eligible for a main-table run.
    return IndexEntry(
        entry_id=entry.entry_id,
        member_node_ids=entry.member_node_ids,
        vector=entry.vector,
        route_text=entry.route_text,
        kind=entry.kind,
        fetch_mode=entry.fetch_mode,
        created_step=entry.created_step,
        updated_step=entry.updated_step,
        metadata=metadata,
    )


def _with_edges(entry: IndexEntry, edges: Sequence[RelationEdge]) -> IndexEntry:
    """Replace an entry's serialized relation records without changing its address."""

    metadata = dict(entry.metadata)
    metadata["versioned_relation_edges"] = [edge.to_dict() for edge in edges]
    return IndexEntry(
        entry_id=entry.entry_id,
        member_node_ids=entry.member_node_ids,
        vector=entry.vector,
        route_text=entry.route_text,
        kind=entry.kind,
        fetch_mode=entry.fetch_mode,
        created_step=entry.created_step,
        updated_step=entry.updated_step,
        metadata=metadata,
    )


def _edge_key(edge: RelationEdge) -> tuple[str, str, str, tuple[str, ...], int]:
    return (
        edge.source_entry_id,
        edge.target_entry_id,
        edge.relation.value,
        edge.distinguishing_dimensions,
        edge.created_step,
    )


def active_relation_edges(entries: Sequence[IndexEntry]) -> tuple[RelationEdge, ...]:
    """Return the de-duplicated active relation graph in canonical order."""

    values: dict[tuple[str, str, str, tuple[str, ...], int], RelationEdge] = {}
    for entry in entries:
        for edge in _entry_edges(entry):
            values[_edge_key(edge)] = edge
    return tuple(values[key] for key in sorted(values))


def _validate_relation_edge_ownership(entries: Sequence[IndexEntry]) -> None:
    """Require each active relationship to live on exactly its two endpoints.

    VERSIONED's reader has no global graph table.  A surviving address can inspect an
    already-routed relation only because that link is serialised with both
    endpoint entries.  Anything weaker (one-sided, third-party, or duplicate
    storage) would either make relation availability order-dependent or give a
    false low byte count, so it fails closed here.
    """

    owners: dict[
        tuple[str, str, str, tuple[str, ...], int], list[str]
    ] = {}
    for entry in entries:
        per_entry: set[tuple[str, str, str, tuple[str, ...], int]] = set()
        for edge in _entry_edges(entry):
            key = _edge_key(edge)
            if key in per_entry:
                raise ValueError("entry serializes the same VERSIONED relation edge twice")
            per_entry.add(key)
            if entry.entry_id not in {edge.source_entry_id, edge.target_entry_id}:
                raise ValueError("VERSIONED relation edge is stored on a non-endpoint entry")
            owners.setdefault(key, []).append(entry.entry_id)
    for key, edge_owners in owners.items():
        edge = RelationEdge(
            source_entry_id=key[0],
            target_entry_id=key[1],
            relation=Relation(key[2]),
            distinguishing_dimensions=key[3],
            created_step=key[4],
        )
        expected = {edge.source_entry_id, edge.target_entry_id}
        if len(edge_owners) != 2 or set(edge_owners) != expected:
            raise ValueError("active VERSIONED relation edge must be serialized exactly once per endpoint")


def relation_link_usage(entries: Sequence[IndexEntry]) -> dict[str, int]:
    """Measure the actual serialized relation metadata kept by active entries.

    Edges are intentionally stored on both endpoints so a surviving address can
    expose its relation without a global graph lookup.  The byte count includes
    the entry owner, the ``versioned_relation_edges`` field name, and JSON containers;
    it therefore represents the actual method-specific metadata which is absent
    from the shared index's base-byte accounting.
    """

    _validate_relation_edge_ownership(entries)
    records = {
        entry.entry_id: {"versioned_relation_edges": [edge.to_dict() for edge in _entry_edges(entry)]}
        for entry in entries
        if _entry_edges(entry)
    }
    serialized = json.dumps(
        {"entry_relation_metadata": records},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return {
        "unique_edges": len(active_relation_edges(entries)),
        "serialized_edge_records": sum(
            len(value["versioned_relation_edges"]) for value in records.values()
        ),
        "link_bytes": len(serialized),
    }


def validate_versioned_c3m_snapshot(
    snapshot: IndexSnapshot,
    *,
    versioned_config: VersionedC3MConfig = VersionedC3MConfig(),
) -> dict[str, int]:
    """Validate VERSIONED-only graph and accounting invariants on a normal snapshot."""

    snapshot.validate()
    if snapshot.method != METHOD:
        raise ValueError(f"expected {METHOD} snapshot")
    entries = snapshot.entries
    active_ids = {entry.entry_id for entry in entries}
    for entry in entries:
        edges = _entry_edges(entry)
        if len(edges) > versioned_config.max_relation_edges_per_entry:
            raise ValueError("entry exceeds VERSIONED relation-edge capacity")
        for edge in edges:
            if edge.source_entry_id not in active_ids or edge.target_entry_id not in active_ids:
                raise ValueError("active VERSIONED relation graph has a dangling edge")
    _validate_relation_edge_ownership(entries)
    links = relation_link_usage(entries)
    if links["link_bytes"] > versioned_config.relation_link_budget_bytes:
        raise ValueError("VERSIONED relation-link budget exceeded")
    base_usage = snapshot.active_usage()
    if base_usage["index_bytes"] + links["link_bytes"] > snapshot.config.max_active_index_bytes:
        raise ValueError("VERSIONED base index plus relation links exceeds active byte budget")
    return {**base_usage, **links, "total_index_bytes": base_usage["index_bytes"] + links["link_bytes"]}


def _can_link(
    left: IndexEntry, right: IndexEntry, *, config: VersionedC3MConfig
) -> bool:
    return (
        len(_entry_edges(left)) < config.max_relation_edges_per_entry
        and len(_entry_edges(right)) < config.max_relation_edges_per_entry
    )


def _has_relation(entry: IndexEntry) -> bool:
    return bool(_entry_edges(entry))


def _archive_incident_edges(entries: list[IndexEntry], *, evicted_entry_id: str) -> int:
    """Remove active links to an evicted address without leaving dangling edges.

    Raw nodes are still losslessly available in the Cold Store.  This operation
    only archives a link that can no longer be followed inside the fixed active
    address budget; it never merges or rewrites the linked evidence.
    """

    archived = {
        _edge_key(edge)
        for entry in entries
        for edge in _entry_edges(entry)
        if evicted_entry_id in {edge.source_entry_id, edge.target_entry_id}
    }
    if not archived:
        return 0
    for index, entry in enumerate(entries):
        retained = tuple(
            edge
            for edge in _entry_edges(entry)
            if _edge_key(edge) not in archived
        )
        if len(retained) != len(_entry_edges(entry)):
            entries[index] = _with_edges(entry, retained)
    return len(archived)


def _safe_overflow_evict(entries: list[IndexEntry], *, max_entries: int) -> tuple[int, int]:
    """Keep the active index bounded without flattening a relation edge.

    The Cold Store remains lossless.  This v0.1 fallback removes the oldest
    unlinked active address when capacity is exceeded; it intentionally does
    not claim the future v0.2 local retrospective consolidation mechanism.
    """

    evictions = relation_archives = 0
    while len(entries) > max_entries:
        unlinked = [entry for entry in entries if not _has_relation(entry)]
        candidates = unlinked or list(entries)
        evicted = min(candidates, key=lambda item: (item.updated_step, item.created_step, item.entry_id))
        entries.remove(evicted)
        relation_archives += _archive_incident_edges(
            entries, evicted_entry_id=evicted.entry_id
        )
        evictions += 1
    return evictions, relation_archives


def _remove_active_edge(entries: list[IndexEntry], edge: RelationEdge) -> None:
    """Archive one graph edge from both endpoint records deterministically."""

    key = _edge_key(edge)
    for index, entry in enumerate(entries):
        retained = tuple(
            value for value in _entry_edges(entry) if _edge_key(value) != key
        )
        if len(retained) != len(_entry_edges(entry)):
            entries[index] = _with_edges(entry, retained)


def _active_index_usage_with_links(
    context: PolicyContext,
    *,
    entries: Sequence[IndexEntry],
    config: BaselineConfig,
) -> dict[str, int]:
    """Measure normal index bytes plus VERSIONED's serialized active relation records.

    This is intentionally an *unvalidated* measurement.  The writer calls it
    while repairing an over-budget candidate set; invoking ``finalize_snapshot``
    here would validate first and raise before the deterministic repair had a
    chance to evict an entry.  The returned snapshot is ephemeral and is never
    serialized or exposed to the reader.
    """

    snapshot = IndexSnapshot(
        schema_version="memlens-linked-index-v2.1",
        method=METHOD,
        episode_ref=context.episode.episode_ref,
        pages=build_pages(
            entries,
            method=METHOD,
            leaf_capacity=config.index.leaf_capacity,
            placement="semantic",
        ),
        config=config.index,
        writer_stats={},
        query_blind=True,
    )
    base = snapshot.active_usage()
    links = relation_link_usage(entries)
    return {
        **base,
        **links,
        "total_index_bytes": base["index_bytes"] + links["link_bytes"],
    }


def _enforce_relation_budget(
    entries: list[IndexEntry],
    *,
    context: PolicyContext,
    config: BaselineConfig,
    versioned_config: VersionedC3MConfig,
) -> tuple[int, dict[str, int], int, int]:
    """Keep only a recency-prioritized active relation cache within budget.

    The entry/page index itself remains governed by the shared ``IndexConfig``.
    Relation links are a method-specific active payload, therefore they are
    explicitly included in the same byte cap rather than treated as free Python
    metadata.  When the cap is reached, the oldest relation is archived first;
    its Raw Nodes remain in the Cold Store and neither endpoint is merged.
    """

    archived = 0
    byte_entry_evictions = 0
    byte_entry_edge_archives = 0
    while True:
        usage = _active_index_usage_with_links(
            context, entries=entries, config=config
        )
        within_link_budget = (
            usage["link_bytes"] <= versioned_config.relation_link_budget_bytes
        )
        within_total_budget = (
            usage["total_index_bytes"] <= config.index.max_active_index_bytes
        )
        if within_link_budget and within_total_budget:
            return (
                archived,
                usage,
                byte_entry_evictions,
                byte_entry_edge_archives,
            )
        # ``IndexSnapshot.validate`` checks the base index before VERSIONED link
        # accounting.  At very small capacities (notably c0.25) the base
        # payload can exceed the byte cap even after the entry-count guard has
        # run.  Evict deterministically until the *base* payload fits, giving
        # unlinked addresses priority so a relation is not discarded unless it
        # is unavoidable; incident links are archived symmetrically.
        if usage["index_bytes"] > config.index.max_active_index_bytes:
            if not entries:
                raise RuntimeError(
                    "VERSIONED base index exceeds the shared active-byte budget"
                )
            unlinked = [entry for entry in entries if not _has_relation(entry)]
            candidates = unlinked or list(entries)
            evicted = min(
                candidates,
                key=lambda item: (
                    item.updated_step,
                    item.created_step,
                    item.entry_id,
                ),
            )
            entries.remove(evicted)
            byte_entry_edge_archives += _archive_incident_edges(
                entries,
                evicted_entry_id=evicted.entry_id,
            )
            byte_entry_evictions += 1
            continue
        edges = active_relation_edges(entries)
        if not edges:
            raise RuntimeError(
                "VERSIONED base index exceeds the shared active-byte budget without relation links"
            )
        edge = min(
            edges,
            key=lambda value: (
                value.created_step,
                value.relation.value,
                value.source_entry_id,
                value.target_entry_id,
            ),
        )
        _remove_active_edge(entries, edge)
        archived += 1


def _versioned_prompt(
    *,
    incoming_text: str,
    candidate_parts: Sequence[str],
) -> str:
    candidates = "\n".join(candidate_parts) if candidate_parts else "NO OLD CANDIDATES"
    return (
        "Apply query-blind Multimodal Versioned Prospective Reflection to one newly "
        "completed session. Compare it only with the retrieved candidate addresses. "
        "Classify the relationship as DUPLICATE (fully interchangeable evidence), "
        "SUPERSEDES (newer state/version replaces an older state but both provenance "
        "must remain addressable), CONTRAST (surface-similar evidence that must remain "
        "separate), or UNRELATED. Only DUPLICATE may merge. For SUPERSEDES or CONTRAST, "
        "list the exact dimensions that future retrieval must distinguish. Return JSON "
        "{\"relation\":\"DUPLICATE|SUPERSEDES|CONTRAST|UNRELATED\","
        "\"candidate\":0|null,\"memory\":\"query-blind routing memory\","
        "\"reason_code\":\"...\",\"distinguishing_dimensions\":["
        "\"entity|quantity|state|temporal|spatial|visual_binding\"]}.\n"
        f"INCOMING SESSION:\n{incoming_text}\n{candidates}"
    )


def build_versioned_c3m_index(
    context: PolicyContext,
    *,
    config: BaselineConfig,
    decisions: DecisionEngine,
    versioned_config: VersionedC3MConfig = VersionedC3MConfig(),
):
    """Build the local VERSIONED-C3M v0.1 writer with one C3M-style VLM call/session.

    This is deliberately separate from ``build_c3m_index`` so it cannot alter
    the frozen external C3M baseline.  Every writer call sees only one arriving
    session and its existing top-k candidate addresses; relation records are
    charged against the same active-index byte cap before the snapshot returns.
    """

    entries: list[IndexEntry] = []
    api_calls = cache_hits = 0
    counts = {
        "duplicate_merges": 0,
        "versioned_updates": 0,
        "contrast_adds": 0,
        "unrelated_adds": 0,
        "invalid_relation_fallbacks": 0,
        "malformed_json_preserve_by_add": 0,
        "relation_capacity_skips": 0,
        "relation_protected_duplicate_adds": 0,
        "cold_store_evictions": 0,
        "relation_eviction_archives": 0,
        "relation_link_archives": 0,
    }
    groups = _session_groups(context)
    for step, nodes in enumerate(groups, start=1):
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
            key=lambda index: (-cosine(incoming.vector, entries[index].vector), entries[index].entry_id),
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
                max_characters=config.decision_context_max_characters // max(2, len(ranked)),
                max_images=max(0, config.decision_max_images - len(images)),
            )
            candidate_parts.append(f"CANDIDATE {rank}:\n{text}")
            images.extend(candidate_images[: config.decision_max_images - len(images)])
        try:
            result = decisions.decide_json(
                request_id=f"versioned_c3m_{context.episode.episode_ref}_{step:04d}",
                prompt=_versioned_prompt(
                    incoming_text=incoming_text, candidate_parts=candidate_parts
                ),
                image_payloads=tuple(images),
                stage="versioned_c3m_prospective",
            )
        except RuntimeError as error:
            # A model response can be transport-valid yet truncated before its
            # JSON object closes.  It is unsafe to guess a merge from that
            # response, but it is equally undesirable to discard an otherwise
            # complete session checkpoint.  Preserve the incoming session as
            # an independent address.  Crucially, this narrow branch does not
            # swallow network/provider errors: only DecisionEngine's explicit
            # exhausted JSON-repair failure may take the conservative path.
            if str(error) != "model did not return valid JSON after parse repair":
                raise
            counts["malformed_json_preserve_by_add"] += 1
            decision = RelationDecision(
                relation=Relation.UNRELATED,
                candidate_rank=None,
                memory=raw_route,
                reason_code="malformed_json_output_preserve_by_add",
            )
        else:
            api_calls += result.physical_calls
            cache_hits += result.cache_hits
            try:
                decision = RelationDecision.from_mapping(
                    result.value, candidate_count=len(ranked)
                )
            except ValueError:
                counts["invalid_relation_fallbacks"] += 1
                decision = RelationDecision(
                    relation=Relation.UNRELATED,
                    candidate_rank=None,
                    memory=raw_route,
                    reason_code="invalid_relation_output_preserve_by_add",
                )
        incoming = _incoming_session_entry(
            context,
            nodes,
            step=step,
            route_text=compact_text(decision.memory, config.route_text_max_characters),
        )
        if decision.relation is Relation.DUPLICATE:
            candidate = entries[ranked[decision.candidate_rank or 0]]
            if _has_relation(candidate):
                entries.append(incoming)
                counts["relation_protected_duplicate_adds"] += 1
            else:
                target_index = ranked[decision.candidate_rank or 0]
                entries[target_index] = merge_entries(
                    candidate,
                    incoming,
                    method=METHOD,
                    step=step,
                    route_text=incoming.route_text,
                    metadata={
                        "operation": "safe_duplicate_merge",
                        "reason_code": compact_text(decision.reason_code, 80),
                        "versioned_relation_edges": [],
                    },
                )
                entries.sort(key=lambda item: (item.created_step, item.entry_id))
                counts["duplicate_merges"] += 1
        elif decision.relation in {Relation.SUPERSEDES, Relation.CONTRAST}:
            target_index = ranked[decision.candidate_rank or 0]
            candidate = entries[target_index]
            if _can_link(candidate, incoming, config=versioned_config):
                edge = RelationEdge.create(
                    source_entry_id=incoming.entry_id,
                    target_entry_id=candidate.entry_id,
                    relation=decision.relation,
                    distinguishing_dimensions=decision.distinguishing_dimensions,
                    created_step=step,
                )
                entries[target_index] = _with_edge(candidate, edge)
                entries.append(_with_edge(incoming, edge))
                if decision.relation is Relation.SUPERSEDES:
                    counts["versioned_updates"] += 1
                else:
                    counts["contrast_adds"] += 1
            else:
                entries.append(incoming)
                counts["relation_capacity_skips"] += 1
        else:
            entries.append(incoming)
            counts["unrelated_adds"] += 1
        evictions, eviction_archives = _safe_overflow_evict(
            entries, max_entries=config.index.max_entries
        )
        counts["cold_store_evictions"] += evictions
        counts["relation_eviction_archives"] += eviction_archives
        (
            link_archives,
            _usage,
            byte_entry_evictions,
            byte_entry_edge_archives,
        ) = _enforce_relation_budget(
            entries,
            context=context,
            config=config,
            versioned_config=versioned_config,
        )
        counts["relation_link_archives"] += link_archives
        counts["cold_store_evictions"] += byte_entry_evictions
        counts["relation_eviction_archives"] += byte_entry_edge_archives
    final_usage = _active_index_usage_with_links(
        context,
        entries=entries,
        config=config,
    )
    snapshot = finalize_snapshot(
        context,
        method=METHOD,
        entries=entries,
        config=config,
        placement="semantic",
        stats={
            "input_nodes": len(context.episode.nodes),
            "input_sessions": len(groups),
            "api_calls": api_calls,
            "cache_hits": cache_hits,
            "top_k": config.c3m_top_k,
            "versioned_config": versioned_config.to_dict(),
            "relation_edge_accounting": "same_active_index_byte_budget",
            "relation_usage": final_usage,
            **counts,
        },
    )
    validated_usage = validate_versioned_c3m_snapshot(snapshot, versioned_config=versioned_config)
    if validated_usage != final_usage:
        raise RuntimeError("VERSIONED relation accounting changed after snapshot finalization")
    return snapshot
