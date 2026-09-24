"""COLLISION-aware bounded retrieval over linked index addresses."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Mapping, Sequence

from c3m.budget import approximate_token_count
from c3m.data import RawMemoryNode
from c3m.index import EvidenceItem, FetchConfig, IndexSnapshot, RetrievalResult
from c3m.index.model import cosine


@dataclass(frozen=True, slots=True)
class CollisionReadConfig:
    """Query-time policy for preserving distinct semantic addresses."""

    address_coverage: int = 12
    state_bonus: float = 0.45
    state_recency_bonus: float = 0.35
    state_focus_nodes: int = 1
    aggregation_page_lexical_bonus: float = 0.75
    aggregation_node_lexical_bonus: float = 0.75

    def __post_init__(self) -> None:
        if isinstance(self.address_coverage, bool) or self.address_coverage < 0:
            raise ValueError("address_coverage must be a non-negative integer")
        if not 0.0 <= self.state_bonus <= 1.0:
            raise ValueError("state_bonus must be in [0, 1]")
        if not 0.0 <= self.state_recency_bonus <= 1.0:
            raise ValueError("state_recency_bonus must be in [0, 1]")
        if isinstance(self.state_focus_nodes, bool) or self.state_focus_nodes <= 0:
            raise ValueError("state_focus_nodes must be a positive integer")
        for name in (
            "aggregation_page_lexical_bonus",
            "aggregation_node_lexical_bonus",
        ):
            if not 0.0 <= getattr(self, name) <= 2.0:
                raise ValueError(f"{name} must be in [0, 2]")

    def to_dict(self) -> dict[str, int | float]:
        return {
            "address_coverage": self.address_coverage,
            "state_bonus": self.state_bonus,
            "state_recency_bonus": self.state_recency_bonus,
            "state_focus_nodes": self.state_focus_nodes,
            "aggregation_page_lexical_bonus": self.aggregation_page_lexical_bonus,
            "aggregation_node_lexical_bonus": self.aggregation_node_lexical_bonus,
        }


_UPDATE_QUERY_RE = re.compile(
    r"\b(current|currently|latest|lately|favorite|favourite|prefer|preferred)\b"
    r"|\bchoose\s+now\b",
    re.IGNORECASE,
)
_AGGREGATION_QUERY_RE = re.compile(
    r"\bhow\s+much\s+total\b|\bhow\s+many\b",
    re.IGNORECASE,
)
_AGGREGATION_STOPWORDS = frozenset(
    {
        "a", "an", "answer", "based", "do", "exact", "example", "facts", "for",
        "have", "how", "i", "in", "information", "much", "my", "of", "on",
        "only", "provided", "single", "spent", "the", "this", "total", "with",
    }
)
_STRONG_STATE_PHRASES = (
    "these days",
    "lately",
    "currently",
    "keep reaching",
    "kept reaching",
    "keep gravitating",
    "kept gravitating",
    "gravitating toward",
    "settled on",
    "favorite",
    "favourite",
    "go-to",
)
_WEAK_STATE_PHRASES = (
    "prefer",
    "preferred",
    "drawn to",
    "leaning toward",
    "leaning towards",
    "reaching for",
    "wanting",
)
_PAST_STATE_PHRASES = ("at first", "early on", "used to", "initially")
_GENERIC_QUERY_WORDS = frozenset(
    {
        "a",
        "answer",
        "current",
        "currently",
        "did",
        "explanation",
        "favorite",
        "favourite",
        "i",
        "is",
        "latest",
        "lately",
        "my",
        "name",
        "no",
        "now",
        "only",
        "or",
        "phrase",
        "prefer",
        "preferred",
        "the",
        "what",
        "which",
        "with",
    }
)


def state_salience(text: str) -> float:
    """Return a query-blind strength for an explicit preference/state claim."""

    lowered = text.casefold()
    explicit_favorite = "favorite" in lowered or "favourite" in lowered
    strong = sum(
        phrase in lowered
        for phrase in _STRONG_STATE_PHRASES
        if phrase not in {"favorite", "favourite"}
    )
    weak = sum(phrase in lowered for phrase in _WEAK_STATE_PHRASES)
    past = sum(phrase in lowered for phrase in _PAST_STATE_PHRASES)
    # Multiple independent current-state cues should outrank a generic thematic
    # match; old-state markers reduce, but never erase, a co-occurring update.
    past_penalty = 0.0 if strong else 0.24 * past
    return max(
        0.0,
        min(
            1.0,
            float(explicit_favorite) + 0.42 * strong + 0.18 * weak - past_penalty,
        ),
    )


def is_state_update_query(query_text: str) -> bool:
    """Detect state/preference queries without treating generic temporal math as state."""

    return bool(_UPDATE_QUERY_RE.search(query_text))


def is_aggregation_query(query_text: str) -> bool:
    """Detect count/sum queries from wording alone."""

    return bool(_AGGREGATION_QUERY_RE.search(query_text))


def _normalized_words(text: str) -> set[str]:
    values = set()
    for raw in re.findall(r"[a-z0-9]+", text.casefold()):
        value = raw
        if value.endswith("ies") and len(value) > 4:
            value = value[:-3] + "y"
        elif value.endswith("s") and not value.endswith("ss") and len(value) > 3:
            value = value[:-1]
        values.add(value)
    return values


def _aggregation_key_words(query_text: str) -> set[str]:
    return _normalized_words(query_text) - _AGGREGATION_STOPWORDS


def _lexical_recall(text: str, key_words: set[str]) -> float:
    if not key_words:
        return 0.0
    return len(_normalized_words(text) & key_words) / len(key_words)


def route_and_fetch_collision(
    snapshot: IndexSnapshot,
    *,
    query_vector: Sequence[float],
    nodes_by_id: Mapping[str, RawMemoryNode],
    node_vectors: Mapping[str, Sequence[float]],
    config: FetchConfig,
    collision_read: CollisionReadConfig = CollisionReadConfig(),
    query_text: str = "",
) -> RetrievalResult:
    """Fetch one representative per distinct address before relevance fill.

    COLLISION-HSP deliberately separates collision-prone records into distinct entries.
    A plain global top-k over all child nodes can immediately undo that work by
    allowing one large entry to consume the entire read budget. This router keeps
    the same page/node/image/token limits, but first grants the most relevant
    active addresses one representative slot, then fills remaining capacity by
    ordinary query similarity.
    """

    snapshot.validate()
    aggregation_query = is_aggregation_query(query_text)
    update_query = is_state_update_query(query_text) and not aggregation_query
    aggregation_words = _aggregation_key_words(query_text) if aggregation_query else set()
    query_words = set(re.findall(r"[a-z]+", query_text.casefold()))
    target_specific = bool(query_words - _GENERIC_QUERY_WORDS)
    max_ingestion = max(
        (node.ingestion_index for node in nodes_by_id.values()), default=0
    )

    def node_score(node: RawMemoryNode) -> float:
        score = cosine(query_vector, node_vectors[node.node_id])
        if update_query:
            salience = state_salience(node.text)
            score += collision_read.state_bonus * salience
            if target_specific and max_ingestion:
                score += (
                    collision_read.state_recency_bonus
                    * salience
                    * node.ingestion_index
                    / max_ingestion
                )
        if aggregation_query:
            score += collision_read.aggregation_node_lexical_bonus * _lexical_recall(
                node.text, aggregation_words
            )
        return score

    def page_score(page: object) -> float:
        semantic = cosine(query_vector, page.vector)  # type: ignore[attr-defined]
        if not aggregation_query:
            return semantic
        lexical = max(
            (_lexical_recall(entry.route_text, aggregation_words) for entry in page.entries),  # type: ignore[attr-defined]
            default=0.0,
        )
        return semantic + collision_read.aggregation_page_lexical_bonus * lexical

    ranked_pages = sorted(
        snapshot.pages,
        key=lambda page: (-page_score(page), page.page_id),
    )
    selected_pages = ranked_pages[: config.page_beam]
    entries = sorted(
        (entry for page in selected_pages for entry in page.entries),
        key=lambda entry: (-cosine(query_vector, entry.vector), entry.entry_id),
    )

    ranked_by_entry: list[list[RawMemoryNode]] = []
    raw_ids: set[str] = set()
    for entry in entries:
        members = [
            nodes_by_id[node_id]
            for node_id in entry.member_node_ids
            if node_id in nodes_by_id
        ]
        members.sort(
            key=lambda node: (
                -node_score(node),
                node.ingestion_index,
                node.turn_position,
                node.node_id,
            )
        )
        ranked_by_entry.append(members)
        raw_ids.update(node.node_id for node in members)

    reserved = [
        members[0]
        for members in ranked_by_entry[: collision_read.address_coverage]
        if members
    ]
    global_rank = sorted(
        (nodes_by_id[node_id] for node_id in raw_ids),
        key=lambda node: (
            -node_score(node),
            node.ingestion_index,
            node.turn_position,
            node.node_id,
        ),
    )
    candidates: list[RawMemoryNode] = []
    seen: set[str] = set()
    ordered_candidates = global_rank if update_query else (*reserved, *global_rank)
    for node in ordered_candidates:
        if node.node_id in seen:
            continue
        seen.add(node.node_id)
        candidates.append(node)

    selected: list[EvidenceItem] = []
    image_count = text_tokens = 0
    max_raw_nodes = (
        min(config.max_raw_nodes, collision_read.state_focus_nodes)
        if update_query
        else config.max_raw_nodes
    )
    for node in candidates:
        if len(selected) >= max_raw_nodes:
            break
        node_tokens = approximate_token_count(node.text)
        node_images = len(node.media_occurrence_refs)
        if text_tokens + node_tokens > config.max_text_tokens:
            continue
        if image_count + node_images > config.max_images:
            continue
        selected.append(
            EvidenceItem(
                evidence_id=node.node_id,
                kind="raw",
                text=node.text,
                node_ids=(node.node_id,),
                media_occurrence_refs=node.media_occurrence_refs,
                session_refs=(node.session_ref,),
                score=node_score(node),
                chronology=node.ingestion_index * 10_000 + node.turn_position,
            )
        )
        text_tokens += node_tokens
        image_count += node_images

    if update_query:
        # A state query needs the best disambiguated address first; chronology is
        # still carried explicitly on every item and in the rendered date label.
        selected.sort(key=lambda item: (-item.score, item.evidence_id))
    else:
        selected.sort(key=lambda item: (item.chronology, item.evidence_id))
    reserved_ids = {node.node_id for node in reserved}
    reserved_selected = sum(item.evidence_id in reserved_ids for item in selected)
    return RetrievalResult(
        page_ids=tuple(page.page_id for page in selected_pages),
        evidence=tuple(selected),
        usage={
            "pages": len(selected_pages),
            "raw_nodes": len(selected),
            "summaries": 0,
            "text_tokens": text_tokens,
            "images": image_count,
            "address_representatives": reserved_selected,
            "source_disjoint_representatives": (
                reserved_selected if aggregation_query else 0
            ),
            "state_aware": int(update_query),
            "state_target_specific": int(update_query and target_specific),
            "aggregation_aware": int(aggregation_query),
        },
    )
