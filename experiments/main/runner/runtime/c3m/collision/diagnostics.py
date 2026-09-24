"""Query/gold-blind candidate construction and independent COLLISION pair auditing."""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
import re
from typing import Any, Mapping, Sequence

from c3m.api import (
    CachedPoixeChat,
    ChatInput,
    ConcurrencyConfig,
    image_data_url,
    parse_json_object,
)
from c3m.baselines import PolicyContext
from c3m.data import RawMemoryNode
from c3m.index.model import cosine


COLLISION_LABELS = frozenset({"SAFE_MERGE", "CANNOT_MERGE", "UNKNOWN"})
REASON_CODES = frozenset(
    {
        "redundant",
        "entity",
        "time",
        "state",
        "quantity",
        "source",
        "spatial",
        "media_binding",
        "unrelated",
        "insufficient_context",
        "other",
        "order_disagreement",
    }
)
DIAGNOSTIC_STRATA = (
    "joint_top",
    "cross_session_top",
    "media_binding_top",
    "temporal_neighbor",
    "low_similarity_control",
)

AUDITOR_SYSTEM = (
    "You are an independent auditor of a query-blind multimodal long-term-memory "
    "index. The final evaluation question, answer, and gold evidence are unavailable. "
    "Judge only whether the two supplied raw records may safely share one semantic "
    "routing address. The lossless raw records remain in a cold store, but a shared "
    "address must still let an unknown future query retrieve and distinguish every "
    "entity, time, state, quantity, source, spatial fact, and image-text binding. "
    "Return only the requested JSON object."
)

AUDITOR_INSTRUCTION = (
    "Assign SAFE_MERGE only when one shared routing address is genuinely safe: the "
    "records are redundant or jointly describable without blurring their distinct "
    "facts and media bindings. Assign CANNOT_MERGE when semantic similarity could make "
    "them collide but they require separately distinguishable addresses. Assign UNKNOWN "
    "when the supplied context is insufficient. Low semantic similarity by itself is "
    "not an COLLISION collision; still judge whether address sharing is safe, while the stored "
    "similarity will separately measure aliasability. Return JSON exactly as "
    "{\"label\":\"SAFE_MERGE|CANNOT_MERGE|UNKNOWN\","
    "\"reason_codes\":[\"entity|time|state|quantity|source|spatial|media_binding|"
    "redundant|unrelated|insufficient_context|other\"],"
    "\"visual_required\":true,\"confidence\":0.0,\"rationale\":\"short reason\"}."
)

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]*|[$€£¥]?\d+(?:[.,:]\d+)*(?:%|[A-Za-z]+)?")
_NUMBER_RE = re.compile(r"[$€£¥]?\d+(?:[.,:]\d+)*(?:%|[A-Za-z]+)?", re.IGNORECASE)
_STATE_CUES = frozenset(
    {
        "now",
        "current",
        "currently",
        "latest",
        "lately",
        "changed",
        "change",
        "instead",
        "prefer",
        "preferred",
        "favorite",
        "favourite",
        "before",
        "after",
        "still",
        "again",
        "no",
        "not",
        "never",
        "stopped",
        "started",
        "became",
        "used",
    }
)
_STOP = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "for",
        "from",
        "had",
        "has",
        "have",
        "i",
        "in",
        "is",
        "it",
        "my",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "with",
    }
)


def _stable_id(prefix: str, value: Any, *, size: int = 24) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return f"{prefix}_{hashlib.sha256(encoded).hexdigest()[:size]}"


def _tokens(text: str) -> frozenset[str]:
    return frozenset(
        value
        for value in (match.group(0).casefold() for match in _TOKEN_RE.finditer(text))
        if value not in _STOP
    )


def _numbers(text: str) -> frozenset[str]:
    return frozenset(match.group(0).casefold() for match in _NUMBER_RE.finditer(text))


def pair_features(
    left: RawMemoryNode,
    right: RawMemoryNode,
    *,
    left_vector: Sequence[float],
    right_vector: Sequence[float],
) -> dict[str, Any]:
    """Compute only query-blind, benchmark-native pair features."""

    left_tokens = _tokens(left.text)
    right_tokens = _tokens(right.text)
    union = left_tokens | right_tokens
    jaccard = len(left_tokens & right_tokens) / len(union) if union else 1.0
    left_numbers = _numbers(left.text)
    right_numbers = _numbers(right.text)
    left_state = bool(left_tokens & _STATE_CUES)
    right_state = bool(right_tokens & _STATE_CUES)
    temporal = (
        left.next_node_id == right.node_id
        or right.next_node_id == left.node_id
        or left.previous_node_id == right.node_id
        or right.previous_node_id == left.node_id
    )
    left_media = len(left.media_occurrence_refs)
    right_media = len(right.media_occurrence_refs)
    return {
        "similarity": round(cosine(left_vector, right_vector), 8),
        "same_session": left.session_ref == right.session_ref,
        "same_date": left.session_time.get("raw") == right.session_time.get("raw"),
        "temporal_neighbors": temporal,
        "token_jaccard": round(jaccard, 8),
        "number_conflict": bool(
            left_numbers and right_numbers and left_numbers != right_numbers
        ),
        "state_cue": left_state or right_state,
        "media_present": bool(left_media or right_media),
        "media_count_mismatch": left_media != right_media,
        "left_media_count": left_media,
        "right_media_count": right_media,
        "length_ratio": round(
            min(len(left.text), len(right.text))
            / max(1, max(len(left.text), len(right.text))),
            8,
        ),
    }


def heuristic_collision_risk(features: Mapping[str, Any]) -> float:
    """A frozen-form query-blind proxy; its threshold is calibrated on dev labels."""

    similarity = float(features["similarity"])
    aliasability = min(1.0, max(0.0, (similarity - 0.48) / 0.37))
    lexical_divergence = 1.0 - float(features["token_jaccard"])
    conflict = 0.08 + 0.18 * lexical_divergence
    conflict += 0.16 * (not bool(features["same_session"]))
    conflict += 0.08 * (not bool(features["same_date"]))
    conflict += 0.22 * bool(features["number_conflict"])
    conflict += 0.14 * bool(features["state_cue"])
    conflict += 0.18 * bool(features["media_present"])
    conflict += 0.08 * bool(features["media_count_mismatch"])
    return round(aliasability * min(1.0, conflict), 8)


def _all_pairs(context: PolicyContext) -> list[dict[str, Any]]:
    nodes = context.episode.nodes
    pairs = []
    for left_index in range(len(nodes)):
        for right_index in range(left_index + 1, len(nodes)):
            left = nodes[left_index]
            right = nodes[right_index]
            features = pair_features(
                left,
                right,
                left_vector=context.node_vectors[left.node_id],
                right_vector=context.node_vectors[right.node_id],
            )
            pairs.append(
                {
                    "left_node_id": left.node_id,
                    "right_node_id": right.node_id,
                    "features": features,
                }
            )
    return pairs


def build_diagnostic_candidates(
    contexts: Sequence[PolicyContext],
) -> tuple[dict[str, Any], ...]:
    """Select five deterministic, complementary pair strata per dev episode."""

    selected: list[dict[str, Any]] = []
    for context in contexts:
        pairs = _all_pairs(context)
        descending = sorted(
            pairs,
            key=lambda value: (
                -float(value["features"]["similarity"]),
                value["left_node_id"],
                value["right_node_id"],
            ),
        )
        filters = {
            "joint_top": lambda value: True,
            "cross_session_top": lambda value: not value["features"]["same_session"],
            "media_binding_top": lambda value: value["features"]["media_present"],
            "temporal_neighbor": lambda value: value["features"]["temporal_neighbors"],
            "low_similarity_control": lambda value: True,
        }
        used: set[tuple[str, str]] = set()
        for stratum in DIAGNOSTIC_STRATA:
            ordered = list(reversed(descending)) if stratum == "low_similarity_control" else descending
            chosen = next(
                (
                    value
                    for value in ordered
                    if filters[stratum](value)
                    and (value["left_node_id"], value["right_node_id"]) not in used
                ),
                None,
            )
            if chosen is None:
                chosen = next(
                    value
                    for value in descending
                    if (value["left_node_id"], value["right_node_id"]) not in used
                )
            key = (chosen["left_node_id"], chosen["right_node_id"])
            used.add(key)
            pair_id = _stable_id("np", [context.episode.episode_ref, *key, stratum])
            selected.append(
                {
                    "pair_id": pair_id,
                    "episode_ref": context.episode.episode_ref,
                    "left_node_id": key[0],
                    "right_node_id": key[1],
                    "stratum": stratum,
                    "features": {
                        **chosen["features"],
                        "heuristic_risk": heuristic_collision_risk(chosen["features"]),
                    },
                    "query_blind": True,
                }
            )
    return tuple(selected)


def _node_header(label: str, node: RawMemoryNode) -> str:
    return (
        f"\n{label}\n"
        f"opaque_session={node.session_ref}; date={node.session_time.get('raw', 'unknown')}; "
        f"turn_position={node.turn_position}; image_count={len(node.media_occurrence_refs)}\n"
        f"text={node.text}\n"
    )


def _messages_for_pair(
    candidate: Mapping[str, Any],
    context: PolicyContext,
    *,
    reverse: bool,
    repair_attempt: int,
    max_images_per_node: int,
) -> tuple[Mapping[str, Any], ...]:
    by_id = context.nodes_by_id
    first = by_id[str(candidate["left_node_id"])]
    second = by_id[str(candidate["right_node_id"])]
    if reverse:
        first, second = second, first
    content: list[dict[str, Any]] = [
        {"type": "text", "text": AUDITOR_INSTRUCTION + _node_header("RECORD A", first)}
    ]
    for occurrence in first.media_occurrence_refs[:max_images_per_node]:
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": image_data_url(context.resolve_media(occurrence)),
                    "detail": "auto",
                },
            }
        )
    content.append({"type": "text", "text": _node_header("RECORD B", second)})
    for occurrence in second.media_occurrence_refs[:max_images_per_node]:
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": image_data_url(context.resolve_media(occurrence)),
                    "detail": "auto",
                },
            }
        )
    if repair_attempt > 1:
        content.append(
            {
                "type": "text",
                "text": (
                    f"Parse repair attempt {repair_attempt}: return one valid JSON object, "
                    "with no Markdown and no surrounding text."
                ),
            }
        )
    return (
        {"role": "system", "content": AUDITOR_SYSTEM},
        {"role": "user", "content": content},
    )


def _normalize_judgment(value: Mapping[str, Any]) -> dict[str, Any]:
    label = str(value.get("label", "UNKNOWN")).strip().upper().replace("-", "_")
    if label not in COLLISION_LABELS:
        raise ValueError(f"invalid COLLISION label: {label}")
    raw_reasons = value.get("reason_codes", value.get("reason_code", ()))
    if isinstance(raw_reasons, str):
        raw_reasons = [raw_reasons]
    if not isinstance(raw_reasons, Sequence):
        raw_reasons = []
    reasons = []
    for reason in raw_reasons:
        normalized = str(reason).strip().casefold().replace(" ", "_").replace("-", "_")
        reasons.append(normalized if normalized in REASON_CODES else "other")
    confidence = float(value.get("confidence", 0.5))
    if not math.isfinite(confidence):
        confidence = 0.5
    return {
        "label": label,
        "reason_codes": sorted(set(reasons)) or ["other"],
        "visual_required": bool(value.get("visual_required", False)),
        "confidence": round(min(1.0, max(0.0, confidence)), 4),
        "rationale": " ".join(str(value.get("rationale", "")).split())[:360],
    }


def label_diagnostic_candidates(
    candidates: Sequence[Mapping[str, Any]],
    contexts: Sequence[PolicyContext],
    *,
    chat: CachedPoixeChat,
    concurrency: ConcurrencyConfig,
    max_attempts: int = 5,
    max_images_per_node: int = 2,
) -> tuple[dict[str, Any], ...]:
    """Run order-swapped audits and map disagreements to UNKNOWN."""

    contexts_by_episode = {context.episode.episode_ref: context for context in contexts}
    pending = {
        (str(candidate["pair_id"]), order): (candidate, order)
        for candidate in candidates
        for order in ("ab", "ba")
    }
    parsed: dict[tuple[str, str], dict[str, Any]] = {}
    for attempt in range(1, max_attempts + 1):
        if not pending:
            break
        jobs = []
        job_keys: dict[str, tuple[str, str]] = {}
        for (pair_id, order), (candidate, _) in pending.items():
            context = contexts_by_episode[str(candidate["episode_ref"])]
            request_id = f"collision_audit_{pair_id}_{order}_parse{attempt}"
            job_keys[request_id] = (pair_id, order)
            jobs.append(
                ChatInput(
                    request_id=request_id,
                    messages=_messages_for_pair(
                        candidate,
                        context,
                        reverse=order == "ba",
                        repair_attempt=attempt,
                        max_images_per_node=max_images_per_node,
                    ),
                    max_tokens=420,
                    temperature=0.0,
                )
            )
        results = chat.complete_many(jobs, concurrency=concurrency, stage="collision_audit")
        next_pending = {}
        for result in results:
            key = job_keys[result.request_id]
            try:
                parsed[key] = _normalize_judgment(parse_json_object(result.text))
            except (TypeError, ValueError, json.JSONDecodeError):
                next_pending[key] = pending[key]
        pending = next_pending
    for key in pending:
        parsed[key] = {
            "label": "UNKNOWN",
            "reason_codes": ["insufficient_context"],
            "visual_required": False,
            "confidence": 0.0,
            "rationale": "No valid JSON after bounded parse repair.",
        }

    records = []
    for candidate in candidates:
        pair_id = str(candidate["pair_id"])
        forward = parsed[(pair_id, "ab")]
        reverse = parsed[(pair_id, "ba")]
        agree = forward["label"] == reverse["label"]
        if agree:
            consensus = {
                "label": forward["label"],
                "reason_codes": sorted(
                    set(forward["reason_codes"]) | set(reverse["reason_codes"])
                ),
                "visual_required": bool(
                    forward["visual_required"] or reverse["visual_required"]
                ),
                "confidence": round(
                    min(float(forward["confidence"]), float(reverse["confidence"])), 4
                ),
                "order_consistent": True,
            }
        else:
            consensus = {
                "label": "UNKNOWN",
                "reason_codes": ["order_disagreement"],
                "visual_required": bool(
                    forward["visual_required"] or reverse["visual_required"]
                ),
                "confidence": 0.0,
                "order_consistent": False,
            }
        records.append(
            {
                **dict(candidate),
                "forward_judgment": forward,
                "reverse_judgment": reverse,
                "consensus": consensus,
            }
        )
    return tuple(records)


def summarize_diagnostics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    labels = Counter(str(record["consensus"]["label"]) for record in records)
    by_stratum: dict[str, Counter[str]] = defaultdict(Counter)
    pressure_values = []
    for record in records:
        label = str(record["consensus"]["label"])
        by_stratum[str(record["stratum"])][label] += 1
        similarity = float(record["features"]["similarity"])
        aliasability = min(1.0, max(0.0, (similarity - 0.48) / 0.37))
        pressure_values.append(aliasability * int(label == "CANNOT_MERGE"))
    known = labels["SAFE_MERGE"] + labels["CANNOT_MERGE"]
    return {
        "pair_count": len(records),
        "labels": {label: labels[label] for label in sorted(COLLISION_LABELS)},
        "known_rate": known / len(records) if records else 0.0,
        "order_consistency_rate": sum(
            int(bool(record["consensus"]["order_consistent"])) for record in records
        )
        / len(records)
        if records
        else 0.0,
        "visual_required_rate": sum(
            int(bool(record["consensus"]["visual_required"])) for record in records
        )
        / len(records)
        if records
        else 0.0,
        "candidate_pressure_mean": sum(pressure_values) / len(pressure_values)
        if pressure_values
        else 0.0,
        "by_stratum": {
            stratum: {label: counts[label] for label in sorted(COLLISION_LABELS)}
            for stratum, counts in sorted(by_stratum.items())
        },
        "auditor_prompt_sha256": hashlib.sha256(
            (AUDITOR_SYSTEM + "\n" + AUDITOR_INSTRUCTION).encode("utf-8")
        ).hexdigest(),
        "query_and_gold_blind": True,
        "consensus_protocol": "AB/BA order swap; disagreement -> UNKNOWN",
    }
