"""Frozen prompt/rendering adapters copied from the selected development protocol."""
from __future__ import annotations
import copy
import re
from pathlib import Path
from typing import Any, Mapping, Sequence
from data import INSTRUCTION_DEFAULT, build_messages
from vlm_models.model_utils import count_message_images, messages_to_openai_chat
from c3m.api import image_data_url
from c3m.data import EpisodeBundle
from c3m.index.model import cosine
from c3m.collision import is_state_update_query, state_salience
MEMLENS_IMAGE_MAX_EDGE = 800


# Copied from scripts/run_dev24_baselines.py
def answer_content(bundle: EpisodeBundle, retrieval: Any) -> list[dict[str, Any]]:
    nodes = {node.node_id: node for node in bundle.raw_episode.nodes}
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "Use only the retrieved long-term memory evidence below. Resolve dates, "
                "updates, comparisons, and arithmetic carefully. Images immediately after "
                "a record belong to that record. Follow the question's requested answer "
                "format exactly and return only the final answer."
            ),
        }
    ]
    for index, evidence in enumerate(retrieval.evidence, start=1):
        if evidence.kind == "raw":
            node = nodes[evidence.node_ids[0]]
            label = (
                f"\nMEMORY RECORD {index} | date={node.session_time.get('raw', 'unknown')}\n"
                f"{evidence.text}"
            )
        else:
            label = f"\nCOMPRESSED MEMORY SUMMARY {index}\n{evidence.text}"
        content.append({"type": "text", "text": label})
        for occurrence_ref in evidence.media_occurrence_refs:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": image_data_url(
                            bundle.private_manifest.resolve_media_bytes(occurrence_ref)
                        ),
                        "detail": "auto",
                    },
                }
            )
    content.append(
        {
            "type": "text",
            "text": f"\nQUESTION\n{bundle.private_manifest.question}",
        }
    )
    return content

# Copied from scripts/run_dev34_full_history.py
def history_statistics(item: Mapping[str, Any]) -> dict[str, int]:
    sessions = item.get("haystack_sessions", ())
    session_count = turn_count = user_turns = assistant_turns = image_count = 0
    text_characters = 0
    for raw_session in sessions:
        session_count += 1
        turns = (
            raw_session.get("session", raw_session.get("turns", ()))
            if isinstance(raw_session, Mapping)
            else raw_session
        )
        for turn in turns:
            turn_count += 1
            role = str(turn.get("role", "")).strip().casefold()
            if role == "user":
                user_turns += 1
            elif role in {"assistant", "ai assistant"}:
                assistant_turns += 1
            text_characters += len(str(turn.get("content", "") or ""))
            image_count += len(turn.get("images", ()) or ())
    return {
        "sessions": session_count,
        "turns": turn_count,
        "user_turns": user_turns,
        "assistant_turns": assistant_turns,
        "images": image_count,
        "history_text_characters": text_characters,
    }

# Copied from scripts/run_dev34_full_history.py
def normalize_memlens_roles(item: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize the four role spellings present in the released dataset.

    The upstream API builder only recognizes the exact lowercase string
    ``assistant``. Without this schema-only normalization, released
    ``AI Assistant`` turns would incorrectly become user messages.
    """

    normalized = copy.deepcopy(dict(item))
    sessions = normalized.get("haystack_sessions", ())
    for raw_session in sessions:
        turns = (
            raw_session.get("session", raw_session.get("turns", ()))
            if isinstance(raw_session, Mapping)
            else raw_session
        )
        for turn in turns:
            role = str(turn.get("role", "")).strip().casefold()
            if role == "user":
                turn["role"] = "user"
            elif role in {"assistant", "ai assistant"}:
                turn["role"] = "assistant"
            else:
                raise RuntimeError(f"unsupported MemLens role spelling: {role!r}")
    return normalized

# Copied from scripts/run_dev34_full_history.py
def full_history_messages(
    item: Mapping[str, Any],
    *,
    dataset_root: Path,
) -> tuple[Mapping[str, Any], ...]:
    """Build the original MemLens native-chat history for Chat Completions."""

    canonical, resolved_images = build_messages(
        normalize_memlens_roles(item),
        str(dataset_root / "release_images"),
        INSTRUCTION_DEFAULT,
        label_images=False,
        no_context=False,
        prefer_url=False,
        text_only=False,
    )
    expected = history_statistics(item)["images"]
    if len(resolved_images) != expected:
        raise RuntimeError(
            f"MemLens image resolution mismatch: expected={expected}, "
            f"resolved={len(resolved_images)}"
        )
    converted = messages_to_openai_chat(
        canonical,
        max_image_size=MEMLENS_IMAGE_MAX_EDGE,
        preserve_remote_urls=False,
    )
    actual = count_message_images(converted)
    if actual != expected:
        raise RuntimeError(
            f"MemLens chat conversion lost images: expected={expected}, actual={actual}"
        )
    # Match the project's explicit image-detail setting while retaining the
    # original MemLens 800 px image-size default.
    for message in converted:
        content = message.get("content", ())
        if not isinstance(content, list):
            continue
        for block in content:
            if block.get("type") == "image_url":
                block["image_url"]["detail"] = "auto"
    return tuple(converted)

# Copied from scripts/run_dev34_shared_state_reader.py
STATE_BONUS = 0.45

# Copied from scripts/run_dev34_shared_state_reader.py
STATE_RECENCY_BONUS = 0.35

# Copied from scripts/run_dev34_shared_state_reader.py
_GENERIC_STATE_QUERY_WORDS = frozenset(
    {
        "a",
        "answer",
        "current",
        "currently",
        "did",
        "do",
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

# Copied from scripts/run_dev34_shared_state_reader.py
_STATE_OBJECT_RE = re.compile(
    r"(?:photo|picture)\s+of\s+(?:(?:my|a|an|the|some)\s+)?"
    r"(?P<object>[a-z0-9][^<.,;\n—]{0,72}?)"
    r"(?=\s*(?:<image>|attached|here|now|[.,;—]))",
    re.IGNORECASE,
)

# Copied from scripts/run_dev34_shared_state_reader.py
def extract_state_object_hint(text: str) -> str | None:
    """Extract a short object mention without consulting the final question."""

    match = _STATE_OBJECT_RE.search(text)
    if match is None:
        return None
    value = re.sub(r"\s+", " ", match.group("object")).strip(" -–—'\"")
    words = value.split()
    if not 1 <= len(words) <= 10:
        return None
    return value

# Copied from scripts/run_dev34_shared_state_reader.py
def state_query_is_target_specific(question: str) -> bool:
    words = set(re.findall(r"[a-z]+", question.casefold()))
    return bool(words - _GENERIC_STATE_QUERY_WORDS)

# Copied from scripts/run_dev34_shared_state_reader.py
def shared_rank_evidence(
    bundle: EpisodeBundle,
    evidence_values: Sequence[Mapping[str, Any]],
    *,
    query_vector: Sequence[float],
    node_vectors: Mapping[str, Sequence[float]],
) -> list[dict[str, Any]]:
    """Apply the same query-side state rank to every method's candidates."""

    nodes = {node.node_id: node for node in bundle.raw_episode.nodes}
    max_ingestion = max((node.ingestion_index for node in nodes.values()), default=0)
    target_specific = state_query_is_target_specific(bundle.private_manifest.question)
    ranked: list[dict[str, Any]] = []
    for evidence in evidence_values:
        value = dict(evidence)
        node_ids = tuple(str(node_id) for node_id in value.get("node_ids", ()))
        present_nodes = [nodes[node_id] for node_id in node_ids if node_id in nodes]
        if value.get("kind") == "raw" and present_nodes:
            node = present_nodes[0]
            semantic = cosine(query_vector, node_vectors[node.node_id])
        else:
            semantic = float(value.get("score", 0.0))
        salience = state_salience(str(value.get("text", "")))
        newest_ingestion = max(
            (node.ingestion_index for node in present_nodes),
            default=0,
        )
        recency = (
            STATE_RECENCY_BONUS * salience * newest_ingestion / max_ingestion
            if target_specific and max_ingestion
            else 0.0
        )
        reader_score = semantic + STATE_BONUS * salience + recency
        value["shared_reader"] = {
            "semantic_score": semantic,
            "state_salience": salience,
            "state_recency_bonus": recency,
            "rank_score": reader_score,
            "object_hint": extract_state_object_hint(str(value.get("text", ""))),
        }
        ranked.append(value)
    ranked.sort(
        key=lambda value: (
            -float(value["shared_reader"]["rank_score"]),
            -int(value.get("chronology", 0)),
            str(value.get("evidence_id", "")),
        )
    )
    return ranked

# Copied from scripts/run_dev34_shared_state_reader.py
def shared_state_answer_content(
    bundle: EpisodeBundle,
    evidence_values: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Render the frozen state-anchor prompt identically for every method."""

    nodes = {node.node_id: node for node in bundle.raw_episode.nodes}
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "Use only the retrieved long-term memory evidence below. Candidate "
                "records are ranked by explicit state relevance, not by date. State "
                "rank is only a retrieval hint: compare records about the target asked "
                "in the question, distinguish an explicit current preference/state "
                "from an old, hypothetical, or unrelated mention, and use arrival to "
                "resolve genuine updates. Follow a STATE_OBJECT_HINT only when its "
                "record truly expresses the requested state, and return the concrete "
                "object/name rather than a descriptive paraphrase. Follow the "
                "question's requested answer format exactly and return only the final "
                "answer."
            ),
        }
    ]
    for index, evidence in enumerate(evidence_values, start=1):
        node_ids = tuple(str(value) for value in evidence.get("node_ids", ()))
        present_nodes = [nodes[node_id] for node_id in node_ids if node_id in nodes]
        hint = evidence.get("shared_reader", {}).get("object_hint")
        hint_text = f" | STATE_OBJECT_HINT={hint}" if hint else ""
        if evidence.get("kind") == "raw" and present_nodes:
            node = present_nodes[0]
            date = node.session_time.get("raw", "unknown")
            arrival = f"{node.ingestion_index + 1}.{node.turn_position}"
            label = (
                f"\nSTATE CANDIDATE {index} | arrival={arrival} | date={date}"
                f"{hint_text}\n{evidence.get('text', '')}"
            )
        else:
            newest = max(
                present_nodes,
                key=lambda node: (node.ingestion_index, node.turn_position),
                default=None,
            )
            arrival = (
                f"{newest.ingestion_index + 1}.{newest.turn_position}"
                if newest is not None
                else "unknown"
            )
            label = (
                f"\nCOMPRESSED MEMORY SUMMARY {index} | arrival={arrival}"
                f"{hint_text}\n{evidence.get('text', '')}"
            )
        content.append({"type": "text", "text": label})
        for occurrence_ref in evidence.get("media_occurrence_refs", ()):
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": image_data_url(
                            bundle.private_manifest.resolve_media_bytes(
                                str(occurrence_ref)
                            )
                        ),
                        "detail": "auto",
                    },
                }
            )
    content.append(
        {
            "type": "text",
            "text": f"\nQUESTION\n{bundle.private_manifest.question}",
        }
    )
    return content

