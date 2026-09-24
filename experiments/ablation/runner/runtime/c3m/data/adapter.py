"""Leakage-safe adapter from raw MemLens items to query-blind sessions.

The raw benchmark item is evaluator-private because it contains the final
question, answer, task labels, and gold session identifiers.  This module
constructs a separate object graph for the Card Builder.  That graph contains
only the current session, opaque identifiers, ingestion order/time, user and
assistant text, and opaque media occurrences.  Image paths, URLs, captions,
and original session/question identifiers remain in a private manifest.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence


class AdapterError(ValueError):
    """Raised when raw data cannot be sanitized without ambiguity."""


FORBIDDEN_BUILDER_FIELDS = frozenset(
    {
        "question",
        "question_date",
        "answer",
        "old_answer",
        "reference_answer",
        "question_id",
        "question_type",
        "question_subtype",
        "answer_session_ids",
        "has_answer",
        "gold",
        "gold_evidence",
        "blip_caption",
        "caption",
        "image_url",
        "image_hf_url",
        "url",
        "file",
        "path",
        "file_path",
        "img_file",
        "session_id",
        "haystack_session_ids",
        "needle",
        "haystack",
    }
)

_IMAGE_PATH_FIELDS = ("file", "path", "file_path", "img_file")


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _opaque(prefix: str, value: Any, *, size: int = 24) -> str:
    return f"{prefix}_{_sha256(_canonical_json_bytes(value))[:size]}"


def normalize_role(role: Any) -> str:
    """Normalize the four role spellings observed in MemLens."""

    if not isinstance(role, str):
        raise AdapterError("turn role must be a string")
    normalized = " ".join(role.strip().casefold().split())
    if normalized == "user":
        return "user"
    if normalized in {"assistant", "ai assistant"}:
        return "assistant"
    raise AdapterError(f"unsupported role: {role!r}")


@dataclass(frozen=True, slots=True)
class SanitizedMediaOccurrence:
    occurrence_ref: str
    asset_ref: str
    source_turn_ref: str
    media_ordinal: int
    raw_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SanitizedTurn:
    turn_ref: str
    role: str
    text: str
    media_occurrences: tuple[SanitizedMediaOccurrence, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_ref": self.turn_ref,
            "role": self.role,
            "text": self.text,
            "media_occurrences": [item.to_dict() for item in self.media_occurrences],
        }


@dataclass(frozen=True, slots=True)
class SanitizedSession:
    session_ref: str
    ingestion_index: int
    session_time: Mapping[str, Any]
    instance_key: str
    content_sha256: str
    turns: tuple[SanitizedTurn, ...]

    def to_dict(self) -> dict[str, Any]:
        value = {
            "session_ref": self.session_ref,
            "ingestion_index": self.ingestion_index,
            "session_time": dict(self.session_time),
            "instance_key": self.instance_key,
            "content_sha256": self.content_sha256,
            "turns": [turn.to_dict() for turn in self.turns],
        }
        assert_query_free(value)
        return value


@dataclass(frozen=True, slots=True)
class SanitizedEpisode:
    episode_ref: str
    horizon: str
    sessions: tuple[SanitizedSession, ...]

    def to_dict(self) -> dict[str, Any]:
        value = {
            "episode_ref": self.episode_ref,
            "horizon": self.horizon,
            "sessions": [session.to_dict() for session in self.sessions],
        }
        assert_query_free(value)
        return value


@dataclass(frozen=True, slots=True)
class PrivateMediaSource:
    occurrence_ref: str
    original_session_id: str | None
    source_path: str
    raw_sha256: str

    def read_bytes(self) -> bytes:
        payload = Path(self.source_path).read_bytes()
        if _sha256(payload) != self.raw_sha256:
            raise AdapterError(f"media content changed: {self.occurrence_ref}")
        return payload


@dataclass(frozen=True, slots=True)
class PrivateEpisodeManifest:
    """Evaluator-only provenance.  Never pass this object to a Card Builder."""

    episode_ref: str
    horizon: str
    question_id: str
    question: Any
    question_date: Any
    answer: Any
    question_type: Any
    question_subtype: Any
    answer_session_ids: tuple[str, ...]
    session_id_by_ref: Mapping[str, str | None]
    media_by_occurrence: Mapping[str, PrivateMediaSource]

    def resolve_media_bytes(self, occurrence_ref: str) -> bytes:
        try:
            source = self.media_by_occurrence[occurrence_ref]
        except KeyError as exc:
            raise AdapterError(f"unknown media occurrence: {occurrence_ref}") from exc
        return source.read_bytes()

    def to_private_dict(self) -> dict[str, Any]:
        """Serialize only for evaluator-private storage."""

        return {
            "private_manifest": True,
            "episode_ref": self.episode_ref,
            "horizon": self.horizon,
            "question_id": self.question_id,
            "question": self.question,
            "question_date": self.question_date,
            "answer": self.answer,
            "question_type": self.question_type,
            "question_subtype": self.question_subtype,
            "answer_session_ids": list(self.answer_session_ids),
            "session_id_by_ref": dict(self.session_id_by_ref),
            "media_by_occurrence": {
                key: asdict(value) for key, value in self.media_by_occurrence.items()
            },
        }


def assert_query_free(value: Any) -> None:
    """Recursively reject evaluator-only or provenance-leaking field names."""

    def walk(node: Any, pointer: str) -> None:
        if isinstance(node, Mapping):
            for raw_key, child in node.items():
                key = str(raw_key)
                lowered = key.casefold()
                if lowered in FORBIDDEN_BUILDER_FIELDS:
                    raise AdapterError(f"forbidden builder field at {pointer}/{key}")
                if "needle" in lowered or "haystack" in lowered:
                    raise AdapterError(f"provenance-leaking field at {pointer}/{key}")
                walk(child, f"{pointer}/{key}")
        elif isinstance(node, (list, tuple)):
            for index, child in enumerate(node):
                walk(child, f"{pointer}/{index}")

    walk(value, "$")


def _image_source_path(image: Any, dataset_root: Path) -> Path:
    if isinstance(image, str):
        raw_path = image
    elif isinstance(image, Mapping):
        raw_path = next(
            (
                image.get(field)
                for field in _IMAGE_PATH_FIELDS
                if isinstance(image.get(field), str) and image.get(field)
            ),
            None,
        )
    else:
        raw_path = None
    if not raw_path:
        raise AdapterError("image metadata has no local file reference")
    if str(raw_path).startswith(("http://", "https://")):
        raise AdapterError("remote image URLs are not accepted by the local adapter")

    candidate = Path(str(raw_path))
    if not candidate.is_absolute():
        candidate = dataset_root / "release_images" / candidate
    candidate = candidate.resolve()
    allowed_root = (dataset_root / "release_images").resolve()
    try:
        candidate.relative_to(allowed_root)
    except ValueError as exc:
        raise AdapterError("image path escapes the dataset release_images directory") from exc
    if not candidate.is_file():
        raise AdapterError(f"local image not found: {raw_path!r}")
    return candidate


def _session_components(
    item: Mapping[str, Any], index: int
) -> tuple[Sequence[Mapping[str, Any]], str, str | None]:
    sessions = item.get("haystack_sessions")
    if not isinstance(sessions, Sequence) or isinstance(sessions, (str, bytes)):
        raise AdapterError("haystack_sessions must be a sequence")
    raw_session = sessions[index]
    dates = item.get("haystack_dates", [])
    identifiers = item.get("haystack_session_ids", [])
    fallback_date = dates[index] if index < len(dates) else "unknown"
    fallback_id = identifiers[index] if index < len(identifiers) else None

    if isinstance(raw_session, Mapping):
        turns = raw_session.get("session", raw_session.get("turns", []))
        date = raw_session.get("date", fallback_date)
        original_id = raw_session.get("session_id", fallback_id)
    else:
        turns = raw_session
        date = fallback_date
        original_id = fallback_id
    if not isinstance(turns, Sequence) or isinstance(turns, (str, bytes)):
        raise AdapterError(f"session {index} turns must be a sequence")
    if not isinstance(date, str):
        date = str(date)
    if original_id is not None and not isinstance(original_id, str):
        original_id = str(original_id)
    return turns, date, original_id


def adapt_item(
    item: Mapping[str, Any],
    *,
    dataset_root: str | Path,
    horizon: str,
    namespace: str = "memlens-collision-v0.1",
) -> tuple[SanitizedEpisode, PrivateEpisodeManifest]:
    """Split one raw item into builder-visible and evaluator-private objects."""

    root = Path(dataset_root).expanduser().resolve()
    if not (root / "release_images").is_dir():
        raise AdapterError("dataset_root must contain release_images/")
    question_id = item.get("question_id")
    if not isinstance(question_id, str) or not question_id:
        raise AdapterError("raw item has no question_id")
    horizon_norm = str(horizon).casefold().replace(" ", "")
    if horizon_norm not in {"32k", "64k", "128k", "256k"}:
        raise AdapterError(f"unsupported horizon: {horizon!r}")

    episode_ref = _opaque("ep", [namespace, horizon_norm, question_id])
    raw_sessions = item.get("haystack_sessions")
    if not isinstance(raw_sessions, Sequence) or isinstance(raw_sessions, (str, bytes)):
        raise AdapterError("haystack_sessions must be a sequence")

    sanitized_sessions: list[SanitizedSession] = []
    session_id_by_ref: dict[str, str | None] = {}
    media_sources: dict[str, PrivateMediaSource] = {}

    for ingestion_index in range(len(raw_sessions)):
        raw_turns, raw_date, original_session_id = _session_components(
            item, ingestion_index
        )
        media_drafts: list[tuple[int, int, str, Path, str]] = []
        turn_drafts: list[tuple[str, str, str, list[tuple[str, Path, str]]]] = []
        for turn_position, raw_turn in enumerate(raw_turns, start=1):
            if not isinstance(raw_turn, Mapping):
                raise AdapterError("each turn must be an object")
            role = normalize_role(raw_turn.get("role"))
            prefix = "u" if role == "user" else "a"
            turn_ref = f"{prefix}{turn_position:04d}"
            text = raw_turn.get("content", "")
            if text is None:
                text = ""
            if not isinstance(text, str):
                raise AdapterError("turn content must be a string")
            raw_images = raw_turn.get("images", []) or []
            if not isinstance(raw_images, Sequence) or isinstance(raw_images, (str, bytes)):
                raise AdapterError("turn images must be a sequence")
            turn_media: list[tuple[str, Path, str]] = []
            for ordinal, image in enumerate(raw_images, start=1):
                source_path = _image_source_path(image, root)
                raw_hash = _sha256(source_path.read_bytes())
                turn_media.append(("", source_path, raw_hash))
                media_drafts.append(
                    (turn_position, ordinal, turn_ref, source_path, raw_hash)
                )
            turn_drafts.append((turn_ref, role, text, turn_media))

        semantic_content = {
            "date": raw_date,
            "turns": [
                {
                    "role": role,
                    "text": text,
                    "media_hashes": [entry[2] for entry in media],
                }
                for _, role, text, media in turn_drafts
            ],
        }
        content_sha256 = _sha256(_canonical_json_bytes(semantic_content))
        session_ref = _opaque(
            "s",
            [episode_ref, ingestion_index, raw_date, content_sha256],
            size=20,
        )
        instance_key = _sha256(
            _canonical_json_bytes(
                {
                    "namespace": namespace,
                    "horizon": horizon_norm,
                    "episode_ref": episode_ref,
                    "ingestion_index": ingestion_index,
                    "session_time": raw_date,
                    "content_sha256": content_sha256,
                }
            )
        )

        occurrences_by_turn: dict[str, list[SanitizedMediaOccurrence]] = {}
        for turn_position, ordinal, turn_ref, source_path, raw_hash in media_drafts:
            occurrence_ref = _opaque(
                "mo",
                [instance_key, turn_position, ordinal, raw_hash],
                size=24,
            )
            occurrence = SanitizedMediaOccurrence(
                occurrence_ref=occurrence_ref,
                asset_ref=f"ma_raw_{raw_hash}",
                source_turn_ref=turn_ref,
                media_ordinal=ordinal,
                raw_sha256=raw_hash,
            )
            occurrences_by_turn.setdefault(turn_ref, []).append(occurrence)
            media_sources[occurrence_ref] = PrivateMediaSource(
                occurrence_ref=occurrence_ref,
                original_session_id=original_session_id,
                source_path=str(source_path),
                raw_sha256=raw_hash,
            )

        turns = tuple(
            SanitizedTurn(
                turn_ref=turn_ref,
                role=role,
                text=text,
                media_occurrences=tuple(occurrences_by_turn.get(turn_ref, ())),
            )
            for turn_ref, role, text, _ in turn_drafts
        )
        session = SanitizedSession(
            session_ref=session_ref,
            ingestion_index=ingestion_index,
            session_time={
                "raw": raw_date,
                "normalized": None,
                "precision": "unknown",
                "timezone": None,
            },
            instance_key=instance_key,
            content_sha256=content_sha256,
            turns=turns,
        )
        assert_query_free(session.to_dict())
        sanitized_sessions.append(session)
        session_id_by_ref[session_ref] = original_session_id

    episode = SanitizedEpisode(
        episode_ref=episode_ref,
        horizon=horizon_norm,
        sessions=tuple(sanitized_sessions),
    )
    manifest = PrivateEpisodeManifest(
        episode_ref=episode_ref,
        horizon=horizon_norm,
        question_id=question_id,
        question=item.get("question"),
        question_date=item.get("question_date"),
        answer=item.get("answer"),
        question_type=item.get("question_type"),
        question_subtype=item.get("question_subtype"),
        answer_session_ids=tuple(str(x) for x in item.get("answer_session_ids", [])),
        session_id_by_ref=session_id_by_ref,
        media_by_occurrence=media_sources,
    )
    assert_query_free(episode.to_dict())
    return episode, manifest


def iter_session_payloads(
    episode: SanitizedEpisode,
    private_manifest: PrivateEpisodeManifest,
) -> Iterator[tuple[SanitizedSession, Mapping[str, bytes]]]:
    """Yield sessions in ingestion order with an ephemeral opaque payload map."""

    if episode.episode_ref != private_manifest.episode_ref:
        raise AdapterError("episode/private manifest mismatch")
    expected = list(range(len(episode.sessions)))
    actual = [session.ingestion_index for session in episode.sessions]
    if actual != expected:
        raise AdapterError("sessions are not in contiguous ingestion order")
    for session in episode.sessions:
        payloads: dict[str, bytes] = {}
        for turn in session.turns:
            for occurrence in turn.media_occurrences:
                payloads[occurrence.occurrence_ref] = (
                    private_manifest.resolve_media_bytes(occurrence.occurrence_ref)
                )
        yield session, payloads

