"""Payload registry with exact deduplication and explicit access revocation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
from io import BytesIO
from typing import Callable, Mapping

from c3m.data.adapter import (
    SanitizedMediaOccurrence,
    SanitizedSession,
    SanitizedTurn,
)


class MediaRegistryError(ValueError):
    pass


class MediaAccessError(PermissionError):
    pass


@dataclass(frozen=True, slots=True)
class StandardizedPayload:
    payload: bytes
    mime_type: str
    width: int | None = None
    height: int | None = None


@dataclass(frozen=True, slots=True)
class MediaAsset:
    asset_ref: str
    standardized_sha256: str
    raw_sha256: str
    mime_type: str
    width: int | None
    height: int | None
    byte_cost: int
    payload_status: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RegisteredOccurrence:
    occurrence_ref: str
    source_turn_ref: str
    media_ordinal: int
    asset_ref: str

    def to_dict(self) -> dict:
        return asdict(self)


PayloadPreprocessor = Callable[[bytes], StandardizedPayload]


def identity_preprocessor(
    payload: bytes, *, mime_type: str = "application/octet-stream"
) -> StandardizedPayload:
    return StandardizedPayload(bytes(payload), mime_type)


def make_pillow_preprocessor(
    *, max_edge: int = 512, image_format: str = "JPEG", quality: int = 90
) -> PayloadPreprocessor:
    """Return deterministic full-image normalization; parameters remain pilot config."""

    if max_edge <= 0:
        raise ValueError("max_edge must be positive")
    normalized_format = image_format.upper()
    if normalized_format not in {"JPEG", "PNG", "WEBP"}:
        raise ValueError("image_format must be JPEG, PNG, or WEBP")

    def preprocess(payload: bytes) -> StandardizedPayload:
        from PIL import Image

        with Image.open(BytesIO(payload)) as source:
            source.load()
            image = source.convert("RGB")
        if max(image.size) > max_edge:
            ratio = max_edge / max(image.size)
            size = (
                max(1, round(image.width * ratio)),
                max(1, round(image.height * ratio)),
            )
            image = image.resize(size, Image.Resampling.LANCZOS)
        output = BytesIO()
        save_kwargs: dict[str, object] = {}
        if normalized_format in {"JPEG", "WEBP"}:
            save_kwargs.update(quality=quality, optimize=False)
        image.save(output, format=normalized_format, **save_kwargs)
        mime = {
            "JPEG": "image/jpeg",
            "PNG": "image/png",
            "WEBP": "image/webp",
        }[normalized_format]
        return StandardizedPayload(
            output.getvalue(), mime, width=image.width, height=image.height
        )

    return preprocess


class MediaRegistry:
    """Store payload once by exact standardized hash, but preserve occurrences."""

    def __init__(self, preprocessor: PayloadPreprocessor | None = None):
        self._preprocessor = preprocessor or identity_preprocessor
        self._payloads: dict[str, bytes] = {}
        self._assets: dict[str, MediaAsset] = {}
        self._occurrences: dict[str, RegisteredOccurrence] = {}

    def register(
        self,
        *,
        occurrence_ref: str,
        source_turn_ref: str,
        media_ordinal: int,
        payload: bytes,
    ) -> RegisteredOccurrence:
        if not occurrence_ref or not source_turn_ref:
            raise MediaRegistryError("occurrence_ref and source_turn_ref are required")
        if isinstance(media_ordinal, bool) or not isinstance(media_ordinal, int) or media_ordinal < 1:
            raise MediaRegistryError("media_ordinal must be a positive integer")
        if not isinstance(payload, (bytes, bytearray, memoryview)) or not payload:
            raise MediaRegistryError("payload must be non-empty bytes")
        raw = bytes(payload)
        raw_hash = hashlib.sha256(raw).hexdigest()
        standardized = self._preprocessor(raw)
        if not isinstance(standardized.payload, bytes) or not standardized.payload:
            raise MediaRegistryError("preprocessor returned an empty/non-bytes payload")
        standardized_hash = hashlib.sha256(standardized.payload).hexdigest()
        asset_ref = f"ma_{standardized_hash}"
        asset = MediaAsset(
            asset_ref=asset_ref,
            standardized_sha256=standardized_hash,
            raw_sha256=raw_hash,
            mime_type=standardized.mime_type,
            width=standardized.width,
            height=standardized.height,
            byte_cost=len(standardized.payload),
            payload_status="retained",
        )
        existing_asset = self._assets.get(asset_ref)
        if existing_asset is None:
            self._assets[asset_ref] = asset
            self._payloads[asset_ref] = standardized.payload
        elif self._payloads.get(asset_ref) != standardized.payload:
            raise MediaRegistryError("SHA-256 collision detected for standardized payload")

        occurrence = RegisteredOccurrence(
            occurrence_ref=occurrence_ref,
            source_turn_ref=source_turn_ref,
            media_ordinal=media_ordinal,
            asset_ref=asset_ref,
        )
        existing_occurrence = self._occurrences.get(occurrence_ref)
        if existing_occurrence is not None and existing_occurrence != occurrence:
            raise MediaRegistryError(f"occurrence_ref reused inconsistently: {occurrence_ref}")
        self._occurrences[occurrence_ref] = occurrence
        return occurrence

    def get_payload(self, asset_ref: str) -> bytes:
        asset = self._assets.get(asset_ref)
        if asset is None:
            raise KeyError(asset_ref)
        if asset.payload_status != "retained" or asset_ref not in self._payloads:
            raise MediaAccessError(f"media asset is not accessible: {asset_ref}")
        return self._payloads[asset_ref]

    def get_occurrence_payload(self, occurrence_ref: str) -> bytes:
        try:
            occurrence = self._occurrences[occurrence_ref]
        except KeyError as exc:
            raise KeyError(occurrence_ref) from exc
        return self.get_payload(occurrence.asset_ref)

    def revoke(self, asset_ref: str) -> None:
        asset = self._assets.get(asset_ref)
        if asset is None:
            raise KeyError(asset_ref)
        self._payloads.pop(asset_ref, None)
        self._assets[asset_ref] = MediaAsset(
            **{**asset.to_dict(), "payload_status": "evicted"}
        )

    def assets(self) -> Mapping[str, MediaAsset]:
        return dict(self._assets)

    def occurrences(self) -> Mapping[str, RegisteredOccurrence]:
        return dict(self._occurrences)

    def budget_manifest(self) -> dict:
        return {
            "assets": [
                asset.to_dict()
                for _, asset in sorted(self._assets.items())
            ],
            "occurrences": [
                occurrence.to_dict()
                for _, occurrence in sorted(self._occurrences.items())
            ],
            "retained_bytes": sum(
                asset.byte_cost
                for asset in self._assets.values()
                if asset.payload_status == "retained"
            ),
        }


def register_session_payloads(
    session: SanitizedSession,
    payloads: Mapping[str, bytes],
    registry: MediaRegistry,
) -> SanitizedSession:
    """Register exactly one session's private payloads and return safe references.

    The adapter initially records a raw-hash placeholder.  This boundary reads
    only the current session's ephemeral payload map, applies the shared image
    preprocessor, and replaces that placeholder with the registry's
    standardized asset reference.  Extra payloads are rejected so a caller
    cannot accidentally expose future-session media to the Card Builder.
    """

    expected = {
        occurrence.occurrence_ref
        for turn in session.turns
        for occurrence in turn.media_occurrences
    }
    supplied = set(payloads)
    missing = expected - supplied
    extra = supplied - expected
    if missing:
        raise MediaRegistryError(
            "missing session payloads: " + ", ".join(sorted(missing))
        )
    if extra:
        raise MediaRegistryError(
            "payload map contains non-current occurrences: "
            + ", ".join(sorted(extra))
        )

    turns: list[SanitizedTurn] = []
    for turn in session.turns:
        materialized: list[SanitizedMediaOccurrence] = []
        for occurrence in turn.media_occurrences:
            payload = payloads[occurrence.occurrence_ref]
            if hashlib.sha256(payload).hexdigest() != occurrence.raw_sha256:
                raise MediaRegistryError(
                    f"raw payload hash mismatch: {occurrence.occurrence_ref}"
                )
            registered = registry.register(
                occurrence_ref=occurrence.occurrence_ref,
                source_turn_ref=turn.turn_ref,
                media_ordinal=occurrence.media_ordinal,
                payload=payload,
            )
            materialized.append(
                replace(occurrence, asset_ref=registered.asset_ref)
            )
        turns.append(replace(turn, media_occurrences=tuple(materialized)))
    return replace(session, turns=tuple(turns))
