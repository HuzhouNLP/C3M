"""Auditable accounting for the fixed multimodal active-memory budget.

Every policy-visible object must enter one of three counters:

* rendered memory text is token-counted;
* unique retained media payloads consume image slots (and bytes, optionally);
* record references, bindings, indexes, embeddings, and policy state consume
  their actual serialized byte length.

The development token counter is deterministic but intentionally injectable.
The experiment must replace it with the frozen reader tokenizer before the
official-195 run.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Callable, Iterable, Mapping

from c3m.media.registry import MediaAsset, MediaRegistry


def approximate_token_count(text: str) -> int:
    """Conservative deterministic counter used before the reader is frozen.

    English text is approximately four characters per token, while CJK text
    is closer to one character per token.  Taking the larger of the two simple
    estimates avoids silently under-accounting mixed-language routing text.
    """

    if not isinstance(text, str):
        raise TypeError("text must be a string")
    cjk = sum("\u3400" <= char <= "\u9fff" for char in text)
    return max(cjk, (len(text) + 3) // 4)


class BudgetAccountingError(ValueError):
    """Raised when a proposed snapshot cannot be accounted exactly."""


@dataclass(frozen=True, slots=True)
class BudgetUsage:
    text_tokens: int
    image_assets: int
    index_bytes: int
    image_bytes: int

    def to_dict(self) -> dict[str, int]:
        return {
            "text_tokens": self.text_tokens,
            "image_assets": self.image_assets,
            "index_bytes": self.index_bytes,
            "image_bytes": self.image_bytes,
        }


@dataclass(frozen=True, slots=True)
class BudgetSpec:
    """Joint hard limits; ``image_bytes=None`` means slots are the image limit."""

    text_tokens: int
    image_assets: int
    index_bytes: int
    image_bytes: int | None = None

    def __post_init__(self) -> None:
        for name in ("text_tokens", "image_assets", "index_bytes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.image_bytes is not None and (
            isinstance(self.image_bytes, bool)
            or not isinstance(self.image_bytes, int)
            or self.image_bytes < 0
        ):
            raise ValueError("image_bytes must be null or a non-negative integer")

    def exceeded_dimensions(self, usage: BudgetUsage) -> dict[str, tuple[int, int]]:
        limits: tuple[tuple[str, int, int], ...] = (
            ("text_tokens", usage.text_tokens, self.text_tokens),
            ("image_assets", usage.image_assets, self.image_assets),
            ("index_bytes", usage.index_bytes, self.index_bytes),
        )
        exceeded = {
            name: (actual, limit)
            for name, actual, limit in limits
            if actual > limit
        }
        if self.image_bytes is not None and usage.image_bytes > self.image_bytes:
            exceeded["image_bytes"] = (usage.image_bytes, self.image_bytes)
        return exceeded

    def accepts(self, usage: BudgetUsage) -> bool:
        return not self.exceeded_dimensions(usage)

    def enforce(self, usage: BudgetUsage) -> None:
        exceeded = self.exceeded_dimensions(usage)
        if exceeded:
            raise BudgetExceeded(spec=self, usage=usage, exceeded=exceeded)


class BudgetExceeded(BudgetAccountingError):
    """A proposed state violates at least one component of the hard budget."""

    def __init__(
        self,
        *,
        spec: BudgetSpec,
        usage: BudgetUsage,
        exceeded: Mapping[str, tuple[int, int]],
    ):
        self.spec = spec
        self.usage = usage
        self.exceeded = dict(exceeded)
        detail = ", ".join(
            f"{name}={actual}>{limit}"
            for name, (actual, limit) in sorted(self.exceeded.items())
        )
        super().__init__(f"hard memory budget exceeded: {detail}")


def _coerce_bytes(value: bytes | bytearray | memoryview, label: str) -> bytes:
    if not isinstance(value, (bytes, bytearray, memoryview)):
        raise TypeError(f"{label} must be bytes")
    return bytes(value)


@dataclass(frozen=True, slots=True)
class StoredRecord:
    """One policy-visible persistent record.

    ``rendered_text`` must be the complete reader/merger-visible textual view.
    ``index_payload`` holds all other policy-visible state attached to the
    record (for example a float32 embedding serialized with ``tobytes()``).
    """

    record_id: str
    rendered_text: str
    media_asset_refs: tuple[str, ...] = ()
    index_payload: bytes = b""

    def __post_init__(self) -> None:
        if not isinstance(self.record_id, str) or not self.record_id:
            raise ValueError("record_id must be a non-empty string")
        if not isinstance(self.rendered_text, str):
            raise TypeError("rendered_text must be a string")
        refs = tuple(self.media_asset_refs)
        if any(not isinstance(ref, str) or not ref for ref in refs):
            raise ValueError("media_asset_refs must contain non-empty strings")
        if len(refs) != len(set(refs)):
            raise ValueError("media_asset_refs must be unique within a record")
        object.__setattr__(self, "media_asset_refs", refs)
        object.__setattr__(
            self, "index_payload", _coerce_bytes(self.index_payload, "index_payload")
        )

    def control_bytes(self) -> bytes:
        """Count persistent IDs and media references rather than hiding them."""

        return json.dumps(
            {
                "record_id": self.record_id,
                "media_asset_refs": list(self.media_asset_refs),
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")


@dataclass(frozen=True, slots=True)
class MemorySnapshot:
    records: tuple[StoredRecord, ...] = ()
    policy_state: bytes = b""

    def __post_init__(self) -> None:
        records = tuple(self.records)
        record_ids = [record.record_id for record in records]
        if len(record_ids) != len(set(record_ids)):
            raise ValueError("snapshot contains duplicate record_id")
        object.__setattr__(self, "records", records)
        object.__setattr__(
            self, "policy_state", _coerce_bytes(self.policy_state, "policy_state")
        )

    @property
    def media_asset_refs(self) -> frozenset[str]:
        return frozenset(
            ref for record in self.records for ref in record.media_asset_refs
        )


def _asset_index(
    registry: MediaRegistry | Mapping[str, MediaAsset],
) -> Mapping[str, MediaAsset]:
    if isinstance(registry, MediaRegistry):
        return registry.assets()
    return registry


def measure_snapshot(
    snapshot: MemorySnapshot,
    registry: MediaRegistry | Mapping[str, MediaAsset],
    *,
    token_counter: Callable[[str], int] = approximate_token_count,
) -> BudgetUsage:
    """Measure a full prospective state without mutating runtime state."""

    if not isinstance(snapshot, MemorySnapshot):
        raise TypeError("snapshot must be MemorySnapshot")
    assets = _asset_index(registry)
    text_tokens = 0
    index_bytes = len(snapshot.policy_state)
    for record in snapshot.records:
        count = token_counter(record.rendered_text)
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise BudgetAccountingError("token_counter must return a non-negative integer")
        text_tokens += count
        index_bytes += len(record.control_bytes()) + len(record.index_payload)

    image_bytes = 0
    for asset_ref in sorted(snapshot.media_asset_refs):
        asset = assets.get(asset_ref)
        if asset is None:
            raise BudgetAccountingError(f"snapshot references unknown media: {asset_ref}")
        if asset.payload_status != "retained":
            raise BudgetAccountingError(f"snapshot references inaccessible media: {asset_ref}")
        image_bytes += asset.byte_cost

    return BudgetUsage(
        text_tokens=text_tokens,
        image_assets=len(snapshot.media_asset_refs),
        index_bytes=index_bytes,
        image_bytes=image_bytes,
    )


