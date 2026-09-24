"""Fail-closed, local context-capacity checks for full-history references.

This module deliberately does *not* know any provider context window.  A
caller must explicitly supply the context limit, desired completion reserve,
conservative image cost, and a token-per-character upper bound.  The gate
only classifies a complete history as sendable or unsendable; it never clips,
summarizes, reorders, or otherwise changes history content.

The estimates are intentionally simple and auditable.  They are a preflight
gate, not a tokenizer implementation or a substitute for the provider's
documented accounting rules.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import ceil, isfinite
from typing import Any, Mapping, Sequence


FULL_HISTORY_CAPACITY_SCHEMA_VERSION = "memlens-full-history-capacity-gate-v0.1"


class FullHistoryCapacityError(ValueError):
    """Raised when a capacity-gate input cannot be measured safely."""


@dataclass(frozen=True, slots=True)
class FullHistoryCapacityConfig:
    """All explicit limits and conservative accounting constants for one run.

    ``max_tokens_per_character`` is an upper bound expressed in *tokens per
    character*.  For every distinct text block, the gate adds
    ``ceil(characters * max_tokens_per_character)``.  Applying ``ceil`` per
    block prevents rounding across message boundaries from understating the
    estimate.

    The two overhead fields are deliberately caller-configurable too: providers
    and chat serializers can add role, separator, or instruction overhead that
    cannot be inferred from history text alone.  Set them explicitly to zero
    only when the calling protocol has established that they do not apply.
    """

    context_token_limit: int
    completion_reserve_tokens: int
    image_token_cost: int
    max_tokens_per_character: float
    fixed_prompt_overhead_tokens: int = 0
    per_message_overhead_tokens: int = 0

    def __post_init__(self) -> None:
        for name in (
            "context_token_limit",
            "completion_reserve_tokens",
            "image_token_cost",
            "fixed_prompt_overhead_tokens",
            "per_message_overhead_tokens",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise FullHistoryCapacityError(
                    f"{name} must be a non-negative integer"
                )
        value = self.max_tokens_per_character
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(value)
            or value <= 0
        ):
            raise FullHistoryCapacityError(
                "max_tokens_per_character must be a positive number"
            )

    @property
    def available_input_tokens(self) -> int:
        """Context tokens available before reserving the completion."""

        return self.context_token_limit - self.completion_reserve_tokens

    def to_dict(self) -> dict[str, int | float]:
        return {
            "context_token_limit": self.context_token_limit,
            "completion_reserve_tokens": self.completion_reserve_tokens,
            "image_token_cost": self.image_token_cost,
            "max_tokens_per_character": self.max_tokens_per_character,
            "fixed_prompt_overhead_tokens": self.fixed_prompt_overhead_tokens,
            "per_message_overhead_tokens": self.per_message_overhead_tokens,
            "available_input_tokens": self.available_input_tokens,
        }


@dataclass(frozen=True, slots=True)
class FullHistoryCandidate:
    """A complete full-history prompt represented without modifying it.

    ``text_blocks`` must contain every prompt text segment that will be sent:
    system instructions, session delimiters, history turns, and final question.
    Images are accounted independently because data URLs are transport details,
    not language-model text.
    """

    question_id: str
    text_blocks: tuple[str, ...]
    image_count: int
    message_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.question_id, str) or not self.question_id:
            raise FullHistoryCapacityError("question_id must be a non-empty string")
        blocks = tuple(self.text_blocks)
        if any(not isinstance(block, str) for block in blocks):
            raise FullHistoryCapacityError("text_blocks must contain only strings")
        if isinstance(self.image_count, bool) or not isinstance(self.image_count, int):
            raise FullHistoryCapacityError("image_count must be a non-negative integer")
        if self.image_count < 0:
            raise FullHistoryCapacityError("image_count must be a non-negative integer")
        if isinstance(self.message_count, bool) or not isinstance(self.message_count, int):
            raise FullHistoryCapacityError("message_count must be a non-negative integer")
        if self.message_count < 0:
            raise FullHistoryCapacityError("message_count must be a non-negative integer")
        object.__setattr__(self, "text_blocks", blocks)

    @property
    def text_characters(self) -> int:
        return sum(len(block) for block in self.text_blocks)

    def to_dict(self) -> dict[str, int | str]:
        return {
            "question_id": self.question_id,
            "text_block_count": len(self.text_blocks),
            "text_characters": self.text_characters,
            "image_count": self.image_count,
            "message_count": self.message_count,
        }


@dataclass(frozen=True, slots=True)
class FullHistoryCapacityDecision:
    """One no-truncation admission decision and its complete accounting."""

    question_id: str
    sendable: bool
    reason: str
    text_characters: int
    text_token_upper_bound: int
    image_count: int
    image_tokens: int
    message_overhead_tokens: int
    fixed_prompt_overhead_tokens: int
    estimated_input_tokens: int
    completion_reserve_tokens: int
    context_token_limit: int
    projected_total_tokens: int
    available_input_tokens: int
    excess_input_tokens: int
    history_truncated: bool = False

    def __post_init__(self) -> None:
        # This is a contractual guardrail.  The capacity helper must never be
        # repurposed as a partial-history builder.
        if self.history_truncated:
            raise FullHistoryCapacityError(
                "full-history capacity gate never permits history truncation"
            )

    def to_dict(self) -> dict[str, int | str | bool]:
        return {
            "question_id": self.question_id,
            "sendable": self.sendable,
            "reason": self.reason,
            "text_characters": self.text_characters,
            "text_token_upper_bound": self.text_token_upper_bound,
            "image_count": self.image_count,
            "image_tokens": self.image_tokens,
            "message_overhead_tokens": self.message_overhead_tokens,
            "fixed_prompt_overhead_tokens": self.fixed_prompt_overhead_tokens,
            "estimated_input_tokens": self.estimated_input_tokens,
            "completion_reserve_tokens": self.completion_reserve_tokens,
            "context_token_limit": self.context_token_limit,
            "projected_total_tokens": self.projected_total_tokens,
            "available_input_tokens": self.available_input_tokens,
            "excess_input_tokens": self.excess_input_tokens,
            "history_truncated": self.history_truncated,
        }


@dataclass(frozen=True, slots=True)
class FullHistoryCapacitySummary:
    """Batch-level audit for a fixed configuration."""

    question_count: int
    sendable_count: int
    unsendable_count: int
    reason_counts: Mapping[str, int]
    max_estimated_input_tokens: int
    max_projected_total_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_count": self.question_count,
            "sendable_count": self.sendable_count,
            "unsendable_count": self.unsendable_count,
            "reason_counts": dict(sorted(self.reason_counts.items())),
            "max_estimated_input_tokens": self.max_estimated_input_tokens,
            "max_projected_total_tokens": self.max_projected_total_tokens,
        }


def candidate_from_chat_messages(
    question_id: str,
    messages: Sequence[Mapping[str, Any]],
) -> FullHistoryCandidate:
    """Measure complete OpenAI-style chat messages without mutating them.

    Only textual and image blocks are accepted because this gate only receives
    explicit accounting constants for those two modalities.  An unknown block
    type fails closed rather than being silently omitted from capacity estimates.
    """

    if isinstance(messages, (str, bytes)):
        raise FullHistoryCapacityError("messages must be a sequence of mappings")

    text_blocks: list[str] = []
    image_count = 0
    for message_index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            raise FullHistoryCapacityError(
                f"message[{message_index}] must be a mapping"
            )
        if "content" not in message:
            raise FullHistoryCapacityError(f"message[{message_index}] has no content")
        content = message["content"]
        if content is None:
            continue
        if isinstance(content, str):
            text_blocks.append(content)
            continue
        if not isinstance(content, Sequence) or isinstance(content, (str, bytes)):
            raise FullHistoryCapacityError(
                f"message[{message_index}].content must be text or a block list"
            )
        for block_index, block in enumerate(content):
            if not isinstance(block, Mapping):
                raise FullHistoryCapacityError(
                    f"message[{message_index}].content[{block_index}] must be a mapping"
                )
            block_type = block.get("type")
            if block_type in {"text", "input_text"}:
                text = block.get("text")
                if not isinstance(text, str):
                    raise FullHistoryCapacityError(
                        f"{block_type} block at message[{message_index}] has no string text"
                    )
                text_blocks.append(text)
            elif block_type in {"image_url", "input_image"}:
                image_count += 1
            else:
                raise FullHistoryCapacityError(
                    "unsupported chat content block at "
                    f"message[{message_index}].content[{block_index}]: {block_type!r}"
                )

    return FullHistoryCandidate(
        question_id=question_id,
        text_blocks=tuple(text_blocks),
        image_count=image_count,
        message_count=len(messages),
    )


def assess_full_history_capacity(
    candidate: FullHistoryCandidate,
    config: FullHistoryCapacityConfig,
) -> FullHistoryCapacityDecision:
    """Classify the complete candidate history under explicit local constants.

    No part of ``candidate`` is removed or transformed.  A non-sendable
    decision means callers must report the full-history reference as unavailable
    for that item, rather than trying to make it fit by truncating it.
    """

    if not isinstance(candidate, FullHistoryCandidate):
        raise TypeError("candidate must be a FullHistoryCandidate")
    if not isinstance(config, FullHistoryCapacityConfig):
        raise TypeError("config must be a FullHistoryCapacityConfig")

    text_tokens = sum(
        ceil(len(text) * config.max_tokens_per_character)
        for text in candidate.text_blocks
    )
    image_tokens = candidate.image_count * config.image_token_cost
    message_overhead = candidate.message_count * config.per_message_overhead_tokens
    estimated_input = (
        text_tokens
        + image_tokens
        + message_overhead
        + config.fixed_prompt_overhead_tokens
    )
    available_input = config.available_input_tokens
    projected_total = estimated_input + config.completion_reserve_tokens

    if available_input < 0:
        reason = "completion_reserve_exceeds_context_limit"
        sendable = False
        excess = estimated_input - available_input
    elif estimated_input > available_input:
        reason = "estimated_full_history_exceeds_context_limit"
        sendable = False
        excess = estimated_input - available_input
    else:
        reason = "fits_without_truncation"
        sendable = True
        excess = 0

    return FullHistoryCapacityDecision(
        question_id=candidate.question_id,
        sendable=sendable,
        reason=reason,
        text_characters=candidate.text_characters,
        text_token_upper_bound=text_tokens,
        image_count=candidate.image_count,
        image_tokens=image_tokens,
        message_overhead_tokens=message_overhead,
        fixed_prompt_overhead_tokens=config.fixed_prompt_overhead_tokens,
        estimated_input_tokens=estimated_input,
        completion_reserve_tokens=config.completion_reserve_tokens,
        context_token_limit=config.context_token_limit,
        projected_total_tokens=projected_total,
        available_input_tokens=available_input,
        excess_input_tokens=excess,
    )


def assess_full_history_batch(
    candidates: Sequence[FullHistoryCandidate],
    config: FullHistoryCapacityConfig,
) -> tuple[tuple[FullHistoryCapacityDecision, ...], FullHistoryCapacitySummary]:
    """Run complete-history admission checks and return per-item results.

    Duplicate IDs are rejected so an artifact cannot appear complete while
    hiding an item behind a repeated question identifier.
    """

    if isinstance(candidates, (str, bytes)):
        raise FullHistoryCapacityError("candidates must be a sequence of candidates")
    identifiers = [candidate.question_id for candidate in candidates]
    duplicates = sorted(
        question_id
        for question_id, count in Counter(identifiers).items()
        if count > 1
    )
    if duplicates:
        raise FullHistoryCapacityError(
            f"duplicate question_id in capacity batch: {duplicates[0]}"
        )

    decisions = tuple(
        assess_full_history_capacity(candidate, config) for candidate in candidates
    )
    reason_counts = Counter(decision.reason for decision in decisions)
    summary = FullHistoryCapacitySummary(
        question_count=len(decisions),
        sendable_count=sum(decision.sendable for decision in decisions),
        unsendable_count=sum(not decision.sendable for decision in decisions),
        reason_counts=dict(reason_counts),
        max_estimated_input_tokens=max(
            (decision.estimated_input_tokens for decision in decisions), default=0
        ),
        max_projected_total_tokens=max(
            (decision.projected_total_tokens for decision in decisions), default=0
        ),
    )
    return decisions, summary


def build_full_history_capacity_report(
    candidates: Sequence[FullHistoryCandidate],
    config: FullHistoryCapacityConfig,
) -> dict[str, Any]:
    """Return a JSON-ready, complete-history gate report without writing it.

    File creation remains the caller's responsibility so this helper stays
    usable in tests and cannot accidentally create an experiment artifact.
    """

    decisions, summary = assess_full_history_batch(candidates, config)
    return {
        "schema_version": FULL_HISTORY_CAPACITY_SCHEMA_VERSION,
        "capacity_config": config.to_dict(),
        "decisions": [decision.to_dict() for decision in decisions],
        "summary": summary.to_dict(),
        "truncation_policy": "never_truncate_full_history",
    }
