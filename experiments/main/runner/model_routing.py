"""Frozen model routing for the Qwen main-table rerun.

The execution model is deliberately configurable, while the judge route is
not: every judgment is made by the same GPT-5.6-Sol route used for the
published GPT condition.  Keeping the two routes in one immutable plan makes
the separation auditable in every checkpoint configuration.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any
import os

from c3m.api import BAILIAN_COMPATIBLE_BASE_URL, POIXE_BASE_URL, POIXE_EU_BASE_URL


# The provider accepts this lowercase API identifier.  The paper/table label
# remains ``Qwen3.8-Flash`` and is handled separately by the table renderer.
QWEN_MAIN_TABLE_MODEL = "qwen3.8-flash"
QWEN_MAIN_TABLE_DISPLAY_NAME = "Qwen3.8-Flash"
QWEN_MAIN_TABLE_BASE_URL = BAILIAN_COMPATIBLE_BASE_URL
GPT_JUDGE_MODEL = os.environ.get("C3M_JUDGE_MODEL", "azure/gpt-5.6-sol")
GPT_JUDGE_FALLBACK_MODEL = os.environ.get("C3M_JUDGE_FALLBACK_MODEL", GPT_JUDGE_MODEL)


@dataclass(frozen=True, slots=True)
class ModelRoute:
    """One OpenAI-compatible logical route, without any secret material."""

    model: str
    base_url: str
    key_label: str
    fallback_model: str | None = None
    alternate_base_url: str | None = None
    retry_route_policy: str = "legacy"
    fallback_on_retryable_errors: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a non-empty string")
        if not isinstance(self.base_url, str) or not self.base_url.strip():
            raise ValueError("base_url must be a non-empty string")
        if self.key_label not in {"poixe", "bailian"}:
            raise ValueError("key_label must be poixe or bailian")
        if self.fallback_model is not None and not self.fallback_model.strip():
            raise ValueError("fallback_model must be non-empty when provided")
        if self.alternate_base_url is not None and not self.alternate_base_url.strip():
            raise ValueError("alternate_base_url must be non-empty when provided")
        if self.retry_route_policy not in {"legacy", "four-route"}:
            raise ValueError("unknown retry route policy")

    def identity(self) -> dict[str, Any]:
        """Stable, non-secret identity used in stage dependency digests."""

        return asdict(self)


@dataclass(frozen=True, slots=True)
class ModelPlan:
    """Execution route for build/retrieve/answer and fixed GPT judge route."""

    execution: ModelRoute
    judge: ModelRoute

    def __post_init__(self) -> None:
        if self.judge.model != GPT_JUDGE_MODEL or self.judge.retry_route_policy != "four-route":
            raise ValueError("the official judge route is fixed to GPT-5.6-Sol")

    def for_phase(self, phase: str) -> ModelRoute:
        if phase == "judge":
            return self.judge
        if phase in {"build", "retrieve", "answer"}:
            return self.execution
        raise ValueError(f"no chat model is defined for phase: {phase}")

    def to_dict(self) -> dict[str, dict[str, Any]]:
        return {"execution": self.execution.identity(), "judge": self.judge.identity()}


def build_plan(args: Any) -> ModelPlan:
    """Build the immutable plan from public CLI settings.

    The endpoint is required even for preflight so a later API invocation
    cannot silently turn a frozen Qwen run into a request against the GPT
    gateway's default endpoint.
    """

    execution = ModelRoute(
        model=args.execution_model,
        base_url=args.execution_base_url,
        key_label=args.execution_key_label,
        fallback_model=args.execution_fallback_model,
        alternate_base_url=args.execution_alternate_base_url,
        retry_route_policy=args.execution_retry_route_policy,
        fallback_on_retryable_errors=args.execution_fallback_on_retryable_errors,
    )
    judge = ModelRoute(
        model=GPT_JUDGE_MODEL,
        base_url=POIXE_BASE_URL,
        key_label="poixe",
        fallback_model=GPT_JUDGE_FALLBACK_MODEL,
        alternate_base_url=POIXE_EU_BASE_URL,
        retry_route_policy="four-route",
    )
    return ModelPlan(execution=execution, judge=judge)
