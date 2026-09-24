"""Secret-safe OpenAI-compatible chat client.

The user chooses the model later.  This adapter deliberately has no default
model and accepts no API key argument: the key is read from POIXE_API_KEY only
when a real client is first needed.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import threading
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlparse

from .concurrent import ConcurrencyConfig, ConcurrentRequestRunner, RequestResult


POIXE_BASE_URL = os.environ.get("C3M_CHAT_BASE_URL", "https://example.invalid/v1")
POIXE_EU_BASE_URL = os.environ.get("C3M_CHAT_ALTERNATE_BASE_URL", POIXE_BASE_URL)
_POIXE_PRIMARY_ORIGIN = POIXE_BASE_URL.removesuffix("/v1")
_POIXE_EU_ORIGIN = POIXE_EU_BASE_URL.removesuffix("/v1")
POIXE_KEY_ENV = "POIXE_API_KEY"


def normalize_poixe_base_url(value: str) -> str:
    """Normalize a configured OpenAI-compatible API root.

    The two known Poixe origins may omit ``/v1``. Other endpoints retain their
    supplied path so a separately routed execution model can be configured
    without altering the fixed judge route.
    """

    if not isinstance(value, str) or not value.strip():
        raise PoixeConfigurationError("base_url must be a non-empty string")
    normalized = value.strip().rstrip("/")
    if normalized in {_POIXE_PRIMARY_ORIGIN, _POIXE_EU_ORIGIN}:
        normalized = f"{normalized}/v1"
    parsed = urlparse(normalized)
    if parsed.scheme not in {"https", "http"} or not parsed.netloc:
        raise PoixeConfigurationError("base_url must be an absolute HTTP(S) URL")
    return normalized


class PoixeConfigurationError(ValueError):
    pass


def _is_gpt_56_route(model: str) -> bool:
    """Whether ``model`` uses the verified GPT-5.6 gateway request contract."""

    route_name = model.rsplit("/", 1)[-1].strip().casefold()
    return route_name.startswith("gpt-5.6-")


@dataclass(frozen=True, slots=True)
class PoixeConfig:
    model: str
    base_url: str = POIXE_BASE_URL
    timeout_seconds: float = 120.0
    max_retries: int = 2

    def __post_init__(self) -> None:
        if not self.model.strip():
            raise PoixeConfigurationError("model must be supplied by the user")
        normalized = normalize_poixe_base_url(self.base_url)
        object.__setattr__(self, "base_url", normalized)
        if self.timeout_seconds <= 0 or self.max_retries < 0:
            raise PoixeConfigurationError("invalid timeout/max_retries")


@dataclass(frozen=True, slots=True)
class ChatCompletionJob:
    request_id: str
    messages: tuple[Mapping[str, Any], ...]
    request_options: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id:
            raise PoixeConfigurationError("request_id must be a non-empty string")
        if not self.messages:
            raise PoixeConfigurationError("messages cannot be empty")


class PoixeClient:
    def __init__(
        self,
        config: PoixeConfig,
        *,
        client_factory: Callable[..., Any] | None = None,
        environ: Mapping[str, str] | None = None,
    ):
        self.config = config
        self._factory = client_factory
        self._environ = os.environ if environ is None else environ
        self._client: Any | None = None
        self._client_lock = threading.Lock()

    def __repr__(self) -> str:
        return (
            f"PoixeClient(model={self.config.model!r}, "
            f"base_url={self.config.base_url!r})"
        )

    def _default_factory(self, **kwargs: Any) -> Any:
        import httpx
        from openai import OpenAI

        # The host's NO_PROXY may contain an unbracketed IPv6 ``::1`` entry,
        # which HTTPX interprets as an invalid port. The two experiment API
        # endpoints are directly reachable, so isolate runs from mutable shell
        # proxy settings for reproducibility.
        return OpenAI(**kwargs, http_client=httpx.Client(trust_env=False))

    def _get_client(self) -> Any:
        if self._client is None:
            with self._client_lock:
                if self._client is not None:
                    return self._client
                api_key = self._environ.get(POIXE_KEY_ENV)
                if not api_key:
                    raise PoixeConfigurationError(
                        f"set {POIXE_KEY_ENV} before making a Poixe API request"
                    )
                factory = self._factory or self._default_factory
                self._client = factory(
                    api_key=api_key,
                    base_url=self.config.base_url,
                    timeout=self.config.timeout_seconds,
                    max_retries=self.config.max_retries,
                )
        return self._client

    def effective_request_options(
        self,
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        """Return the exact non-message options sent to the provider.

        The verified GPT-5.6 route rejects legacy ``max_tokens`` and explicit
        temperature fields.  The compatibility rule is intentionally narrow:
        arbitrary OpenAI-compatible models keep their original request shape.
        New experiment protocols use ``temperature=None`` and record the
        provider-default decoding policy; ``0`` remains accepted here only so
        older scripts fail neither silently nor spuriously.
        """

        if max_tokens is not None and max_tokens <= 0:
            raise PoixeConfigurationError("max_tokens must be positive")
        if temperature is not None and not isinstance(temperature, (int, float)):
            raise PoixeConfigurationError("temperature must be numeric or None")

        options: dict[str, Any] = {}
        if _is_gpt_56_route(self.config.model):
            if max_tokens is not None:
                options["max_completion_tokens"] = max_tokens
            if temperature not in (None, 0.0, 1.0):
                raise PoixeConfigurationError(
                    "the GPT-5.6 gateway only supports its provider-default temperature"
                )
            # The gateway rejects even an explicit 0/1.  Omitting the field
            # is the provider-documented way to select its fixed default.
            return options

        if max_tokens is not None:
            options["max_tokens"] = max_tokens
        if temperature is not None:
            options["temperature"] = temperature
        return options

    def build_chat_request(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        response_format: Mapping[str, Any] | None = None,
        stream: bool | None = None,
        stream_options: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not messages:
            raise PoixeConfigurationError("messages cannot be empty")
        request: dict[str, Any] = {
            "model": self.config.model,
            "messages": list(messages),
        }
        request.update(
            self.effective_request_options(
                max_tokens=max_tokens,
                temperature=temperature,
            )
        )
        if response_format is not None:
            request["response_format"] = dict(response_format)
        if stream is not None:
            request["stream"] = bool(stream)
        if stream_options is not None:
            if not stream:
                raise PoixeConfigurationError(
                    "stream_options require stream=True"
                )
            request["stream_options"] = dict(stream_options)
        return request

    def create_chat_completion(
        self,
        messages: Sequence[Mapping[str, Any]],
        **request_options: Any,
    ) -> Any:
        request = self.build_chat_request(messages, **request_options)
        return self._get_client().chat.completions.create(**request)

    def create_chat_completion_streamed(
        self,
        messages: Sequence[Mapping[str, Any]],
        **request_options: Any,
    ) -> Mapping[str, Any]:
        """Receive SSE chunks and reconstruct the ordinary response subset.

        Streaming is a transport workaround for gateways that time out while a
        long structured response is generated.  Callers still receive one
        complete JSON string and apply the same parser/validator/cache logic.
        """

        request_options = dict(request_options)
        request_options["stream"] = True
        request_options["stream_options"] = {"include_usage": True}
        stream = self.create_chat_completion(messages, **request_options)
        content_parts: list[str] = []
        returned_model: str | None = None
        finish_reason: str | None = None
        usage: dict[str, Any] = {}

        def field(value: Any, name: str, default: Any = None) -> Any:
            if isinstance(value, Mapping):
                return value.get(name, default)
            return getattr(value, name, default)

        try:
            for chunk in stream:
                model = field(chunk, "model")
                if isinstance(model, str) and model:
                    returned_model = model
                raw_usage = field(chunk, "usage")
                if raw_usage is not None:
                    if isinstance(raw_usage, Mapping):
                        usage = dict(raw_usage)
                    elif hasattr(raw_usage, "model_dump"):
                        dumped = raw_usage.model_dump()
                        if isinstance(dumped, Mapping):
                            usage = dict(dumped)
                choices = field(chunk, "choices", ()) or ()
                for choice in choices:
                    reason = field(choice, "finish_reason")
                    if isinstance(reason, str) and reason:
                        finish_reason = reason
                    delta = field(choice, "delta")
                    piece = field(delta, "content") if delta is not None else None
                    if isinstance(piece, str):
                        content_parts.append(piece)
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                close()
        return {
            "model": returned_model,
            "choices": [
                {
                    "message": {"content": "".join(content_parts)},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": usage,
        }

    def create_chat_completions_concurrent(
        self,
        jobs: Sequence[ChatCompletionJob],
        *,
        concurrency: ConcurrencyConfig = ConcurrencyConfig(),
    ) -> tuple[RequestResult[Any], ...]:
        """Execute independent Chat Completions calls with bounded concurrency."""

        runner: ConcurrentRequestRunner[ChatCompletionJob, Any] = (
            ConcurrentRequestRunner(concurrency)
        )

        def execute(job: ChatCompletionJob) -> Any:
            return self.create_chat_completion(
                job.messages,
                **dict(job.request_options),
            )

        return runner.run(
            ((job.request_id, job) for job in jobs),
            execute,
        )
