"""Cached Poixe chat calls and multimodal message construction."""

from __future__ import annotations

import base64
from dataclasses import dataclass, replace
from io import BytesIO
import json
import re
import threading
from typing import Any, Callable, Iterable, Mapping, Sequence

from PIL import Image

from c3m.cache import SQLiteCache, canonical_digest

from .concurrent import (
    ConcurrencyConfig,
    ConcurrentRequestRunner,
    RetryableResponseError,
    is_retryable_api_error,
    safe_error_metadata,
)
from .poixe import (
    POIXE_BASE_URL,
    POIXE_EU_BASE_URL,
    POIXE_KEY_ENV,
    PoixeClient,
    PoixeConfig,
    normalize_poixe_base_url,
)


# Legacy runs only use an alternate proxy route after an explicit rate-limit
# response.  New versioned runners may opt into switching after *any*
# retryable primary-route error; the two policies intentionally coexist so a
# historical frozen artifact can keep its original transport semantics.
RATE_LIMIT_FALLBACK_STATUS_CODES = frozenset({429})


def image_data_url(
    payload: bytes,
    *,
    max_edge: int = 1024,
    quality: int = 88,
) -> str:
    """Normalize a local image before placing it in an OpenAI-style message."""

    with Image.open(BytesIO(payload)) as source:
        source.load()
        image = source.convert("RGB")
    if max(image.size) > max_edge:
        scale = max_edge / max(image.size)
        size = (
            max(1, round(image.width * scale)),
            max(1, round(image.height * scale)),
        )
        image = image.resize(size, Image.Resampling.LANCZOS)
    target = BytesIO()
    image.save(target, format="JPEG", quality=quality, optimize=False)
    encoded = base64.b64encode(target.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def multimodal_user_content(
    text: str,
    image_payloads: Sequence[bytes] = (),
) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [{"type": "text", "text": text}]
    content.extend(
        {
            "type": "image_url",
            "image_url": {"url": image_data_url(payload), "detail": "auto"},
        }
        for payload in image_payloads
    )
    return content


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse a model JSON object, tolerating one Markdown code fence."""

    stripped = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", stripped, re.DOTALL)
    if fenced:
        stripped = fenced.group(1)
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError:
        begin = stripped.find("{")
        end = stripped.rfind("}")
        if begin < 0 or end <= begin:
            raise
        value = json.loads(stripped[begin : end + 1])
    if not isinstance(value, dict):
        raise ValueError("model response must be a JSON object")
    return value


@dataclass(frozen=True, slots=True)
class ChatInput:
    request_id: str
    messages: tuple[Mapping[str, Any], ...]
    max_tokens: int
    temperature: float | None = None
    streamed: bool = False

    def __post_init__(self) -> None:
        if not self.request_id or not self.messages:
            raise ValueError("chat request_id/messages cannot be empty")
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if self.temperature is not None and not isinstance(self.temperature, (int, float)):
            raise ValueError("chat temperature must be numeric or None")


@dataclass(frozen=True, slots=True)
class ChatResult:
    request_id: str
    text: str
    cache_key: str
    cache_hit: bool
    usage: Mapping[str, Any]
    actual_model: str = ""
    fallback_used: bool = False
    actual_base_url: str = ""


@dataclass(frozen=True, slots=True)
class _ChatTransportResponse:
    text: str
    usage: Mapping[str, Any]
    actual_model: str
    actual_base_url: str


class CachedPoixeChat:
    CACHE_NAMESPACE = "poixe-chat-v2.2"

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        cache: SQLiteCache,
        base_url: str = POIXE_BASE_URL,
        event_sink: Callable[[Mapping[str, Any]], None] | None = None,
        timeout_seconds: float = 180.0,
        single_request_concurrency: ConcurrencyConfig = ConcurrencyConfig(),
        force_stream: bool = False,
        fallback_model: str | None = None,
        fallback_on_retryable_errors: bool = False,
        alternate_base_url: str | None = POIXE_EU_BASE_URL,
        alternate_after_retries: int = 3,
        retry_route_policy: str | None = None,
    ):
        if not api_key:
            raise ValueError("Poixe API key is required")
        self.retry_route_policy = retry_route_policy or (
            "four-route" if model == "azure/gpt-5.6-sol" else "legacy"
        )
        if self.retry_route_policy not in {"four-route", "legacy"}:
            raise ValueError("unknown retry route policy")
        if self.retry_route_policy == "four-route":
            single_request_concurrency = replace(single_request_concurrency, max_attempts=4)
        self.model = model
        # Bailian/Qwen execution calls can remain silent while generating a
        # long structured response.  Force SSE at the route level while
        # leaving the fixed judge route's request contract untouched.
        self.force_stream = bool(force_stream)
        self.base_url = normalize_poixe_base_url(base_url)
        self.fallback_model = (
            fallback_model.strip()
            if isinstance(fallback_model, str) and fallback_model.strip()
            else None
        )
        if self.fallback_model == model:
            self.fallback_model = None
        if isinstance(alternate_after_retries, bool) or alternate_after_retries < 1:
            raise ValueError("alternate_after_retries must be a positive integer")
        self.alternate_after_retries = int(alternate_after_retries)
        if alternate_base_url is not None:
            alternate_base_url = normalize_poixe_base_url(alternate_base_url)
            if alternate_base_url == self.base_url:
                alternate_base_url = None
        self.alternate_base_url = alternate_base_url
        self._fallback_on_retryable_errors = bool(fallback_on_retryable_errors)
        self._cache = cache
        self._event_sink = event_sink
        self._client = PoixeClient(
            PoixeConfig(
                model=model,
                base_url=self.base_url,
                timeout_seconds=timeout_seconds,
                max_retries=0,
            ),
            environ={POIXE_KEY_ENV: api_key},
        )
        self._fallback_client = (
            PoixeClient(
                PoixeConfig(
                    model=self.fallback_model,
                    base_url=self.base_url,
                    timeout_seconds=timeout_seconds,
                    max_retries=0,
                ),
                environ={POIXE_KEY_ENV: api_key},
            )
            if self.fallback_model is not None
            else None
        )
        self._alternate_client = (
            PoixeClient(
                PoixeConfig(
                    model=model,
                    base_url=self.alternate_base_url,
                    timeout_seconds=timeout_seconds,
                    max_retries=0,
                ),
                environ={POIXE_KEY_ENV: api_key},
            )
            if self.alternate_base_url is not None
            else None
        )
        self._alternate_fallback_client = (
            PoixeClient(
                PoixeConfig(
                    model=self.fallback_model,
                    base_url=self.alternate_base_url,
                    timeout_seconds=timeout_seconds,
                    max_retries=0,
                ),
                environ={POIXE_KEY_ENV: api_key},
            )
            if self.alternate_base_url is not None and self.fallback_model is not None
            else None
        )
        self._fallback_request_ids: set[str] = set()
        self._alternate_request_ids: set[str] = set()
        self._request_attempts: dict[str, int] = {}
        self._routing_lock = threading.Lock()
        self._single_runner: ConcurrentRequestRunner[
            ChatInput, _ChatTransportResponse
        ] = ConcurrentRequestRunner(
            single_request_concurrency,
            event_sink=event_sink,
        )

    def __repr__(self) -> str:
        return (
            f"CachedPoixeChat(model={self.model!r}, "
            f"fallback_model={self.fallback_model!r}, api_key=<redacted>)"
        )

    def _cache_key(self, value: ChatInput) -> str:
        effective = getattr(self._client, "effective_request_options", None)
        if callable(effective):
            request_options = effective(
                max_tokens=value.max_tokens,
                temperature=value.temperature,
            )
        else:
            # Test transports intentionally implement only completion methods.
            request_options = {
                "max_tokens": value.max_tokens,
                "temperature": value.temperature,
            }
        return canonical_digest(
            {
                "model": self.model,
                "base_url": self.base_url,
                "fallback_model": self.fallback_model,
                "alternate_base_url": self.alternate_base_url,
                "retry_route_policy": self.retry_route_policy,
                "fallback_on_retryable_errors": self._fallback_on_retryable_errors,
                "alternate_after_retries": self.alternate_after_retries,
                "messages": list(value.messages),
                "effective_request_options": request_options,
                "streamed": value.streamed,
                "force_stream": self.force_stream,
            }
        )

    @staticmethod
    def _extract_response(response: Any) -> tuple[str, Mapping[str, Any]]:
        def field(value: Any, key: str, default: Any = None) -> Any:
            if isinstance(value, Mapping):
                return value.get(key, default)
            return getattr(value, key, default)

        choices = field(response, "choices", ()) or ()
        if not choices:
            raise RetryableResponseError("Poixe response has no choices")
        message = field(choices[0], "message", {})
        content = field(message, "content", "")
        if not isinstance(content, str) or not content.strip():
            raise RetryableResponseError("Poixe response has empty text")
        raw_usage = field(response, "usage", {}) or {}
        if isinstance(raw_usage, Mapping):
            usage = dict(raw_usage)
        elif hasattr(raw_usage, "model_dump"):
            dumped = raw_usage.model_dump()
            usage = dict(dumped) if isinstance(dumped, Mapping) else {}
        else:
            usage = {}
        return content.strip(), usage

    def _uses_fallback(self, request_id: str) -> bool:
        with self._routing_lock:
            return request_id in self._fallback_request_ids

    def _arm_fallback(
        self,
        request_id: str,
        *,
        status_code: int | None,
        trigger: str,
    ) -> None:
        if self._fallback_client is None or self.fallback_model is None:
            return
        with self._routing_lock:
            first_activation = request_id not in self._fallback_request_ids
            self._fallback_request_ids.add(request_id)
        if first_activation and self._event_sink is not None:
            self._event_sink(
                {
                    "event": "model_fallback_armed",
                    "provider": "poixe",
                    "request_id": request_id,
                    "from_model": self.model,
                    "to_model": self.fallback_model,
                    "status_code": status_code,
                    "trigger": trigger,
                }
            )

    def _clear_fallback(self, request_id: str) -> None:
        with self._routing_lock:
            self._fallback_request_ids.discard(request_id)

    def _client_for_attempt(
        self, request_id: str
    ) -> tuple[PoixeClient, int, bool]:
        """Choose model and endpoint for one physical transport attempt.

        ``ConcurrentRequestRunner`` owns the retry loop, so this method counts
        invocations for each logical request.  The primary endpoint is used for
        attempts 1--3; attempt 4 (the first retry after three retries) arms the
        EU endpoint and keeps that route for the rest of the request.
        """

        if self.retry_route_policy == "four-route":
            with self._routing_lock:
                attempt = self._request_attempts.get(request_id, 0) + 1
                self._request_attempts[request_id] = attempt
            routes = (self._client, self._alternate_client or self._client,
                      self._fallback_client or self._client,
                      self._alternate_fallback_client or self._fallback_client or self._alternate_client or self._client)
            if attempt > len(routes):
                raise RuntimeError("four-route request budget exhausted")
            client = routes[attempt - 1]
            if self._event_sink is not None:
                self._event_sink({"event": "request_route_selected", "provider": "poixe",
                    "request_id": request_id, "transport_attempt": attempt,
                    "actual_model": client.config.model,
                    "actual_base_url": client.config.base_url,
                    "retry_route_policy": self.retry_route_policy})
            return client, attempt, attempt in (2, 4)

        with self._routing_lock:
            attempt = self._request_attempts.get(request_id, 0) + 1
            self._request_attempts[request_id] = attempt
            use_alternate = request_id in self._alternate_request_ids
            if (
                not use_alternate
                and self._alternate_client is not None
                and attempt > self.alternate_after_retries
            ):
                self._alternate_request_ids.add(request_id)
                use_alternate = True
                first_activation = True
            else:
                first_activation = False
            use_fallback_model = request_id in self._fallback_request_ids

        if first_activation and self._event_sink is not None:
            self._event_sink(
                {
                    "event": "endpoint_fallback_armed",
                    "provider": "poixe",
                    "request_id": request_id,
                    "from_base_url": self.base_url,
                    "to_base_url": self.alternate_base_url,
                    "transport_attempt": attempt,
                    "after_retries": self.alternate_after_retries,
                }
            )

        if use_alternate:
            client = (
                self._alternate_fallback_client
                if use_fallback_model
                else self._alternate_client
            )
        else:
            client = self._fallback_client if use_fallback_model else self._client
        if client is None:
            raise RuntimeError("Poixe route client is not configured")
        return client, attempt, use_alternate

    def _clear_request_state(self, request_id: str) -> None:
        with self._routing_lock:
            self._request_attempts.pop(request_id, None)
            self._alternate_request_ids.discard(request_id)

    def _request_from(
        self,
        client: PoixeClient,
        value: ChatInput,
    ) -> _ChatTransportResponse:
        options = {
            "max_tokens": value.max_tokens,
            "temperature": value.temperature,
        }
        if value.streamed or self.force_stream:
            response = client.create_chat_completion_streamed(
                value.messages,
                **options,
            )
        else:
            response = client.create_chat_completion(
                value.messages,
                **options,
            )
        text, usage = self._extract_response(response)
        return _ChatTransportResponse(
            text=text,
            usage=usage,
            actual_model=client.config.model,
            # Lightweight test transports historically expose only ``model``.
            # Real PoixeClient configs always record the endpoint explicitly.
            actual_base_url=getattr(client.config, "base_url", self.base_url),
        )

    def _request(self, value: ChatInput) -> _ChatTransportResponse:
        client, _attempt, _use_alternate = self._client_for_attempt(value.request_id)
        try:
            return self._request_from(client, value)
        except Exception as error:
            metadata = safe_error_metadata(error)
            status_code = metadata["status_code"]
            trigger: str | None = None
            if self.retry_route_policy == "legacy" and self._fallback_client is not None:
                if self._fallback_on_retryable_errors and is_retryable_api_error(error):
                    trigger = "retryable_api_error"
                elif (
                    isinstance(status_code, int)
                    and status_code in RATE_LIMIT_FALLBACK_STATUS_CODES
                ):
                    trigger = "rate_limit"
            if trigger is not None:
                # Re-raise so the shared runner records the primary failure.
                # Its next logical retry stays on the fallback route.
                self._arm_fallback(
                    value.request_id,
                    status_code=status_code if isinstance(status_code, int) else None,
                    trigger=trigger,
                )
            raise

    def _cached_result(self, value: ChatInput, *, key: str, cached: Any) -> ChatResult:
        actual_model = str(
            cached.metadata.get(
                "actual_model",
                cached.metadata.get("model", self.model),
            )
        )
        fallback_used = bool(
            cached.metadata.get("fallback_used", actual_model != self.model)
        )
        return ChatResult(
            request_id=value.request_id,
            text=str(cached.value["text"]),
            cache_key=key,
            cache_hit=True,
            usage=cached.metadata.get("usage", {}),
            actual_model=actual_model,
            fallback_used=fallback_used,
            actual_base_url=str(
                cached.metadata.get("actual_base_url", self.base_url)
            ),
        )

    def _store_response(
        self,
        value: ChatInput,
        *,
        key: str,
        response: _ChatTransportResponse,
    ) -> ChatResult:
        fallback_used = response.actual_model != self.model
        endpoint_fallback_used = response.actual_base_url != self.base_url
        metadata = {
            "model": response.actual_model,
            "logical_model": self.model,
            "actual_model": response.actual_model,
            "fallback_model": self.fallback_model,
            "fallback_used": fallback_used,
            "actual_base_url": response.actual_base_url,
            "endpoint_fallback_used": endpoint_fallback_used,
            "usage": dict(response.usage),
            **self._request_metadata(value),
        }
        self._cache.put(
            self.CACHE_NAMESPACE,
            key,
            {"text": response.text},
            metadata=metadata,
        )
        self._clear_fallback(value.request_id)
        if endpoint_fallback_used and self._event_sink is not None:
            self._event_sink(
                {
                    "event": "endpoint_fallback_completed",
                    "provider": "poixe",
                    "request_id": value.request_id,
                    "base_url": response.actual_base_url,
                }
            )
        self._clear_request_state(value.request_id)
        if fallback_used and self._event_sink is not None:
            self._event_sink(
                {
                    "event": "model_fallback_completed",
                    "provider": "poixe",
                    "request_id": value.request_id,
                    "logical_model": self.model,
                    "actual_model": response.actual_model,
                }
            )
        return ChatResult(
            request_id=value.request_id,
            text=response.text,
            cache_key=key,
            cache_hit=False,
            usage=response.usage,
            actual_model=response.actual_model,
            fallback_used=fallback_used,
            actual_base_url=response.actual_base_url,
        )

    @staticmethod
    def _request_metadata(value: ChatInput) -> dict[str, int]:
        text_chars = image_count = 0

        def visit(node: Any) -> None:
            nonlocal text_chars, image_count
            if isinstance(node, Mapping):
                if node.get("type") == "text" and isinstance(node.get("text"), str):
                    text_chars += len(node["text"])
                elif node.get("type") == "image_url":
                    image_count += 1
                else:
                    for child in node.values():
                        visit(child)
            elif isinstance(node, (list, tuple)):
                for child in node:
                    visit(child)
            elif isinstance(node, str):
                text_chars += len(node)

        visit(value.messages)
        return {"text_characters": text_chars, "image_count": image_count}

    def complete_many(
        self,
        inputs: Iterable[ChatInput],
        *,
        concurrency: ConcurrencyConfig = ConcurrencyConfig(),
        stage: str = "chat",
    ) -> tuple[ChatResult, ...]:
        if self.retry_route_policy == "four-route":
            concurrency = replace(concurrency, max_attempts=4)
        material = tuple(inputs)
        if len({value.request_id for value in material}) != len(material):
            raise ValueError("chat request IDs must be unique")
        keys = {value.request_id: self._cache_key(value) for value in material}
        results: dict[str, ChatResult] = {}
        missing: list[ChatInput] = []
        for value in material:
            key = keys[value.request_id]
            cached = self._cache.get(self.CACHE_NAMESPACE, key)
            if cached is None:
                missing.append(value)
            else:
                results[value.request_id] = self._cached_result(
                    value,
                    key=key,
                    cached=cached,
                )
        if missing:
            runner: ConcurrentRequestRunner[
                ChatInput, _ChatTransportResponse
            ] = ConcurrentRequestRunner(
                concurrency,
                event_sink=self._event_sink,
            )
            def request_and_cache(
                value: ChatInput,
            ) -> _ChatTransportResponse:
                response = self._request(value)
                key = keys[value.request_id]
                self._store_response(value, key=key, response=response)
                return response

            try:
                outcomes = runner.run(
                    ((value.request_id, value) for value in missing),
                    request_and_cache,
                    event_context={"provider": "poixe", "stage": stage},
                )
            finally:
                for value in missing:
                    self._clear_request_state(value.request_id)
                    self._clear_fallback(value.request_id)
            for outcome in outcomes:
                results[outcome.request_id] = ChatResult(
                    request_id=outcome.request_id,
                    text=outcome.value.text,
                    cache_key=keys[outcome.request_id],
                    cache_hit=False,
                    usage=outcome.value.usage,
                    actual_model=outcome.value.actual_model,
                    fallback_used=outcome.value.actual_model != self.model,
                    actual_base_url=outcome.value.actual_base_url,
                )
        return tuple(results[value.request_id] for value in material)

    def complete_one(self, value: ChatInput, *, stage: str = "chat") -> ChatResult:
        """Complete one call through a shared adaptive gate.

        This path is safe to call from independent episode worker threads and
        preserves within-episode sequential dependencies for streaming memory
        policies such as C3M and MemRefine.
        """

        key = self._cache_key(value)
        cached = self._cache.get(self.CACHE_NAMESPACE, key)
        if cached is not None:
            return self._cached_result(
                value,
                key=key,
                cached=cached,
            )
        try:
            outcome = self._single_runner.execute_one(
                value.request_id,
                value,
                self._request,
                event_context={"provider": "poixe", "stage": stage},
            )
        except BaseException:
            self._clear_request_state(value.request_id)
            self._clear_fallback(value.request_id)
            raise
        return self._store_response(value, key=key, response=outcome.value)

    def complete(
        self,
        value: ChatInput,
        *,
        concurrency: ConcurrencyConfig | None = None,
        stage: str = "chat",
    ) -> ChatResult:
        config = concurrency or ConcurrencyConfig(
            concurrency=1,
            min_concurrency=1,
            max_attempts=4,
        )
        return self.complete_many((value,), concurrency=config, stage=stage)[0]
