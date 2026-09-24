"""Cached client for Bailian's Qwen multimodal embedding endpoint."""

from __future__ import annotations

import base64
import os
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
import math
import threading
from typing import Any, Callable, Iterable, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PIL import Image

from c3m.cache import SQLiteCache, canonical_digest

from .concurrent import ConcurrencyConfig, ConcurrentRequestRunner


BAILIAN_COMPATIBLE_BASE_URL = os.environ.get("C3M_EMBEDDING_BASE_URL", "https://example.invalid/compatible-mode/v1")
MULTIMODAL_EMBEDDING_PATH = (
    "/api/v1/services/embeddings/multimodal-embedding/multimodal-embedding"
)


class BailianConfigurationError(ValueError):
    pass


class BailianHTTPError(RuntimeError):
    def __init__(self, status_code: int, error_type: str = "BailianHTTPError"):
        self.status_code = status_code
        super().__init__(f"{error_type}[status={status_code}]")


@dataclass(frozen=True, slots=True)
class BailianEmbeddingConfig:
    model: str = "qwen3-vl-embedding"
    compatible_base_url: str = BAILIAN_COMPATIBLE_BASE_URL
    dimension: int = 256
    timeout_seconds: float = 120.0
    image_max_edge: int = 768
    image_quality: int = 85
    enable_fusion: bool = True
    document_instruction: str = (
        "Represent this multimodal long-term memory record for future retrieval."
    )
    query_instruction: str = (
        "Retrieve long-term memory records that help answer this question."
    )

    def __post_init__(self) -> None:
        if not self.model.strip():
            raise BailianConfigurationError("embedding model cannot be empty")
        if self.dimension not in {64, 128, 256, 512, 768, 1024, 2048}:
            raise BailianConfigurationError("unsupported qwen3-vl embedding dimension")
        if self.timeout_seconds <= 0 or self.image_max_edge <= 0:
            raise BailianConfigurationError("timeout/image_max_edge must be positive")
        if not 1 <= self.image_quality <= 100:
            raise BailianConfigurationError("image_quality must be in [1, 100]")

    @property
    def endpoint(self) -> str:
        marker = "/compatible-mode/v1"
        base = self.compatible_base_url.rstrip("/")
        if base.endswith(marker):
            base = base[: -len(marker)]
        return base + MULTIMODAL_EMBEDDING_PATH


@dataclass(frozen=True, slots=True)
class EmbeddingInput:
    request_id: str
    text: str
    image_payloads: tuple[bytes, ...] = ()
    input_type: str = "document"

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("request_id must be non-empty")
        if self.input_type not in {"document", "query"}:
            raise ValueError("input_type must be document or query")
        if not self.text.strip() and not self.image_payloads:
            raise ValueError("embedding input cannot be empty")


@dataclass(frozen=True, slots=True)
class EmbeddingResult:
    request_id: str
    vector: tuple[float, ...]
    cache_key: str
    cache_hit: bool
    usage: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class _PreparedEmbedding:
    request_id: str
    input_type: str
    text: str
    images: tuple[bytes, ...]
    image_hashes: tuple[str, ...]
    cache_key: str


class BailianEmbeddingClient:
    """Send fusion requests and cache only normalized vectors/usage metadata."""

    CACHE_NAMESPACE = "qwen3-vl-embedding-v2.1"

    def __init__(
        self,
        config: BailianEmbeddingConfig,
        *,
        api_key: str,
        cache: SQLiteCache,
        opener: Callable[..., Any] | None = None,
        event_sink: Callable[[Mapping[str, Any]], None] | None = None,
    ):
        if not api_key:
            raise BailianConfigurationError("Bailian API key is required")
        self.config = config
        self._api_key = api_key
        self._cache = cache
        self._opener = opener or urlopen
        self._event_sink = event_sink
        self._image_cache: dict[str, bytes] = {}
        self._image_lock = threading.Lock()

    def __repr__(self) -> str:
        return (
            f"BailianEmbeddingClient(model={self.config.model!r}, "
            f"dimension={self.config.dimension}, api_key=<redacted>)"
        )

    def _normalize_image(self, payload: bytes) -> tuple[bytes, str]:
        raw_hash = hashlib.sha256(payload).hexdigest()
        with self._image_lock:
            cached = self._image_cache.get(raw_hash)
        if cached is not None:
            return cached, hashlib.sha256(cached).hexdigest()
        with Image.open(BytesIO(payload)) as source:
            source.load()
            image = source.convert("RGB")
        if max(image.size) > self.config.image_max_edge:
            scale = self.config.image_max_edge / max(image.size)
            size = (
                max(1, round(image.width * scale)),
                max(1, round(image.height * scale)),
            )
            image = image.resize(size, Image.Resampling.LANCZOS)
        target = BytesIO()
        image.save(
            target,
            format="JPEG",
            quality=self.config.image_quality,
            optimize=False,
        )
        normalized = target.getvalue()
        with self._image_lock:
            self._image_cache.setdefault(raw_hash, normalized)
        return normalized, hashlib.sha256(normalized).hexdigest()

    def _prepare(self, value: EmbeddingInput) -> _PreparedEmbedding:
        images: list[bytes] = []
        hashes: list[str] = []
        for payload in value.image_payloads:
            normalized, digest = self._normalize_image(bytes(payload))
            images.append(normalized)
            hashes.append(digest)
        instruction = (
            self.config.document_instruction
            if value.input_type == "document"
            else self.config.query_instruction
        )
        text = f"Instruct: {instruction}\nInput: {value.text}"
        key = canonical_digest(
            {
                "model": self.config.model,
                "dimension": self.config.dimension,
                "enable_fusion": self.config.enable_fusion,
                "input_type": value.input_type,
                "text": text,
                "image_hashes": hashes,
                "preprocess": {
                    "format": "JPEG",
                    "max_edge": self.config.image_max_edge,
                    "quality": self.config.image_quality,
                },
            }
        )
        return _PreparedEmbedding(
            request_id=value.request_id,
            input_type=value.input_type,
            text=text,
            images=tuple(images),
            image_hashes=tuple(hashes),
            cache_key=key,
        )

    def _request(self, value: _PreparedEmbedding) -> tuple[tuple[float, ...], Mapping[str, Any]]:
        contents: list[dict[str, str]] = [{"text": value.text}]
        contents.extend(
            {
                "image": "data:image/jpeg;base64,"
                + base64.b64encode(payload).decode("ascii")
            }
            for payload in value.images
        )
        request_body = {
            "model": self.config.model,
            "input": {"contents": contents},
            "parameters": {
                "dimension": self.config.dimension,
                "enable_fusion": self.config.enable_fusion,
            },
        }
        request = Request(
            self.config.endpoint,
            data=json.dumps(request_body, separators=(",", ":")).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with self._opener(request, timeout=self.config.timeout_seconds) as response:
                raw = response.read()
        except HTTPError as error:
            raise BailianHTTPError(int(error.code)) from None
        except URLError as error:
            raise ConnectionError("Bailian transport failure") from error
        try:
            payload = json.loads(raw)
            vector_raw = payload["output"]["embeddings"][0]["embedding"]
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
            raise RuntimeError("malformed Bailian embedding response") from error
        vector = tuple(float(component) for component in vector_raw)
        if len(vector) != self.config.dimension:
            raise RuntimeError("Bailian returned an unexpected embedding dimension")
        norm = math.sqrt(sum(component * component for component in vector))
        if not math.isfinite(norm) or norm <= 0:
            raise RuntimeError("Bailian returned an invalid embedding")
        normalized = tuple(component / norm for component in vector)
        usage = payload.get("usage", {})
        return normalized, dict(usage) if isinstance(usage, Mapping) else {}

    def embed_many(
        self,
        inputs: Iterable[EmbeddingInput],
        *,
        concurrency: ConcurrencyConfig = ConcurrencyConfig(),
    ) -> tuple[EmbeddingResult, ...]:
        material = tuple(inputs)
        prepared = tuple(self._prepare(value) for value in material)
        if len({value.request_id for value in prepared}) != len(prepared):
            raise ValueError("embedding request IDs must be unique")

        results: dict[str, EmbeddingResult] = {}
        missing_by_key: dict[str, _PreparedEmbedding] = {}
        request_ids_by_key: dict[str, list[str]] = {}
        for value in prepared:
            request_ids_by_key.setdefault(value.cache_key, []).append(value.request_id)
            cached = self._cache.get(self.CACHE_NAMESPACE, value.cache_key)
            if cached is None:
                missing_by_key.setdefault(value.cache_key, value)
                continue
            vector = tuple(float(component) for component in cached.value["vector"])
            results[value.request_id] = EmbeddingResult(
                request_id=value.request_id,
                vector=vector,
                cache_key=value.cache_key,
                cache_hit=True,
                usage=cached.metadata.get("usage", {}),
            )

        if missing_by_key:
            job_key_by_id = {
                f"embed_{cache_key[:20]}": cache_key for cache_key in missing_by_key
            }
            if len(job_key_by_id) != len(missing_by_key):
                raise RuntimeError("embedding cache-key prefix collision")
            runner: ConcurrentRequestRunner[
                _PreparedEmbedding,
                tuple[tuple[float, ...], Mapping[str, Any]],
            ] = ConcurrentRequestRunner(
                concurrency,
                event_sink=self._event_sink,
            )

            def request_and_cache(
                value: _PreparedEmbedding,
            ) -> tuple[tuple[float, ...], Mapping[str, Any]]:
                vector, usage = self._request(value)
                self._cache.put(
                    self.CACHE_NAMESPACE,
                    value.cache_key,
                    {"vector": list(vector)},
                    metadata={
                        "model": self.config.model,
                        "dimension": self.config.dimension,
                        "input_type": value.input_type,
                        "text_characters": len(value.text),
                        "image_count": len(value.images),
                        "usage": dict(usage),
                    },
                )
                return vector, usage

            outcomes = runner.run(
                (
                    (f"embed_{cache_key[:20]}", value)
                    for cache_key, value in missing_by_key.items()
                ),
                request_and_cache,
                event_context={"provider": "bailian", "stage": "embedding"},
            )
            for outcome in outcomes:
                value = missing_by_key[job_key_by_id[outcome.request_id]]
                vector, usage = outcome.value
                for request_id in request_ids_by_key[value.cache_key]:
                    results[request_id] = EmbeddingResult(
                        request_id=request_id,
                        vector=vector,
                        cache_key=value.cache_key,
                        cache_hit=False,
                        usage=usage,
                    )

        # Duplicate cache keys that were already cached need aliases too.
        for value in prepared:
            if value.request_id in results:
                continue
            first_id = request_ids_by_key[value.cache_key][0]
            exemplar = results[first_id]
            results[value.request_id] = EmbeddingResult(
                request_id=value.request_id,
                vector=exemplar.vector,
                cache_key=exemplar.cache_key,
                cache_hit=exemplar.cache_hit,
                usage=exemplar.usage,
            )
        return tuple(results[value.request_id] for value in prepared)
