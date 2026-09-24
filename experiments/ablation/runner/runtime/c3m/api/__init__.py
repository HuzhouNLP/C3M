"""API adapters with secret-safe configuration and bounded concurrency."""

from .concurrent import (
    DEFAULT_BATCH_CONCURRENCY,
    MAX_CONCURRENCY,
    PILOT_CONCURRENCY,
    ConcurrencyConfig,
    ConcurrentBatchError,
    ConcurrentRequestRunner,
    RequestExecutionError,
    RequestFailure,
    RequestResult,
)
from .poixe import (
    POIXE_BASE_URL,
    POIXE_EU_BASE_URL,
    ChatCompletionJob,
    PoixeClient,
    PoixeConfig,
    normalize_poixe_base_url,
)
from .bailian import (
    BAILIAN_COMPATIBLE_BASE_URL,
    BailianEmbeddingClient,
    BailianEmbeddingConfig,
    EmbeddingInput,
    EmbeddingResult,
)
from .cached_chat import (
    CachedPoixeChat,
    ChatInput,
    ChatResult,
    image_data_url,
    multimodal_user_content,
    parse_json_object,
)

__all__ = [
    "BAILIAN_COMPATIBLE_BASE_URL",
    "BailianEmbeddingClient",
    "BailianEmbeddingConfig",
    "CachedPoixeChat",
    "ChatCompletionJob",
    "ChatInput",
    "ChatResult",
    "ConcurrencyConfig",
    "ConcurrentBatchError",
    "ConcurrentRequestRunner",
    "DEFAULT_BATCH_CONCURRENCY",
    "MAX_CONCURRENCY",
    "PILOT_CONCURRENCY",
    "POIXE_BASE_URL",
    "POIXE_EU_BASE_URL",
    "EmbeddingInput",
    "EmbeddingResult",
    "PoixeClient",
    "PoixeConfig",
    "RequestFailure",
    "RequestExecutionError",
    "RequestResult",
    "image_data_url",
    "multimodal_user_content",
    "normalize_poixe_base_url",
    "parse_json_object",
]
