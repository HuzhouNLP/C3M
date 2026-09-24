"""Bounded concurrent execution for independent API requests.

This module deliberately knows nothing about prompts or credentials. Jobs
carry opaque IDs and request payloads; API keys remain inside the lazy client.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import random
import threading
import time
from typing import Any, Callable, Generic, Iterable, Mapping, TypeVar


PILOT_CONCURRENCY = 128
DEFAULT_BATCH_CONCURRENCY = 128
MAX_CONCURRENCY = 256

T = TypeVar("T")
R = TypeVar("R")
EventSink = Callable[[Mapping[str, Any]], None]


@dataclass(frozen=True, slots=True)
class ConcurrencyConfig:
    concurrency: int = DEFAULT_BATCH_CONCURRENCY
    min_concurrency: int = 4
    hard_cap: int = MAX_CONCURRENCY
    max_attempts: int = 4
    base_backoff_seconds: float = 1.0
    max_backoff_seconds: float = 30.0
    recovery_successes: int = 50
    jitter_seed: int = 0

    def __post_init__(self) -> None:
        integer_fields = {
            "concurrency": self.concurrency,
            "min_concurrency": self.min_concurrency,
            "hard_cap": self.hard_cap,
            "max_attempts": self.max_attempts,
            "recovery_successes": self.recovery_successes,
        }
        for name, value in integer_fields.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.concurrency > self.hard_cap:
            raise ValueError(
                f"concurrency={self.concurrency} exceeds hard cap {self.hard_cap}"
            )
        if self.min_concurrency > self.concurrency:
            raise ValueError("min_concurrency cannot exceed concurrency")
        if self.base_backoff_seconds < 0 or self.max_backoff_seconds < 0:
            raise ValueError("backoff values must be non-negative")
        if self.base_backoff_seconds > self.max_backoff_seconds:
            raise ValueError("base backoff cannot exceed max backoff")


@dataclass(frozen=True, slots=True)
class RequestResult(Generic[R]):
    request_id: str
    value: R
    attempts: int
    elapsed_seconds: float


@dataclass(frozen=True, slots=True)
class RequestFailure:
    request_id: str
    attempts: int
    error_type: str
    status_code: int | None
    retryable: bool


class ConcurrentBatchError(RuntimeError):
    """One or more jobs failed; no prompt, response, or credential is logged."""

    def __init__(self, failures: Iterable[RequestFailure]):
        self.failures = tuple(failures)
        detail = ", ".join(
            (
                f"{failure.request_id}:{failure.error_type}"
                + (f"[status={failure.status_code}]" if failure.status_code else "")
            )
            for failure in self.failures
        )
        super().__init__(f"{len(self.failures)} concurrent request(s) failed: {detail}")


class RequestExecutionError(RuntimeError):
    """One logical request exhausted its transport retry budget.

    The original exception text is intentionally not retained: gateways often
    include request or response fragments in it.  The structured event log has
    the safe error class/status metadata for every physical attempt.
    """

    def __init__(self, failure: RequestFailure):
        self.failure = failure
        status = (
            f"[status={failure.status_code}]" if failure.status_code is not None else ""
        )
        super().__init__(
            f"request {failure.request_id} failed after {failure.attempts} "
            f"attempt(s): {failure.error_type}{status}"
        )


class RetryableResponseError(RuntimeError):
    """A syntactically successful transport response with no usable content.

    Some OpenAI-compatible gateways occasionally return a 2xx envelope whose
    ``choices`` field is empty, or whose first message has no text.  This is a
    transient provider-side completion failure rather than a malformed caller
    request, so it belongs to the ordinary bounded retry path.
    """


def _status_code(error: BaseException) -> int | None:
    value = getattr(error, "status_code", None)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    response = getattr(error, "response", None)
    value = getattr(response, "status_code", None)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _retry_after_seconds(error: BaseException) -> float | None:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if not isinstance(headers, Mapping):
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if value >= 0 else None


def is_retryable_api_error(error: BaseException) -> bool:
    """Retry transient transport/server errors, not malformed requests."""

    if isinstance(error, RetryableResponseError):
        return True
    code = _status_code(error)
    # 520/524 are Cloudflare-style upstream failures. Poixe may surface them
    # while the model is otherwise healthy, so handle them like the other
    # transient gateway and timeout responses.
    if code in {408, 409, 429, 500, 502, 503, 504, 520, 524}:
        return True
    # The OpenAI SDK raises a status-less APIError when an SSE stream contains
    # an error event.  A malformed request normally arrives as APIStatusError
    # with a 4xx status, so retry this status-less transport/server event once
    # under the caller's ordinary max_attempts budget.
    error_classes = {
        (candidate.__module__, candidate.__name__)
        for candidate in type(error).__mro__
    }
    if any(
        module.startswith("openai")
        and name in {"APIError", "APIConnectionError", "APITimeoutError"}
        for module, name in error_classes
    ) and code is None:
        return True
    return isinstance(error, (TimeoutError, ConnectionError))


def safe_error_metadata(error: BaseException) -> dict[str, Any]:
    """Return operational error metadata without exception text or payloads."""

    return {
        "error_type": type(error).__name__,
        "status_code": _status_code(error),
        "retryable": is_retryable_api_error(error),
    }


class _AdaptiveGate:
    def __init__(self, config: ConcurrencyConfig):
        self.initial_limit = config.concurrency
        self.minimum = config.min_concurrency
        self.recovery_successes = config.recovery_successes
        self.limit = config.concurrency
        self.active = 0
        self._successes_since_throttle = 0
        self._condition = threading.Condition()

    def acquire(self, cancelled: threading.Event | None = None) -> bool:
        with self._condition:
            while self.active >= self.limit:
                if cancelled is not None and cancelled.is_set():
                    return False
                self._condition.wait()
            if cancelled is not None and cancelled.is_set():
                return False
            self.active += 1
            return True

    def release(self) -> None:
        with self._condition:
            self.active -= 1
            self._condition.notify_all()

    def throttled(self) -> None:
        with self._condition:
            # Rate-limit/service-overload feedback lowers the gate one worker
            # at a time.  In particular, a burst must never halve a 64-worker
            # run into a tiny serial run; each independent 429/503 observation
            # simply permits one less in-flight request.
            self.limit = max(self.minimum, self.limit - 1)
            self._successes_since_throttle = 0
            self._condition.notify_all()

    def succeeded(self) -> None:
        with self._condition:
            if self.limit >= self.initial_limit:
                return
            self._successes_since_throttle += 1
            if self._successes_since_throttle >= self.recovery_successes:
                self.limit += 1
                self._successes_since_throttle = 0
                self._condition.notify_all()

    def wake_waiters(self) -> None:
        with self._condition:
            self._condition.notify_all()


class ConcurrentRequestRunner(Generic[T, R]):
    """Run independent jobs with bounded concurrency and safe retry metadata."""

    def __init__(
        self,
        config: ConcurrencyConfig = ConcurrencyConfig(),
        *,
        sleeper: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        event_sink: EventSink | None = None,
    ):
        self.config = config
        self._sleeper = sleeper
        self._clock = clock
        self._gate = _AdaptiveGate(config)
        self._rng = random.Random(config.jitter_seed)
        self._rng_lock = threading.Lock()
        self._event_sink = event_sink
        self._cancelled = threading.Event()

    def _emit(self, event: str, **fields: Any) -> None:
        if self._event_sink is not None:
            self._event_sink({"event": event, **fields})

    @property
    def current_concurrency_limit(self) -> int:
        return self._gate.limit

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    def cancel(self) -> None:
        """Prevent this runner from beginning another request attempt."""

        self._cancelled.set()
        self._gate.wake_waiters()

    def _backoff_seconds(self, attempt: int, error: BaseException) -> float:
        exponential = min(
            self.config.max_backoff_seconds,
            self.config.base_backoff_seconds * (2 ** (attempt - 1)),
        )
        retry_after = _retry_after_seconds(error) or 0.0
        with self._rng_lock:
            jitter = self._rng.uniform(0.0, max(0.001, exponential * 0.25))
        return min(
            self.config.max_backoff_seconds,
            max(exponential, retry_after) + jitter,
        )

    def _execute(
        self,
        request_id: str,
        payload: T,
        function: Callable[[T], R],
        *,
        event_context: Mapping[str, Any] | None = None,
    ) -> RequestResult[R] | RequestFailure:
        context = dict(event_context or {})
        started = self._clock()
        for attempt in range(1, self.config.max_attempts + 1):
            if self.cancelled:
                self._emit(
                    "request_cancelled_before_attempt",
                    **context,
                    request_id=request_id,
                    completed_transport_attempts=attempt - 1,
                )
                return RequestFailure(
                    request_id=request_id,
                    attempts=attempt - 1,
                    error_type="RequestCancelled",
                    status_code=None,
                    retryable=False,
                )
            acquired = self._gate.acquire(self._cancelled)
            # Recheck after the gate wait: cancellation may have arrived after
            # the pre-check while a 429-reduced limit kept this call queued.
            if not acquired or self.cancelled:
                if acquired:
                    self._gate.release()
                self._emit(
                    "request_cancelled_before_attempt",
                    **context,
                    request_id=request_id,
                    completed_transport_attempts=attempt - 1,
                )
                return RequestFailure(
                    request_id=request_id,
                    attempts=attempt - 1,
                    error_type="RequestCancelled",
                    status_code=None,
                    retryable=False,
                )
            self._emit(
                "request_attempt_started",
                **context,
                request_id=request_id,
                transport_attempt=attempt,
                concurrency_limit=self._gate.limit,
            )
            try:
                value = function(payload)
            except Exception as error:
                retryable = is_retryable_api_error(error)
                status = _status_code(error)
                if status in {429, 503}:
                    self._gate.throttled()
                will_retry = retryable and attempt < self.config.max_attempts
                if not retryable or attempt == self.config.max_attempts:
                    self._emit(
                        "request_attempt_failed",
                        **context,
                        request_id=request_id,
                        transport_attempt=attempt,
                        elapsed_seconds=round(
                            max(0.0, self._clock() - started), 6
                        ),
                        error_type=type(error).__name__,
                        status_code=status,
                        retryable=retryable,
                        will_retry=False,
                        concurrency_limit=self._gate.limit,
                    )
                    return RequestFailure(
                        request_id=request_id,
                        attempts=attempt,
                        error_type=type(error).__name__,
                        status_code=status,
                        retryable=retryable,
                    )
                delay = self._backoff_seconds(attempt, error)
                self._emit(
                    "request_attempt_failed",
                    **context,
                    request_id=request_id,
                    transport_attempt=attempt,
                    elapsed_seconds=round(
                        max(0.0, self._clock() - started), 6
                    ),
                    error_type=type(error).__name__,
                    status_code=status,
                    retryable=retryable,
                    will_retry=will_retry,
                    backoff_seconds=round(delay, 6),
                    concurrency_limit=self._gate.limit,
                )
            else:
                self._gate.succeeded()
                elapsed = max(0.0, self._clock() - started)
                self._emit(
                    "request_attempt_succeeded",
                    **context,
                    request_id=request_id,
                    transport_attempt=attempt,
                    elapsed_seconds=round(elapsed, 6),
                    concurrency_limit=self._gate.limit,
                )
                return RequestResult(
                    request_id=request_id,
                    value=value,
                    attempts=attempt,
                    elapsed_seconds=elapsed,
                )
            finally:
                self._gate.release()
            self._sleeper(delay)
        raise AssertionError("retry loop terminated unexpectedly")

    def execute_one(
        self,
        request_id: str,
        payload: T,
        function: Callable[[T], R],
        *,
        event_context: Mapping[str, Any] | None = None,
    ) -> RequestResult[R]:
        """Execute one logical request with this runner's shared retry gate.

        This is used by multi-stage pipelines so a transient API failure
        retries only the current physical API call, never the entire Card
        generation/audit/repair state machine.
        """

        if not isinstance(request_id, str) or not request_id:
            raise ValueError("request_id must be a non-empty string")
        outcome = self._execute(
            request_id,
            payload,
            function,
            event_context=event_context,
        )
        if isinstance(outcome, RequestFailure):
            raise RequestExecutionError(outcome)
        return outcome

    def run(
        self,
        jobs: Iterable[tuple[str, T]],
        function: Callable[[T], R],
        *,
        event_context: Mapping[str, Any] | None = None,
        on_interrupt: Callable[[], None] | None = None,
    ) -> tuple[RequestResult[R], ...]:
        """Return successful values in input order or raise aggregate failure."""

        material = tuple(jobs)
        request_ids = [request_id for request_id, _ in material]
        if any(not isinstance(request_id, str) or not request_id for request_id in request_ids):
            raise ValueError("every request_id must be a non-empty string")
        if len(request_ids) != len(set(request_ids)):
            raise ValueError("request_id values must be unique")
        if not material:
            return ()

        self._emit(
            "request_batch_started",
            **dict(event_context or {}),
            request_count=len(material),
            configured_concurrency=self.config.concurrency,
            minimum_concurrency=self.config.min_concurrency,
            maximum_transport_attempts=self.config.max_attempts,
        )

        completed: dict[str, RequestResult[R]] = {}
        failures: list[RequestFailure] = []
        executor = ThreadPoolExecutor(
            max_workers=self.config.concurrency,
            thread_name_prefix="memlens-api",
        )
        futures: dict[Future[RequestResult[R] | RequestFailure], str] = {}
        try:
            futures = {
                executor.submit(
                    self._execute,
                    request_id,
                    payload,
                    function,
                    event_context=event_context,
                ): request_id
                for request_id, payload in material
            }
            for future in as_completed(futures):
                outcome = future.result()
                if isinstance(outcome, RequestFailure):
                    failures.append(outcome)
                else:
                    completed[outcome.request_id] = outcome
        except BaseException as error:
            self.cancel()
            if on_interrupt is not None:
                try:
                    on_interrupt()
                except Exception:
                    # Cancellation propagation is best effort; the local
                    # runner still cancels and drains its own futures.
                    pass
            cancelled_pending = sum(future.cancel() for future in futures)
            try:
                self._emit(
                    "request_batch_interrupted",
                    **dict(event_context or {}),
                    request_count=len(material),
                    completed_count=len(completed),
                    cancelled_pending_count=cancelled_pending,
                    **safe_error_metadata(error),
                )
            except Exception:
                # Preserve the triggering BaseException and still drain the
                # executor if the diagnostics sink itself is unavailable.
                pass
            finally:
                # Keep the logger valid for the already-running calls while
                # they wind down. Cancellation prevents their next API call;
                # queued futures are cancelled immediately.
                executor.shutdown(wait=True, cancel_futures=True)
            raise
        else:
            executor.shutdown(wait=True)
        if failures:
            order = {request_id: index for index, request_id in enumerate(request_ids)}
            failures.sort(key=lambda item: order[item.request_id])
            self._emit(
                "request_batch_failed",
                **dict(event_context or {}),
                request_count=len(material),
                success_count=len(completed),
                failure_count=len(failures),
            )
            raise ConcurrentBatchError(failures)
        self._emit(
            "request_batch_completed",
            **dict(event_context or {}),
            request_count=len(material),
            success_count=len(completed),
            failure_count=0,
        )
        return tuple(completed[request_id] for request_id in request_ids)
