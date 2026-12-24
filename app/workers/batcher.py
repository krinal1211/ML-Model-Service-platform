"""Dynamic batching: group concurrent single-image requests into one batch inference.

`DynamicBatcher.submit(image)` is awaited by each caller (the gRPC inference
worker's `Predict` handler, M4.3) with one image. Requests wait in a pending list until
either `max_batch_size` requests are waiting or the oldest has waited
`max_wait_ms`; the collected batch then goes to `InferenceService.predict_batch`
in a worker thread (so the event loop never blocks on PyTorch), and each
caller receives its own predictions or its own error.

Design:
- One background task (the flush loop) owns all batching and runs at most one
  batch inference at a time. Requests that arrive while a batch is running
  wait in the pending list and form the next batch.
- Requests live in a plain list guarded by the single event loop thread; an
  `asyncio.Event` only signals "something changed", so a timed-out wait can
  never lose a request. One timer is used per collection window, not per
  request.
- Every caller future is always resolved: with predictions, the image's
  `InvalidImageError`, an `InferenceServiceError` for a whole-batch failure,
  or `BatcherClosedError` if the batcher shuts down before running it.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from PIL import Image

from app.core.config import Settings
from app.models.image_classification_model import BatchItemResult, ClassPrediction
from app.services.inference_service import InferenceServiceError

logger = logging.getLogger(__name__)

# Upper bounds that catch configuration mistakes (for example seconds typed as
# milliseconds) and keep one batch's memory small on an 8 GB laptop.
MAX_ALLOWED_BATCH_SIZE = 64
MAX_ALLOWED_WAIT_MS = 1000

ImageInput = Image.Image | bytes | bytearray


class BatcherClosedError(RuntimeError):
    """Raised to a caller when the batcher is closed or shut down before its request ran."""


class BatchPredictor(Protocol):
    """What the batcher needs from the inference side (satisfied by `InferenceService`)."""

    def predict_batch(self, images: Sequence[ImageInput]) -> list[BatchItemResult]:
        """Classify the images in one call; one result per image, in input order."""
        ...


@dataclass(frozen=True)
class BatcherSettings:
    """Validated dynamic-batching limits.

    `max_batch_size`: flush as soon as this many requests are waiting.
    `max_wait_ms`: flush when the oldest waiting request has waited this long.
    Raises `ValueError` at construction for values outside
    1..`MAX_ALLOWED_BATCH_SIZE` and 1..`MAX_ALLOWED_WAIT_MS`.
    """

    max_batch_size: int = 4
    max_wait_ms: int = 10

    def __post_init__(self) -> None:
        """Reject unsafe or meaningless limits with a message naming the field."""
        if not 1 <= self.max_batch_size <= MAX_ALLOWED_BATCH_SIZE:
            raise ValueError(
                f"max_batch_size must be between 1 and {MAX_ALLOWED_BATCH_SIZE}, got {self.max_batch_size}."
            )
        if not 1 <= self.max_wait_ms <= MAX_ALLOWED_WAIT_MS:
            raise ValueError(f"max_wait_ms must be between 1 and {MAX_ALLOWED_WAIT_MS}, got {self.max_wait_ms}.")

    @classmethod
    def from_settings(cls, config: Settings) -> BatcherSettings:
        """Build validated batching limits from application settings.

        Called at worker startup with `Settings` (`DYNAMIC_BATCH_MAX_SIZE`,
        `DYNAMIC_BATCH_MAX_WAIT_MS`); raises `ValueError` for invalid values.
        """
        return cls(max_batch_size=config.dynamic_batch_max_size, max_wait_ms=config.dynamic_batch_max_wait_ms)


@dataclass
class _Request:
    """One caller's image, its result future and when it arrived (loop time)."""

    image: ImageInput
    future: asyncio.Future = field(repr=False)
    enqueued_at: float


class DynamicBatcher:
    """Collect concurrent single-image requests into batches for `predict_batch`.

    Use as `async with DynamicBatcher(service, settings) as batcher:` (or call
    `start()` and `close()`), then `await batcher.submit(image)` from any number
    of concurrent tasks on the same event loop.
    """

    def __init__(
        self,
        predictor: BatchPredictor,
        settings: BatcherSettings | None = None,
        *,
        run_in_thread: Callable[..., Awaitable[Any]] = asyncio.to_thread,
    ) -> None:
        """Store the predictor and limits; nothing runs until `start()`.

        Called by the gRPC inference worker or tests with an object providing
        `predict_batch` (normally `InferenceService`) and optional
        `BatcherSettings` (defaults: 4 images, 10 ms). `run_in_thread` runs the
        synchronous inference off the event loop and is injectable for tests.
        """
        self._predictor = predictor
        self.settings = settings or BatcherSettings()
        self._run_in_thread = run_in_thread
        self._pending: list[_Request] = []
        self._wakeup = asyncio.Event()
        self._closing = False
        self._task: asyncio.Task | None = None

    async def __aenter__(self) -> DynamicBatcher:
        """Start the flush loop and return the batcher."""
        self.start()
        return self

    async def __aexit__(self, *exc_info) -> None:
        """Close the batcher, running requests that are already waiting."""
        await self.close()

    @property
    def closed(self) -> bool:
        """True once `close()` was called or the flush loop has stopped."""
        return self._closing or (self._task is not None and self._task.done())

    def start(self) -> None:
        """Start the background flush loop on the running event loop (idempotent).

        Called by `__aenter__` or the owner before the first `submit`. Raises
        `BatcherClosedError` if the batcher was already closed.
        """
        if self._closing:
            raise BatcherClosedError("Batcher is closed.")
        if self._task is None:
            self._task = asyncio.get_running_loop().create_task(self._flush_loop(), name="dynamic-batcher")

    async def submit(self, image: ImageInput) -> list[ClassPrediction]:
        """Queue one image and wait for its predictions.

        Called concurrently by request handlers with one PIL image or image
        bytes. Returns the image's ranked predictions, or raises the image's
        `InvalidImageError`, `InferenceServiceError` if its whole batch
        failed, or `BatcherClosedError` if the batcher is closed (or closes
        before running the request). Raises `RuntimeError` if `start()` was
        never called. Cancelling the caller drops the request if its batch
        has not started yet.
        """
        if self.closed:
            raise BatcherClosedError("Batcher is closed; request not accepted.")
        if self._task is None:
            raise RuntimeError("DynamicBatcher.start() must be called before submit().")
        loop = asyncio.get_running_loop()
        request = _Request(image=image, future=loop.create_future(), enqueued_at=loop.time())
        self._pending.append(request)
        self._wakeup.set()
        return await request.future

    async def close(self, timeout: float | None = None) -> None:
        """Stop accepting requests, run those already waiting, and stop the loop.

        Called by `__aexit__` or the owner at shutdown. Waiting requests are
        flushed immediately (without waiting for the batch window) in batches
        of at most `max_batch_size`. If `timeout` seconds pass first, the loop
        is cancelled and every caller still waiting gets `BatcherClosedError`
        (an inference thread that is already running cannot be stopped and
        finishes in the background). Safe to call more than once.
        """
        self._closing = True
        self._wakeup.set()
        if self._task is None:
            return
        try:
            await asyncio.wait_for(asyncio.shield(self._task), timeout)
        except TimeoutError:
            logger.warning("Dynamic batcher did not drain within %.1f s; failing waiting requests.", timeout)
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        except Exception:
            # The loop died from an unexpected error; its `finally` already
            # failed every waiting request, so shutdown only reports it.
            logger.exception("Dynamic batcher loop stopped with an error.")

    async def _flush_loop(self) -> None:
        """Background task: collect pending requests into batches and run them one at a time.

        Started by `start()`. Waits for a request, then keeps collecting until
        the batch is full or the oldest request has waited `max_wait_ms`
        (skipped once closing), takes up to `max_batch_size` requests in
        arrival order and runs them. Leftovers start the next round at once.
        On exit, for any reason, every request still waiting is failed with
        `BatcherClosedError`, so no caller is left hanging.
        """
        max_size = self.settings.max_batch_size
        max_wait = self.settings.max_wait_ms / 1000
        loop = asyncio.get_running_loop()
        try:
            while True:
                if not self._pending:
                    if self._closing:
                        return
                    self._wakeup.clear()
                    await self._wakeup.wait()
                    continue

                deadline = self._pending[0].enqueued_at + max_wait
                while len(self._pending) < max_size and not self._closing:
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        break
                    self._wakeup.clear()
                    try:
                        async with asyncio.timeout(remaining):
                            await self._wakeup.wait()
                    except TimeoutError:
                        break

                batch = self._pending[:max_size]
                del self._pending[:max_size]
                await self._run_batch(batch)
        finally:
            self._closing = True
            leftovers, self._pending = self._pending, []
            for request in leftovers:
                _fail(request, BatcherClosedError("Batcher closed before the request ran."))

    async def _run_batch(self, batch: list[_Request]) -> None:
        """Run one batch through `predict_batch` and resolve every caller in it.

        Called only by `_flush_loop`, so batches never overlap. Requests whose
        caller already went away (cancelled future) are skipped. Inference runs
        in a worker thread. Per-image results go to their own callers in
        order; a whole-batch failure (exception, or a result count that does
        not match) gives each caller its own `InferenceServiceError`. If this
        task is cancelled mid-batch (forced close), the callers get
        `BatcherClosedError`.
        """
        live = [request for request in batch if not request.future.done()]
        if not live:
            return
        # Size only: never log image bytes or request data.
        logger.info("Running batch of %d image(s).", len(live))
        try:
            results = await self._run_in_thread(self._predictor.predict_batch, [r.image for r in live])
            if len(results) != len(live):
                raise InferenceServiceError(f"predict_batch returned {len(results)} results for {len(live)} images.")
        except asyncio.CancelledError:
            for request in live:
                _fail(request, BatcherClosedError("Batcher closed while the batch was running."))
            raise
        except Exception as exc:
            logger.warning("Batch of %d image(s) failed: %r", len(live), exc)
            for request in live:
                error = InferenceServiceError("Batch image classification failed.")
                error.__cause__ = exc
                _fail(request, error)
            return

        for request, result in zip(live, results):
            if request.future.done():
                continue
            if result.ok:
                request.future.set_result(result.predictions)
            else:
                request.future.set_exception(result.error)


def _fail(request: _Request, error: BaseException) -> None:
    """Resolve a request's future with `error` unless it is already done (e.g. cancelled)."""
    if not request.future.done():
        request.future.set_exception(error)
