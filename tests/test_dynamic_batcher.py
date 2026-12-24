"""Tests for the M4.2 `DynamicBatcher` (no real model is loaded).

A `FakePredictor` stands in for `InferenceService.predict_batch`: it labels
each image by its bytes, turns images starting with b"bad" into per-image
`InvalidImageError` results, records every batch, and can block, fail, sleep
or return the wrong number of results. Tests run with `asyncio.run`, like the
rest of the suite.
"""

import asyncio
import logging
import threading
import time

import pytest

from app.core.config import Settings
from app.models.image_classification_model import BatchItemResult, ClassPrediction
from app.services.image_preprocessing import InvalidImageError
from app.services.inference_service import InferenceServiceError
from app.workers.batcher import (
    MAX_ALLOWED_BATCH_SIZE,
    MAX_ALLOWED_WAIT_MS,
    BatcherClosedError,
    BatcherSettings,
    DynamicBatcher,
)


class FakePredictor:
    """Thread-safe stand-in for `InferenceService.predict_batch`.

    Records each batch (the list of images), tracks how many calls overlap,
    and supports a `gate` (blocks until set), a per-call `delay`, a `fail`
    exception and `short_by` (returns that many results too few).
    """

    def __init__(self, *, delay: float = 0.0, fail: Exception | None = None, short_by: int = 0, gate: threading.Event | None = None) -> None:
        """Configure the fake's behaviour; start with no recorded batches."""
        self.delay = delay
        self.fail = fail
        self.short_by = short_by
        self.gate = gate
        self.batches: list[list[bytes]] = []
        self.started = threading.Event()
        self._lock = threading.Lock()
        self._active = 0
        self.max_active = 0

    def predict_batch(self, images):
        """Record the batch, optionally block/sleep/fail, and return one result per image.

        Called by the batcher in a worker thread with the batch's images.
        """
        with self._lock:
            self.batches.append(list(images))
            self._active += 1
            self.max_active = max(self.max_active, self._active)
        self.started.set()
        try:
            if self.gate is not None:
                self.gate.wait(timeout=5)
            if self.delay:
                time.sleep(self.delay)
            if self.fail is not None:
                raise self.fail
            results = [self._result_for(image) for image in images]
            return results[: len(results) - self.short_by] if self.short_by else results
        finally:
            with self._lock:
                self._active -= 1

    @staticmethod
    def _result_for(image: bytes) -> BatchItemResult:
        """Return a per-image error for b"bad..." images, else a prediction labelled with the image."""
        if image.startswith(b"bad"):
            return BatchItemResult(error=InvalidImageError(f"cannot decode {image!r}"))
        return BatchItemResult(predictions=[ClassPrediction(class_id=0, label=image.decode(), score=1.0)])


def label_of(predictions: list[ClassPrediction]) -> str:
    """Return the label of the single fake prediction a caller received."""
    return predictions[0].label


async def submit_all(batcher: DynamicBatcher, images: list[bytes]) -> list:
    """Submit images as concurrent tasks (in order) and gather results or exceptions."""
    tasks = [asyncio.create_task(batcher.submit(image)) for image in images]
    return await asyncio.gather(*tasks, return_exceptions=True)


def test_single_request_is_flushed_when_the_wait_expires():
    """A lone request is not held forever: it runs after `max_wait_ms` as a batch of one."""
    predictor = FakePredictor()

    async def scenario():
        """Submit one image and measure how long it waited."""
        async with DynamicBatcher(predictor, BatcherSettings(max_batch_size=4, max_wait_ms=30)) as batcher:
            loop = asyncio.get_running_loop()
            started = loop.time()
            result = await batcher.submit(b"a")
            return result, loop.time() - started

    result, elapsed = asyncio.run(scenario())
    assert label_of(result) == "a"
    assert predictor.batches == [[b"a"]]
    assert elapsed >= 0.02


def test_full_batch_is_flushed_without_waiting_for_the_window():
    """Reaching `max_batch_size` flushes at once, long before a 1 s window ends."""
    predictor = FakePredictor()

    async def scenario():
        """Submit exactly four images concurrently and time the batch."""
        async with DynamicBatcher(predictor, BatcherSettings(max_batch_size=4, max_wait_ms=1000)) as batcher:
            started = time.perf_counter()
            results = await submit_all(batcher, [b"a", b"b", b"c", b"d"])
            return results, time.perf_counter() - started

    results, elapsed = asyncio.run(scenario())
    assert [label_of(r) for r in results] == ["a", "b", "c", "d"]
    assert predictor.batches == [[b"a", b"b", b"c", b"d"]]
    assert elapsed < 0.5


def test_many_concurrent_callers_are_split_into_ordered_batches_and_mapped_back():
    """Ten callers with max size 4 form batches 4, 4, 2 in arrival order; each gets its own result."""
    predictor = FakePredictor()
    images = [f"img-{i}".encode() for i in range(10)]

    async def scenario():
        """Submit ten images concurrently."""
        async with DynamicBatcher(predictor, BatcherSettings(max_batch_size=4, max_wait_ms=50)) as batcher:
            return await submit_all(batcher, images)

    results = asyncio.run(scenario())
    assert [label_of(r) for r in results] == [image.decode() for image in images]
    assert [len(batch) for batch in predictor.batches] == [4, 4, 2]
    assert [image for batch in predictor.batches for image in batch] == images


def test_invalid_image_fails_only_its_own_caller():
    """A per-image `InvalidImageError` goes to that caller; the others in the batch succeed."""
    predictor = FakePredictor()

    async def scenario():
        """Submit a batch with one undecodable image in the middle."""
        async with DynamicBatcher(predictor, BatcherSettings(max_batch_size=3, max_wait_ms=1000)) as batcher:
            return await submit_all(batcher, [b"ok-1", b"bad-2", b"ok-3"])

    first, second, third = asyncio.run(scenario())
    assert label_of(first) == "ok-1" and label_of(third) == "ok-3"
    assert isinstance(second, InvalidImageError)
    assert len(predictor.batches) == 1


@pytest.mark.parametrize(
    "predictor",
    [
        FakePredictor(fail=RuntimeError("model crashed")),
        FakePredictor(fail=InferenceServiceError("Batch image classification failed.")),
        FakePredictor(short_by=1),
    ],
    ids=["runtime-error", "service-error", "wrong-result-count"],
)
def test_whole_batch_failure_gives_every_caller_its_own_service_error(predictor):
    """A batch-wide failure resolves every caller with a separate `InferenceServiceError`."""
    async def scenario():
        """Submit three images into one batch that fails as a whole."""
        async with DynamicBatcher(predictor, BatcherSettings(max_batch_size=3, max_wait_ms=1000)) as batcher:
            return await submit_all(batcher, [b"a", b"b", b"c"])

    results = asyncio.run(scenario())
    assert all(isinstance(r, InferenceServiceError) for r in results)
    assert len({id(r) for r in results}) == 3
    assert all(r.__cause__ is not None for r in results)


def test_batcher_keeps_working_after_a_failed_batch():
    """One failed batch does not stop the loop; the next batch still runs."""
    predictor = FakePredictor(fail=RuntimeError("once"))

    async def scenario():
        """Fail one batch, then clear the failure and submit again."""
        async with DynamicBatcher(predictor, BatcherSettings(max_batch_size=2, max_wait_ms=10)) as batcher:
            first = await submit_all(batcher, [b"a"])
            predictor.fail = None
            second = await batcher.submit(b"b")
            return first, second

    first, second = asyncio.run(scenario())
    assert isinstance(first[0], InferenceServiceError)
    assert label_of(second) == "b"


def test_requests_arriving_during_a_flush_form_the_next_batch():
    """While a batch is running, new requests wait and become the following batch (no overlap)."""
    gate = threading.Event()
    predictor = FakePredictor(gate=gate)

    async def scenario():
        """Block the first batch, submit two more, then release the first."""
        async with DynamicBatcher(predictor, BatcherSettings(max_batch_size=4, max_wait_ms=10)) as batcher:
            first = asyncio.create_task(batcher.submit(b"first"))
            await asyncio.to_thread(predictor.started.wait, 5)
            later = [asyncio.create_task(batcher.submit(image)) for image in (b"second", b"third")]
            await asyncio.sleep(0.05)
            assert len(predictor.batches) == 1
            gate.set()
            return await first, await asyncio.gather(*later)

    first, later = asyncio.run(scenario())
    assert label_of(first) == "first"
    assert [label_of(r) for r in later] == ["second", "third"]
    assert predictor.batches == [[b"first"], [b"second", b"third"]]
    assert predictor.max_active == 1


def test_batch_inference_calls_never_overlap():
    """Only one `predict_batch` call runs at a time, even under a steady stream of requests."""
    predictor = FakePredictor(delay=0.02)
    images = [f"img-{i}".encode() for i in range(12)]

    async def scenario():
        """Submit twelve images with max size 2 so several batches are needed."""
        async with DynamicBatcher(predictor, BatcherSettings(max_batch_size=2, max_wait_ms=5)) as batcher:
            return await submit_all(batcher, images)

    results = asyncio.run(scenario())
    assert [label_of(r) for r in results] == [image.decode() for image in images]
    assert predictor.max_active == 1
    assert all(len(batch) <= 2 for batch in predictor.batches)


def test_inference_runs_off_the_event_loop():
    """The event loop keeps running other tasks while a slow batch is in progress."""
    predictor = FakePredictor(delay=0.2)

    async def scenario():
        """Count loop ticks while one slow batch runs."""
        ticks = 0

        async def ticker():
            """Tick every 10 ms until cancelled."""
            nonlocal ticks
            while True:
                await asyncio.sleep(0.01)
                ticks += 1

        async with DynamicBatcher(predictor, BatcherSettings(max_batch_size=1, max_wait_ms=1)) as batcher:
            ticking = asyncio.create_task(ticker())
            await batcher.submit(b"slow")
            ticking.cancel()
        return ticks

    assert asyncio.run(scenario()) >= 5


def test_cancelled_caller_is_dropped_before_its_batch_runs():
    """A caller cancelled while waiting is not sent to inference; others are unaffected."""
    predictor = FakePredictor()

    async def scenario():
        """Cancel one of two waiting requests before the window ends."""
        async with DynamicBatcher(predictor, BatcherSettings(max_batch_size=4, max_wait_ms=100)) as batcher:
            dropped = asyncio.create_task(batcher.submit(b"dropped"))
            kept = asyncio.create_task(batcher.submit(b"kept"))
            await asyncio.sleep(0)
            dropped.cancel()
            return await kept, dropped

    kept, dropped = asyncio.run(scenario())
    assert label_of(kept) == "kept"
    assert dropped.cancelled()
    assert predictor.batches == [[b"kept"]]


def test_close_runs_pending_requests_immediately_and_resolves_everyone():
    """Closing flushes waiting requests at once (no 1 s wait), in batches of at most max size."""
    predictor = FakePredictor()
    images = [f"img-{i}".encode() for i in range(6)]

    async def scenario():
        """Queue six requests under a long window, then close."""
        batcher = DynamicBatcher(predictor, BatcherSettings(max_batch_size=4, max_wait_ms=1000))
        batcher.start()
        tasks = [asyncio.create_task(batcher.submit(image)) for image in images]
        await asyncio.sleep(0)
        started = time.perf_counter()
        await batcher.close()
        elapsed = time.perf_counter() - started
        return await asyncio.gather(*tasks), elapsed

    results, elapsed = asyncio.run(scenario())
    assert [label_of(r) for r in results] == [image.decode() for image in images]
    assert [len(batch) for batch in predictor.batches] == [4, 2]
    assert elapsed < 0.5


def test_requests_after_close_are_refused():
    """After `close()`, `submit` raises `BatcherClosedError` and `start` cannot restart it."""
    async def scenario():
        """Close an idle batcher, then try to use it."""
        batcher = DynamicBatcher(FakePredictor())
        batcher.start()
        await batcher.close()
        assert batcher.closed
        with pytest.raises(BatcherClosedError):
            await batcher.submit(b"late")
        with pytest.raises(BatcherClosedError):
            batcher.start()
        await batcher.close()

    asyncio.run(scenario())


def test_forced_close_after_timeout_fails_every_waiting_caller():
    """If draining exceeds the close timeout, running and queued callers all get `BatcherClosedError`."""
    gate = threading.Event()
    predictor = FakePredictor(gate=gate)

    async def scenario():
        """Block a batch, queue more requests, and close with a short timeout."""
        batcher = DynamicBatcher(predictor, BatcherSettings(max_batch_size=1, max_wait_ms=1))
        batcher.start()
        tasks = [asyncio.create_task(batcher.submit(image)) for image in (b"running", b"queued-1", b"queued-2")]
        await asyncio.to_thread(predictor.started.wait, 5)
        await batcher.close(timeout=0.05)
        results = await asyncio.gather(*tasks, return_exceptions=True)
        gate.set()  # let the abandoned inference thread finish
        return results, tasks

    results, tasks = asyncio.run(scenario())
    assert all(isinstance(r, BatcherClosedError) for r in results)
    assert all(task.done() for task in tasks)
    assert predictor.batches == [[b"running"]]


def test_submit_before_start_is_a_clear_error():
    """Using the batcher without starting it fails clearly instead of hanging."""
    async def scenario():
        """Submit to a batcher that was never started."""
        with pytest.raises(RuntimeError, match="start"):
            await DynamicBatcher(FakePredictor()).submit(b"a")

    asyncio.run(scenario())


def test_default_settings_are_four_images_and_ten_milliseconds():
    """The initial defaults are 4 images and 10 ms."""
    assert BatcherSettings() == BatcherSettings(max_batch_size=4, max_wait_ms=10)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_batch_size": 0},
        {"max_batch_size": MAX_ALLOWED_BATCH_SIZE + 1},
        {"max_wait_ms": 0},
        {"max_wait_ms": -5},
        {"max_wait_ms": MAX_ALLOWED_WAIT_MS + 1},
    ],
)
def test_invalid_settings_are_rejected(kwargs):
    """Batch sizes and waits outside the allowed ranges fail at construction."""
    with pytest.raises(ValueError):
        BatcherSettings(**kwargs)


def test_settings_are_built_from_application_config():
    """`from_settings` copies `DYNAMIC_BATCH_*` values and validates them."""
    config = Settings(dynamic_batch_max_size=8, dynamic_batch_max_wait_ms=20)
    assert BatcherSettings.from_settings(config) == BatcherSettings(max_batch_size=8, max_wait_ms=20)
    with pytest.raises(ValueError):
        BatcherSettings.from_settings(Settings(dynamic_batch_max_size=100))


def test_application_config_defaults_match_batcher_defaults():
    """`DYNAMIC_BATCH_MAX_SIZE`/`DYNAMIC_BATCH_MAX_WAIT_MS` default to 4 and 10 when unset."""
    import os

    if os.getenv("DYNAMIC_BATCH_MAX_SIZE") or os.getenv("DYNAMIC_BATCH_MAX_WAIT_MS"):
        pytest.skip("dynamic batching settings are set in this environment.")
    config = Settings()
    assert (config.dynamic_batch_max_size, config.dynamic_batch_max_wait_ms) == (4, 10)


def test_each_batch_is_logged_with_its_size_but_not_its_images(caplog: pytest.LogCaptureFixture):
    """One INFO line per flushed batch states the batch size and never contains image bytes."""
    predictor = FakePredictor()

    async def scenario():
        """Run batches of 3 and 1 images."""
        async with DynamicBatcher(predictor, BatcherSettings(max_batch_size=3, max_wait_ms=5)) as batcher:
            await submit_all(batcher, [b"secret-1", b"secret-2", b"secret-3"])
            await batcher.submit(b"secret-4")

    with caplog.at_level(logging.INFO, logger="app.workers.batcher"):
        asyncio.run(scenario())
    lines = [r.getMessage() for r in caplog.records if r.name == "app.workers.batcher"]
    assert lines == ["Running batch of 3 image(s).", "Running batch of 1 image(s)."]
    assert not any("secret" in line for line in lines)
