"""Tests for the torch-free classification seam used by `JobProcessor` (M4.5a).

Covers the moved `InvalidImageError` and `utc_now` (same objects as before),
`LocalClassifier` (thread, pass-through, cancellation), the new
`classifier=`/`inference_service=` arguments of `JobProcessor`, an async
classifier on the success, permanent and temporary paths, and a fresh-process
check that importing `app.workers.job_processor` loads no ML or web stack.

No Docker or model weights are needed: Redis is `FakeWorkerJobStore` and the
classifiers are small fakes.
"""

import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from uuid import UUID

import pytest

import app.core.clock as clock_module
import app.services.image_errors as image_errors_module
import app.services.image_preprocessing as preprocessing_module
import app.services.job_service as job_service_module
from app.schemas.job import JobMessage
from app.services.classifier import LocalClassifier
from app.services.image_storage import LocalImageStorage
from app.workers.job_processor import ERROR_IMAGE_INVALID, Action, JobProcessor
from job_fakes import FakeWorkerJobStore, make_png_bytes

PROJECT_ROOT = Path(__file__).resolve().parents[1]
JOB_ID = UUID("6d0c9a52-1e47-4b3f-8f61-2a9c4e7b0d33")
NOW = datetime(2026, 12, 24, 9, 0, tzinfo=timezone.utc)
LEASE = 120
MAX_ATTEMPTS = 3


@dataclass(frozen=True)
class Scored:
    """A minimal `LabeledScore` (label and score only, no class_id)."""

    label: str
    score: float


class FakeAsyncClassifier:
    """Async `Classifier` fake that records calls and returns or raises a scripted outcome."""

    def __init__(self, outcome) -> None:
        """Store the result to return, or the exception to raise, on every call.

        Called by tests with a list of `Scored` items or an exception instance.
        """
        self.outcome = outcome
        self.calls: list[tuple[bytes, UUID]] = []

    async def classify(self, image_bytes: bytes, *, job_id: UUID):
        """Record the call, then return or raise the scripted outcome.

        Called by `JobProcessor.process` with the stored image bytes and job ID.
        """
        self.calls.append((image_bytes, job_id))
        await asyncio.sleep(0)
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


class RecordingPredictor:
    """Blocking predictor fake that records the thread it ran on."""

    def __init__(self, outcome) -> None:
        """Store the result to return, or the exception to raise.

        Called by `LocalClassifier` tests with a result list or an exception.
        """
        self.outcome = outcome
        self.thread_ids: list[int] = []

    def predict(self, image: bytes):
        """Record the current thread, then return or raise the outcome.

        Called by `LocalClassifier.classify` inside `asyncio.to_thread`.
        """
        self.thread_ids.append(threading.get_ident())
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


def make_body() -> bytes:
    """Encode the test job's message exactly as the API publishes it.

    Called by the processor tests; returns the JSON body bytes.
    """
    message = JobMessage(job_id=JOB_ID, image_ref=f"{JOB_ID}.png", content_type="image/png", submitted_at=NOW)
    return message.model_dump_json().encode()


def build_processor(tmp_path: Path, classifier) -> tuple[JobProcessor, FakeWorkerJobStore, bytes]:
    """Create a `JobProcessor` with an async classifier, a fake store and one stored image.

    Called by the processor tests; returns (processor, store, image bytes).
    """
    store = FakeWorkerJobStore()
    store.add(JOB_ID)
    storage = LocalImageStorage(tmp_path)
    image = make_png_bytes()
    storage.save(JOB_ID, "image/png", image)
    tokens = iter(f"token-{index}" for index in range(1, 100))
    processor = JobProcessor(
        store=store,
        storage=storage,
        classifier=classifier,
        max_attempts=MAX_ATTEMPTS,
        lease_seconds=LEASE,
        clock=lambda: NOW,
        token_factory=lambda: next(tokens),
    )
    return processor, store, image


# --- Moved helpers keep their identity -------------------------------------


def test_invalid_image_error_is_the_same_class_from_both_modules() -> None:
    """The re-export from `image_preprocessing` is the class defined in `image_errors`."""
    assert preprocessing_module.InvalidImageError is image_errors_module.InvalidImageError
    assert issubclass(image_errors_module.InvalidImageError, ValueError)
    assert image_errors_module.InvalidImageError.__name__ == "InvalidImageError"
    with pytest.raises(preprocessing_module.InvalidImageError):
        raise image_errors_module.InvalidImageError("bad image")


def test_utc_now_is_the_same_function_and_returns_aware_utc() -> None:
    """`job_service.utc_now` is `clock.utc_now`, and it returns the current UTC time."""
    assert job_service_module.utc_now is clock_module.utc_now
    before = datetime.now(timezone.utc)
    value = clock_module.utc_now()
    after = datetime.now(timezone.utc)
    assert value.tzinfo is not None and value.utcoffset() == timedelta(0)
    assert before <= value <= after


def test_default_clocks_still_use_utc_now() -> None:
    """`JobService` and `JobProcessor` keep `utc_now` as their default clock."""
    service_default = inspect.signature(job_service_module.JobService.__init__).parameters["clock"].default
    processor_default = inspect.signature(JobProcessor.__init__).parameters["clock"].default
    assert service_default is clock_module.utc_now
    assert processor_default is clock_module.utc_now


# --- LocalClassifier --------------------------------------------------------


def test_local_classifier_runs_predict_in_a_worker_thread_and_returns_its_result() -> None:
    """`classify` calls `predict` off the event-loop thread and returns the same object."""
    result = [Scored("cat", 0.9)]
    predictor = RecordingPredictor(result)

    async def scenario():
        """Classify once and return the event-loop thread ID and the result."""
        loop_thread = threading.get_ident()
        returned = await LocalClassifier(predictor).classify(b"image", job_id=JOB_ID)
        return loop_thread, returned

    loop_thread, returned = asyncio.run(scenario())
    assert returned is result
    assert len(predictor.thread_ids) == 1 and predictor.thread_ids[0] != loop_thread


@pytest.mark.parametrize(
    "error", [image_errors_module.InvalidImageError("undecodable"), RuntimeError("boom")]
)
def test_local_classifier_passes_exceptions_through_unchanged(error: Exception) -> None:
    """The predictor's exception reaches the caller as the same instance."""
    classifier = LocalClassifier(RecordingPredictor(error))
    with pytest.raises(type(error)) as caught:
        asyncio.run(classifier.classify(b"image", job_id=JOB_ID))
    assert caught.value is error


def test_local_classifier_cancellation_leaves_the_thread_to_finish() -> None:
    """Cancelling `classify` raises `CancelledError`; the blocked thread still completes."""
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    class BlockingPredictor:
        """Predictor that blocks until the test releases it."""

        def predict(self, image: bytes):
            """Signal start, wait for release, then signal finish.

            Called by `LocalClassifier.classify` in a worker thread.
            """
            started.set()
            release.wait(5)
            finished.set()
            return [Scored("late", 0.5)]

    async def scenario():
        """Start classify, cancel it while the thread blocks, then release the thread."""
        task = asyncio.create_task(LocalClassifier(BlockingPredictor()).classify(b"x", job_id=JOB_ID))
        await asyncio.to_thread(started.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not finished.is_set()
        release.set()
        await asyncio.to_thread(finished.wait, 5)

    asyncio.run(scenario())
    assert finished.is_set()


# --- JobProcessor arguments -------------------------------------------------


@pytest.mark.parametrize("given", ["both", "neither"])
def test_processor_requires_exactly_one_classifier_argument(tmp_path: Path, given: str) -> None:
    """Passing both or neither of `classifier=`/`inference_service=` raises `ValueError`."""
    options = (
        {"classifier": FakeAsyncClassifier([]), "inference_service": RecordingPredictor([])}
        if given == "both"
        else {}
    )
    with pytest.raises(ValueError, match="exactly one"):
        JobProcessor(
            store=FakeWorkerJobStore(),
            storage=LocalImageStorage(tmp_path),
            max_attempts=MAX_ATTEMPTS,
            lease_seconds=LEASE,
            **options,
        )


def test_legacy_inference_service_is_wrapped_and_kept(tmp_path: Path) -> None:
    """`inference_service=` is kept on the processor and wrapped in a `LocalClassifier`."""
    predictor = RecordingPredictor([])
    processor = JobProcessor(
        store=FakeWorkerJobStore(),
        storage=LocalImageStorage(tmp_path),
        inference_service=predictor,
        max_attempts=MAX_ATTEMPTS,
        lease_seconds=LEASE,
    )
    assert processor.inference_service is predictor
    assert isinstance(processor.classifier, LocalClassifier)
    assert processor.classifier.predictor is predictor


def test_classifier_argument_is_used_directly(tmp_path: Path) -> None:
    """`classifier=` is stored as-is and `inference_service` stays None."""
    classifier = FakeAsyncClassifier([])
    processor, _store, _image = build_processor(tmp_path, classifier)
    assert processor.classifier is classifier
    assert processor.inference_service is None


# --- JobProcessor with an async classifier ---------------------------------


def test_async_classifier_success_completes_and_acks(tmp_path: Path) -> None:
    """A successful classify stores COMPLETED with its predictions, deletes the image, and ACKs."""
    classifier = FakeAsyncClassifier([Scored("cat", 0.75), Scored("dog", 0.25)])
    processor, store, image = build_processor(tmp_path, classifier)

    decision = asyncio.run(processor.process(make_body()))

    assert decision.action is Action.ACK
    assert classifier.calls == [(image, JOB_ID)]
    record = store.records[JOB_ID]
    assert record["status"] == "COMPLETED" and record["attempts"] == 1
    assert record["result"] == [{"label": "cat", "score": 0.75}, {"label": "dog", "score": 0.25}]
    assert store.operations == ["claim", "complete"]
    assert not (tmp_path / f"{JOB_ID}.png").exists()


def test_async_classifier_invalid_image_fails_permanently(tmp_path: Path) -> None:
    """`InvalidImageError` from the classifier stores FAILED and returns REJECT (DLQ)."""
    classifier = FakeAsyncClassifier(image_errors_module.InvalidImageError("undecodable"))
    processor, store, _image = build_processor(tmp_path, classifier)

    decision = asyncio.run(processor.process(make_body()))

    assert decision.action is Action.REJECT
    record = store.records[JOB_ID]
    assert record["status"] == "FAILED" and record["error"] == ERROR_IMAGE_INVALID
    assert store.operations == ["claim", "fail"]
    assert not (tmp_path / f"{JOB_ID}.png").exists()


def test_async_classifier_temporary_error_releases_and_delays(tmp_path: Path) -> None:
    """Any other classifier error sets QUEUED (attempt counted) and returns DELAY 5000 ms."""
    classifier = FakeAsyncClassifier(ConnectionError("worker unreachable"))
    processor, store, _image = build_processor(tmp_path, classifier)

    decision = asyncio.run(processor.process(make_body()))

    assert decision.action is Action.DELAY and decision.delay_ms == 5000
    record = store.records[JOB_ID]
    assert record["status"] == "QUEUED" and record["attempts"] == 1
    assert record["last_error"] == "ConnectionError"
    assert store.operations == ["claim", "release"]
    assert (tmp_path / f"{JOB_ID}.png").exists()


def test_cancellation_during_async_classify_writes_nothing(tmp_path: Path) -> None:
    """Cancelling `process` mid-classify propagates `CancelledError`; Redis keeps only the claim."""
    entered = asyncio.Event()

    class HangingClassifier:
        """Async classifier that never returns until cancelled."""

        async def classify(self, image_bytes: bytes, *, job_id: UUID):
            """Signal entry, then wait forever.

            Called by `JobProcessor.process`; only ends by cancellation.
            """
            entered.set()
            await asyncio.Event().wait()

    async def scenario(processor: JobProcessor):
        """Start processing, cancel it inside classify, and expect `CancelledError`."""
        task = asyncio.create_task(processor.process(make_body()))
        await asyncio.wait_for(entered.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    processor, store, _image = build_processor(tmp_path, HangingClassifier())
    asyncio.run(scenario(processor))
    assert store.operations == ["claim"]
    assert store.records[JOB_ID]["status"] == "PROCESSING"
    assert (tmp_path / f"{JOB_ID}.png").exists()


# --- Import weight ----------------------------------------------------------


def test_importing_job_processor_loads_no_ml_or_web_stack() -> None:
    """In a fresh process, `import app.workers.job_processor` loads no torch, torchvision, PIL or fastapi."""
    code = (
        "import json, sys\n"
        "import app.workers.job_processor\n"
        "import app.services.classifier, app.services.image_errors, app.core.clock\n"
        "heavy = ['torch', 'torchvision', 'PIL', 'fastapi']\n"
        "print(json.dumps([m for m in heavy if m in sys.modules]))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) == []
