"""Unit tests for the inference worker: claim/ACK rules, retries and duplicates.

No Docker needed: Redis is `FakeWorkerJobStore`, RabbitMQ deliveries are
`FakeDelivery`, and inference uses the real `InferenceService` + preprocessing
with a tiny fake network (or a scripted fake when errors are injected).
"""

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

import pytest
import torch
from torch import nn

from app.models.image_classification_model import MobileNetV2Classifier
from app.schemas.job import JobMessage
from app.services.image_preprocessing import InvalidImageError
from app.services.image_storage import LocalImageStorage
from app.services.inference_service import InferenceService, InferenceServiceError
from app.services.job_queue import JobTopologyMismatchError
from app.services.job_store import JobStoreError
import app.workers.inference_worker as worker_module
from app.workers.inference_worker import PREFETCH_COUNT, handle_delivery
from app.workers.job_processor import (
    ERROR_ATTEMPTS_EXHAUSTED,
    ERROR_IMAGE_INVALID,
    ERROR_IMAGE_MISSING,
    Action,
    Decision,
    JobProcessor,
)
from job_fakes import FakeDelivery, FakeWorkerJobStore, make_png_bytes

JOB_ID = UUID("3f2a6c1e-8b4d-4f0a-9c2e-1d5b7a9e0f11")
NOW = datetime(2026, 12, 22, 10, 15, tzinfo=timezone.utc)
LEASE = 120
MAX_ATTEMPTS = 3


class TinyNetwork(nn.Module):
    """Deterministic 1000-class logits so the real classifier runs without weights."""

    def __init__(self) -> None:
        """Create fixed logits and a call counter.

        Called by `build` with no input.
        """
        super().__init__()
        self.register_buffer("logits", torch.arange(1000, dtype=torch.float32))
        self.calls = 0

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        """Return the fixed logits for each image in the batch.

        Called by `MobileNetV2Classifier.predict` with a tensor batch.
        """
        self.calls += 1
        return self.logits.unsqueeze(0).expand(batch.shape[0], -1)


class ScriptedInference:
    """Fake `InferenceService` that raises scripted errors, then succeeds."""

    def __init__(self, errors: list[Exception]) -> None:
        """Hold errors to raise on successive calls and a real service for successes.

        Called by tests with a list of exceptions (one per failing attempt).
        """
        self.errors = list(errors)
        self.calls = 0
        self._real = InferenceService(MobileNetV2Classifier(model=TinyNetwork()))

    def predict(self, image_bytes: bytes):
        """Raise the next scripted error, or delegate to the real service.

        Called by `JobProcessor` in a worker thread with image bytes.
        """
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return self._real.predict(image_bytes)


def make_body(job_id: UUID = JOB_ID) -> bytes:
    """Encode a valid job message exactly as the API publishes it.

    Called by tests with an optional job ID; returns the JSON body bytes.
    """
    message = JobMessage(
        job_id=job_id, image_ref=f"{job_id}.png", content_type="image/png", submitted_at=NOW
    )
    return message.model_dump_json().encode()


def build(tmp_path: Path, inference=None, *, with_image: bool = True, **record):
    """Create a processor with a fake store holding one job, plus its helpers.

    Called by tests with a temporary folder, an optional inference fake and
    initial record fields; returns (processor, store, storage, inference).
    """
    store = FakeWorkerJobStore()
    store.add(JOB_ID, **record)
    storage = LocalImageStorage(tmp_path)
    if with_image:
        storage.save(JOB_ID, "image/png", make_png_bytes())
    inference = inference or InferenceService(MobileNetV2Classifier(model=TinyNetwork()))
    tokens = iter(f"token-{index}" for index in range(1, 100))
    processor = JobProcessor(
        store=store,
        storage=storage,
        inference_service=inference,
        max_attempts=MAX_ATTEMPTS,
        lease_seconds=LEASE,
        clock=lambda: NOW,
        token_factory=lambda: next(tokens),
    )
    return processor, store, storage, inference


def run(processor: JobProcessor, body: bytes | None = None) -> Decision:
    """Process one delivery body synchronously.

    Called by tests; returns the processor's `Decision`.
    """
    return asyncio.run(processor.process(body if body is not None else make_body()))


def image_exists(tmp_path: Path) -> bool:
    """Report whether the test job's image is still stored.

    Called by tests after processing; returns True or False.
    """
    return (tmp_path / f"{JOB_ID}.png").exists()


# --- Successful processing ---------------------------------------------------


def test_success_stores_result_before_ack_and_deletes_image(tmp_path: Path) -> None:
    """Verify the happy path: claim, real inference, COMPLETED with predictions, then ACK.

    Called by pytest; asserts the decision, persisted result, attempt count,
    that the existing classifier ran once, and that the image was removed.
    """
    processor, store, _storage, inference = build(tmp_path)

    decision = run(processor)

    record = store.records[JOB_ID]
    assert decision.action is Action.ACK
    assert record["status"] == "COMPLETED" and record["attempts"] == 1
    assert len(record["result"]) == 5
    assert all(set(item) == {"label", "score"} for item in record["result"])
    assert store.operations == ["claim", "complete"]
    assert inference.classifier.model.calls == 1
    assert not image_exists(tmp_path)


# --- Malformed messages, duplicates, expired records -------------------------


@pytest.mark.parametrize(
    "body",
    [b"not json", b"{}", make_body().replace(b'"schema_version":1', b'"schema_version":9')],
)
def test_malformed_message_is_rejected_without_touching_redis(tmp_path: Path, body: bytes) -> None:
    """Verify invalid messages are REJECTed (not requeued) and Redis is untouched.

    Called by pytest with a malformed body; asserts REJECT and no store calls.
    """
    processor, store, _storage, _inference = build(tmp_path)

    assert run(processor, body).action is Action.REJECT
    assert store.operations == []


def test_expired_record_is_acked_and_image_removed(tmp_path: Path) -> None:
    """Verify a message whose Redis record expired is dropped cleanly.

    Called by pytest; asserts ACK, no inference and no leftover image.
    """
    processor, store, _storage, inference = build(tmp_path)
    store.records.clear()

    decision = run(processor)

    assert decision.action is Action.ACK and decision.reason == "record expired or removed"
    assert inference.classifier.model.calls == 0 and not image_exists(tmp_path)


@pytest.mark.parametrize("status", ["COMPLETED", "FAILED"])
def test_duplicate_delivery_of_finished_job_is_skipped(tmp_path: Path, status: str) -> None:
    """Verify a redelivered or duplicate message for a finished job does no work.

    Called by pytest with a final status; asserts ACK, unchanged record and no
    inference.
    """
    processor, store, _storage, inference = build(tmp_path, status=status, attempts=1)

    decision = run(processor)

    assert decision.action is Action.ACK
    assert store.records[JOB_ID]["status"] == status and store.records[JOB_ID]["attempts"] == 1
    assert inference.classifier.model.calls == 0


def test_second_delivery_after_success_is_a_harmless_duplicate(tmp_path: Path) -> None:
    """Verify processing the same message twice runs inference only once.

    Called by pytest; simulates a duplicate publish and asserts one inference
    and one attempt.
    """
    processor, store, _storage, inference = build(tmp_path)

    first, second = run(processor), run(processor)

    assert (first.action, second.action) == (Action.ACK, Action.ACK)
    assert inference.classifier.model.calls == 1 and store.records[JOB_ID]["attempts"] == 1


# --- Leases and crashed workers ----------------------------------------------


def test_job_held_by_live_lease_is_requeued_not_dropped(tmp_path: Path) -> None:
    """Verify a delivery for a job another worker is processing is deferred.

    Called by pytest; asserts REQUEUE with the busy delay, no inference, no
    attempt counted, and the image kept for the lease holder.
    """
    processor, store, _storage, inference = build(
        tmp_path, status="PROCESSING", attempts=1, lease_token="other", lease_expires_at=60.0
    )

    decision = run(processor)

    assert decision.action is Action.REQUEUE and decision.delay_seconds == 5.0
    assert store.records[JOB_ID]["attempts"] == 1
    assert inference.classifier.model.calls == 0 and image_exists(tmp_path)


def test_crashed_worker_job_is_reclaimed_after_lease_expires(tmp_path: Path) -> None:
    """Verify recovery from a worker that died mid-job without ACKing.

    Called by pytest; the first claim is left unfinished (crash), the
    redelivery is deferred while the lease is valid, then claimed as attempt 2
    and completed once the lease has expired.
    """
    processor, store, _storage, _inference = build(tmp_path)
    asyncio.run(
        store.claim(JOB_ID, token="crashed", lease_seconds=LEASE, max_attempts=3, now=NOW, exhausted_error="x")
    )

    assert run(processor).action is Action.REQUEUE  # lease still valid
    store.now = LEASE + 1  # crashed worker's lease expires
    decision = run(processor)

    assert decision.action is Action.ACK
    assert store.records[JOB_ID]["status"] == "COMPLETED" and store.records[JOB_ID]["attempts"] == 2


def test_attempts_exhausted_by_crashes_fail_without_running(tmp_path: Path) -> None:
    """Verify a job that crashed workers three times is failed, not run a fourth time.

    Called by pytest with an expired third attempt; asserts REJECT (dead
    letter), FAILED with the exhaustion error, no inference and the image removed.
    """
    processor, store, _storage, inference = build(
        tmp_path, status="PROCESSING", attempts=3, lease_token="crashed", lease_expires_at=-1.0
    )

    decision = run(processor)

    record = store.records[JOB_ID]
    assert decision.action is Action.REJECT
    assert (record["status"], record["error"]) == ("FAILED", ERROR_ATTEMPTS_EXHAUSTED)
    assert inference.classifier.model.calls == 0 and not image_exists(tmp_path)


def test_lost_lease_acks_but_keeps_image_for_new_owner(tmp_path: Path) -> None:
    """Verify a slow worker whose lease was taken over does not overwrite or delete.

    Called by pytest; another worker re-claims during inference, so `complete`
    reports LEASE_LOST. Asserts ACK, the new owner's PROCESSING state intact
    and the image kept.
    """
    processor, store, _storage, _inference = build(tmp_path)
    original_complete = store.complete

    async def steal_then_complete(job_id, **kwargs):
        """Simulate another worker re-claiming just before this one finishes.

        Called by `JobProcessor` in place of `complete`; returns its outcome.
        """
        store.records[job_id]["lease_token"] = "new-owner"
        return await original_complete(job_id, **kwargs)

    store.complete = steal_then_complete

    decision = run(processor)

    assert decision.action is Action.ACK and decision.reason == "lease lost to another delivery"
    assert store.records[JOB_ID]["status"] == "PROCESSING" and image_exists(tmp_path)


# --- Permanent failures ------------------------------------------------------


def test_missing_image_fails_permanently(tmp_path: Path) -> None:
    """Verify a job whose image file is gone is FAILED immediately (no retry).

    Called by pytest; asserts REJECT (dead letter), FAILED with the public
    message, one attempt.
    """
    processor, store, _storage, _inference = build(tmp_path, with_image=False)

    decision = run(processor)

    record = store.records[JOB_ID]
    assert decision.action is Action.REJECT
    assert (record["status"], record["error"], record["attempts"]) == ("FAILED", ERROR_IMAGE_MISSING, 1)


def test_undecodable_image_fails_permanently(tmp_path: Path) -> None:
    """Verify an image the existing preprocessing rejects is FAILED, not retried.

    Called by pytest with corrupt stored bytes and the real inference service;
    asserts REJECT (dead letter), FAILED with the public message and the image removed.
    """
    processor, store, storage, _inference = build(tmp_path, with_image=False)
    (tmp_path / f"{JOB_ID}.png").write_bytes(b"corrupt")

    decision = run(processor)

    assert decision.action is Action.REJECT
    assert (store.records[JOB_ID]["status"], store.records[JOB_ID]["error"]) == ("FAILED", ERROR_IMAGE_INVALID)
    assert not image_exists(tmp_path)


# --- Temporary failures and the three-attempt limit --------------------------


def test_temporary_errors_retry_with_backoff_then_fail_on_third_attempt(tmp_path: Path) -> None:
    """Verify attempts 1 and 2 are released and requeued, attempt 3 fails the job.

    Called by pytest with an inference fake that always fails; asserts the
    growing delays (2 s, 4 s), QUEUED with `last_error` between attempts, and
    FAILED + REJECT (dead letter) + image removed after the third attempt.
    """
    errors = [InferenceServiceError("boom")] * 3
    processor, store, _storage, inference = build(tmp_path, ScriptedInference(errors))

    first = run(processor)
    assert (first.action, first.delay_seconds) == (Action.REQUEUE, 2.0)
    assert store.records[JOB_ID]["status"] == "QUEUED"
    assert store.records[JOB_ID]["last_error"] == "InferenceServiceError"

    second = run(processor)
    assert (second.action, second.delay_seconds) == (Action.REQUEUE, 4.0)

    third = run(processor)
    record = store.records[JOB_ID]
    assert third.action is Action.REJECT
    assert (record["status"], record["error"], record["attempts"]) == ("FAILED", ERROR_ATTEMPTS_EXHAUSTED, 3)
    assert inference.calls == 3 and not image_exists(tmp_path)


def test_temporary_error_then_success_completes_on_retry(tmp_path: Path) -> None:
    """Verify a job that fails once and then succeeds ends COMPLETED on attempt 2.

    Called by pytest; asserts REQUEUE then ACK with stored predictions.
    """
    processor, store, _storage, _inference = build(tmp_path, ScriptedInference([RuntimeError("flaky")]))

    assert run(processor).action is Action.REQUEUE
    decision = run(processor)

    assert decision.action is Action.ACK
    assert store.records[JOB_ID]["status"] == "COMPLETED" and store.records[JOB_ID]["attempts"] == 2


def test_invalid_image_error_is_not_retried(tmp_path: Path) -> None:
    """Verify `InvalidImageError` from inference is permanent even on attempt 1.

    Called by pytest with a scripted error; asserts one call, FAILED and REJECT.
    """
    inference = ScriptedInference([InvalidImageError("bad")])
    processor, store, _storage, _inference = build(tmp_path, inference)

    assert run(processor).action is Action.REJECT
    assert store.records[JOB_ID]["status"] == "FAILED" and inference.calls == 1


# --- Redis unavailable: never ACK without persisted state --------------------


def test_redis_down_at_claim_requeues_without_counting_attempt(tmp_path: Path) -> None:
    """Verify a Redis outage before claiming neither ACKs nor uses an attempt.

    Called by pytest; asserts REQUEUE, no inference and attempts still 0.
    """
    processor, store, _storage, inference = build(tmp_path)
    store.failures["claim"] = JobStoreError("down")

    decision = run(processor)

    assert decision.action is Action.REQUEUE and decision.reason == "Redis unavailable"
    assert store.records[JOB_ID]["attempts"] == 0 and inference.classifier.model.calls == 0


@pytest.mark.parametrize("operation", ["complete", "fail", "release"])
def test_redis_down_when_persisting_never_acks(tmp_path: Path, operation: str) -> None:
    """Verify the message is requeued, not ACKed, when the final state cannot be saved.

    Called by pytest with the failing Redis operation; arranges the path that
    reaches it and asserts REQUEUE, the job still PROCESSING and the image kept.
    """
    inference = {
        "complete": None,
        "fail": ScriptedInference([InvalidImageError("bad")]),
        "release": ScriptedInference([RuntimeError("flaky")]),
    }[operation]
    processor, store, _storage, _inference = build(tmp_path, inference)
    store.failures[operation] = JobStoreError("down")

    decision = run(processor)

    assert decision.action is Action.REQUEUE and decision.reason == "Redis unavailable"
    assert store.records[JOB_ID]["status"] == "PROCESSING" and image_exists(tmp_path)


def test_result_is_recomputed_after_redis_outage_at_completion(tmp_path: Path) -> None:
    """Verify a result lost to a Redis outage is produced again on redelivery.

    Called by pytest; the first completion fails, the lease expires, and the
    redelivery completes the job as attempt 2.
    """
    processor, store, _storage, inference = build(tmp_path)
    store.failures["complete"] = JobStoreError("down")

    assert run(processor).action is Action.REQUEUE
    store.now = LEASE + 1
    assert run(processor).action is Action.ACK

    assert store.records[JOB_ID]["status"] == "COMPLETED" and store.records[JOB_ID]["attempts"] == 2
    assert inference.classifier.model.calls == 2


# --- RabbitMQ consumer mechanics ---------------------------------------------


class FixedProcessor:
    """Processor stand-in that returns a preset decision or raises."""

    def __init__(self, decision: Decision | None = None, error: Exception | None = None) -> None:
        """Store the decision to return or the error to raise.

        Called by consumer tests.
        """
        self.decision = decision
        self.error = error

    async def process(self, body: bytes) -> Decision:
        """Return the preset decision or raise the preset error.

        Called by `handle_delivery` with the message body.
        """
        if self.error is not None:
            raise self.error
        return self.decision


def deliver(processor, sleeps: list[float]) -> FakeDelivery:
    """Run `handle_delivery` on a fake message, recording requested sleeps.

    Called by consumer tests; returns the delivery with its action log.
    """
    delivery = FakeDelivery(make_body())

    async def fake_sleep(seconds: float) -> None:
        """Record a sleep instead of waiting.

        Called by `handle_delivery` before a NACK.
        """
        sleeps.append(seconds)

    asyncio.run(handle_delivery(delivery, processor, sleep=fake_sleep))
    return delivery


@pytest.mark.parametrize(
    ("decision", "expected"),
    [
        (Decision(Action.ACK, "done"), [("ack", None)]),
        (Decision(Action.REJECT, "bad"), [("reject", False)]),
        (Decision(Action.REQUEUE, "retry", 4.0), [("nack", True)]),
    ],
)
def test_consumer_carries_out_each_decision(decision: Decision, expected: list) -> None:
    """Verify ACK, REJECT (no requeue) and delayed NACK (requeue) are applied.

    Called by pytest with a decision and expected action; asserts exactly one
    action and the delay used before a NACK.
    """
    sleeps: list[float] = []

    delivery = deliver(FixedProcessor(decision), sleeps)

    assert delivery.actions == expected
    assert sleeps == ([4.0] if decision.action is Action.REQUEUE else [])


def test_unexpected_processor_error_requeues_and_never_acks() -> None:
    """Verify a bug in processing cannot cause a job to be acknowledged and lost.

    Called by pytest; asserts a delayed NACK with requeue and no ACK.
    """
    sleeps: list[float] = []

    delivery = deliver(FixedProcessor(error=RuntimeError("bug")), sleeps)

    assert delivery.actions == [("nack", True)] and sleeps == [worker_module.RECONNECT_DELAY_SECONDS]


def test_worker_uses_prefetch_one() -> None:
    """Verify each worker holds at most one unacknowledged job.

    Called by pytest; asserts the prefetch constant passed to `set_qos`.
    """
    assert PREFETCH_COUNT == 1


def test_create_job_processor_reuses_existing_classifier(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify the worker builds the existing InferenceService/classifier and settings.

    Called by pytest with monkeypatch; replaces MobileNetV2 construction with a
    tiny network (no weight download) and asserts the wiring and limits.
    """
    monkeypatch.setattr(
        worker_module, "MobileNetV2Classifier", lambda: MobileNetV2Classifier(model=TinyNetwork())
    )

    processor, store = worker_module.create_job_processor(worker_module.settings)
    try:
        assert isinstance(processor.inference_service, InferenceService)
        assert processor.max_attempts == worker_module.settings.job_max_attempts
        assert processor.lease_seconds == worker_module.settings.job_lease_seconds
        assert processor.storage.root == worker_module.settings.image_storage_dir
    finally:
        asyncio.run(store.close())


# --- M3.1: dead-letter routing of permanent failures --------------------------


class SnapshotDelivery(FakeDelivery):
    """Fake delivery that records the job's Redis status at the moment of each action."""

    def __init__(self, body: bytes, store: FakeWorkerJobStore) -> None:
        """Hold the body, the fake store to inspect, and an empty snapshot list.

        Called by ordering tests with a message body and the processor's store.
        """
        super().__init__(body)
        self.store = store
        self.status_at_action: list[str] = []

    async def ack(self) -> None:
        """Record the stored status, then the ACK.

        Called by `handle_delivery`.
        """
        self.status_at_action.append(self.store.records[JOB_ID]["status"])
        await super().ack()

    async def nack(self, requeue: bool = True) -> None:
        """Record the stored status, then the NACK.

        Called by `handle_delivery`.
        """
        self.status_at_action.append(self.store.records[JOB_ID]["status"])
        await super().nack(requeue)

    async def reject(self, requeue: bool = False) -> None:
        """Record the stored status, then the REJECT.

        Called by `handle_delivery`.
        """
        self.status_at_action.append(self.store.records[JOB_ID]["status"])
        await super().reject(requeue)


def deliver_through_consumer(processor: JobProcessor, store: FakeWorkerJobStore) -> SnapshotDelivery:
    """Run one delivery end to end through `handle_delivery` without real sleeps.

    Called by ordering tests with a processor and its store; returns the
    delivery with its action log and status snapshots.
    """
    delivery = SnapshotDelivery(make_body(), store)

    async def no_sleep(_seconds: float) -> None:
        """Skip the requeue delay.

        Called by `handle_delivery` before a NACK.
        """

    asyncio.run(handle_delivery(delivery, processor, sleep=no_sleep))
    return delivery


def test_failed_state_is_persisted_before_message_is_dead_lettered(tmp_path: Path) -> None:
    """Verify a permanent failure is stored as FAILED before RabbitMQ sees the REJECT.

    Called by pytest with a missing image; asserts exactly one
    reject(requeue=False) and that Redis already said FAILED at that moment.
    """
    processor, store, _storage, _inference = build(tmp_path, with_image=False)

    delivery = deliver_through_consumer(processor, store)

    assert delivery.actions == [("reject", False)]
    assert delivery.status_at_action == ["FAILED"]


def test_redis_down_while_failing_requeues_and_never_dead_letters(tmp_path: Path) -> None:
    """Verify a failure that cannot be stored is requeued, not sent to the DLQ.

    Called by pytest with a missing image and a Redis error on `fail`; asserts
    a NACK with requeue, no reject, and the job still PROCESSING.
    """
    processor, store, _storage, _inference = build(tmp_path, with_image=False)
    store.failures["fail"] = JobStoreError("down")

    delivery = deliver_through_consumer(processor, store)

    assert delivery.actions == [("nack", True)]
    assert store.records[JOB_ID]["status"] == "PROCESSING"


def test_successful_job_is_acked_not_dead_lettered(tmp_path: Path) -> None:
    """Verify the normal success path still ends in a plain ACK after COMPLETED.

    Called by pytest; asserts one ACK and COMPLETED stored before it.
    """
    processor, store, _storage, _inference = build(tmp_path)

    delivery = deliver_through_consumer(processor, store)

    assert delivery.actions == [("ack", None)]
    assert delivery.status_at_action == ["COMPLETED"]


@pytest.mark.parametrize("status", ["COMPLETED", "FAILED"])
def test_duplicate_of_finished_job_is_acked_not_dead_lettered(tmp_path: Path, status: str) -> None:
    """Verify a duplicate delivery of a finished job (even a FAILED one) is only ACKed.

    Called by pytest with each terminal status; asserts one ACK and no reject,
    so the DLQ receives each failed job at most once.
    """
    processor, store, _storage, _inference = build(tmp_path, status=status, attempts=1)

    delivery = deliver_through_consumer(processor, store)

    assert delivery.actions == [("ack", None)]


def test_failure_after_another_delivery_finished_is_acked(tmp_path: Path) -> None:
    """Verify a permanent failure that loses the race to a finished job is ACKed.

    Called by pytest; another delivery completes the job just before this one
    stores FAILED, so `fail` reports ALREADY_FINISHED. Asserts ACK (not REJECT)
    and the COMPLETED result untouched.
    """
    processor, store, _storage, _inference = build(tmp_path, with_image=False)
    original_fail = store.fail

    async def finished_elsewhere_then_fail(job_id, **kwargs):
        """Simulate another delivery finishing the job first.

        Called by `JobProcessor` in place of `fail`; returns its outcome.
        """
        store.records[job_id]["status"] = "COMPLETED"
        return await original_fail(job_id, **kwargs)

    store.fail = finished_elsewhere_then_fail

    decision = run(processor)

    assert decision.action is Action.ACK
    assert store.records[JOB_ID]["status"] == "COMPLETED"


def test_failure_after_lease_lost_is_acked_not_dead_lettered(tmp_path: Path) -> None:
    """Verify a worker whose lease was taken over never dead-letters the job.

    Called by pytest; another worker re-claims before `fail`, so it reports
    LEASE_LOST. Asserts ACK and the new owner's PROCESSING state intact.
    """
    processor, store, _storage, _inference = build(tmp_path, with_image=False)
    original_fail = store.fail

    async def steal_then_fail(job_id, **kwargs):
        """Simulate another worker re-claiming just before this one fails the job.

        Called by `JobProcessor` in place of `fail`; returns its outcome.
        """
        store.records[job_id]["lease_token"] = "new-owner"
        return await original_fail(job_id, **kwargs)

    store.fail = steal_then_fail

    decision = run(processor)

    assert decision.action is Action.ACK and decision.reason == "lease lost to another delivery"
    assert store.records[JOB_ID]["status"] == "PROCESSING"


def test_temporary_failures_are_never_dead_lettered(tmp_path: Path) -> None:
    """Verify attempts 1 and 2 of a temporary error keep the M2 requeue behaviour.

    Called by pytest through the consumer; asserts NACK with requeue (never a
    reject) and the job back in QUEUED for the next attempt.
    """
    errors = [InferenceServiceError("boom")] * 2
    processor, store, _storage, _inference = build(tmp_path, ScriptedInference(errors))

    first = deliver_through_consumer(processor, store)
    second = deliver_through_consumer(processor, store)

    assert first.actions == second.actions == [("nack", True)]
    assert first.status_at_action == second.status_at_action == ["QUEUED"]


class ClosableStore:
    """Minimal store stand-in whose `close` is observable."""

    def __init__(self) -> None:
        """Start not closed.

        Called by `test_run_worker_reports_topology_mismatch_and_keeps_retrying`.
        """
        self.closed = False

    async def close(self) -> None:
        """Mark the store closed.

        Called by `run_worker` on exit.
        """
        self.closed = True


def test_run_worker_reports_topology_mismatch_and_keeps_retrying(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify an incompatible existing queue is logged with the migration command.

    Called by pytest; the first `consume` raises `JobTopologyMismatchError`,
    the second stops the loop. Asserts an ERROR log naming the queue and the
    `--if-empty` delete command, a retry (second consume), and Redis closed.
    """
    store = ClosableStore()
    calls: list[int] = []

    async def fake_consume(_config, _processor) -> None:
        """Fail with a mismatch first, then stop the worker loop.

        Called by `run_worker` in place of the RabbitMQ consumer.
        """
        calls.append(1)
        if len(calls) == 1:
            raise JobTopologyMismatchError(
                "queue", "ml.jobs.image_classification", "PRECONDITION_FAILED - inequivalent arg"
            )
        raise asyncio.CancelledError

    monkeypatch.setattr(worker_module, "create_job_processor", lambda _config: (FixedProcessor(), store))
    monkeypatch.setattr(worker_module, "consume", fake_consume)
    monkeypatch.setattr(worker_module, "RECONNECT_DELAY_SECONDS", 0)

    with caplog.at_level("ERROR", logger=worker_module.__name__):
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(worker_module.run_worker(worker_module.settings))

    errors = [record.getMessage() for record in caplog.records if record.levelname == "ERROR"]
    assert len(errors) == 1
    assert "ml.jobs.image_classification" in errors[0]
    assert "rabbitmqctl delete_queue ml.jobs.image_classification --if-empty" in errors[0]
    assert len(calls) == 2 and store.closed
