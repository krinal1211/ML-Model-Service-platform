"""Unit tests for the inference worker: claim/ACK rules, retries and duplicates.

No Docker needed: Redis is `FakeWorkerJobStore`, RabbitMQ deliveries are
`FakeDelivery`, and inference uses the real `InferenceService` + preprocessing
with a tiny fake network (or a scripted fake when errors are injected).
"""

import asyncio
import copy
import logging
import os
import threading
import time
from types import SimpleNamespace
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
from app.services.job_queue import (
    JobPublishFailedError,
    JobPublishUncertainError,
    JobTopologyMismatchError,
)
from app.services.job_store import ClaimOutcome, ClaimResult, JobStoreError
from app.core.config import Settings
import app.workers.inference_worker as worker_module
import app.workers.job_processor as processor_module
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


def build(
    tmp_path: Path,
    inference=None,
    *,
    with_image: bool = True,
    store: FakeWorkerJobStore | None = None,
    processor_options: dict | None = None,
    **record,
):
    """Create a processor with a fake store holding one job, plus its helpers.

    Called by tests with a temporary folder, an optional inference fake,
    an optional store (e.g. one with a real clock), optional extra
    `JobProcessor` arguments (e.g. short lease heartbeat timing) and initial
    record fields; returns (processor, store, storage, inference).
    """
    store = store or FakeWorkerJobStore()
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
        clock=lambda: NOW,
        token_factory=lambda: next(tokens),
        **{"lease_seconds": LEASE, **(processor_options or {})},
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


def test_job_held_by_live_lease_is_delayed_not_dropped(tmp_path: Path) -> None:
    """Verify a delivery for a job another worker is processing is deferred.

    Called by pytest; asserts DELAY with the 5000 ms busy delay (M3.2), no
    inference, no attempt counted, and the image kept for the lease holder.
    """
    processor, store, _storage, inference = build(
        tmp_path, status="PROCESSING", attempts=1, lease_token="other", lease_expires_at=60.0
    )

    decision = run(processor)

    assert (decision.action, decision.delay_ms) == (Action.DELAY, 5000)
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

    assert run(processor).action is Action.DELAY  # lease still valid: BUSY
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
    """Verify attempts 1 and 2 are released and delayed, attempt 3 fails the job.

    Called by pytest with an inference fake that always fails; asserts the
    M3.2 delays (5000 ms, then 15000 ms), QUEUED with `last_error` between
    attempts, and FAILED + REJECT (dead letter) + image removed after the
    third attempt.
    """
    errors = [InferenceServiceError("boom")] * 3
    processor, store, _storage, inference = build(tmp_path, ScriptedInference(errors))

    first = run(processor)
    assert (first.action, first.delay_ms) == (Action.DELAY, 5000)
    assert store.records[JOB_ID]["status"] == "QUEUED"
    assert store.records[JOB_ID]["last_error"] == "InferenceServiceError"

    second = run(processor)
    assert (second.action, second.delay_ms) == (Action.DELAY, 15000)
    assert store.records[JOB_ID]["status"] == "QUEUED"

    third = run(processor)
    record = store.records[JOB_ID]
    assert third.action is Action.REJECT
    assert (record["status"], record["error"], record["attempts"]) == ("FAILED", ERROR_ATTEMPTS_EXHAUSTED, 3)
    assert inference.calls == 3 and not image_exists(tmp_path)


def test_temporary_error_then_success_completes_on_retry(tmp_path: Path) -> None:
    """Verify a job that fails once and then succeeds ends COMPLETED on attempt 2.

    Called by pytest; asserts DELAY then ACK with stored predictions.
    """
    processor, store, _storage, _inference = build(tmp_path, ScriptedInference([RuntimeError("flaky")]))

    assert run(processor).action is Action.DELAY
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


# --- M3.2b: DELAY handling (confirmed delayed copy, then ACK) ---------------


class FakeDelayedPublisher:
    """Delayed publisher stand-in that logs into the delivery's action log."""

    def __init__(self, log: list, error: Exception | None = None) -> None:
        """Share the delivery's action log; `error` is raised instead of confirming.

        Called by DELAY tests with `delivery.actions` and an optional error.
        """
        self.log = log
        self.error = error

    async def publish_copy(self, body: bytes, message_id: str | None, delay_ms: int) -> None:
        """Log the copy's body, message_id and delay, then confirm or raise.

        Called by `handle_delivery` for a DELAY decision.
        """
        self.log.append(("publish", body, message_id, delay_ms))
        if self.error is not None:
            raise self.error


def deliver_delay(
    delay_ms: int = 15000, error: Exception | None = None, with_publisher: bool = True
) -> tuple[FakeDelivery, list[float], Action]:
    """Run `handle_delivery` with a DELAY decision and a fake delayed publisher.

    Called by DELAY tests; returns the delivery (publish/ack/nack log), the
    requested sleeps and the action `handle_delivery` reports.
    """
    delivery = FakeDelivery(make_body(), message_id=str(JOB_ID))
    sleeps: list[float] = []
    publisher = FakeDelayedPublisher(delivery.actions, error) if with_publisher else None

    async def fake_sleep(seconds: float) -> None:
        """Record a sleep instead of waiting.

        Called by `handle_delivery` before a fallback NACK.
        """
        sleeps.append(seconds)

    action = asyncio.run(
        handle_delivery(
            delivery,
            FixedProcessor(Decision(Action.DELAY, "retry later", delay_ms=delay_ms)),
            sleep=fake_sleep,
            delayed_publisher=publisher,
        )
    )
    return delivery, sleeps, action


def test_delay_acks_original_only_after_copy_is_confirmed() -> None:
    """Verify the order: confirmed copy first, then ACK, with no sleep.

    Called by pytest; asserts the copy carries the original body and
    message_id with the decision's delay, and the ACK follows it.
    """
    delivery, sleeps, action = deliver_delay(delay_ms=5000)

    assert delivery.actions == [("publish", make_body(), str(JOB_ID), 5000), ("ack", None)]
    assert sleeps == [] and action is Action.DELAY


@pytest.mark.parametrize(
    "error",
    [
        JobPublishFailedError("RabbitMQ rejected the job message."),  # Nack or unroutable return
        JobPublishUncertainError("RabbitMQ did not confirm the job message."),  # timeout / lost
        RuntimeError("unexpected publisher bug"),
    ],
    ids=["failed-or-unroutable", "uncertain", "unexpected"],
)
def test_unconfirmed_copy_never_acks_and_falls_back_to_delayed_requeue(error: Exception) -> None:
    """Verify the agreed fallback: wait the intended delay, then NACK with requeue.

    Called by pytest with each way the copy can fail; asserts no ACK, a sleep
    of 15 s (the decision's 15000 ms), a requeueing NACK and REQUEUE reported.
    """
    delivery, sleeps, action = deliver_delay(delay_ms=15000, error=error)

    assert delivery.actions == [("publish", make_body(), str(JOB_ID), 15000), ("nack", True)]
    assert sleeps == [15.0] and action is Action.REQUEUE


def test_delay_without_publisher_falls_back_to_delayed_requeue() -> None:
    """Verify a DELAY with no publisher wired never ACKs the original.

    Called by pytest; asserts the 5 s fallback NACK.
    """
    delivery, sleeps, action = deliver_delay(delay_ms=5000, with_publisher=False)

    assert delivery.actions == [("nack", True)] and sleeps == [5.0] and action is Action.REQUEUE


def test_existing_decisions_never_publish_delayed_copies() -> None:
    """Verify ACK, REJECT and REQUEUE ignore the delayed publisher (M3.2b changes nothing else).

    Called by pytest; asserts no publish for any non-DELAY decision.
    """
    for decision in (Decision(Action.ACK, "done"), Decision(Action.REJECT, "bad"), Decision(Action.REQUEUE, "r", 4.0)):
        delivery = FakeDelivery(make_body(), message_id=str(JOB_ID))

        async def no_sleep(_seconds: float) -> None:
            """Skip the requeue delay.

            Called by `handle_delivery` before a NACK.
            """

        asyncio.run(
            handle_delivery(
                delivery,
                FixedProcessor(decision),
                sleep=no_sleep,
                delayed_publisher=FakeDelayedPublisher(delivery.actions),
            )
        )
        assert not [entry for entry in delivery.actions if entry[0] == "publish"]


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
        assert processor.heartbeat_timing.lease_seconds == worker_module.settings.job_lease_seconds
        assert processor.heartbeat_timing.interval_seconds == worker_module.settings.job_lease_renew_interval_seconds
        assert processor.heartbeat_timing.max_processing_seconds == worker_module.settings.job_max_processing_seconds
        assert processor.retry_delays_ms == worker_module.settings.job_retry_delays_ms
        assert processor.busy_delay_ms == worker_module.settings.job_busy_delay_ms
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


def deliver_through_consumer(
    processor: JobProcessor,
    store: FakeWorkerJobStore,
    *,
    with_publisher: bool = False,
    publish_error: Exception | None = None,
    sleeps: list[float] | None = None,
) -> SnapshotDelivery:
    """Run one delivery end to end through `handle_delivery` without real sleeps.

    Called by ordering tests with a processor and its store, optionally with
    a delayed publisher (that snapshots Redis at publish time and confirms,
    or raises `publish_error`) and a list collecting requested sleeps;
    returns the delivery with its action log and status snapshots.
    """
    delivery = SnapshotDelivery(make_body(), store)
    publisher = SnapshotPublisher(delivery, store, publish_error) if with_publisher else None

    async def no_sleep(seconds: float) -> None:
        """Record the requeue delay instead of waiting.

        Called by `handle_delivery` before a NACK.
        """
        if sleeps is not None:
            sleeps.append(seconds)

    asyncio.run(handle_delivery(delivery, processor, sleep=no_sleep, delayed_publisher=publisher))
    return delivery


class SnapshotPublisher:
    """Delayed publisher stand-in that records the job's Redis status at publish time."""

    def __init__(self, delivery: SnapshotDelivery, store: FakeWorkerJobStore, error: Exception | None) -> None:
        """Share the delivery's logs; `error` is raised instead of confirming.

        Called by `deliver_through_consumer`.
        """
        self.delivery = delivery
        self.store = store
        self.error = error

    async def publish_copy(self, body: bytes, message_id: str | None, delay_ms: int) -> None:
        """Snapshot the Redis status, log the copy, then confirm or raise.

        Called by `handle_delivery` for a DELAY decision.
        """
        self.delivery.status_at_action.append(self.store.records[JOB_ID]["status"])
        self.delivery.actions.append(("publish", delay_ms))
        if self.error is not None:
            raise self.error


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
    """Verify attempts 1 and 2 of a temporary error are delayed, never rejected.

    Called by pytest through the consumer with a confirming delayed
    publisher; asserts a delayed copy then ACK (never a reject), with the
    job already back in QUEUED for the next attempt.
    """
    errors = [InferenceServiceError("boom")] * 2
    processor, store, _storage, _inference = build(tmp_path, ScriptedInference(errors))

    first = deliver_through_consumer(processor, store, with_publisher=True)
    second = deliver_through_consumer(processor, store, with_publisher=True)

    assert [entry[0] for entry in first.actions] == [entry[0] for entry in second.actions] == ["publish", "ack"]
    assert first.status_at_action == second.status_at_action == ["QUEUED", "QUEUED"]


# --- M3.2c: delayed retries and BUSY through delay queues --------------------


@pytest.mark.parametrize(("attempt", "expected_ms"), [(1, 5000), (2, 15000), (3, 15000), (7, 15000)])
def test_retry_delay_is_selected_per_attempt_and_capped_at_the_last(
    tmp_path: Path, attempt: int, expected_ms: int
) -> None:
    """Verify attempt 1 waits 5 s, attempt 2 15 s, and later attempts reuse 15 s.

    Called by pytest per attempt number; the cap means a larger
    `JOB_MAX_ATTEMPTS` never needs a delay queue that was not declared.
    """
    processor, _store, _storage, _inference = build(tmp_path)

    assert processor.retry_delay_for(attempt) == expected_ms


def test_empty_retry_delay_list_is_refused(tmp_path: Path) -> None:
    """Verify a processor cannot be built without any retry delay.

    Called by pytest; asserts `ValueError`.
    """
    with pytest.raises(ValueError, match="retry_delays_ms"):
        JobProcessor(
            store=FakeWorkerJobStore(),
            storage=LocalImageStorage(tmp_path),
            inference_service=ScriptedInference([]),
            max_attempts=MAX_ATTEMPTS,
            lease_seconds=LEASE,
            retry_delays_ms=(),
        )


def test_redis_is_queued_before_the_copy_is_published_and_acked(tmp_path: Path) -> None:
    """Verify the order Redis QUEUED -> confirmed 5 s copy -> ACK for attempt 1.

    Called by pytest through the consumer; asserts Redis already said QUEUED
    (lease cleared, attempt 1 counted) when the copy was published and when
    the original was ACKed.
    """
    processor, store, _storage, _inference = build(tmp_path, ScriptedInference([InferenceServiceError("boom")]))

    delivery = deliver_through_consumer(processor, store, with_publisher=True)

    assert delivery.actions == [("publish", 5000), ("ack", None)]
    assert delivery.status_at_action == ["QUEUED", "QUEUED"]
    record = store.records[JOB_ID]
    assert record["attempts"] == 1 and "lease_token" not in record and "lease_expires_at" not in record
    assert store.operations == ["claim", "release"]


def test_second_temporary_failure_uses_the_15_second_queue(tmp_path: Path) -> None:
    """Verify attempt 2 is released to QUEUED and then delayed by 15000 ms.

    Called by pytest through the consumer twice.
    """
    errors = [InferenceServiceError("boom")] * 2
    processor, store, _storage, _inference = build(tmp_path, ScriptedInference(errors))

    deliver_through_consumer(processor, store, with_publisher=True)
    second = deliver_through_consumer(processor, store, with_publisher=True)

    assert second.actions == [("publish", 15000), ("ack", None)]
    assert second.status_at_action == ["QUEUED", "QUEUED"] and store.records[JOB_ID]["attempts"] == 2


def test_busy_job_is_delayed_without_touching_redis(tmp_path: Path) -> None:
    """Verify BUSY publishes a 5 s copy and changes nothing in Redis.

    Called by pytest with another worker's live lease; asserts the record is
    identical afterwards (same attempts, same lease token and expiry, same
    status), only `claim` ran, no inference ran and the image is kept.
    """
    processor, store, _storage, inference = build(
        tmp_path, status="PROCESSING", attempts=1, lease_token="other", lease_expires_at=60.0
    )
    before = copy.deepcopy(store.records[JOB_ID])

    delivery = deliver_through_consumer(processor, store, with_publisher=True)

    assert delivery.actions == [("publish", 5000), ("ack", None)]
    assert store.records[JOB_ID] == before
    assert store.operations == ["claim"]
    assert inference.classifier.model.calls == 0 and image_exists(tmp_path)


def test_third_temporary_failure_is_failed_and_dead_lettered_not_delayed(tmp_path: Path) -> None:
    """Verify attempt 3 keeps the M3.1 path: FAILED stored, then REJECT, no copy.

    Called by pytest through the consumer three times.
    """
    errors = [InferenceServiceError("boom")] * 3
    processor, store, _storage, _inference = build(tmp_path, ScriptedInference(errors))

    deliver_through_consumer(processor, store, with_publisher=True)
    deliver_through_consumer(processor, store, with_publisher=True)
    third = deliver_through_consumer(processor, store, with_publisher=True)

    assert third.actions == [("reject", False)]
    assert third.status_at_action == ["FAILED"]
    assert store.records[JOB_ID]["error"] == ERROR_ATTEMPTS_EXHAUSTED


@pytest.mark.parametrize(
    "error",
    [JobPublishFailedError("rejected"), JobPublishUncertainError("no confirm")],
    ids=["failed", "uncertain"],
)
def test_unconfirmed_retry_copy_falls_back_and_the_job_still_completes(tmp_path: Path, error: Exception) -> None:
    """Verify the fallback with the real processor: no ACK, 5 s sleep, NACK, then retry.

    Called by pytest with each publish failure; the job is already QUEUED, so
    the requeued original is claimed as attempt 2 and completes normally.
    """
    processor, store, _storage, _inference = build(tmp_path, ScriptedInference([RuntimeError("flaky")]))
    sleeps: list[float] = []

    first = deliver_through_consumer(processor, store, with_publisher=True, publish_error=error, sleeps=sleeps)

    assert first.actions == [("publish", 5000), ("nack", True)]
    assert sleeps == [5.0] and store.records[JOB_ID]["status"] == "QUEUED"

    second = deliver_through_consumer(processor, store, with_publisher=True)
    assert second.actions == [("ack", None)]
    assert store.records[JOB_ID]["status"] == "COMPLETED" and store.records[JOB_ID]["attempts"] == 2


def test_redis_outage_still_sleeps_and_requeues_without_a_copy(tmp_path: Path) -> None:
    """Verify correction C1: Redis outages keep the sleep + NACK path, no delayed copy.

    Called by pytest with Redis failing at claim time.
    """
    processor, store, _storage, _inference = build(tmp_path)
    store.failures["claim"] = JobStoreError("down")
    sleeps: list[float] = []

    delivery = deliver_through_consumer(processor, store, with_publisher=True, sleeps=sleeps)

    assert delivery.actions == [("nack", True)] and sleeps == [5.0]


def test_delayed_copy_of_a_finished_job_is_acked_without_running(tmp_path: Path) -> None:
    """Verify a delayed copy arriving after the job completed is a harmless duplicate.

    Called by pytest with a COMPLETED record; asserts ACK, no copy, no inference.
    """
    processor, store, _storage, inference = build(tmp_path, status="COMPLETED", attempts=2)

    delivery = deliver_through_consumer(processor, store, with_publisher=True)

    assert delivery.actions == [("ack", None)]
    assert inference.classifier.model.calls == 0


def test_crash_before_ack_duplicate_is_resolved_by_the_claim(tmp_path: Path) -> None:
    """Verify crash case D: original redelivered plus the delayed copy, one result.

    Called by pytest. Attempt 1 fails and its 5 s copy is confirmed, but the
    worker "dies" before the ACK, so RabbitMQ redelivers the original at once:
    it is claimed as attempt 2 (without the backoff) and completes. The stale
    copy then arrives, finds COMPLETED and is just ACKed: inference ran twice
    in total (attempt 1 failure + attempt 2 success), never a third time.
    """
    inference = ScriptedInference([RuntimeError("flaky")])
    processor, store, _storage, _inference = build(tmp_path, inference)

    first = run(processor)  # copy confirmed; crash before ACK (ACK never sent)
    assert (first.action, first.delay_ms) == (Action.DELAY, 5000)
    redelivered = run(processor)  # original redelivered immediately
    stale_copy = run(processor)  # the 5 s copy returns later

    assert redelivered.action is Action.ACK and stale_copy.action is Action.ACK
    assert store.records[JOB_ID]["status"] == "COMPLETED" and store.records[JOB_ID]["attempts"] == 2
    assert inference.calls == 2


def test_stale_delayed_copy_can_use_an_attempt_early_documented_limitation(tmp_path: Path) -> None:
    """Document accepted limitation 8b: a stale copy can skip a backoff and use an attempt.

    Called by pytest. As above, attempt 1's copy is confirmed but the worker
    dies before the ACK; the redelivered original runs attempt 2 at once and
    fails again (job QUEUED, 15 s copy). The stale 5 s copy then claims
    attempt 3 early and fails it, so the job ends FAILED after roughly 5 s
    instead of 20 s. Nothing is lost or double-completed: exactly three
    attempts ran and the job is dead-lettered once.
    """
    errors = [InferenceServiceError("boom")] * 3
    inference = ScriptedInference(errors)
    processor, store, _storage, _inference = build(tmp_path, inference)

    run(processor)  # attempt 1: QUEUED + 5 s copy confirmed, crash before ACK
    redelivered = run(processor)  # attempt 2 without backoff: QUEUED + 15 s copy
    stale_copy = run(processor)  # stale 5 s copy claims attempt 3 early

    assert (redelivered.action, redelivered.delay_ms) == (Action.DELAY, 15000)
    assert stale_copy.action is Action.REJECT
    record = store.records[JOB_ID]
    assert (record["status"], record["attempts"]) == ("FAILED", 3) and inference.calls == 3
    late_copy = run(processor)  # the 15 s copy finally arrives: duplicate of a finished job
    assert late_copy.action is Action.ACK and inference.calls == 3


# --- M3.3c: lease heartbeat wired around inference ----------------------------

HEARTBEAT_FAST = {"lease_seconds": 1, "renew_interval_seconds": 0.05, "max_processing_seconds": 30}


class RealClockStore(FakeWorkerJobStore):
    """Fake store whose lease clock is real elapsed time, so leases really expire.

    Also records a timeline of (operation, time) for renewals and the final
    transitions, to check that renewals stop before complete/fail/release.
    """

    def __init__(self) -> None:
        """Start the real clock and an empty timeline.

        Called by heartbeat tests.
        """
        self._start = time.monotonic()
        super().__init__()
        self.timeline: list[tuple[str, float]] = []

    @property
    def now(self) -> float:
        """Return seconds since the store was created (the fake Redis clock).

        Read by the fake Lua rules for lease checks.
        """
        return time.monotonic() - self._start

    @now.setter
    def now(self, _value: float) -> None:
        """Ignore assignments (the base class sets `now = 0.0`); time is real here.

        Called by `FakeWorkerJobStore.__init__`.
        """

    async def renew_lease(self, job_id, *, token, lease_seconds):
        """Record the renewal time, then apply the fake renewal rules.

        Called by the lease heartbeat.
        """
        self.timeline.append(("renew", self.now))
        return await super().renew_lease(job_id, token=token, lease_seconds=lease_seconds)

    async def complete(self, job_id, *, token, predictions, now):
        """Record the completion time, then apply the fake rules.

        Called by `JobProcessor._complete`.
        """
        self.timeline.append(("complete", self.now))
        return await super().complete(job_id, token=token, predictions=predictions, now=now)

    async def fail(self, job_id, *, token, error, now):
        """Record the failure time, then apply the fake rules.

        Called by `JobProcessor._fail`.
        """
        self.timeline.append(("fail", self.now))
        return await super().fail(job_id, token=token, error=error, now=now)

    async def release_for_retry(self, job_id, *, token, error, now):
        """Record the release time, then apply the fake rules.

        Called by `JobProcessor._retry_or_fail`.
        """
        self.timeline.append(("release", self.now))
        return await super().release_for_retry(job_id, token=token, error=error, now=now)

    def renewals(self) -> list[float]:
        """Return the times of all renewal attempts.

        Called by tests.
        """
        return [moment for operation, moment in self.timeline if operation == "renew"]


class SlowInference:
    """Inference stand-in that blocks its worker thread, then predicts or raises."""

    def __init__(self, seconds: float = 0.0, error: Exception | None = None, gate: threading.Event | None = None) -> None:
        """Remember how long to block (or which event to wait for) and what to raise.

        Called by heartbeat tests.
        """
        self.seconds = seconds
        self.error = error
        self.gate = gate
        self.calls = 0

    def predict(self, image_bytes: bytes) -> list:
        """Block like a slow model in a worker thread, then return or raise.

        Called by `JobProcessor` through `asyncio.to_thread`.
        """
        self.calls += 1
        if self.gate is not None:
            self.gate.wait(timeout=10)
        else:
            time.sleep(self.seconds)
        if self.error is not None:
            raise self.error
        return [SimpleNamespace(label="cat", score=0.9)]


def test_heartbeat_keeps_a_long_inference_its_job_beyond_the_original_lease(tmp_path: Path) -> None:
    """Verify renewals during a 1.6 s inference with a 1 s lease, then normal completion.

    Called by pytest. While inference runs past the original 1 s lease, a
    competing claim gets BUSY (the lease was renewed). The job then
    completes on attempt 1, every renewal happened before `complete`, and no
    renewal happens after the processor returns.
    """
    store = RealClockStore()
    processor, store, _storage, _inference = build(
        tmp_path, SlowInference(1.6), store=store, processor_options=HEARTBEAT_FAST
    )

    async def scenario() -> tuple[Decision, ClaimResult]:
        """Run the processor, compete for the job mid-inference, then finish.

        Called by `asyncio.run`; returns the decision and the competing claim.
        """
        task = asyncio.create_task(processor.process(make_body()))
        await asyncio.sleep(1.3)  # past the original 1 s lease
        competing = await store.claim(
            JOB_ID, token="other", lease_seconds=1, max_attempts=MAX_ATTEMPTS, now=NOW, exhausted_error="x"
        )
        decision = await task
        await asyncio.sleep(0.3)  # any leftover heartbeat would renew now
        return decision, competing

    decision, competing = asyncio.run(scenario())

    assert competing.outcome is ClaimOutcome.BUSY
    assert decision.action is Action.ACK
    record = store.records[JOB_ID]
    assert (record["status"], record["attempts"]) == ("COMPLETED", 1)
    operations = [op for op, _ in store.timeline]  # list order = call order
    assert operations.count("renew") >= 10
    assert operations[-1] == "complete" and operations.count("complete") == 1


@pytest.mark.parametrize(
    ("error", "final", "action"),
    [(None, "complete", Action.ACK), (InvalidImageError("bad"), "fail", Action.REJECT),
     (RuntimeError("flaky"), "release", Action.DELAY)],
    ids=["complete", "fail", "release"],
)
def test_heartbeat_is_stopped_before_the_final_transition(
    tmp_path: Path, error: Exception | None, final: str, action: Action
) -> None:
    """Verify renewals happen during inference and none at or after complete/fail/release.

    Called by pytest for success, a permanent error and a temporary error;
    also checks each still produces its usual M3.1/M3.2 decision.
    """
    store = RealClockStore()
    processor, store, _storage, _inference = build(
        tmp_path, SlowInference(0.4, error), store=store, processor_options=HEARTBEAT_FAST
    )

    async def scenario() -> Decision:
        """Process the job, then wait to catch any late renewal.

        Called by `asyncio.run`; returns the decision.
        """
        decision = await processor.process(make_body())
        await asyncio.sleep(0.25)
        return decision

    decision = asyncio.run(scenario())

    operations = [op for op, _ in store.timeline]
    assert decision.action is action
    assert operations.count("renew") >= 3 and operations[-1] == final
    assert final not in operations[:-1]


def test_redis_renewal_error_does_not_stop_inference(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Verify a failed renewal is logged and retried while inference completes normally.

    Called by pytest with the first renewal raising `JobStoreError`.
    """
    store = RealClockStore()
    store.failures["renew"] = JobStoreError("down")
    processor, store, _storage, _inference = build(
        tmp_path, SlowInference(0.4), store=store, processor_options=HEARTBEAT_FAST
    )

    with caplog.at_level(logging.WARNING, logger="app.workers.lease_heartbeat"):
        decision = run(processor)

    assert decision.action is Action.ACK and store.records[JOB_ID]["status"] == "COMPLETED"
    assert any("Redis unavailable" in r.getMessage() for r in caplog.records)
    assert len(store.renewals()) >= 2


def test_lost_lease_during_inference_never_overwrites_the_new_owner(tmp_path: Path) -> None:
    """Verify a worker that loses its job mid-inference stops renewing and writes nothing.

    Called by pytest. While inference runs, the job is taken over by another
    worker (new token, attempt 2). The heartbeat gets LEASE_LOST and stops;
    afterwards `complete` is refused, the message is just ACKed, the new
    owner's PROCESSING record is untouched and the image is kept for it.
    """
    store = RealClockStore()
    processor, store, _storage, _inference = build(
        tmp_path, SlowInference(0.8), store=store, processor_options=HEARTBEAT_FAST
    )

    async def scenario() -> tuple[Decision, float]:
        """Run the processor and hand the job to another worker mid-inference.

        Called by `asyncio.run`; returns the decision and the takeover time.
        """
        task = asyncio.create_task(processor.process(make_body()))
        await asyncio.sleep(0.3)
        store.records[JOB_ID].update(lease_token="new-owner", attempts=2, lease_expires_at=store.now + 60)
        taken_at = store.now
        return await task, taken_at

    decision, taken_at = asyncio.run(scenario())

    assert decision.action is Action.ACK and decision.reason == "lease lost to another delivery"
    record = store.records[JOB_ID]
    assert (record["status"], record["lease_token"], record["attempts"]) == ("PROCESSING", "new-owner", 2)
    assert "result" not in record and image_exists(tmp_path)
    assert len([moment for moment in store.renewals() if moment > taken_at]) <= 1  # the refused one


class RecordingHeartbeat(processor_module.LeaseHeartbeat):
    """`LeaseHeartbeat` subclass that records every heartbeat the processor creates."""

    created: list[UUID] = []

    def __init__(self, store, job_id, token, timing, clock=None) -> None:
        """Record the job ID, then behave exactly like `LeaseHeartbeat`.

        Called by `JobProcessor.process` (patched in).
        """
        RecordingHeartbeat.created.append(job_id)
        super().__init__(store, job_id, token, timing, clock)


@pytest.mark.parametrize(
    ("record", "remove", "body", "expected"),
    [
        ({"status": "PROCESSING", "attempts": 1, "lease_token": "other", "lease_expires_at": 60.0}, False, None, Action.DELAY),
        ({"status": "COMPLETED", "attempts": 1}, False, None, Action.ACK),
        ({"status": "FAILED", "attempts": 1}, False, None, Action.ACK),
        ({"status": "PROCESSING", "attempts": 3, "lease_token": "x", "lease_expires_at": -1.0}, False, None, Action.REJECT),
        ({}, True, None, Action.ACK),
        ({}, False, b"not json", Action.REJECT),
    ],
    ids=["busy", "completed", "failed", "exhausted", "missing", "malformed"],
)
def test_no_heartbeat_starts_unless_the_job_was_claimed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record: dict, remove: bool, body: bytes | None, expected: Action
) -> None:
    """Verify BUSY, finished, exhausted, missing and malformed deliveries never start a heartbeat.

    Called by pytest per unclaimed case with the heartbeat class patched to
    record creations; asserts the usual decision, no heartbeat, no renewal.
    """
    RecordingHeartbeat.created = []
    monkeypatch.setattr(processor_module, "LeaseHeartbeat", RecordingHeartbeat)
    processor, store, _storage, _inference = build(tmp_path, **record)
    if remove:
        del store.records[JOB_ID]

    decision = run(processor, body)

    assert decision.action is expected
    assert RecordingHeartbeat.created == [] and "renew" not in store.operations


def test_claimed_job_starts_exactly_one_heartbeat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify the positive case: one CLAIMED delivery creates one heartbeat.

    Called by pytest with the heartbeat class patched to record creations.
    """
    RecordingHeartbeat.created = []
    monkeypatch.setattr(processor_module, "LeaseHeartbeat", RecordingHeartbeat)
    processor, _store, _storage, _inference = build(tmp_path)

    assert run(processor).action is Action.ACK
    assert RecordingHeartbeat.created == [JOB_ID]


def test_processing_cap_stops_renewal_and_lets_another_worker_take_over(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify a "hung" inference stops being renewed after the cap and can be taken over.

    Called by pytest with a 1 s lease, 1.2 s cap and a 2.6 s inference.
    Renewals stop at the cap with an ERROR; the lease then expires, a rescuing
    claim succeeds as attempt 2, and the slow worker's late result is refused.
    """
    store = RealClockStore()
    options = {"lease_seconds": 1, "renew_interval_seconds": 0.05, "max_processing_seconds": 1.2}
    processor, store, _storage, _inference = build(
        tmp_path, SlowInference(2.6), store=store, processor_options=options
    )

    async def scenario() -> tuple[Decision, ClaimResult]:
        """Run the slow job and try to rescue it after its lease ran out.

        Called by `asyncio.run`; returns the slow decision and the rescue claim.
        """
        task = asyncio.create_task(processor.process(make_body()))
        await asyncio.sleep(2.4)  # cap (1.2 s) + lease (1 s) have passed
        rescue = await store.claim(
            JOB_ID, token="rescuer", lease_seconds=30, max_attempts=MAX_ATTEMPTS, now=NOW, exhausted_error="x"
        )
        return await task, rescue

    with caplog.at_level(logging.ERROR, logger="app.workers.lease_heartbeat"):
        decision, rescue = asyncio.run(scenario())

    assert (rescue.outcome, rescue.attempts) == (ClaimOutcome.CLAIMED, 2)
    assert decision.action is Action.ACK and decision.reason == "lease lost to another delivery"
    assert store.records[JOB_ID]["lease_token"] == "rescuer"
    assert max(store.renewals()) < 1.2 + 0.2
    assert any("no longer renewing" in r.getMessage() for r in caplog.records)


def test_worker_cancellation_mid_inference_stops_heartbeat_and_writes_nothing(tmp_path: Path) -> None:
    """Verify shutdown during inference: no ACK/NACK, no Redis write, lease left to expire.

    Called by pytest. The consumer is cancelled while the (uninterruptible)
    inference thread is blocked. Asserts: CancelledError propagates, the
    delivery gets no ack/nack/reject (RabbitMQ will redeliver it), Redis
    still shows our PROCESSING attempt with no transition, renewals stop at
    once, and after the lease expires another worker can claim the job.
    The thread is then released so the event loop can shut down.
    """
    store = RealClockStore()
    gate = threading.Event()
    processor, store, _storage, _inference = build(
        tmp_path, SlowInference(gate=gate), store=store, processor_options=HEARTBEAT_FAST
    )
    delivery = FakeDelivery(make_body(), message_id=str(JOB_ID))

    async def scenario() -> tuple[int, int, ClaimResult]:
        """Cancel the consumer mid-inference, then check recovery.

        Called by `asyncio.run`; returns renewal counts and the later claim.
        """
        task = asyncio.create_task(handle_delivery(delivery, processor))
        await asyncio.sleep(0.3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        renewals_at_cancel = len(store.renewals())
        await asyncio.sleep(1.2)  # longer than the 1 s lease
        later = await store.claim(
            JOB_ID, token="next", lease_seconds=30, max_attempts=MAX_ATTEMPTS, now=NOW, exhausted_error="x"
        )
        gate.set()  # let the orphaned inference thread finish
        return renewals_at_cancel, len(store.renewals()), later

    try:
        renewals_at_cancel, renewals_after, later = asyncio.run(scenario())
    finally:
        gate.set()

    assert delivery.actions == []
    assert renewals_at_cancel >= 2 and renewals_after == renewals_at_cancel
    assert not {"complete", "fail", "release"} & {op for op, _ in store.timeline}
    assert (later.outcome, later.attempts) == (ClaimOutcome.CLAIMED, 2)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"job_lease_seconds": 30, "job_lease_renew_interval_seconds": 15}, "must be shorter than the lease"),
        ({"job_lease_seconds": 30, "job_max_processing_seconds": 30}, "must be greater than the lease"),
    ],
)
def test_invalid_lease_settings_fail_before_the_model_loads(
    monkeypatch: pytest.MonkeyPatch, overrides: dict, message: str
) -> None:
    """Verify unsafe lease settings stop the worker at startup with a clear error.

    Called by pytest per invalid combination; the classifier is patched to
    fail the test if it were constructed, proving validation comes first.
    """
    def must_not_load() -> None:
        """Fail if the model would be loaded.

        Called only if validation did not stop startup.
        """
        raise AssertionError("model loaded before lease settings were validated")

    monkeypatch.setattr(worker_module, "MobileNetV2Classifier", must_not_load)

    with pytest.raises(ValueError, match=message):
        worker_module.create_job_processor(Settings(**overrides))


def test_lease_heartbeat_defaults_are_30_10_300() -> None:
    """Verify the approved defaults JOB_LEASE_SECONDS=30, interval 10, cap 300.

    Called by pytest; skipped when the environment overrides any of them.
    """
    names = ("JOB_LEASE_SECONDS", "JOB_LEASE_RENEW_INTERVAL_SECONDS", "JOB_MAX_PROCESSING_SECONDS")
    if any(os.getenv(name) for name in names):
        pytest.skip("Lease settings are overridden in this environment.")
    fields = Settings.__dataclass_fields__

    assert (
        fields["job_lease_seconds"].default,
        fields["job_lease_renew_interval_seconds"].default,
        fields["job_max_processing_seconds"].default,
    ) == (30, 10, 300)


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
