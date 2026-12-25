"""Per-message decision logic for the inference worker, independent of RabbitMQ.

`JobProcessor.process` takes one raw message body and returns a `Decision`
(ACK, DELAY via a delay queue, REQUEUE after a sleep, or REJECT). The
RabbitMQ consumer in
`inference_worker.py` only carries that decision out, so every rule here can be
unit-tested with fakes.

Safety rule: ACK or REJECT is returned only after the job's final state is
persisted in Redis, or Redis shows there is nothing left for this message to
do. REJECT (no requeue) sends the message to the dead-letter queue: it is used
for malformed messages and for permanent failures once FAILED is stored.
Completed and duplicate deliveries are ACKed. Temporary errors (after Redis
is set back to QUEUED) and jobs whose lease another worker holds (Redis left
untouched) are DELAYed: retried through a RabbitMQ delay queue (5 s, then
15 s by default). Only Redis outages and unknown states still sleep + requeue.

While a claimed job's image is read and inference runs, a `LeaseHeartbeat`
renews the job's Redis lease (M3.3), so a slow inference keeps its job; the
heartbeat is fully stopped before the job is completed, failed or released.

Inference goes through the async `Classifier` protocol (M4.5a): the RabbitMQ
worker passes its in-process `InferenceService`, which is wrapped in a
`LocalClassifier`; a scheduler can pass a remote classifier instead. A
classifier that implements `PreClaimClassifier` (the remote one, M4.5d2)
reserves worker capacity *before* the job is claimed: with no free worker the
message is DELAYed without touching Redis (no attempt counted), and the
reservation is released on every outcome. This module imports no PyTorch,
torchvision, PIL or FastAPI.

Metrics (M4 monitoring): `ml_job_end_to_end_seconds` is observed once per
job, when this delivery's `complete` returns OK, i.e. Redis confirms that
this lease holder moved the job to COMPLETED. The Lua guard lets that happen
only once per job, so duplicate, recovered or late deliveries (which get
FINISHED, ALREADY_FINISHED or LEASE_LOST) never record it again. The time is
measured from the message's `submitted_at` to the `now` stored with the
result; recording happens before the Decision is returned, so ACK ordering
is unchanged.
"""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
import logging
from typing import Protocol
from uuid import UUID, uuid4

from pydantic import ValidationError

from app.schemas.job import JobMessage
from app.schemas.prediction import PredictionItem
from app.core.clock import utc_now
from app.core.metrics import JOB_END_TO_END_SECONDS
from app.services.classifier import Classifier, LocalClassifier, PreClaimClassifier, SyncPredictor
from app.services.image_errors import InvalidImageError
from app.services.image_storage import (
    ImageNotFoundError,
    ImageStorageError,
    InvalidImageRefError,
    LocalImageStorage,
)
from app.services.job_store import (
    ClaimOutcome,
    ClaimResult,
    JobStoreError,
    RenewResult,
    TransitionOutcome,
)
from app.services.worker_registry import WorkerRegistryUnavailableError
from app.workers.lease_heartbeat import HeartbeatTiming, LeaseHeartbeat

logger = logging.getLogger(__name__)

# Public error messages stored on FAILED jobs (details stay in worker logs).
ERROR_IMAGE_MISSING = "Job image is no longer available."
ERROR_IMAGE_INVALID = "Uploaded image could not be decoded."
ERROR_ATTEMPTS_EXHAUSTED = "Job failed after the maximum number of attempts."


class Action(StrEnum):
    """What the consumer must do with the RabbitMQ message."""

    ACK = "ACK"  # Done: remove the message from the queue.
    REQUEUE = "REQUEUE"  # Wait `delay_seconds`, then NACK with requeue=True.
    REJECT = "REJECT"  # Reject without requeue -> dead-letter queue (malformed or FAILED).
    # Publish a confirmed copy to the `delay_ms` delay queue, then ACK; if the
    # publish fails, wait `delay_ms` and NACK with requeue=True instead.
    DELAY = "DELAY"


@dataclass(frozen=True)
class Decision:
    """The processor's verdict for one delivery, with a reason for logs.

    `delay_seconds` is the wait before a REQUEUE; `delay_ms` selects the delay
    queue for a DELAY.
    """

    action: Action
    reason: str
    delay_seconds: float = 0.0
    delay_ms: int = 0


class WorkerJobStore(Protocol):
    """The Redis operations the worker needs (real `JobStore` or a test fake)."""

    async def claim(
        self,
        job_id: UUID,
        *,
        token: str,
        lease_seconds: int,
        max_attempts: int,
        now: datetime,
        exhausted_error: str,
    ) -> ClaimResult:
        """Atomically claim one attempt, or report why it cannot be claimed."""

    async def complete(
        self, job_id: UUID, *, token: str, predictions: list[PredictionItem], now: datetime
    ) -> TransitionOutcome:
        """Persist predictions and mark the job COMPLETED."""

    async def fail(self, job_id: UUID, *, token: str, error: str, now: datetime) -> TransitionOutcome:
        """Mark the job FAILED with a public error message."""

    async def release_for_retry(
        self, job_id: UUID, *, token: str, error: str, now: datetime
    ) -> TransitionOutcome:
        """Return the job to QUEUED so a later delivery can retry it."""

    async def renew_lease(self, job_id: UUID, *, token: str, lease_seconds: int) -> RenewResult:
        """Extend this worker's lease on a PROCESSING job, if it still owns it."""


class JobProcessor:
    """Turn one job message into a persisted result and an ACK/NACK decision."""

    def __init__(
        self,
        *,
        store: WorkerJobStore,
        storage: LocalImageStorage,
        classifier: Classifier | None = None,
        inference_service: SyncPredictor | None = None,
        max_attempts: int,
        lease_seconds: int,
        retry_delays_ms: tuple[int, ...] = (5000, 15000),
        busy_delay_ms: int = 5000,
        renew_interval_seconds: float = 10.0,
        max_processing_seconds: float = 300.0,
        store_unavailable_delay_seconds: float = 5.0,
        clock: Callable[[], datetime] = utc_now,
        token_factory: Callable[[], str] = lambda: uuid4().hex,
    ) -> None:
        """Wire the worker's collaborators and retry timing.

        Called by the worker entry point (or tests with fakes). Exactly one
        of `classifier` (an async `Classifier`, e.g. a remote one) or the
        legacy `inference_service` (a blocking predictor such as
        `InferenceService`, wrapped in a `LocalClassifier`) must be given;
        `self.inference_service` keeps the legacy object (None otherwise).
        `retry_delays_ms` lists the delay after each failed attempt (attempt 1
        uses the first entry, attempt 2 the second, later attempts the last);
        each must have a declared delay queue. `busy_delay_ms` is used when
        another worker holds the lease. `lease_seconds`,
        `renew_interval_seconds` and `max_processing_seconds` form the lease
        heartbeat's `HeartbeatTiming`, which is validated here so invalid
        settings fail at worker startup. `clock` and `token_factory` are
        injectable for predictable tests. Raises `ValueError` for an empty
        delay list, unsafe heartbeat timing, or not exactly one of
        `classifier`/`inference_service`.
        """
        if (classifier is None) == (inference_service is None):
            raise ValueError("Pass exactly one of classifier= or inference_service=.")
        if not retry_delays_ms:
            raise ValueError("retry_delays_ms must contain at least one delay.")
        self.heartbeat_timing = HeartbeatTiming(
            lease_seconds=lease_seconds,
            interval_seconds=renew_interval_seconds,
            max_processing_seconds=max_processing_seconds,
        )
        self.store = store
        self.storage = storage
        self.inference_service = inference_service
        self.classifier: Classifier = (
            classifier if classifier is not None else LocalClassifier(inference_service)
        )
        self.max_attempts = max_attempts
        self.lease_seconds = lease_seconds
        self.retry_delays_ms = tuple(retry_delays_ms)
        self.busy_delay_ms = busy_delay_ms
        self.store_unavailable_delay_seconds = store_unavailable_delay_seconds
        self.clock = clock
        self.token_factory = token_factory

    async def process(self, body: bytes) -> Decision:
        """Validate, claim, run inference, persist, and decide the message's fate.

        Called by the RabbitMQ consumer with a raw message body; returns the
        `Decision` to carry out. Never raises for expected failures. A lease
        heartbeat runs only while a claimed job's image is read and inference
        runs; leaving that block (normally or by an error) stops it before any
        complete/fail/release. If the worker is cancelled mid-inference, the
        heartbeat stops and `CancelledError` propagates: the inference thread
        cannot be interrupted and finishes in the background, nothing is
        written to Redis, the lease then expires and the unacknowledged message
        is redelivered.

        With a `PreClaimClassifier` (checked on every call), capacity is
        reserved first: None means DELAY `busy_delay_ms` and
        `WorkerRegistryUnavailableError` means REQUEUE, both without calling
        `claim`. Otherwise the job is claimed and classified on the reserved
        slot, and the slot is released in a `finally` (every claim outcome,
        error and cancellation). Other classifiers go straight to
        `_claim_and_run`, exactly as before M4.5d2.
        """
        try:
            message = JobMessage.model_validate_json(body)
        except ValidationError:
            logger.error("Rejecting malformed job message (%d bytes).", len(body))
            return Decision(Action.REJECT, "malformed message")

        classifier = self.classifier
        if not isinstance(classifier, PreClaimClassifier):
            return await self._claim_and_run(message, classifier)
        try:
            slot = await classifier.acquire()
        except WorkerRegistryUnavailableError:
            logger.warning("Job %s: worker registry unavailable before claim; requeueing.", message.job_id)
            return Decision(Action.REQUEUE, "worker registry unavailable", self.store_unavailable_delay_seconds)
        if slot is None:
            logger.info("Job %s: no inference worker available; delaying without claiming.", message.job_id)
            return Decision(Action.DELAY, "no inference worker available", delay_ms=self.busy_delay_ms)
        try:  # no await between acquire() returning and this try: the slot cannot leak
            return await self._claim_and_run(message, slot)
        finally:
            slot.release()

    async def _claim_and_run(self, message: JobMessage, classifier: Classifier) -> Decision:
        """Claim the job, run inference under the lease heartbeat, persist, and decide.

        Called by `process` with a validated message and what to classify
        with: `self.classifier` (legacy path) or a reserved `ClassifierSlot`.
        This is the pre-M4.5d2 body of `process` unchanged, except that it
        calls `classifier.classify`.
        """
        token = self.token_factory()
        try:
            claim = await self.store.claim(
                message.job_id,
                token=token,
                lease_seconds=self.lease_seconds,
                max_attempts=self.max_attempts,
                now=self.clock(),
                exhausted_error=ERROR_ATTEMPTS_EXHAUSTED,
            )
        except JobStoreError:
            logger.warning("Job %s: Redis unavailable at claim; requeueing.", message.job_id)
            return self._store_unavailable()

        if claim.outcome is not ClaimOutcome.CLAIMED:
            return await self._handle_unclaimed(message, claim)

        logger.info("Job %s: attempt %d/%d started.", message.job_id, claim.attempts, self.max_attempts)
        try:
            async with LeaseHeartbeat(self.store, message.job_id, token, self.heartbeat_timing):
                image_bytes = await asyncio.to_thread(self.storage.read, message.image_ref)
                predictions = await classifier.classify(image_bytes, job_id=message.job_id)
        except (ImageNotFoundError, InvalidImageRefError):
            logger.error("Job %s: image missing; failing permanently.", message.job_id)
            return await self._fail(message, token, ERROR_IMAGE_MISSING)
        except InvalidImageError:
            logger.error("Job %s: image undecodable; failing permanently.", message.job_id)
            return await self._fail(message, token, ERROR_IMAGE_INVALID)
        except Exception as exc:  # Temporary: storage I/O, inference runtime errors, etc.
            logger.warning("Job %s: attempt %d failed: %r", message.job_id, claim.attempts, exc)
            return await self._retry_or_fail(message, token, claim.attempts, exc)

        items = [PredictionItem(label=item.label, score=item.score) for item in predictions]
        return await self._complete(message, token, items)

    async def _handle_unclaimed(self, message: JobMessage, claim: ClaimResult) -> Decision:
        """Decide what to do when this delivery could not claim the job.

        Called by `process` with the message and a non-CLAIMED result. MISSING
        and FINISHED leave nothing to do (image removed, message ACKed).
        EXHAUSTED means the claim script has already stored FAILED (e.g. the
        job crashed workers on every attempt), so the message is rejected to
        the dead-letter queue. BUSY means another worker holds a valid lease:
        the message is delayed (re-checked later), never dropped, in case that
        worker crashes. BUSY changes nothing in Redis: no attempt is counted
        and the other worker's lease is left alone.
        """
        if claim.outcome is ClaimOutcome.BUSY:
            logger.info("Job %s: another worker holds the lease; delaying.", message.job_id)
            return Decision(Action.DELAY, "lease held by another worker", delay_ms=self.busy_delay_ms)

        await self._delete_image_quietly(message)
        if claim.outcome is ClaimOutcome.EXHAUSTED:
            logger.error("Job %s: attempts exhausted; marked FAILED, dead-lettering.", message.job_id)
            return Decision(Action.REJECT, "attempts exhausted; marked FAILED")

        reasons = {
            ClaimOutcome.MISSING: "record expired or removed",
            ClaimOutcome.FINISHED: "duplicate delivery of a finished job",
        }
        logger.info("Job %s: %s; acknowledging.", message.job_id, reasons[claim.outcome])
        return Decision(Action.ACK, reasons[claim.outcome])

    async def _complete(self, message: JobMessage, token: str, items: list[PredictionItem]) -> Decision:
        """Persist predictions as COMPLETED, then allow the ACK.

        Called by `process` after successful inference. If Redis fails, the
        message is requeued, not ACKed, so the result can be recomputed.
        Only when Redis confirms our COMPLETED (outcome OK) is the job's
        end-to-end latency recorded (`record_end_to_end_latency`); a Redis
        error or a pre-empted outcome records nothing.
        """
        completed_at = self.clock()
        try:
            outcome = await self.store.complete(
                message.job_id, token=token, predictions=items, now=completed_at
            )
        except JobStoreError:
            logger.warning("Job %s: could not store result; requeueing.", message.job_id)
            return self._store_unavailable()
        if outcome is TransitionOutcome.OK:
            record_end_to_end_latency(message, completed_at)
        return await self._after_transition(message, outcome, "completed")

    async def _fail(self, message: JobMessage, token: str, error: str) -> Decision:
        """Persist a FAILED state with a public error, then dead-letter the message.

        Called by `process` for permanent errors and by `_retry_or_fail` on the
        last attempt. Only after Redis confirms FAILED is REJECT returned (the
        message moves to the dead-letter queue). If Redis fails, the message
        is requeued, never rejected, so the failure is not lost.
        """
        try:
            outcome = await self.store.fail(message.job_id, token=token, error=error, now=self.clock())
        except JobStoreError:
            logger.warning("Job %s: could not store failure; requeueing.", message.job_id)
            return self._store_unavailable()
        return await self._after_transition(message, outcome, "failed", on_success=Action.REJECT)

    async def _retry_or_fail(
        self, message: JobMessage, token: str, attempt: int, exc: Exception
    ) -> Decision:
        """Handle a temporary error: fail on the last attempt, otherwise retry.

        Called by `process` with the attempt number just used. The job goes
        back to QUEUED in Redis first, and only then is DELAY returned, so the
        delayed copy can be claimed as soon as it returns (and, if the worker
        dies before the copy is confirmed, the redelivered original can be
        claimed at once). The delay comes from `retry_delay_for`.
        """
        if attempt >= self.max_attempts:
            return await self._fail(message, token, ERROR_ATTEMPTS_EXHAUSTED)
        try:
            outcome = await self.store.release_for_retry(
                message.job_id, token=token, error=type(exc).__name__, now=self.clock()
            )
        except JobStoreError:
            # The lease stays in place; a later delivery claims it once it expires.
            logger.warning("Job %s: could not release for retry; requeueing.", message.job_id)
            return self._store_unavailable()
        if outcome is TransitionOutcome.OK:
            delay_ms = self.retry_delay_for(attempt)
            return Decision(
                Action.DELAY, f"temporary error, retry after attempt {attempt}", delay_ms=delay_ms
            )
        return await self._after_transition(message, outcome, "released")

    async def _after_transition(
        self,
        message: JobMessage,
        outcome: TransitionOutcome,
        verb: str,
        on_success: Action = Action.ACK,
    ) -> Decision:
        """Turn a persisted (or pre-empted) state change into the final action.

        Called after `complete`, `fail` or `release_for_retry`; `on_success` is
        the action once our own state change is saved (REJECT for FAILED, ACK
        otherwise). The image is deleted unless the lease was lost, because
        then another worker owns the job and still needs the image. Outcomes
        where Redis shows another delivery is responsible (lease lost, already
        finished, expired) are plain ACKs, never dead-lettered.
        """
        if outcome is TransitionOutcome.LEASE_LOST:
            logger.warning("Job %s: lease lost to another worker; leaving the job to it.", message.job_id)
            return Decision(Action.ACK, "lease lost to another delivery")
        await self._delete_image_quietly(message)
        if outcome is TransitionOutcome.OK:
            logger.info("Job %s: %s.", message.job_id, verb)
            return Decision(on_success, verb)
        logger.info("Job %s: %s; acknowledging.", message.job_id, outcome.value.lower())
        return Decision(Action.ACK, outcome.value.lower())

    def retry_delay_for(self, attempt: int) -> int:
        """Return the delay in ms after failed attempt number `attempt` (1-based).

        Called by `_retry_or_fail`. Attempt 1 uses the first configured delay,
        attempt 2 the second, and any later attempt the last one, so raising
        `JOB_MAX_ATTEMPTS` never needs an undeclared delay queue.
        """
        index = min(max(attempt, 1), len(self.retry_delays_ms)) - 1
        return self.retry_delays_ms[index]

    def _store_unavailable(self) -> Decision:
        """Build the decision used whenever Redis cannot be updated.

        Called by the methods above; returns REQUEUE with the configured delay.
        The message is never ACKed because the job's state is not persisted.
        """
        return Decision(Action.REQUEUE, "Redis unavailable", self.store_unavailable_delay_seconds)

    async def _delete_image_quietly(self, message: JobMessage) -> None:
        """Remove a job's image once it is no longer needed; never raises.

        Called when a job is finished or abandoned. Deletion is idempotent and
        failures are only logged (leaving an orphaned file), because the job's
        state is already decided.
        """
        try:
            await asyncio.to_thread(self.storage.delete, message.image_ref)
        except (ImageStorageError, InvalidImageRefError):
            logger.warning("Job %s: could not delete image.", message.job_id, exc_info=True)


def record_end_to_end_latency(message: JobMessage, completed_at: datetime) -> None:
    """Observe `ml_job_end_to_end_seconds` for one confirmed completion; never raises.

    Called by `JobProcessor._complete` only after Redis returned OK for this
    delivery's COMPLETED transition, with the message (its `submitted_at`,
    set by the API and kept by M3.4 recovery) and the `now` stored with the
    result. Returns nothing. A duration that cannot be computed (a naive
    datetime from an injected clock) or that is negative (clock skew between
    the API and scheduler hosts) is skipped and only logged at DEBUG, so a
    bad clock can never change the job's outcome.
    """
    try:
        seconds = (completed_at - message.submitted_at).total_seconds()
    except TypeError:  # naive vs aware datetime
        logger.debug("Job %s: cannot compute end-to-end latency; not recorded.", message.job_id)
        return
    if seconds < 0:
        logger.debug("Job %s: end-to-end latency %r s is invalid (clock skew?); not recorded.", message.job_id, seconds)
        return
    JOB_END_TO_END_SECONDS.observe(seconds)
