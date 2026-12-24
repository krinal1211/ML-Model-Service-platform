"""Tests for `JobProcessor` with a pre-claim classifier (M4.5d2).

A `PreClaimClassifier` reserves capacity before the job is claimed. These
tests check that:

- no capacity gives DELAY and a registry outage gives REQUEUE, both without
  calling `claim` or counting an attempt;
- a reserved slot is used for inference and released exactly once on every
  claim outcome, error and cancellation;
- every claimed outcome (success, permanent and temporary failure) gives the
  same decision, Redis record, store operations and image handling as the
  legacy path;
- the real `RemoteClassifier` + `WorkerSelector` fail over inside one attempt
  and end with no reservations held;
- `LocalClassifier` / `inference_service=` still take the legacy path.

No Docker, network, gRPC or model weights: Redis is `FakeWorkerJobStore`,
workers are fake clients. No `grpc.aio` object is created, so each test can
use its own `asyncio.run` like the rest of the worker tests.
"""

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

import pytest

from app.schemas.job import JobMessage
from app.services.classifier import LocalClassifier, PreClaimClassifier
from app.services.image_errors import InvalidImageError
from app.services.image_storage import LocalImageStorage
from app.services.inference_client import RemotePrediction, WorkerOverloadedError, WorkerUnavailableError
from app.services.job_store import JobStoreError
from app.services.remote_classifier import InferenceClientPool, RemoteClassifier
from app.services.worker_registry import (
    STATE_ACTIVE,
    WorkerHealth,
    WorkerRecord,
    WorkerRegistryUnavailableError,
    WorkerSnapshot,
)
from app.services.worker_selector import SelectorSettings, WorkerSelector
from app.workers.job_processor import (
    ERROR_ATTEMPTS_EXHAUSTED,
    ERROR_IMAGE_INVALID,
    ERROR_IMAGE_MISSING,
    Action,
    Decision,
    JobProcessor,
)
from job_fakes import FakeWorkerJobStore, make_png_bytes

JOB_ID = UUID("8f3a1c2e-4b5d-4e6f-9a7b-0c1d2e3f4a5b")
NOW = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)
LEASE = 120
MAX_ATTEMPTS = 3
HEARTBEAT_FAST = {"lease_seconds": 1, "renew_interval_seconds": 0.05, "max_processing_seconds": 30}


@dataclass(frozen=True)
class Scored:
    """A minimal `LabeledScore`."""

    label: str
    score: float


RESULT = [Scored("tabby", 0.8), Scored("lynx", 0.1)]


# --- Fakes -----------------------------------------------------------------


class FakeSlot:
    """`ClassifierSlot` fake: scripted outcome, optional gate or delay, counted releases."""

    def __init__(self, outcome=None, *, gate: asyncio.Event | None = None, delay: float = 0.0) -> None:
        """Store the outcome (result list or exception), a gate to wait on and a delay.

        Called by tests; `outcome` None means `RESULT`.
        """
        self.outcome = RESULT if outcome is None else outcome
        self.gate = gate
        self.delay = delay
        self.calls: list[tuple[bytes, UUID]] = []
        self.started = asyncio.Event()
        self.release_calls = 0

    async def classify(self, image_bytes: bytes, *, job_id: UUID):
        """Record the call, wait as scripted, then return or raise the outcome.

        Called by `JobProcessor._claim_and_run` after the claim.
        """
        self.calls.append((image_bytes, job_id))
        self.started.set()
        if self.gate is not None:
            await self.gate.wait()
        await asyncio.sleep(self.delay)
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome

    def release(self) -> None:
        """Count the release.

        Called by `JobProcessor.process` in its `finally`.
        """
        self.release_calls += 1


class FakePreClaimClassifier:
    """`PreClaimClassifier` fake: `acquire` returns a slot, None, or raises; `classify` must not be used."""

    def __init__(self, acquired, *, gate: asyncio.Event | None = None) -> None:
        """Store what `acquire` returns (a slot or None) or raises (an exception).

        Called by tests; `gate` makes `acquire` wait until it is set.
        """
        self.acquired = acquired
        self.gate = gate
        self.acquire_calls = 0
        self.waiting = asyncio.Event()
        self.direct_classify_calls = 0

    async def acquire(self):
        """Count the call, wait at the gate if any, then return or raise.

        Called by `JobProcessor.process` before claiming.
        """
        self.acquire_calls += 1
        if self.gate is not None:
            self.waiting.set()
            await self.gate.wait()
        if isinstance(self.acquired, BaseException):
            raise self.acquired
        return self.acquired

    async def classify(self, image_bytes: bytes, *, job_id: UUID):
        """Fail the test if used: the processor must classify on the slot.

        Present only so the fake satisfies `PreClaimClassifier`.
        """
        self.direct_classify_calls += 1
        raise AssertionError("JobProcessor must classify on the reserved slot")


class FakeAsyncClassifier:
    """Legacy async `Classifier` (no `acquire`) with a scripted outcome."""

    def __init__(self, outcome=None) -> None:
        """Store the outcome; None means `RESULT`.

        Called by the equivalence tests.
        """
        self.outcome = RESULT if outcome is None else outcome
        self.calls: list[tuple[bytes, UUID]] = []

    async def classify(self, image_bytes: bytes, *, job_id: UUID):
        """Record the call and return or raise the outcome.

        Called by `JobProcessor._claim_and_run`.
        """
        self.calls.append((image_bytes, job_id))
        await asyncio.sleep(0)
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


class GatedClaimStore(FakeWorkerJobStore):
    """Fake store whose `claim` waits at a gate, so a test can cancel during it."""

    def __init__(self) -> None:
        """Start like `FakeWorkerJobStore`, with an unset gate.

        Called by the cancellation test.
        """
        super().__init__()
        self.gate = asyncio.Event()
        self.waiting = asyncio.Event()

    async def claim(self, job_id, **options):
        """Record the call, wait at the gate, then claim normally.

        Called by `JobProcessor._claim_and_run`.
        """
        self.operations.append("claim-wait")
        self.waiting.set()
        await self.gate.wait()
        return await super().claim(job_id, **options)


def make_body() -> bytes:
    """Encode the test job's message as the API publishes it."""
    message = JobMessage(job_id=JOB_ID, image_ref=f"{JOB_ID}.png", content_type="image/png", submitted_at=NOW)
    return message.model_dump_json().encode()


def build(tmp_path: Path, classifier, *, store: FakeWorkerJobStore | None = None, record: dict | None = None, **options):
    """Create a processor with `classifier`, a fake store and one stored image.

    Called by tests. `record` holds the job's initial Redis fields (None =
    no record at all); `options` override `JobProcessor` arguments.
    Returns (processor, store, image bytes, image path).
    """
    store = store if store is not None else FakeWorkerJobStore()
    if record is not None:
        store.add(JOB_ID, **record)
    storage = LocalImageStorage(tmp_path)
    image = make_png_bytes()
    storage.save(JOB_ID, "image/png", image)
    tokens = iter(f"token-{index}" for index in range(1, 100))
    settings = {
        "store": store,
        "storage": storage,
        "classifier": classifier,
        "max_attempts": MAX_ATTEMPTS,
        "lease_seconds": LEASE,
        "clock": lambda: NOW,
        "token_factory": lambda: next(tokens),
        **options,
    }
    return JobProcessor(**settings), store, image, tmp_path / f"{JOB_ID}.png"


# --- Before the claim ------------------------------------------------------


def test_no_worker_available_delays_without_touching_redis(tmp_path: Path) -> None:
    """`acquire` -> None: DELAY 5000 ms, no store call, record still QUEUED with 0 attempts, image kept."""
    classifier = FakePreClaimClassifier(None)
    processor, store, _, image_path = build(tmp_path, classifier, record={})
    decision = asyncio.run(processor.process(make_body()))
    assert decision == Decision(Action.DELAY, "no inference worker available", delay_ms=5000)
    assert store.operations == []
    assert store.records[JOB_ID] == {"status": "QUEUED", "attempts": 0}
    assert image_path.exists()
    assert classifier.acquire_calls == 1


def test_no_worker_delay_uses_the_configured_busy_delay(tmp_path: Path) -> None:
    """The "no worker" DELAY reuses `busy_delay_ms`, which must have a declared delay queue."""
    processor, _, _, _ = build(tmp_path, FakePreClaimClassifier(None), record={}, busy_delay_ms=15000)
    assert asyncio.run(processor.process(make_body())).delay_ms == 15000


def test_registry_unavailable_requeues_without_claiming(tmp_path: Path) -> None:
    """`acquire` raising `WorkerRegistryUnavailableError`: REQUEUE after the store-unavailable delay, no claim."""
    classifier = FakePreClaimClassifier(WorkerRegistryUnavailableError("redis down"))
    processor, store, _, image_path = build(tmp_path, classifier, record={}, store_unavailable_delay_seconds=5.0)
    decision = asyncio.run(processor.process(make_body()))
    assert decision == Decision(Action.REQUEUE, "worker registry unavailable", 5.0)
    assert store.operations == []
    assert store.records[JOB_ID]["attempts"] == 0
    assert image_path.exists()


def test_unexpected_acquire_error_propagates_without_claiming(tmp_path: Path) -> None:
    """Any other `acquire` error (a bug) propagates (the consumer requeues it); nothing is claimed."""
    bug = KeyError("bug")
    processor, store, _, _ = build(tmp_path, FakePreClaimClassifier(bug), record={})
    with pytest.raises(KeyError) as raised:
        asyncio.run(processor.process(make_body()))
    assert raised.value is bug
    assert store.operations == []


def test_malformed_message_is_rejected_before_acquiring(tmp_path: Path) -> None:
    """A malformed body is REJECTed without reserving capacity."""
    classifier = FakePreClaimClassifier(FakeSlot())
    processor, store, _, _ = build(tmp_path, classifier, record={})
    decision = asyncio.run(processor.process(b"not json"))
    assert decision.action is Action.REJECT
    assert classifier.acquire_calls == 0 and store.operations == []


# --- Equivalence with the legacy path --------------------------------------

UNCLAIMED_RECORDS = {
    "missing": None,
    "finished": {"status": "COMPLETED", "attempts": 1},
    "busy": {"status": "PROCESSING", "attempts": 1, "lease_token": "other", "lease_expires_at": 100.0},
    "exhausted": {"status": "QUEUED", "attempts": MAX_ATTEMPTS},
}


def run_both(tmp_path: Path, record, slot: FakeSlot, legacy_outcome=None):
    """Process the same delivery on the legacy and the pre-claim path.

    Called by the equivalence tests with the initial record, the slot for
    the pre-claim path and the legacy classifier's outcome. Returns, for each
    path, (decision, record after, store operations, image still present).
    """
    results = []
    for name, classifier in (("legacy", FakeAsyncClassifier(legacy_outcome)), ("pre-claim", FakePreClaimClassifier(slot))):
        directory = tmp_path / name
        directory.mkdir()
        processor, store, _, image_path = build(directory, classifier, record=None if record is None else dict(record))
        decision = asyncio.run(processor.process(make_body()))
        results.append((decision, store.records.get(JOB_ID), list(store.operations), image_path.exists()))
    return results


@pytest.mark.parametrize("state", list(UNCLAIMED_RECORDS), ids=list(UNCLAIMED_RECORDS))
def test_every_unclaimed_outcome_matches_legacy_and_releases(tmp_path: Path, state: str) -> None:
    """MISSING, FINISHED, BUSY, EXHAUSTED: same decision, record, operations and image as legacy; slot released once, unused."""
    slot = FakeSlot()
    legacy, pre_claim = run_both(tmp_path, UNCLAIMED_RECORDS[state], slot)
    assert pre_claim == legacy
    assert slot.release_calls == 1 and slot.calls == []


@pytest.mark.parametrize(
    "outcome, action, status",
    [
        (None, Action.ACK, "COMPLETED"),
        (InvalidImageError("cannot decode"), Action.REJECT, "FAILED"),
        (RuntimeError("worker down"), Action.DELAY, "QUEUED"),
    ],
    ids=["success", "invalid-image", "temporary"],
)
def test_claimed_outcomes_match_legacy_and_release(tmp_path: Path, outcome, action: Action, status: str) -> None:
    """Success, permanent and temporary failures: identical results to the legacy path; slot used once and released once."""
    slot = FakeSlot(outcome)
    legacy, pre_claim = run_both(tmp_path, {}, slot, legacy_outcome=outcome)
    assert pre_claim == legacy
    decision, record, operations, _ = pre_claim
    assert decision.action is action and record["status"] == status and record["attempts"] == 1
    assert operations[0] == "claim"
    assert slot.release_calls == 1 and len(slot.calls) == 1


# --- Claimed outcomes in detail ---------------------------------------------


def test_success_uses_the_slot_and_stores_its_predictions(tmp_path: Path) -> None:
    """The slot gets the stored image and job ID; its predictions are stored; image deleted; ACK."""
    slot = FakeSlot()
    classifier = FakePreClaimClassifier(slot)
    processor, store, image, image_path = build(tmp_path, classifier, record={})
    decision = asyncio.run(processor.process(make_body()))
    assert decision == Decision(Action.ACK, "completed")
    assert slot.calls == [(image, JOB_ID)]
    assert classifier.direct_classify_calls == 0
    assert store.records[JOB_ID]["result"] == [{"label": "tabby", "score": 0.8}, {"label": "lynx", "score": 0.1}]
    assert store.operations == ["claim", "complete"]
    assert not image_path.exists()
    assert slot.release_calls == 1


def test_permanent_failures_reject_and_release(tmp_path: Path) -> None:
    """Undecodable image and missing image both store FAILED and REJECT; the slot is released each time."""
    slot = FakeSlot(InvalidImageError("cannot decode"))
    (tmp_path / "a").mkdir()
    processor, store, _, _ = build(tmp_path / "a", FakePreClaimClassifier(slot), record={})
    assert asyncio.run(processor.process(make_body())) == Decision(Action.REJECT, "failed")
    assert store.records[JOB_ID]["error"] == ERROR_IMAGE_INVALID and slot.release_calls == 1

    missing_slot = FakeSlot()
    (tmp_path / "b").mkdir()
    processor, store, _, image_path = build(tmp_path / "b", FakePreClaimClassifier(missing_slot), record={})
    image_path.unlink()
    assert asyncio.run(processor.process(make_body())) == Decision(Action.REJECT, "failed")
    assert store.records[JOB_ID]["error"] == ERROR_IMAGE_MISSING
    assert missing_slot.calls == [] and missing_slot.release_calls == 1


def test_temporary_failure_retries_then_fails_on_the_last_attempt(tmp_path: Path) -> None:
    """Attempt 1: QUEUED + DELAY 5000. Last attempt: FAILED + REJECT. Released both times."""
    slot = FakeSlot(RuntimeError("worker down"))
    processor, store, _, _ = build(tmp_path, FakePreClaimClassifier(slot), record={})
    decision = asyncio.run(processor.process(make_body()))
    assert decision == Decision(Action.DELAY, "temporary error, retry after attempt 1", delay_ms=5000)
    assert store.records[JOB_ID]["status"] == "QUEUED" and store.records[JOB_ID]["attempts"] == 1
    assert store.records[JOB_ID]["last_error"] == "RuntimeError"
    assert slot.release_calls == 1

    store.records[JOB_ID]["attempts"] = MAX_ATTEMPTS - 1
    last_slot = FakeSlot(RuntimeError("worker down"))
    processor.classifier = FakePreClaimClassifier(last_slot)  # checked per call
    decision = asyncio.run(processor.process(make_body()))
    assert decision == Decision(Action.REJECT, "failed")
    assert store.records[JOB_ID]["status"] == "FAILED" and store.records[JOB_ID]["error"] == ERROR_ATTEMPTS_EXHAUSTED
    assert last_slot.release_calls == 1


def test_claim_store_error_requeues_and_releases(tmp_path: Path) -> None:
    """`claim` raising `JobStoreError`: REQUEUE (Redis unavailable); the slot is released, unused."""
    slot = FakeSlot()
    processor, store, _, image_path = build(tmp_path, FakePreClaimClassifier(slot), record={})
    store.failures["claim"] = JobStoreError("redis down")
    decision = asyncio.run(processor.process(make_body()))
    assert decision == Decision(Action.REQUEUE, "Redis unavailable", 5.0)
    assert slot.release_calls == 1 and slot.calls == []
    assert store.records[JOB_ID]["attempts"] == 0 and image_path.exists()


def test_complete_store_error_requeues_and_releases(tmp_path: Path) -> None:
    """Redis failing at `complete` after a remote success: REQUEUE as before; slot released."""
    slot = FakeSlot()
    processor, store, _, image_path = build(tmp_path, FakePreClaimClassifier(slot), record={})
    store.failures["complete"] = JobStoreError("redis down")
    assert asyncio.run(processor.process(make_body())) == Decision(Action.REQUEUE, "Redis unavailable", 5.0)
    assert slot.release_calls == 1 and image_path.exists()


# --- Cancellation ------------------------------------------------------------


def test_cancellation_during_acquire_propagates_and_claims_nothing(tmp_path: Path) -> None:
    """Cancelled while `acquire` waits: `CancelledError` propagates; no claim."""
    classifier = FakePreClaimClassifier(FakeSlot(), gate=asyncio.Event())
    processor, store, _, _ = build(tmp_path, classifier, record={})

    async def scenario():
        """Start processing, cancel while `acquire` waits."""
        task = asyncio.create_task(processor.process(make_body()))
        await classifier.waiting.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    assert store.operations == []
    assert classifier.acquired.release_calls == 0  # never handed to the processor


def test_cancellation_during_claim_releases_the_slot(tmp_path: Path) -> None:
    """Cancelled while `claim` waits: `CancelledError` propagates; the slot is released; nothing is written."""
    slot = FakeSlot()
    store = GatedClaimStore()
    processor, store, _, _ = build(tmp_path, FakePreClaimClassifier(slot), store=store, record={})

    async def scenario():
        """Start processing, cancel while `claim` waits."""
        task = asyncio.create_task(processor.process(make_body()))
        await store.waiting.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    assert slot.release_calls == 1 and slot.calls == []
    assert store.operations == ["claim-wait"]
    assert store.records[JOB_ID] == {"status": "QUEUED", "attempts": 0}


def test_cancellation_during_inference_releases_the_slot(tmp_path: Path) -> None:
    """Cancelled mid-classify: `CancelledError` propagates; only the claim was written; slot released; image kept."""
    slot = FakeSlot(gate=asyncio.Event())
    processor, store, _, image_path = build(tmp_path, FakePreClaimClassifier(slot), record={})

    async def scenario():
        """Start processing, cancel while the slot's call waits."""
        task = asyncio.create_task(processor.process(make_body()))
        await slot.started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    assert slot.release_calls == 1
    assert store.operations == ["claim"]
    assert store.records[JOB_ID]["status"] == "PROCESSING" and store.records[JOB_ID]["attempts"] == 1
    assert image_path.exists()


# --- Lease heartbeat -------------------------------------------------------


def test_lease_is_renewed_during_slow_remote_inference(tmp_path: Path) -> None:
    """A slow slot call (longer than the 1 s test lease) is covered by renewals, which stop before `complete`."""
    slot = FakeSlot(delay=1.3)
    processor, store, _, _ = build(tmp_path, FakePreClaimClassifier(slot), record={}, **HEARTBEAT_FAST)
    decision = asyncio.run(processor.process(make_body()))
    assert decision == Decision(Action.ACK, "completed")
    renewals = [index for index, operation in enumerate(store.operations) if operation == "renew"]
    assert len(renewals) >= 5
    assert store.operations[0] == "claim" and store.operations[-1] == "complete"
    assert max(renewals) < store.operations.index("complete")
    assert slot.release_calls == 1


# --- Real RemoteClassifier + WorkerSelector -------------------------------


def snapshot(worker_id: str, address: str, *, active: int = 0) -> WorkerSnapshot:
    """Build one HEALTHY registry snapshot (capacity 16)."""
    record = WorkerRecord(
        worker_id=worker_id, address=address, active_jobs=active, capacity=16,
        state=STATE_ACTIVE, registered_at_ms=1_000, last_heartbeat_ms=2_000,
    )
    return WorkerSnapshot(record=record, health=WorkerHealth.HEALTHY, heartbeat_age_ms=500)


class FakeSource:
    """Registry stand-in returning fixed workers, or raising `error` while it is set."""

    def __init__(self, snapshots: list[WorkerSnapshot]) -> None:
        """Store the workers.

        Called by `remote_setup`.
        """
        self.snapshots = snapshots
        self.error: Exception | None = None

    async def list_workers(self) -> list[WorkerSnapshot]:
        """Return the workers or raise the configured error.

        Called by `WorkerSelector.refresh`.
        """
        if self.error is not None:
            raise self.error
        return list(self.snapshots)


class FakeClient:
    """`InferenceClient` stand-in: raises the next scripted error, else returns predictions."""

    def __init__(self, address: str, errors: list[Exception]) -> None:
        """Store the address and errors still to raise.

        Called by the pool factory in `remote_setup`.
        """
        self.address = address
        self.errors = list(errors)
        self.calls = 0

    async def predict(self, job_id: UUID, image_bytes: bytes):
        """Count the call, then raise or answer.

        Called by `RemoteSlot.classify`.
        """
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return [RemotePrediction(f"from-{self.address}", 0.9)]

    async def close(self) -> None:
        """Do nothing (nothing to close)."""


def remote_setup(workers: list[tuple[str, str, int]], errors: dict[str, list[Exception]]):
    """Build a real `RemoteClassifier` over a real `WorkerSelector`, a fake registry and fake clients.

    Called by tests; returns (classifier, selector, source, clients by address).
    """
    source = FakeSource([snapshot(worker_id, address, active=active) for worker_id, address, active in workers])
    selector = WorkerSelector(source, SelectorSettings(registry_cache_seconds=0))
    clients: dict[str, FakeClient] = {}

    def factory(address: str) -> FakeClient:
        """Create and remember the fake client for `address`."""
        clients[address] = FakeClient(address, errors.get(address, []))
        return clients[address]

    return RemoteClassifier(selector, InferenceClientPool(factory)), selector, source, clients


A1, A2 = "127.0.0.1:2001", "127.0.0.1:2002"


def test_real_remote_classifier_fails_over_within_one_attempt(tmp_path: Path) -> None:
    """Worker 1 unavailable, worker 2 answers: COMPLETED on attempt 1 with worker 2's result; no reservation left."""
    classifier, selector, _, clients = remote_setup(
        [("w1", A1, 0), ("w2", A2, 1)], {A1: [WorkerUnavailableError("down", address=A1)]}
    )
    processor, store, _, _ = build(tmp_path, classifier, record={})
    decision = asyncio.run(processor.process(make_body()))
    assert decision == Decision(Action.ACK, "completed")
    record = store.records[JOB_ID]
    assert record["status"] == "COMPLETED" and record["attempts"] == 1
    assert record["result"] == [{"label": f"from-{A2}", "score": 0.9}]
    assert store.operations == ["claim", "complete"]
    assert (clients[A1].calls, clients[A2].calls) == (1, 1)
    assert selector.total_in_flight == 0


def test_real_remote_classifier_both_workers_failing_is_one_temporary_attempt(tmp_path: Path) -> None:
    """Both workers refuse: one attempt counted, QUEUED + DELAY 5000; no reservation left."""
    classifier, selector, _, _ = remote_setup(
        [("w1", A1, 0), ("w2", A2, 1)],
        {A1: [WorkerOverloadedError("busy", address=A1)], A2: [WorkerUnavailableError("down", address=A2)]},
    )
    processor, store, _, _ = build(tmp_path, classifier, record={})
    decision = asyncio.run(processor.process(make_body()))
    assert decision == Decision(Action.DELAY, "temporary error, retry after attempt 1", delay_ms=5000)
    assert store.records[JOB_ID]["attempts"] == 1 and store.records[JOB_ID]["last_error"] == "WorkerUnavailableError"
    assert selector.total_in_flight == 0


def test_real_remote_classifier_without_workers_or_registry(tmp_path: Path) -> None:
    """No registered worker gives DELAY without a claim; a registry outage gives REQUEUE without a claim."""
    classifier, selector, source, _ = remote_setup([], {})
    processor, store, _, _ = build(tmp_path, classifier, record={})
    assert asyncio.run(processor.process(make_body())).reason == "no inference worker available"
    source.error = WorkerRegistryUnavailableError("redis down")
    assert asyncio.run(processor.process(make_body())).reason == "worker registry unavailable"
    assert store.operations == [] and store.records[JOB_ID]["attempts"] == 0
    assert selector.total_in_flight == 0


def test_real_remote_classifier_unclaimed_job_frees_the_worker(tmp_path: Path) -> None:
    """A duplicate delivery of a finished job: ACK, no worker call, reservation back to zero."""
    classifier, selector, _, clients = remote_setup([("w1", A1, 0)], {})
    processor, store, _, _ = build(tmp_path, classifier, record={"status": "COMPLETED", "attempts": 1})
    assert asyncio.run(processor.process(make_body())) == Decision(Action.ACK, "duplicate delivery of a finished job")
    assert clients == {} and selector.total_in_flight == 0


# --- The legacy path is unchanged ------------------------------------------


def test_protocol_detection() -> None:
    """`RemoteClassifier` is a `PreClaimClassifier`; `LocalClassifier` and plain async classifiers are not."""
    classifier, _, _, _ = remote_setup([], {})
    assert isinstance(classifier, PreClaimClassifier)
    assert isinstance(FakePreClaimClassifier(None), PreClaimClassifier)
    assert not isinstance(LocalClassifier(object()), PreClaimClassifier)
    assert not isinstance(FakeAsyncClassifier(), PreClaimClassifier)


def test_inference_service_processor_takes_the_legacy_path(tmp_path: Path, monkeypatch) -> None:
    """With `inference_service=`, `process` never acquires and runs `_claim_and_run` with the `LocalClassifier`."""

    class Predictor:
        """Blocking predictor returning `RESULT`."""

        def predict(self, image: bytes):
            """Return the fixed result."""
            return RESULT

    store = FakeWorkerJobStore()
    store.add(JOB_ID)
    storage = LocalImageStorage(tmp_path)
    storage.save(JOB_ID, "image/png", make_png_bytes())
    processor = JobProcessor(
        store=store, storage=storage, inference_service=Predictor(), max_attempts=MAX_ATTEMPTS,
        lease_seconds=LEASE, clock=lambda: NOW, token_factory=lambda: "token-1",
    )
    seen = []
    original = JobProcessor._claim_and_run

    async def spy(self, message, classifier):
        """Record which classifier `_claim_and_run` received, then run it."""
        seen.append(classifier)
        return await original(self, message, classifier)

    monkeypatch.setattr(JobProcessor, "_claim_and_run", spy)
    decision = asyncio.run(processor.process(make_body()))
    assert decision == Decision(Action.ACK, "completed")
    assert isinstance(processor.classifier, LocalClassifier) and not isinstance(processor.classifier, PreClaimClassifier)
    assert seen == [processor.classifier]
    assert store.operations == ["claim", "complete"]
