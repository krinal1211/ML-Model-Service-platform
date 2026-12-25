"""Tests for the M4 monitoring (P3) job metrics recorded by the scheduler's processing path.

`JobProcessor` records `ml_job_end_to_end_seconds` once per job, only when
Redis confirms this delivery's COMPLETED; `handle_delivery` records
`ml_job_deliveries_total` and `ml_job_processing_seconds` once per handled
delivery, labelled with the action actually performed. The tests use the
torch-free fakes from `job_fakes` and an async fake classifier (no model,
no Redis, no RabbitMQ), and assert metric deltas in the default registry,
so they are independent of other tests in the session. Durations come from
injected clocks, never from real elapsed time.
"""

import asyncio
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from uuid import UUID

import pytest
from prometheus_client import REGISTRY

from app.core.config import PROJECT_ROOT
from app.schemas.job import JobMessage
from app.schemas.prediction import PredictionItem
from app.services.image_errors import InvalidImageError
from app.services.image_storage import LocalImageStorage
from app.services.job_store import JobStoreError
from app.workers import job_consumer
from app.workers.job_consumer import handle_delivery
from app.workers.job_processor import Action, Decision, JobProcessor, record_end_to_end_latency
from job_fakes import FakeDelivery, FakeWorkerJobStore

JOB_ID = UUID("6d0f3b2a-1c4e-4a7b-9e8d-2f5a6b7c8d9e")
SUBMITTED = datetime(2026, 12, 24, 9, 0, tzinfo=timezone.utc)
COMPLETED_AFTER = timedelta(seconds=42.5)
MAX_ATTEMPTS = 3
ACTIONS = [action.value for action in Action]


def sample(name: str, **labels: str) -> float:
    """Return the current value of one sample in the default Prometheus registry (0 if absent).

    Called by every test before and after its scenario, so assertions are
    deltas and never depend on earlier tests.
    """
    return REGISTRY.get_sample_value(name, labels) or 0.0


def end_to_end() -> tuple[float, float]:
    """Return the current (count, sum) of `ml_job_end_to_end_seconds`.

    Called by the processor tests before and after processing.
    """
    return sample("ml_job_end_to_end_seconds_count"), sample("ml_job_end_to_end_seconds_sum")


def deliveries() -> dict[str, float]:
    """Return the current `ml_job_deliveries_total` value for each of the four actions.

    Called by the consumer tests before and after `handle_delivery`.
    """
    return {action: sample("ml_job_deliveries_total", action=action) for action in ACTIONS}


def delivery_delta(before: dict[str, float]) -> dict[str, float]:
    """Return how much each action's delivery counter grew since `before` (only non-zero entries).

    Called by the consumer tests with a `deliveries()` snapshot.
    """
    now = deliveries()
    return {action: now[action] - before[action] for action in ACTIONS if now[action] != before[action]}


class FakeClassifier:
    """Torch-free async classifier: optionally runs a hook, raises a scripted error, or returns one label.

    `during` is called with no arguments while "inference" runs, so a test
    can change the fake Redis record (lease taken over, job finished by
    another delivery, record expired) before this delivery stores its result.
    """

    def __init__(self, *, error: Exception | None = None, during=None) -> None:
        """Store the optional error and hook; count calls."""
        self.error = error
        self.during = during
        self.calls = 0

    async def classify(self, image_bytes: bytes, *, job_id: UUID) -> list[PredictionItem]:
        """Run the hook, then raise the configured error or return one prediction.

        Called by `JobProcessor._claim_and_run` with the stored image bytes.
        """
        self.calls += 1
        if self.during is not None:
            self.during()
        if self.error is not None:
            raise self.error
        return [PredictionItem(label="tabby cat", score=0.9)]


def make_body() -> bytes:
    """Encode the test job's message as the API publishes it (submitted at `SUBMITTED`)."""
    message = JobMessage(job_id=JOB_ID, image_ref=f"{JOB_ID}.png", content_type="image/png", submitted_at=SUBMITTED)
    return message.model_dump_json().encode()


def build(tmp_path: Path, classifier: FakeClassifier | None = None, *, clock=None, **record):
    """Create a `JobProcessor` over a fake store holding the test job and its stored image.

    Called by the processor tests with a temporary folder, an optional
    classifier, an optional clock (default: `SUBMITTED + COMPLETED_AFTER`)
    and initial record fields. Returns (processor, store).
    """
    store = FakeWorkerJobStore()
    store.add(JOB_ID, **record)
    storage = LocalImageStorage(tmp_path)
    storage.save(JOB_ID, "image/png", b"not decoded by the fake classifier")
    tokens = iter(f"token-{index}" for index in range(1, 100))
    processor = JobProcessor(
        store=store,
        storage=storage,
        classifier=classifier or FakeClassifier(),
        max_attempts=MAX_ATTEMPTS,
        lease_seconds=30,
        clock=clock or (lambda: SUBMITTED + COMPLETED_AFTER),
        token_factory=lambda: next(tokens),
    )
    return processor, store


def run(processor: JobProcessor) -> Decision:
    """Process the test job's message once and return the decision."""
    return asyncio.run(processor.process(make_body()))


# --- End-to-end latency (JobProcessor) ----------------------------------------------


def test_confirmed_completion_records_end_to_end_latency_from_submission(tmp_path: Path) -> None:
    """A COMPLETED confirmed by the store adds one observation equal to completion time minus `submitted_at`."""
    processor, store = build(tmp_path)
    count_before, sum_before = end_to_end()

    decision = run(processor)

    assert decision.action is Action.ACK
    assert store.records[JOB_ID]["status"] == "COMPLETED"
    count_after, sum_after = end_to_end()
    assert count_after - count_before == 1
    assert sum_after - sum_before == pytest.approx(COMPLETED_AFTER.total_seconds())


def test_duplicate_or_recovered_redelivery_of_a_completed_job_records_nothing(tmp_path: Path) -> None:
    """A second delivery of the same job (duplicate, or an M3.4 recovery copy) finds it FINISHED and records nothing.

    Recovery republishes the same message (same `submitted_at`), so this is
    the same path: one job, one observation, however many deliveries.
    """
    processor, store = build(tmp_path)
    count_before, _ = end_to_end()

    first, second = run(processor), run(processor)

    assert (first.action, second.action) == (Action.ACK, Action.ACK)
    assert second.reason == "duplicate delivery of a finished job"
    assert end_to_end()[0] - count_before == 1
    assert store.records[JOB_ID]["attempts"] == 1


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda record: record.update(lease_token="token-of-another-worker"), "lease lost to another delivery"),
        (lambda record: record.update(status="COMPLETED"), "already_finished"),
    ],
    ids=["lease-taken-over", "finished-by-another-delivery"],
)
def test_completion_pre_empted_in_redis_records_nothing(tmp_path: Path, change, reason: str) -> None:
    """When another delivery owns or finished the job before our `complete`, Redis refuses it and nothing is recorded.

    Models a lease that expired during a slow inference and was re-claimed
    (or already completed) by another scheduler; that other delivery's own
    confirmed completion is the only one that may be recorded.
    """
    holder: dict = {}
    processor, store = build(tmp_path, FakeClassifier(during=lambda: change(holder["record"])))
    holder["record"] = store.records[JOB_ID]
    count_before, _ = end_to_end()

    decision = run(processor)

    assert decision.action is Action.ACK and decision.reason == reason
    assert end_to_end()[0] == count_before


def test_completion_of_an_expired_record_records_nothing(tmp_path: Path) -> None:
    """If the job record expired during inference (`complete` returns MISSING), no latency is recorded."""
    store_holder: dict = {}
    processor, store = build(tmp_path, FakeClassifier(during=lambda: store_holder["store"].records.clear()))
    store_holder["store"] = store
    count_before, _ = end_to_end()

    decision = run(processor)

    assert decision.action is Action.ACK and decision.reason == "missing"
    assert end_to_end()[0] == count_before


def test_unconfirmed_completion_records_nothing_and_is_requeued(tmp_path: Path) -> None:
    """A Redis error while storing the result is not a confirmed completion: REQUEUE, no observation."""
    processor, store = build(tmp_path)
    store.failures["complete"] = JobStoreError("Redis unavailable")
    count_before, _ = end_to_end()

    decision = run(processor)

    assert decision.action is Action.REQUEUE
    assert store.records[JOB_ID]["status"] == "PROCESSING"
    assert end_to_end()[0] == count_before


@pytest.mark.parametrize(
    ("classifier", "record", "action"),
    [
        (FakeClassifier(error=InvalidImageError("cannot decode")), {}, Action.REJECT),
        (FakeClassifier(error=RuntimeError("worker crashed")), {}, Action.DELAY),
        (FakeClassifier(error=RuntimeError("worker crashed")), {"attempts": MAX_ATTEMPTS - 1}, Action.REJECT),
        (FakeClassifier(), {"attempts": MAX_ATTEMPTS}, Action.REJECT),
    ],
    ids=["permanent-failure", "temporary-failure-retried", "last-attempt-failed", "attempts-exhausted-at-claim"],
)
def test_failed_or_retried_jobs_record_no_end_to_end_latency(tmp_path: Path, classifier, record, action) -> None:
    """FAILED, retried and exhausted jobs never reach a confirmed COMPLETED, so nothing is recorded."""
    processor, _store = build(tmp_path, classifier, **record)
    count_before, _ = end_to_end()

    decision = run(processor)

    assert decision.action is action
    assert end_to_end()[0] == count_before


@pytest.mark.parametrize(
    "completed_at",
    [SUBMITTED - timedelta(seconds=5), datetime(2026, 12, 24, 9, 1)],
    ids=["before-submission-clock-skew", "naive-datetime"],
)
def test_invalid_timing_is_skipped_without_changing_the_outcome(tmp_path: Path, completed_at: datetime) -> None:
    """A negative or uncomputable duration is not recorded, and the job still completes and is ACKed."""
    processor, store = build(tmp_path, clock=lambda: completed_at)
    count_before, sum_before = end_to_end()

    decision = run(processor)

    assert decision.action is Action.ACK
    assert store.records[JOB_ID]["status"] == "COMPLETED"
    assert end_to_end() == (count_before, sum_before)


def test_record_end_to_end_latency_records_zero_but_skips_negative_without_raising() -> None:
    """The helper records a zero duration (valid: same-instant completion) and skips a negative one silently."""
    message = JobMessage.model_validate_json(make_body())
    count_before, sum_before = end_to_end()

    record_end_to_end_latency(message, SUBMITTED)
    record_end_to_end_latency(message, SUBMITTED - timedelta(microseconds=1))

    assert end_to_end() == (count_before + 1, sum_before)


# --- Delivery outcomes and processing time (handle_delivery) ---------------------------


class ScriptedProcessor:
    """Fake `MessageProcessor` that returns a fixed decision, or raises a fixed error."""

    def __init__(self, decision: Decision | None = None, error: Exception | None = None) -> None:
        """Store the decision to return or the error to raise."""
        self.decision = decision
        self.error = error

    async def process(self, body: bytes) -> Decision:
        """Return the scripted decision or raise the scripted error.

        Called by `handle_delivery` with the delivery body.
        """
        if self.error is not None:
            raise self.error
        return self.decision


class FakeDelayedPublisher:
    """Fake confirmed-copy publisher that succeeds, or raises a given error."""

    def __init__(self, error: Exception | None = None) -> None:
        """Store the optional error; record published copies."""
        self.error = error
        self.copies: list[int] = []

    async def publish_copy(self, body: bytes, message_id: str | None, delay_ms: int) -> None:
        """Record the copy's delay, or raise the configured error.

        Called by `publish_delayed_copy` for a DELAY decision.
        """
        if self.error is not None:
            raise self.error
        self.copies.append(delay_ms)


async def no_sleep(seconds: float) -> None:
    """Stand-in for `asyncio.sleep` before a requeue: returns at once."""


def handle(delivery, processor, publisher=None) -> Action:
    """Run `handle_delivery` synchronously with the fake sleep and an optional delayed publisher."""
    return asyncio.run(handle_delivery(delivery, processor, sleep=no_sleep, delayed_publisher=publisher))


@pytest.mark.parametrize(
    ("decision", "expected_actions"),
    [
        (Decision(Action.ACK, "completed"), [("ack", None)]),
        (Decision(Action.REJECT, "failed"), [("reject", False)]),
        (Decision(Action.REQUEUE, "Redis unavailable", 5.0), [("nack", True)]),
        (Decision(Action.DELAY, "retry", delay_ms=5000), [("ack", None)]),
    ],
    ids=["ACK", "REJECT", "REQUEUE", "DELAY"],
)
def test_each_delivery_outcome_is_counted_exactly_once(decision: Decision, expected_actions) -> None:
    """ACK, REJECT, REQUEUE and a confirmed DELAY each add 1 to their own counter and processing histogram only."""
    action = decision.action.value
    before = deliveries()
    processing_before = sample("ml_job_processing_seconds_count", action=action)
    delivery = FakeDelivery(b"{}", message_id=str(JOB_ID))

    performed = handle(delivery, ScriptedProcessor(decision), FakeDelayedPublisher())

    assert performed is decision.action
    assert delivery.actions == expected_actions
    assert delivery_delta(before) == {action: 1}
    assert sample("ml_job_processing_seconds_count", action=action) - processing_before == 1


@pytest.mark.parametrize(
    "publisher", [None, FakeDelayedPublisher(error=RuntimeError("no confirm"))], ids=["no-publisher", "copy-failed"]
)
def test_delay_whose_copy_is_not_confirmed_is_counted_as_requeue(publisher) -> None:
    """A DELAY that falls back to sleep + NACK is counted as the REQUEUE actually performed, never as DELAY."""
    before = deliveries()
    delivery = FakeDelivery(b"{}", message_id=str(JOB_ID))

    performed = handle(delivery, ScriptedProcessor(Decision(Action.DELAY, "retry", delay_ms=5000)), publisher)

    assert performed is Action.REQUEUE
    assert delivery.actions == [("nack", True)]
    assert delivery_delta(before) == {"REQUEUE": 1}


def test_unexpected_processor_error_is_counted_as_requeue() -> None:
    """A processor crash keeps the existing REQUEUE handling and is counted once as REQUEUE."""
    before = deliveries()
    delivery = FakeDelivery(b"{}")

    performed = handle(delivery, ScriptedProcessor(error=RuntimeError("bug")))

    assert performed is Action.REQUEUE
    assert delivery.actions == [("nack", True)]
    assert delivery_delta(before) == {"REQUEUE": 1}


def test_processing_time_covers_only_the_processor_not_the_requeue_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """The observed processing time is the processor's duration; the 5 s requeue wait is excluded.

    The consumer's `time.perf_counter` is replaced by a fake clock (readings
    100.0 before and 100.25 after `process`), and the fake requeue sleep
    advances that clock by the requested 5 s, so the expected value is exact
    on every platform and needs no real waiting.
    """
    clock = SimpleNamespace(now=100.0)
    readings = iter([100.0, 100.25])
    monkeypatch.setattr(job_consumer, "time", SimpleNamespace(perf_counter=lambda: next(readings)))

    async def advancing_sleep(seconds: float) -> None:
        """Fake requeue wait: advance the fake clock by the requested seconds."""
        clock.now += seconds

    count_before = sample("ml_job_processing_seconds_count", action="REQUEUE")
    sum_before = sample("ml_job_processing_seconds_sum", action="REQUEUE")

    asyncio.run(handle_delivery(
        FakeDelivery(b"{}"), ScriptedProcessor(Decision(Action.REQUEUE, "Redis unavailable", 5.0)),
        sleep=advancing_sleep,
    ))

    assert clock.now == 105.0  # the requeue wait did happen
    assert sample("ml_job_processing_seconds_count", action="REQUEUE") - count_before == 1
    assert sample("ml_job_processing_seconds_sum", action="REQUEUE") - sum_before == pytest.approx(0.25)


def test_a_delivery_whose_ack_fails_is_not_counted() -> None:
    """If the ACK itself raises (channel lost), the delivery was not completed, so nothing is recorded."""

    class BrokenAckDelivery(FakeDelivery):
        """Delivery whose ACK fails like a closed channel."""

        async def ack(self) -> None:
            """Raise as aio-pika does when the channel is gone."""
            raise ConnectionError("channel closed")

    before = deliveries()
    with pytest.raises(ConnectionError):
        handle(BrokenAckDelivery(b"{}"), ScriptedProcessor(Decision(Action.ACK, "completed")))
    assert delivery_delta(before) == {}


def test_a_delivery_cancelled_during_processing_is_not_counted() -> None:
    """Cancellation (e.g. scheduler grace expiry) mid-processing leaves the message unACKed and uncounted."""

    class HangingProcessor:
        """Processor that never finishes until cancelled."""

        def __init__(self) -> None:
            """Create the event set once processing has started."""
            self.started = asyncio.Event()

        async def process(self, body: bytes) -> Decision:
            """Signal the start, then wait forever."""
            self.started.set()
            await asyncio.Event().wait()

    async def scenario(delivery: FakeDelivery) -> None:
        """Start handling, cancel it once processing runs, and wait for the cancellation."""
        processor = HangingProcessor()
        task = asyncio.create_task(handle_delivery(delivery, processor, sleep=no_sleep))
        await processor.started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    before = deliveries()
    delivery = FakeDelivery(b"{}")
    asyncio.run(asyncio.wait_for(scenario(delivery), 10))
    assert delivery.actions == []
    assert delivery_delta(before) == {}


def test_completed_job_is_stored_and_timed_before_the_ack_and_counted_after_it(tmp_path: Path) -> None:
    """Real processor + consumer: at ACK time the job is COMPLETED and its latency recorded; the delivery counts after.

    This pins the existing ACK-after-persistence ordering: the metrics add no
    step between storing the result and the ACK, and the delivery counter
    only moves once the ACK has completed.
    """
    processor, store = build(tmp_path)
    count_before, _ = end_to_end()
    acks_before = sample("ml_job_deliveries_total", action="ACK")
    seen_at_ack: dict = {}

    class InspectingDelivery(FakeDelivery):
        """Delivery that records the job state and metrics at the moment it is ACKed."""

        async def ack(self) -> None:
            """Snapshot the Redis status and both metrics, then record the ACK."""
            seen_at_ack.update(
                status=store.records[JOB_ID]["status"],
                end_to_end=end_to_end()[0] - count_before,
                acks=sample("ml_job_deliveries_total", action="ACK") - acks_before,
            )
            await super().ack()

    delivery = InspectingDelivery(make_body(), message_id=str(JOB_ID))
    performed = handle(delivery, processor)

    assert performed is Action.ACK
    assert seen_at_ack == {"status": "COMPLETED", "end_to_end": 1, "acks": 0}
    assert sample("ml_job_deliveries_total", action="ACK") - acks_before == 1
    assert not (tmp_path / f"{JOB_ID}.png").exists()


def test_consumer_exports_all_four_action_series_from_import_and_stays_torch_free() -> None:
    """In a fresh interpreter, importing the consumer exports the four action series at 0 and loads no ML stack.

    Also checks that importing the consumer and processor starts no metrics
    HTTP server (only the scheduler and gRPC worker entry points do that).
    """
    code = (
        "import sys, threading\n"
        "from prometheus_client import generate_latest\n"
        "import app.workers.job_consumer, app.workers.job_processor\n"
        "text = generate_latest().decode()\n"
        "for action in ('ACK', 'DELAY', 'REQUEUE', 'REJECT'):\n"
        "    assert f'ml_job_deliveries_total{{action=\"{action}\"}} 0.0' in text, action\n"
        "    assert f'ml_job_processing_seconds_count{{action=\"{action}\"}} 0.0' in text, action\n"
        "heavy = [m for m in sys.modules if m.split('.')[0] in ('torch', 'torchvision', 'PIL', 'fastapi', 'starlette', 'numpy')]\n"
        "servers = [t for t in threading.enumerate() if 'serve_forever' in t.name]\n"
        "print('HEAVY=' + ','.join(sorted(heavy)) + ';SERVERS=' + str(len(servers)))\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=60,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert completed.returncode == 0, completed.stderr
    assert "HEAVY=;SERVERS=0" in completed.stdout
