"""Unit tests for `LeaseHeartbeat` (M3.3 lease renewal), without Redis.

The heartbeat runs on a real event loop with very short intervals (20 ms), a
`FakeWorkerJobStore` that follows the renewal Lua rules, and an injectable
clock for the processing cap. It is not wired into the worker yet.
"""

import asyncio
import logging
from uuid import UUID

import pytest

from app.services.job_store import JobStoreError, RenewResult, TransitionOutcome
from app.workers.lease_heartbeat import HeartbeatTiming, LeaseHeartbeat, StopReason
from job_fakes import FakeWorkerJobStore

JOB_ID = UUID("3f2a6c1e-8b4d-4f0a-9c2e-1d5b7a9e0f11")
FAST = HeartbeatTiming(lease_seconds=1, interval_seconds=0.02, max_processing_seconds=60)
LOGGER = "app.workers.lease_heartbeat"


def owned_store(**fields) -> FakeWorkerJobStore:
    """Return a fake store holding one PROCESSING job leased to token "mine".

    Called by tests; `fields` override the record (e.g. another owner).
    """
    store = FakeWorkerJobStore()
    store.add(JOB_ID, **{"status": "PROCESSING", "attempts": 1, "lease_token": "mine", "lease_expires_at": 1.0, **fields})
    return store


async def run_for(heartbeat: LeaseHeartbeat, seconds: float) -> None:
    """Run a heartbeat for about `seconds`, then stop it and wait.

    Called inside test scenarios.
    """
    heartbeat.start()
    await asyncio.sleep(seconds)
    await heartbeat.stop()


def renew_calls(store: FakeWorkerJobStore) -> int:
    """Count how many renewals reached the fake store.

    Called by tests.
    """
    return store.operations.count("renew")


# --- Periodic renewal and stopping -------------------------------------------


def test_lease_is_renewed_every_interval_until_stopped() -> None:
    """Verify repeated renewals while running, then a clean STOPPED.

    Called by pytest; about 0.2 s at a 20 ms interval should give several
    renewals, each extending the lease to clock + 1 s.
    """
    store = owned_store()
    store.now = 0.5
    heartbeat = LeaseHeartbeat(store, JOB_ID, "mine", FAST)

    asyncio.run(run_for(heartbeat, 0.2))

    assert heartbeat.renewals >= 3 and heartbeat.renewals == renew_calls(store)
    assert store.records[JOB_ID]["lease_expires_at"] == 1.5
    assert heartbeat.stop_reason is StopReason.STOPPED and not heartbeat.running


def test_stop_ends_the_wait_immediately_and_is_idempotent() -> None:
    """Verify stopping before the first interval ends at once, with no renewal.

    Called by pytest with a 10 s interval; asserts the stop takes far less
    than one interval, nothing was renewed, and a second stop is harmless.
    """
    store = owned_store()
    timing = HeartbeatTiming(lease_seconds=30, interval_seconds=10, max_processing_seconds=300)

    async def scenario() -> float:
        """Start, stop right away twice, and time the stop.

        Called by `asyncio.run`; returns the stop duration.
        """
        heartbeat = LeaseHeartbeat(store, JOB_ID, "mine", timing)
        heartbeat.start()
        loop = asyncio.get_running_loop()
        begin = loop.time()
        await heartbeat.stop()
        await heartbeat.stop()
        assert heartbeat.stop_reason is StopReason.STOPPED and not heartbeat.running
        return loop.time() - begin

    assert asyncio.run(scenario()) < 1.0
    assert renew_calls(store) == 0


def test_context_manager_stops_on_exit_even_after_an_error() -> None:
    """Verify `async with` stops the heartbeat when the block raises.

    Called by pytest; the block's error propagates unchanged and the
    heartbeat is no longer running afterwards.
    """
    store = owned_store()

    async def scenario() -> LeaseHeartbeat:
        """Run a failing block inside the heartbeat.

        Called by `asyncio.run`; returns the heartbeat for inspection.
        """
        heartbeat = LeaseHeartbeat(store, JOB_ID, "mine", FAST)
        with pytest.raises(RuntimeError, match="inference failed"):
            async with heartbeat:
                await asyncio.sleep(0.05)
                raise RuntimeError("inference failed")
        return heartbeat

    heartbeat = asyncio.run(scenario())

    assert heartbeat.stop_reason is StopReason.STOPPED and not heartbeat.running


def test_starting_twice_is_refused() -> None:
    """Verify a heartbeat cannot be started a second time.

    Called by pytest.
    """
    async def scenario() -> None:
        """Start twice, then stop.

        Called by `asyncio.run`.
        """
        heartbeat = LeaseHeartbeat(owned_store(), JOB_ID, "mine", FAST)
        heartbeat.start()
        try:
            with pytest.raises(RuntimeError, match="already started"):
                heartbeat.start()
        finally:
            await heartbeat.stop()

    asyncio.run(scenario())


class BlockingRenewer:
    """Store stand-in whose renewal blocks until released, recording its progress."""

    def __init__(self) -> None:
        """Create the events used to observe and release one in-flight renewal.

        Called by in-flight tests.
        """
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.events: list[str] = []

    async def renew_lease(self, job_id: UUID, *, token: str, lease_seconds: int) -> RenewResult:
        """Signal entry, wait to be released, then report OK.

        Called by `LeaseHeartbeat._renew_once`; records "started", then
        "finished" or "cancelled" (which must never happen).
        """
        self.events.append("started")
        self.entered.set()
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.events.append("cancelled")
            raise
        self.events.append("finished")
        return RenewResult(TransitionOutcome.OK)


def test_stop_waits_for_an_in_flight_renewal_without_cancelling_it() -> None:
    """Verify `stop()` does not return while a renewal is running, and never cancels it.

    Called by pytest; stops during a blocked renewal, checks the stop is
    still waiting, releases the renewal, then asserts it finished normally.
    """
    async def scenario() -> tuple[BlockingRenewer, LeaseHeartbeat]:
        """Block a renewal, request a stop, then release the renewal.

        Called by `asyncio.run`; returns the renewer and heartbeat.
        """
        renewer = BlockingRenewer()
        heartbeat = LeaseHeartbeat(renewer, JOB_ID, "mine", FAST)
        heartbeat.start()
        await renewer.entered.wait()
        stopping = asyncio.create_task(heartbeat.stop())
        await asyncio.sleep(0.1)
        assert not stopping.done()  # still waiting for the Redis call
        renewer.release.set()
        await stopping
        return renewer, heartbeat

    renewer, heartbeat = asyncio.run(scenario())

    assert renewer.events == ["started", "finished"]
    assert heartbeat.renewals == 1 and heartbeat.stop_reason is StopReason.STOPPED


def test_cancelled_caller_does_not_cancel_the_in_flight_renewal() -> None:
    """Verify worker cancellation during `stop()` still lets the renewal finish.

    Called by pytest; cancels the coroutine waiting in `stop()` while a
    renewal is blocked, asserts the caller sees CancelledError, then that the
    renewal completes and the heartbeat exits by itself.
    """
    async def scenario() -> tuple[BlockingRenewer, LeaseHeartbeat]:
        """Cancel the stopper, then release the blocked renewal.

        Called by `asyncio.run`; returns the renewer and heartbeat.
        """
        renewer = BlockingRenewer()
        heartbeat = LeaseHeartbeat(renewer, JOB_ID, "mine", FAST)
        heartbeat.start()
        await renewer.entered.wait()
        stopping = asyncio.create_task(heartbeat.stop())
        await asyncio.sleep(0.05)
        stopping.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stopping
        renewer.release.set()
        for _ in range(100):
            if not heartbeat.running:
                break
            await asyncio.sleep(0.01)
        return renewer, heartbeat

    renewer, heartbeat = asyncio.run(scenario())

    assert renewer.events == ["started", "finished"]
    assert heartbeat.stop_reason is StopReason.STOPPED and not heartbeat.running


# --- Redis errors and late renewals ------------------------------------------


def test_redis_error_is_logged_and_retried_next_interval(caplog: pytest.LogCaptureFixture) -> None:
    """Verify a temporary Redis failure is a WARNING, followed by successful renewals.

    Called by pytest with the first renewal failing once.
    """
    store = owned_store()
    store.failures["renew"] = JobStoreError("down")
    heartbeat = LeaseHeartbeat(store, JOB_ID, "mine", FAST)

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        asyncio.run(run_for(heartbeat, 0.15))

    assert any("Redis unavailable" in r.getMessage() and r.levelname == "WARNING" for r in caplog.records)
    assert renew_calls(store) >= 2 and heartbeat.renewals == renew_calls(store) - 1
    assert heartbeat.stop_reason is StopReason.STOPPED


def test_late_renewal_is_a_warning_and_renewal_continues(caplog: pytest.LogCaptureFixture) -> None:
    """Verify a renewal after expiry (token still ours) logs a WARNING and keeps going.

    Called by pytest with a lease that already expired on the fake clock.
    """
    store = owned_store(lease_expires_at=1.0)
    store.now = 5.0  # expired, but nobody claimed the job
    heartbeat = LeaseHeartbeat(store, JOB_ID, "mine", FAST)

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        asyncio.run(run_for(heartbeat, 0.15))

    late = [r for r in caplog.records if "renewed late" in r.getMessage()]
    assert len(late) == 1 and late[0].levelname == "WARNING"  # later renewals are on time
    assert heartbeat.renewals >= 2 and store.records[JOB_ID]["lease_expires_at"] == 6.0
    assert heartbeat.stop_reason is StopReason.STOPPED


# --- Ownership lost and processing cap ---------------------------------------


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ({"lease_token": "new-owner"}, StopReason.LEASE_LOST),
        ({"status": "QUEUED"}, StopReason.LEASE_LOST),
        ({"status": "COMPLETED"}, StopReason.ALREADY_FINISHED),
        ({"status": "FAILED"}, StopReason.ALREADY_FINISHED),
    ],
    ids=["taken-over", "released", "completed", "failed"],
)
def test_renewal_stops_when_the_job_is_no_longer_ours(
    caplog: pytest.LogCaptureFixture, fields: dict, reason: StopReason
) -> None:
    """Verify one refused renewal ends the heartbeat, with no further attempts.

    Called by pytest per ownership state; runs for many intervals and
    asserts exactly one renewal call, the stop reason and a WARNING.
    """
    store = owned_store(**fields)
    before = dict(store.records[JOB_ID])
    heartbeat = LeaseHeartbeat(store, JOB_ID, "mine", FAST)

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        asyncio.run(run_for(heartbeat, 0.2))

    assert renew_calls(store) == 1 and heartbeat.renewals == 0
    assert heartbeat.stop_reason is reason
    assert store.records[JOB_ID] == before
    assert any(f"stopping lease renewal ({reason.value})" in r.getMessage() for r in caplog.records)


def test_missing_record_stops_renewal_and_creates_nothing() -> None:
    """Verify an expired/removed record ends the heartbeat after one attempt.

    Called by pytest with an empty fake store.
    """
    store = FakeWorkerJobStore()
    heartbeat = LeaseHeartbeat(store, JOB_ID, "mine", FAST)

    asyncio.run(run_for(heartbeat, 0.15))

    assert renew_calls(store) == 1 and store.records == {}
    assert heartbeat.stop_reason is StopReason.MISSING


def test_processing_cap_stops_renewal(caplog: pytest.LogCaptureFixture) -> None:
    """Verify renewal stops once processing has lasted `max_processing_seconds`.

    Called by pytest with an injected clock: renewals happen while the clock
    is below the 60 s cap, then the clock jumps past it and the heartbeat
    stops by itself with an ERROR, making no further renewal calls.
    """
    store = owned_store()
    fake_time = {"now": 0.0}

    async def scenario() -> LeaseHeartbeat:
        """Renew for a while, jump the clock past the cap, wait for the stop.

        Called by `asyncio.run`; returns the heartbeat.
        """
        heartbeat = LeaseHeartbeat(store, JOB_ID, "mine", FAST, clock=lambda: fake_time["now"])
        heartbeat.start()
        await asyncio.sleep(0.1)
        assert heartbeat.renewals >= 1
        calls_before_cap = renew_calls(store)
        fake_time["now"] = 60.0
        for _ in range(100):
            if not heartbeat.running:
                break
            await asyncio.sleep(0.01)
        assert renew_calls(store) <= calls_before_cap + 1  # at most one already past its check
        await heartbeat.stop()
        return heartbeat

    with caplog.at_level(logging.ERROR, logger=LOGGER):
        heartbeat = asyncio.run(scenario())

    assert heartbeat.stop_reason is StopReason.MAX_PROCESSING
    assert any(r.levelname == "ERROR" and "no longer renewing" in r.getMessage() for r in caplog.records)


# --- Timing validation -------------------------------------------------------


def test_default_timing_is_the_approved_30_10_300() -> None:
    """Verify the heartbeat defaults: 30 s lease, 10 s interval, 300 s cap.

    Called by pytest.
    """
    assert HeartbeatTiming() == HeartbeatTiming(lease_seconds=30, interval_seconds=10.0, max_processing_seconds=300.0)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"interval_seconds": 0}, "interval must be greater than zero"),
        ({"interval_seconds": -1}, "interval must be greater than zero"),
        ({"lease_seconds": 0}, "Lease duration must be greater than zero"),
        ({"lease_seconds": -30}, "Lease duration must be greater than zero"),
        ({"lease_seconds": 30, "interval_seconds": 15}, "must be shorter than the lease"),
        ({"lease_seconds": 30, "interval_seconds": 20}, "must be shorter than the lease"),
        ({"lease_seconds": 30, "max_processing_seconds": 30}, "must be greater than the lease"),
        ({"lease_seconds": 30, "max_processing_seconds": 10}, "must be greater than the lease"),
    ],
)
def test_invalid_timing_is_rejected(kwargs: dict, message: str) -> None:
    """Verify each unsafe timing combination raises `ValueError` with a clear message.

    Called by pytest per invalid combination.
    """
    with pytest.raises(ValueError, match=message):
        HeartbeatTiming(**kwargs)


def test_borderline_valid_timing_is_accepted() -> None:
    """Verify a just-valid combination (2 x 14 s < 30 s lease < 31 s cap) is accepted.

    Called by pytest.
    """
    timing = HeartbeatTiming(lease_seconds=30, interval_seconds=14, max_processing_seconds=31)

    assert timing.interval_seconds == 14
