"""Lease heartbeat: keep a claimed job's Redis lease alive during long inference.

A worker that claims a job gets a lease (M2) that expires after
`lease_seconds`. Without renewal, a slow inference could outlive its lease and
another delivery could take the job over. `LeaseHeartbeat` runs next to the
inference (which runs in a worker thread, so the event loop stays free) and
renews the lease every `interval_seconds` through `JobStore.renew_lease`.

Safety rules:
- Stopping only sets an `asyncio.Event` and then waits for the heartbeat task
  to finish; a Redis call that is already running is never cancelled (doing so
  could leave a Redis connection in an unknown state).
- Renewal stops for good when Redis shows the job is no longer ours
  (LEASE_LOST, ALREADY_FINISHED, MISSING); the final complete/fail/release
  guard then refuses any write, so nothing is overwritten.
- Renewal also stops after `max_processing_seconds`, so a hung inference
  cannot keep a job forever: its lease then expires and another delivery can
  take over.
- Temporary Redis errors are logged and retried at the next interval.
"""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
import logging
from typing import Protocol
from uuid import UUID

from app.services.job_store import JobStoreError, RenewResult, TransitionOutcome

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HeartbeatTiming:
    """Lease length, renewal interval and processing cap for one heartbeat.

    Defaults are the approved M3.3 values: a 30 s lease renewed every 10 s
    (so two renewals can be missed before it expires), with renewal stopping
    after 300 s of processing.
    """

    lease_seconds: int = 30
    interval_seconds: float = 10.0
    max_processing_seconds: float = 300.0

    def __post_init__(self) -> None:
        """Reject timing that could let a healthy worker lose its lease.

        Called automatically when the dataclass is created (worker startup or
        tests). Raises `ValueError` naming the problem when the interval or
        lease is not positive, when two intervals are not shorter than the
        lease, or when the processing cap is not longer than the lease.
        """
        if self.interval_seconds <= 0:
            raise ValueError(f"Heartbeat interval must be greater than zero, got {self.interval_seconds}.")
        if self.lease_seconds <= 0:
            raise ValueError(f"Lease duration must be greater than zero, got {self.lease_seconds}.")
        if 2 * self.interval_seconds >= self.lease_seconds:
            raise ValueError(
                f"Two heartbeat intervals ({2 * self.interval_seconds} s) must be shorter than "
                f"the lease ({self.lease_seconds} s)."
            )
        if self.max_processing_seconds <= self.lease_seconds:
            raise ValueError(
                f"Processing cap ({self.max_processing_seconds} s) must be greater than "
                f"the lease ({self.lease_seconds} s)."
            )


class StopReason(StrEnum):
    """Why a heartbeat stopped renewing."""

    STOPPED = "stopped"  # `stop()` was called: processing finished normally.
    LEASE_LOST = "lease_lost"  # Another delivery owns the job (or it was released).
    ALREADY_FINISHED = "already_finished"  # The job is COMPLETED or FAILED.
    MISSING = "missing"  # The record expired or was removed.
    MAX_PROCESSING = "max_processing"  # The processing cap was reached.


_STOP_FOR_OUTCOME = {
    TransitionOutcome.LEASE_LOST: StopReason.LEASE_LOST,
    TransitionOutcome.ALREADY_FINISHED: StopReason.ALREADY_FINISHED,
    TransitionOutcome.MISSING: StopReason.MISSING,
}


class LeaseRenewer(Protocol):
    """The one store operation the heartbeat needs (real `JobStore` or a fake)."""

    async def renew_lease(self, job_id: UUID, *, token: str, lease_seconds: int) -> RenewResult:
        """Extend the caller's lease if it still owns the job."""


class LeaseHeartbeat:
    """Renew one job's lease periodically until stopped, lost, or capped.

    Used as `async with LeaseHeartbeat(...):` around the inference step: it
    starts on entry and on exit waits until it has fully stopped. After it
    stops, `stop_reason` says why and `renewals` counts successful renewals.
    """

    def __init__(
        self,
        store: LeaseRenewer,
        job_id: UUID,
        token: str,
        timing: HeartbeatTiming,
        clock: Callable[[], float] | None = None,
    ) -> None:
        """Remember what to renew and how often; nothing runs until `start`.

        Called by the worker's job processor (M3.3c) or tests with the store,
        the claimed job ID, the claim token, the timing and an optional
        monotonic clock (default: the event loop's clock) used for the cap.
        """
        self.store = store
        self.job_id = job_id
        self.token = token
        self.timing = timing
        self._clock = clock
        self._stop_requested = asyncio.Event()
        self._task: asyncio.Task | None = None
        self.renewals = 0
        self.stop_reason: StopReason | None = None

    async def __aenter__(self) -> "LeaseHeartbeat":
        """Start the heartbeat when entering an `async with` block.

        Called by `async with`; returns the running heartbeat.
        """
        self.start()
        return self

    async def __aexit__(self, *exc_info) -> None:
        """Stop the heartbeat and wait for it when leaving the block.

        Called by `async with` on success, error or cancellation; never
        suppresses the block's exception.
        """
        await self.stop()

    def start(self) -> None:
        """Start the background renewal task (once).

        Called by `__aenter__` or tests from inside a running event loop.
        Raises `RuntimeError` if the heartbeat was already started.
        """
        if self._task is not None:
            raise RuntimeError("LeaseHeartbeat was already started.")
        self._task = asyncio.create_task(self._run(), name=f"lease-heartbeat-{self.job_id}")

    async def stop(self) -> None:
        """Ask the heartbeat to stop and wait until it has.

        Called by `__aexit__` or tests; safe to call repeatedly or before
        `start`. Only sets the stop event, so a renewal already in flight
        finishes normally instead of being cancelled. The task is awaited
        through `asyncio.shield`: if the caller itself is cancelled while
        waiting, the renewal still completes and the task then exits by
        itself; the caller's cancellation is re-raised.
        """
        self._stop_requested.set()
        if self._task is None:
            return
        await asyncio.shield(self._task)

    @property
    def running(self) -> bool:
        """Report whether the renewal task has started and not yet finished.

        Called by tests and logs; returns True while renewing.
        """
        return self._task is not None and not self._task.done()

    async def _run(self) -> None:
        """Wait one interval, renew, and repeat until a stop condition is met.

        Called once as the background task by `start`. Never raises: every
        outcome ends with `stop_reason` set. Waiting uses the stop event with
        a timeout, so `stop()` ends the wait at once, while a running
        `renew_lease` call is always allowed to finish.
        """
        clock = self._clock or asyncio.get_running_loop().time
        started = clock()
        while True:
            if await self._wait_for_stop(self.timing.interval_seconds):
                self.stop_reason = StopReason.STOPPED
                return
            if clock() - started >= self.timing.max_processing_seconds:
                logger.error(
                    "Job %s: still processing after %.0f s; no longer renewing its lease so "
                    "another worker can take it over once the lease expires.",
                    self.job_id, self.timing.max_processing_seconds,
                )
                self.stop_reason = StopReason.MAX_PROCESSING
                return
            reason = await self._renew_once()
            if reason is not None:
                self.stop_reason = reason
                return

    async def _wait_for_stop(self, seconds: float) -> bool:
        """Wait up to `seconds` for a stop request; return True if one arrived.

        Called by `_run` between renewals. Only the event wait is timed out,
        never a Redis call.
        """
        try:
            await asyncio.wait_for(self._stop_requested.wait(), timeout=seconds)
        except TimeoutError:
            return False
        return True

    async def _renew_once(self) -> StopReason | None:
        """Renew the lease once and decide whether renewing should continue.

        Called by `_run` every interval. Returns None to keep going (renewed,
        renewed late, or a temporary Redis error to retry next interval), or
        the `StopReason` when Redis shows the job is no longer ours.
        """
        try:
            result = await self.store.renew_lease(
                self.job_id, token=self.token, lease_seconds=self.timing.lease_seconds
            )
        except JobStoreError:
            logger.warning(
                "Job %s: could not renew lease (Redis unavailable); retrying in %.0f s.",
                self.job_id, self.timing.interval_seconds,
            )
            return None
        except Exception:
            logger.exception(
                "Job %s: unexpected error renewing lease; retrying in %.0f s.",
                self.job_id, self.timing.interval_seconds,
            )
            return None

        if result.outcome is TransitionOutcome.OK:
            self.renewals += 1
            if result.late:
                logger.warning(
                    "Job %s: lease had expired before renewal but no other worker had taken "
                    "the job; renewed late.",
                    self.job_id,
                )
            else:
                logger.debug("Job %s: lease renewed for %d s.", self.job_id, self.timing.lease_seconds)
            return None

        reason = _STOP_FOR_OUTCOME[result.outcome]
        logger.warning("Job %s: stopping lease renewal (%s).", self.job_id, reason.value)
        return reason
