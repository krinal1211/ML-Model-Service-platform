"""Recovery sweep for jobs whose RabbitMQ message is probably gone (M3.4).

Some failures leave a Redis record that says QUEUED or PROCESSING while no
message for the job exists anymore: the API dying between creating the record
and the confirmed publish, two uncertain publishes, a delayed copy lost by the
broker, or a stuck worker holding the only message after the processing cap.
Nothing else re-checks such jobs, so they would wait for their TTL.

`JobRecoverySweep.sweep` walks the `job:*` keys with SCAN and, for each QUEUED
or PROCESSING record, asks `JobStore.mark_for_recovery` (one atomic Lua
script, Redis clock) whether the job is stuck. Only when the mark succeeds is
the original job message rebuilt and published again with the existing
`JobPublisher` (publisher confirms, mandatory, persistent). A duplicate
message is harmless: the worker's atomic claim resolves it (BUSY/FINISHED).

The sweep never changes status, attempts or lease ownership and never touches
existing RabbitMQ messages. It does not yet give up on a job: recovery
exhaustion and DLQ handling are a later, separate design, and `recovery_count`
is deliberately not used here (it is incremented before publishing, so a
RabbitMQ outage would otherwise use up a job's allowance).
"""

from collections import Counter
from dataclasses import dataclass, field
import logging
import math
from typing import Protocol
from uuid import UUID

from pydantic import ValidationError

from app.schemas.job import JobMessage, JobStatus
from app.services.job_queue import JobPublishFailedError, JobPublishUncertainError
from app.services.job_store import (
    JOB_KEY_PREFIX,
    JobRecordUnreadableError,
    JobStoreError,
    RecoveryKind,
    RecoveryMarkOutcome,
    RecoveryMarkResult,
)

logger = logging.getLogger(__name__)

# Stop reasons reported in `SweepReport.stopped_early`.
STOP_MARK_LIMIT = "mark limit reached"
STOP_REDIS_UNAVAILABLE = "redis unavailable"
STOP_PUBLISH_FAILED = "publish failed"


class RecoveryPublisher(Protocol):
    """The publishing the sweep needs: the existing `JobPublisher` (or a test fake).

    Declared here rather than imported from `job_service`, because that
    module imports the image preprocessing (torch); the maintenance process
    must stay free of the ML stack.
    """

    async def publish(self, message: JobMessage) -> None:
        """Queue a message with confirms, or raise `JobPublishFailedError`/`JobPublishUncertainError`."""


class RecoveryStore(Protocol):
    """The Redis operations the sweep needs (real `JobStore` or a test fake)."""

    async def scan_job_ids(
        self, cursor: int = 0, *, count: int = 100, match: str = f"{JOB_KEY_PREFIX}*"
    ) -> tuple[int, list[UUID]]:
        """Run one SCAN step; return (next cursor, job IDs)."""

    async def get_recovery_fields(self, job_id: UUID) -> dict[str, str] | None:
        """Return the fields the sweep needs, or None if the record is gone."""

    async def mark_for_recovery(
        self,
        job_id: UUID,
        *,
        kind: RecoveryKind,
        observed: str,
        threshold_seconds: float,
        remark_interval_seconds: float,
    ) -> RecoveryMarkResult:
        """Atomically mark a still-stuck job, or say why not."""


@dataclass(frozen=True)
class RecoverySettings:
    """Thresholds and limits of one recovery sweep.

    `queued_stale_seconds`: how long a QUEUED job must have waited.
    `processing_grace_seconds`: how long ago a PROCESSING lease must have
    expired. `remark_interval_seconds`: the minimum time before the same job
    may be marked (and republished) again. `max_marks_per_sweep`: successful
    marks after which the sweep stops. `scan_count`: the SCAN COUNT hint.
    `scan_match`: the key pattern (always under `job:`; tests narrow it).
    """

    queued_stale_seconds: float = 300
    processing_grace_seconds: float = 60
    remark_interval_seconds: float = 300
    max_marks_per_sweep: int = 100
    scan_count: int = 100
    scan_match: str = f"{JOB_KEY_PREFIX}*"

    def __post_init__(self) -> None:
        """Reject settings that would make the sweep unsafe or meaningless.

        Called automatically on construction; raises `ValueError` naming the
        problem. The re-mark interval must be positive, or the same job could
        be republished on every sweep.
        """
        for name in ("queued_stale_seconds", "processing_grace_seconds"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite number >= 0, got {value}.")
        if not math.isfinite(self.remark_interval_seconds) or self.remark_interval_seconds <= 0:
            raise ValueError(
                f"remark_interval_seconds must be greater than zero, got {self.remark_interval_seconds}."
            )
        if self.max_marks_per_sweep <= 0 or self.scan_count <= 0:
            raise ValueError("max_marks_per_sweep and scan_count must be greater than zero.")
        if not self.scan_match.startswith(JOB_KEY_PREFIX):
            raise ValueError(f"scan_match must start with {JOB_KEY_PREFIX!r}, got {self.scan_match!r}.")


@dataclass
class SweepReport:
    """What one sweep did, for logging and tests.

    `scanned` counts scanned job IDs (including SCAN duplicates); `marked`
    successful atomic marks; `published` confirmed republishes;
    `publish_failures` marks whose publish failed (kept for a later sweep);
    `candidate_errors` jobs skipped because of a record problem or an
    unexpected error; `skipped` maps a reason (an outcome such as NOT_STALE,
    or "missing", "finished", "duplicate in sweep"...) to a count;
    `stopped_early` is None, or why the sweep ended before SCAN finished.
    """

    scanned: int = 0
    marked: int = 0
    published: int = 0
    publish_failures: int = 0
    candidate_errors: int = 0
    skipped: Counter = field(default_factory=Counter)
    stopped_early: str | None = None


class _StopSweep(Exception):
    """Internal signal from `_recover_one` that the whole sweep must end now."""

    def __init__(self, reason: str) -> None:
        """Carry the stop reason for `SweepReport.stopped_early`.

        Raised by `_recover_one` when publishing fails.
        """
        super().__init__(reason)
        self.reason = reason


class JobRecoverySweep:
    """Find stuck QUEUED/PROCESSING jobs and republish their messages once."""

    def __init__(
        self, *, store: RecoveryStore, publisher: RecoveryPublisher, settings: RecoverySettings
    ) -> None:
        """Wire the Redis store, the existing job publisher and the sweep settings.

        Called by the (future) maintenance process or tests. `publisher` is
        the same `JobPublisher` the API uses (or a fake); the sweep never
        closes it, because its owner does.
        """
        self.store = store
        self.publisher = publisher
        self.settings = settings

    async def sweep(self) -> SweepReport:
        """Run one complete recovery pass over all job keys; never raises for Redis/RabbitMQ.

        Called periodically by the (future) maintenance loop or by tests.
        Follows SCAN cursors until Redis returns cursor 0, handling one job at
        a time (only the current SCAN batch and the IDs marked in this sweep
        are held in memory). Ends early when `max_marks_per_sweep` marks
        succeeded, when Redis becomes unavailable (the sweep is abandoned;
        the next one starts afresh) or when a publish fails (RabbitMQ is
        probably unavailable, so no further jobs are marked). Problems with a
        single record are logged and counted, and the sweep carries on.
        Returns the `SweepReport`.
        """
        report = SweepReport()
        marked_ids: set[UUID] = set()
        cursor = 0
        try:
            while True:
                cursor, job_ids = await self.store.scan_job_ids(
                    cursor, count=self.settings.scan_count, match=self.settings.scan_match
                )
                for job_id in job_ids:
                    report.scanned += 1
                    if job_id in marked_ids:
                        report.skipped["duplicate in sweep"] += 1
                        continue
                    await self._recover_one_safely(job_id, report, marked_ids)
                    if report.marked >= self.settings.max_marks_per_sweep:
                        report.stopped_early = STOP_MARK_LIMIT
                        return self._finish(report)
                if cursor == 0:
                    return self._finish(report)
        except _StopSweep as stop:
            report.stopped_early = stop.reason
        except JobStoreError:
            logger.warning("Recovery sweep abandoned: Redis is unavailable.", exc_info=True)
            report.stopped_early = STOP_REDIS_UNAVAILABLE
        return self._finish(report)

    async def _recover_one_safely(self, job_id: UUID, report: SweepReport, marked_ids: set[UUID]) -> None:
        """Run `_recover_one`, turning a single job's unexpected error into a count.

        Called by `sweep` per scanned job. Redis outages (`JobStoreError`) and
        the publish-failure stop signal propagate, because they end the sweep;
        an unreadable key or any other error is logged, counted in
        `candidate_errors`, and the sweep moves on to the next job.
        """
        try:
            await self._recover_one(job_id, report, marked_ids)
        except JobRecordUnreadableError:
            logger.warning("Recovery: job %s has an unreadable record; skipping.", job_id, exc_info=True)
            report.candidate_errors += 1
        except (_StopSweep, JobStoreError):
            raise
        except Exception:
            logger.exception("Recovery: unexpected error for job %s; skipping it.", job_id)
            report.candidate_errors += 1

    async def _recover_one(self, job_id: UUID, report: SweepReport, marked_ids: set[UUID]) -> None:
        """Mark one job atomically if it is stuck, then republish its message.

        Called by `_recover_one_safely`. Reads the record (gone → "missing"),
        maps its status to a recovery kind (COMPLETED/FAILED → "finished"),
        and rebuilds the original message *before* marking, so a record that
        cannot form a valid message is never marked. The Lua mark is the only
        judge of staleness, ownership and the re-mark interval; any refusal
        is counted under its outcome name and nothing is published. After a
        successful mark the message is published with confirms; if that
        fails, the mark stays in Redis (a later sweep retries after the
        re-mark interval) and `_StopSweep` ends this sweep.
        """
        fields = await self.store.get_recovery_fields(job_id)
        if fields is None:
            report.skipped["missing"] += 1
            return
        status = fields.get("status")
        if status in (JobStatus.COMPLETED.value, JobStatus.FAILED.value):
            report.skipped["finished"] += 1
            return
        candidate = self._candidate(status, fields)
        if candidate is None:
            logger.warning("Recovery: job %s has status %r without the fields to recover it.", job_id, status)
            report.candidate_errors += 1
            return
        kind, observed, threshold = candidate
        message = self._rebuild_message(job_id, fields)
        if message is None:
            report.candidate_errors += 1
            return

        result = await self.store.mark_for_recovery(
            job_id,
            kind=kind,
            observed=observed,
            threshold_seconds=threshold,
            remark_interval_seconds=self.settings.remark_interval_seconds,
        )
        if result.outcome is not RecoveryMarkOutcome.MARKED:
            report.skipped[result.outcome.value] += 1
            return
        marked_ids.add(job_id)
        report.marked += 1

        try:
            await self.publisher.publish(message)
        except (JobPublishFailedError, JobPublishUncertainError) as exc:
            report.publish_failures += 1
            logger.warning(
                "Recovery: job %s marked (%s, recovery %d) but its message was not confirmed (%s); "
                "keeping the record, a later sweep retries; stopping this sweep.",
                job_id, kind.value, result.recovery_count, exc,
            )
            raise _StopSweep(STOP_PUBLISH_FAILED) from exc
        report.published += 1
        logger.warning(
            "Recovery: republished %s job %s (recovery %d).", kind.value, job_id, result.recovery_count
        )

    def _candidate(self, status: str | None, fields: dict[str, str]) -> tuple[RecoveryKind, str, float] | None:
        """Map a record to (kind, observed value, threshold), or None if it cannot be judged.

        Called by `_recover_one`. QUEUED uses the exact `updated_at` read and
        the stale threshold; PROCESSING uses the `lease_token` read and the
        grace period. Returns None for any other status or a missing field.
        """
        if status == JobStatus.QUEUED.value and fields.get("updated_at"):
            return RecoveryKind.QUEUED, fields["updated_at"], self.settings.queued_stale_seconds
        if status == JobStatus.PROCESSING.value and fields.get("lease_token"):
            return RecoveryKind.PROCESSING, fields["lease_token"], self.settings.processing_grace_seconds
        return None

    def _rebuild_message(self, job_id: UUID, fields: dict[str, str]) -> JobMessage | None:
        """Rebuild the job's original message from its record, or None if invalid.

        Called by `_recover_one` before marking. The API published
        `submitted_at` equal to the record's `created_at`, so the rebuilt body
        matches the original message; the same validation as on publish
        applies (image reference must belong to the job). Logs and returns
        None when a field is missing or invalid.
        """
        try:
            return JobMessage(
                job_id=job_id,
                image_ref=fields["image_ref"],
                content_type=fields["content_type"],
                submitted_at=fields["created_at"],
            )
        except (KeyError, ValidationError, ValueError):
            logger.warning("Recovery: job %s cannot be rebuilt into a valid message; skipping.", job_id)
            return None

    def _finish(self, report: SweepReport) -> SweepReport:
        """Log a one-line summary of the sweep and return the report.

        Called by `sweep` on every exit path.
        """
        logger.info(
            "Recovery sweep: scanned %d, marked %d, published %d, publish failures %d, "
            "record errors %d, skipped %s%s.",
            report.scanned, report.marked, report.published, report.publish_failures,
            report.candidate_errors, dict(report.skipped),
            f", stopped early ({report.stopped_early})" if report.stopped_early else "",
        )
        return report
