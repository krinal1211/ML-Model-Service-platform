"""In-memory stand-ins for Redis and RabbitMQ used by job tests (not a test module)."""

from datetime import datetime, timezone
from io import BytesIO
from typing import Callable
from uuid import UUID

from PIL import Image

from app.schemas.job import JobMessage
from app.schemas.prediction import PredictionItem
from app.services.job_store import (
    ClaimOutcome,
    ClaimResult,
    NewJobRecord,
    RECOVERY_READ_FIELDS,
    RecoveryKind,
    RecoveryMarkOutcome,
    RecoveryMarkResult,
    RenewResult,
    TransitionOutcome,
)


def make_png_bytes() -> bytes:
    """Create a small valid PNG for job submission tests.

    Called by service and API tests with no input; returns encoded bytes.
    """
    output = BytesIO()
    Image.new("RGB", (48, 32), color=(120, 80, 40)).save(output, format="PNG")
    return output.getvalue()


class FakeJobStore:
    """Record Redis operations in memory and optionally fail them on demand."""

    def __init__(self) -> None:
        """Start with no records and no injected failures.

        Called by tests with no input; tests set `fail_create`/`fail_delete` to
        an exception instance to simulate Redis errors.
        """
        self.records: dict[UUID, NewJobRecord] = {}
        self.hashes: dict[UUID, dict[str, str]] = {}
        self.deleted: list[UUID] = []
        self.fail_create: Exception | None = None
        self.fail_delete: Exception | None = None
        self.fail_get: Exception | None = None
        self.closed = False

    async def create(self, record: NewJobRecord) -> None:
        """Store a record (and its Redis-style hash), or raise the configured failure.

        Called by `JobService.submit` with a new record; returns nothing.
        """
        if self.fail_create is not None:
            raise self.fail_create
        self.records[record.job_id] = record
        self.hashes[record.job_id] = record.to_redis_fields()

    async def get(self, job_id: UUID) -> dict[str, str] | None:
        """Return a copy of the stored hash, None if absent, or raise the configured failure.

        Called by `JobService.get_status`; tests may also put arbitrary hashes
        into `hashes` to simulate any worker state.
        """
        if self.fail_get is not None:
            raise self.fail_get
        fields = self.hashes.get(job_id)
        return dict(fields) if fields is not None else None

    async def delete(self, job_id: UUID) -> None:
        """Remove a record, or raise the configured failure.

        Called by `JobService` cleanup with a job ID; returns nothing.
        """
        if self.fail_delete is not None:
            raise self.fail_delete
        self.records.pop(job_id, None)
        self.hashes.pop(job_id, None)
        self.deleted.append(job_id)

    async def close(self) -> None:
        """Mark the fake store closed.

        Called by `JobService.close` at app shutdown; returns nothing.
        """
        self.closed = True


class FakePublisher:
    """Record published messages and replay a scripted list of outcomes."""

    def __init__(self, outcomes: list[Exception | None] | None = None) -> None:
        """Prepare outcomes consumed one per publish call (None = success).

        Called by tests with an optional outcome list; once it is exhausted,
        every further publish succeeds.
        """
        self.outcomes = list(outcomes or [])
        self.attempts: list[JobMessage] = []
        self.closed = False

    async def publish(self, message: JobMessage) -> None:
        """Record the attempt, then succeed or raise the next scripted error.

        Called by `JobService` with a job message; returns nothing.
        """
        self.attempts.append(message)
        outcome = self.outcomes.pop(0) if self.outcomes else None
        if outcome is not None:
            raise outcome

    async def close(self) -> None:
        """Mark the fake publisher closed.

        Called by `JobService.close` at app shutdown; returns nothing.
        """
        self.closed = True


class FakeWorkerJobStore:
    """Python mirror of the Redis Lua scripts, with a clock tests can advance.

    Records are plain dicts keyed by job ID. `now` (seconds) stands in for the
    Redis server clock used by leases; `failures` maps an operation name
    ("claim", "complete", "fail", "release", "renew") to an exception raised once.
    """

    def __init__(self) -> None:
        """Start empty at time zero with no injected failures.

        Called by worker tests with no input.
        """
        self.records: dict[UUID, dict] = {}
        self.now = 0.0
        self.failures: dict[str, Exception] = {}
        self.operations: list[str] = []

    def add(self, job_id: UUID, **fields) -> dict:
        """Insert a record (QUEUED, 0 attempts by default) and return it.

        Called by tests to set up the state a delivery will find.
        """
        record = {"status": "QUEUED", "attempts": 0, **fields}
        self.records[job_id] = record
        return record

    def _maybe_fail(self, operation: str) -> None:
        """Raise and forget the injected failure for `operation`, if any.

        Called at the start of every fake operation; records the call.
        """
        self.operations.append(operation)
        if operation in self.failures:
            raise self.failures.pop(operation)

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
        """Apply the same rules as `_CLAIM_SCRIPT`.

        Called by `JobProcessor.process`; returns a `ClaimResult`.
        """
        self._maybe_fail("claim")
        record = self.records.get(job_id)
        if record is None:
            return ClaimResult(ClaimOutcome.MISSING)
        if record["status"] in ("COMPLETED", "FAILED"):
            return ClaimResult(ClaimOutcome.FINISHED, record["attempts"])
        if record["status"] == "PROCESSING" and record.get("lease_expires_at", 0) > self.now:
            return ClaimResult(ClaimOutcome.BUSY, record["attempts"])
        if record["attempts"] >= max_attempts:
            record.update(status="FAILED", error=exhausted_error)
            record.pop("lease_token", None)
            return ClaimResult(ClaimOutcome.EXHAUSTED, record["attempts"])
        record["attempts"] += 1
        record.update(status="PROCESSING", lease_token=token, lease_expires_at=self.now + lease_seconds)
        return ClaimResult(ClaimOutcome.CLAIMED, record["attempts"])

    def _guard(self, job_id: UUID, token: str) -> TransitionOutcome | None:
        """Apply `_TRANSITION_GUARD`: return a blocking outcome, or None if allowed.

        Called by the three transition fakes with the job ID and claim token.
        """
        record = self.records.get(job_id)
        if record is None:
            return TransitionOutcome.MISSING
        if record["status"] in ("COMPLETED", "FAILED"):
            return TransitionOutcome.ALREADY_FINISHED
        if record["status"] != "PROCESSING" or record.get("lease_token") != token:
            return TransitionOutcome.LEASE_LOST
        return None

    async def complete(
        self, job_id: UUID, *, token: str, predictions: list[PredictionItem], now: datetime
    ) -> TransitionOutcome:
        """Apply `_COMPLETE_SCRIPT`.

        Called by `JobProcessor` after inference; returns the outcome.
        """
        self._maybe_fail("complete")
        blocked = self._guard(job_id, token)
        if blocked:
            return blocked
        record = self.records[job_id]
        record.update(status="COMPLETED", result=[item.model_dump() for item in predictions])
        record.pop("lease_token", None)
        return TransitionOutcome.OK

    async def fail(self, job_id: UUID, *, token: str, error: str, now: datetime) -> TransitionOutcome:
        """Apply `_FAIL_SCRIPT`.

        Called by `JobProcessor` for permanent or final failures; returns the outcome.
        """
        self._maybe_fail("fail")
        blocked = self._guard(job_id, token)
        if blocked:
            return blocked
        record = self.records[job_id]
        record.update(status="FAILED", error=error)
        record.pop("lease_token", None)
        return TransitionOutcome.OK

    async def release_for_retry(
        self, job_id: UUID, *, token: str, error: str, now: datetime
    ) -> TransitionOutcome:
        """Apply `_RELEASE_SCRIPT`.

        Called by `JobProcessor` after a temporary error; returns the outcome.
        """
        self._maybe_fail("release")
        blocked = self._guard(job_id, token)
        if blocked:
            return blocked
        record = self.records[job_id]
        record.update(status="QUEUED", last_error=error)
        record.pop("lease_token", None)
        record.pop("lease_expires_at", None)
        return TransitionOutcome.OK


    async def renew_lease(self, job_id: UUID, *, token: str, lease_seconds: int) -> RenewResult:
        """Apply `_RENEW_SCRIPT`: extend only `lease_expires_at` for the lease holder.

        Called by worker tests (and later the lease heartbeat) with the claim
        token; returns a `RenewResult` (`late` when the lease had already
        expired but the token still owned the job). Never creates a record
        and never changes status, attempts or other fields.
        """
        self._maybe_fail("renew")
        if lease_seconds <= 0:
            raise ValueError(f"lease_seconds must be greater than zero, got {lease_seconds}.")
        blocked = self._guard(job_id, token)
        if blocked:
            return RenewResult(blocked)
        record = self.records[job_id]
        late = record.get("lease_expires_at", 0) <= self.now
        record["lease_expires_at"] = self.now + lease_seconds
        return RenewResult(TransitionOutcome.OK, late=late)


class FakeDelivery:
    """Stand-in for an aio-pika incoming message that records what was done to it."""

    def __init__(self, body: bytes, message_id: str | None = None) -> None:
        """Hold the message body, its optional `message_id` and an empty action log.

        Called by consumer tests with a body (and a job ID for delayed copies).
        """
        self.body = body
        self.message_id = message_id
        self.actions: list[tuple[str, bool | None]] = []

    async def ack(self) -> None:
        """Record an ACK.

        Called by `handle_delivery`.
        """
        self.actions.append(("ack", None))

    async def nack(self, requeue: bool = True) -> None:
        """Record a NACK and whether it requeues.

        Called by `handle_delivery`.
        """
        self.actions.append(("nack", requeue))

    async def reject(self, requeue: bool = False) -> None:
        """Record a REJECT and whether it requeues.

        Called by `handle_delivery`.
        """
        self.actions.append(("reject", requeue))


class FakeRecoveryStore:
    """In-memory stand-in for the Redis side of the recovery sweep (M3.4b).

    Records are dicts of string fields keyed by job ID, like Redis hashes.
    `now` (epoch seconds) plays the Redis clock. `mark_for_recovery` follows
    the same rules, in the same order, as `_MARK_RECOVERY_SCRIPT` (whose real
    behaviour is tested against Redis). SCAN is paged `page_size` IDs at a
    time, or follows `pages` exactly when a test sets it (to script
    duplicates). `failures` maps "scan", "read" or "mark" to an exception
    raised once; `before_read` / `before_mark` hooks let a test change or
    delete a record at exactly that moment.
    """

    BASE_TIME = 1_800_000_000.0

    def __init__(self, page_size: int = 3) -> None:
        """Start empty at `BASE_TIME`.

        Called by recovery tests with an optional SCAN page size.
        """
        self.records: dict[UUID, dict[str, str]] = {}
        self.now = self.BASE_TIME
        self.page_size = page_size
        self.pages: list[list[UUID]] | None = None
        self.failures: dict[str, Exception] = {}
        self.before_read: Callable[[UUID], None] | None = None
        self.before_mark: Callable[[UUID], None] | None = None
        self.mark_calls: list[dict] = []
        self.scan_calls: list[dict] = []

    @staticmethod
    def iso(epoch: float) -> str:
        """Format epoch seconds the way the API/worker write `updated_at`.

        Called by the record helpers below.
        """
        return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()

    def add(self, job_id: UUID, status: str, **fields: str) -> dict[str, str]:
        """Insert a record with valid message fields for `job_id`; return it.

        Called by tests; `fields` override or extend the defaults.
        """
        created = self.iso(self.now - 3600)
        record = {
            "job_id": str(job_id),
            "status": status,
            "image_ref": f"{job_id}.png",
            "content_type": "image/png",
            "created_at": created,
            "updated_at": created,
            "attempts": "0",
            **fields,
        }
        self.records[job_id] = record
        return record

    def add_queued(self, job_id: UUID, age_seconds: float, **fields: str) -> dict[str, str]:
        """Insert a QUEUED record last updated `age_seconds` ago.

        Called by tests.
        """
        return self.add(job_id, "QUEUED", updated_at=self.iso(self.now - age_seconds), **fields)

    def add_processing(
        self, job_id: UUID, token: str, expired_seconds_ago: float, **fields: str
    ) -> dict[str, str]:
        """Insert a PROCESSING record whose lease ended `expired_seconds_ago` (negative = still valid).

        Called by tests.
        """
        return self.add(
            job_id, "PROCESSING", attempts="1", lease_token=token,
            lease_expires_at=f"{self.now - expired_seconds_ago:.6f}", **fields,
        )

    def _maybe_fail(self, operation: str) -> None:
        """Raise and forget the injected failure for `operation`, if any.

        Called at the start of each fake operation.
        """
        if operation in self.failures:
            raise self.failures.pop(operation)

    async def scan_job_ids(self, cursor: int = 0, *, count: int = 100, match: str = "job:*") -> tuple[int, list[UUID]]:
        """Return one SCAN page and the next cursor (0 when done).

        Called by the sweep; IDs are snapshotted from the records when the
        sweep starts (cursor 0), like a SCAN over a key space that only
        guarantees keys present for the whole scan.
        """
        self._maybe_fail("scan")
        self.scan_calls.append({"cursor": cursor, "count": count, "match": match})
        if self.pages is not None:
            page = self.pages[cursor]
            return (cursor + 1 if cursor + 1 < len(self.pages) else 0), list(page)
        if cursor == 0:
            self._snapshot = sorted(self.records, key=str)
        page = self._snapshot[cursor:cursor + self.page_size]
        next_cursor = cursor + self.page_size
        return (next_cursor if next_cursor < len(self._snapshot) else 0), page

    async def get_recovery_fields(self, job_id: UUID) -> dict[str, str] | None:
        """Return the sweep's fields of a record, or None if it is gone.

        Called by the sweep after SCAN; runs `before_read` first.
        """
        if self.before_read:
            self.before_read(job_id)
        self._maybe_fail("read")
        record = self.records.get(job_id)
        if record is None:
            return None
        return {name: record[name] for name in RECOVERY_READ_FIELDS if name in record}

    async def mark_for_recovery(
        self,
        job_id: UUID,
        *,
        kind: RecoveryKind,
        observed: str,
        threshold_seconds: float,
        remark_interval_seconds: float,
    ) -> RecoveryMarkResult:
        """Apply `_MARK_RECOVERY_SCRIPT`'s rules to the in-memory record.

        Called by the sweep; runs `before_mark` first and records the call.
        Writes only `recovered_at` and `recovery_count` when MARKED.
        """
        if self.before_mark:
            self.before_mark(job_id)
        self._maybe_fail("mark")
        self.mark_calls.append({"job_id": job_id, "kind": kind, "observed": observed,
                                "threshold": threshold_seconds, "interval": remark_interval_seconds})
        record = self.records.get(job_id)
        if record is None:
            return RecoveryMarkResult(RecoveryMarkOutcome.MISSING)
        count = int(record.get("recovery_count", "0"))

        def result(outcome: RecoveryMarkOutcome) -> RecoveryMarkResult:
            """Build a result carrying the current count."""
            return RecoveryMarkResult(outcome, count)

        status = record["status"]
        if status in ("COMPLETED", "FAILED"):
            return result(RecoveryMarkOutcome.FINISHED)
        if status != kind.value:
            return result(RecoveryMarkOutcome.STATE_CHANGED)
        if kind is RecoveryKind.QUEUED:
            if record.get("updated_at") != observed:
                return result(RecoveryMarkOutcome.STATE_CHANGED)
            try:
                updated = datetime.fromisoformat(observed)
            except ValueError:
                return result(RecoveryMarkOutcome.INVALID_RECORD)
            if updated.tzinfo is None:
                return result(RecoveryMarkOutcome.INVALID_RECORD)
            if self.now - updated.timestamp() < threshold_seconds:
                return result(RecoveryMarkOutcome.NOT_STALE)
        else:
            if record.get("lease_token") != observed:
                return result(RecoveryMarkOutcome.STATE_CHANGED)
            if self.now - float(record["lease_expires_at"]) < threshold_seconds:
                return result(RecoveryMarkOutcome.LEASE_ACTIVE)
        recovered = record.get("recovered_at")
        if recovered is not None and self.now - float(recovered) < remark_interval_seconds:
            return result(RecoveryMarkOutcome.RECENTLY_RECOVERED)
        count += 1
        record["recovered_at"] = f"{self.now:.6f}"
        record["recovery_count"] = str(count)
        return result(RecoveryMarkOutcome.MARKED)
