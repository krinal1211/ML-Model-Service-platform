"""Redis storage for asynchronous job records.

Each job is one Redis hash at `job:{job_id}` with an expiry (TTL), so finished
or abandoned jobs disappear automatically. The API creates records; the worker
claims and finishes them through small Lua scripts. Redis runs a script as one
uninterruptible step, so "check the state, then change it" can never be
interleaved with another worker doing the same.

Hash fields: job_id, status, image_ref, content_type, created_at, updated_at,
attempts, and while PROCESSING lease_token + lease_expires_at; result (JSON
predictions) when COMPLETED; error when FAILED; last_error after a retry.
While a job is PROCESSING, its lease holder can extend `lease_expires_at`
with `renew_lease` (M3.3 heartbeat).
"""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
import json
from uuid import UUID

from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.core.config import Settings
from app.schemas.job import JobStatus
from app.schemas.prediction import PredictionItem

JOB_KEY_PREFIX = "job:"


class JobStoreError(RuntimeError):
    """Raised when Redis cannot complete a job-record operation."""


class ClaimOutcome(StrEnum):
    """Result of a worker trying to claim a job for one processing attempt."""

    CLAIMED = "CLAIMED"  # This worker now owns the job (status PROCESSING).
    MISSING = "MISSING"  # No record: it expired (TTL) or was cleaned up.
    FINISHED = "FINISHED"  # Already COMPLETED/FAILED: a duplicate delivery.
    BUSY = "BUSY"  # Another worker holds a valid lease right now.
    EXHAUSTED = "EXHAUSTED"  # Attempts used up; the script marked it FAILED.


class TransitionOutcome(StrEnum):
    """Result of a worker finishing, failing or releasing a claimed job."""

    OK = "OK"  # The new state was written.
    MISSING = "MISSING"  # The record expired; nothing was written.
    ALREADY_FINISHED = "ALREADY_FINISHED"  # Another delivery finished it first.
    LEASE_LOST = "LEASE_LOST"  # Another worker re-claimed it after our lease expired.


@dataclass(frozen=True)
class ClaimResult:
    """What `JobStore.claim` decided, plus the attempt number when claimed."""

    outcome: ClaimOutcome
    attempts: int = 0


@dataclass(frozen=True)
class RenewResult:
    """What `JobStore.renew_lease` decided.

    `outcome` is OK when the lease was extended, otherwise why it was not
    (MISSING, ALREADY_FINISHED or LEASE_LOST). `late` is True when the lease
    had already expired but no other worker had taken the job over, so the
    original token still owned it and the renewal was accepted.
    """

    outcome: TransitionOutcome
    late: bool = False


@dataclass(frozen=True)
class NewJobRecord:
    """Fields written to Redis when a job is first accepted."""

    job_id: UUID
    image_ref: str
    content_type: str
    created_at: datetime

    def to_redis_fields(self) -> dict[str, str]:
        """Convert the record into the string fields of a Redis hash.

        Called by `JobStore.create` with no input; returns the hash mapping
        with status QUEUED, zero attempts and ISO-8601 timestamps.
        """
        timestamp = self.created_at.isoformat()
        return {
            "job_id": str(self.job_id),
            "status": JobStatus.QUEUED.value,
            "image_ref": self.image_ref,
            "content_type": self.content_type,
            "created_at": timestamp,
            "updated_at": timestamp,
            "attempts": "0",
        }


# --- Lua scripts -------------------------------------------------------------
# KEYS[1] is always the job key. Times for leases come from Redis' own clock
# (TIME), so workers never disagree about whether a lease has expired.

_CLAIM_SCRIPT = """
if redis.call('EXISTS', KEYS[1]) == 0 then return {'MISSING', '0'} end
local status = redis.call('HGET', KEYS[1], 'status')
local attempts = tonumber(redis.call('HGET', KEYS[1], 'attempts') or '0')
if status == 'COMPLETED' or status == 'FAILED' then return {'FINISHED', tostring(attempts)} end
local t = redis.call('TIME')
local now = tonumber(t[1]) + tonumber(t[2]) / 1000000
if status == 'PROCESSING' then
  local lease = tonumber(redis.call('HGET', KEYS[1], 'lease_expires_at') or '0')
  if lease > now then return {'BUSY', tostring(attempts)} end
end
local ttl = tonumber(ARGV[5])
if attempts >= tonumber(ARGV[3]) then
  redis.call('HSET', KEYS[1], 'status', 'FAILED', 'error', ARGV[6], 'updated_at', ARGV[4])
  redis.call('HDEL', KEYS[1], 'lease_token', 'lease_expires_at')
  redis.call('EXPIRE', KEYS[1], ttl)
  return {'EXHAUSTED', tostring(attempts)}
end
attempts = attempts + 1
redis.call('HSET', KEYS[1], 'status', 'PROCESSING', 'attempts', tostring(attempts),
  'lease_token', ARGV[1], 'lease_expires_at', string.format('%.6f', now + tonumber(ARGV[2])),
  'updated_at', ARGV[4])
redis.call('EXPIRE', KEYS[1], ttl)
return {'CLAIMED', tostring(attempts)}
"""

# Shared guard for the three transitions below: only the current lease holder
# of a PROCESSING job may change it.
_TRANSITION_GUARD = """
if redis.call('EXISTS', KEYS[1]) == 0 then return 'MISSING' end
local status = redis.call('HGET', KEYS[1], 'status')
if status == 'COMPLETED' or status == 'FAILED' then return 'ALREADY_FINISHED' end
if status ~= 'PROCESSING' or redis.call('HGET', KEYS[1], 'lease_token') ~= ARGV[1] then
  return 'LEASE_LOST'
end
"""

# ARGV: token, result JSON, updated_at, ttl
_COMPLETE_SCRIPT = _TRANSITION_GUARD + """
redis.call('HSET', KEYS[1], 'status', 'COMPLETED', 'result', ARGV[2], 'updated_at', ARGV[3])
redis.call('HDEL', KEYS[1], 'lease_token', 'lease_expires_at', 'error')
redis.call('EXPIRE', KEYS[1], tonumber(ARGV[4]))
return 'OK'
"""

# ARGV: token, public error message, updated_at, ttl
_FAIL_SCRIPT = _TRANSITION_GUARD + """
redis.call('HSET', KEYS[1], 'status', 'FAILED', 'error', ARGV[2], 'updated_at', ARGV[3])
redis.call('HDEL', KEYS[1], 'lease_token', 'lease_expires_at')
redis.call('EXPIRE', KEYS[1], tonumber(ARGV[4]))
return 'OK'
"""

# ARGV: token, last error message, updated_at, ttl
_RELEASE_SCRIPT = _TRANSITION_GUARD + """
redis.call('HSET', KEYS[1], 'status', 'QUEUED', 'last_error', ARGV[2], 'updated_at', ARGV[3])
redis.call('HDEL', KEYS[1], 'lease_token', 'lease_expires_at')
redis.call('EXPIRE', KEYS[1], tonumber(ARGV[4]))
return 'OK'
"""


# ARGV: token, lease seconds. Only the current lease holder of a PROCESSING job
# may extend its lease (same guard as above). Writes nothing but
# lease_expires_at: status, attempts, updated_at and the key's TTL are unchanged
# (HSET on an existing hash keeps its TTL). An already expired lease is renewed
# too, because a matching token means no other worker has claimed the job;
# that case is reported as LATE.
_RENEW_SCRIPT = _TRANSITION_GUARD + """
local t = redis.call('TIME')
local now = tonumber(t[1]) + tonumber(t[2]) / 1000000
local previous = tonumber(redis.call('HGET', KEYS[1], 'lease_expires_at') or '0')
redis.call('HSET', KEYS[1], 'lease_expires_at', string.format('%.6f', now + tonumber(ARGV[2])))
if previous <= now then return 'LATE' end
return 'OK'
"""


def job_key(job_id: UUID) -> str:
    """Build the Redis key that holds one job's record.

    Called by `JobStore` methods with a job ID; returns `"job:<job_id>"`.
    """
    return f"{JOB_KEY_PREFIX}{job_id}"


def create_redis_client(settings: Settings) -> Redis:
    """Build the async Redis client used by the API and the worker.

    Called by the app's job-service factory and the worker with settings;
    returns a client that connects lazily on first use, decodes replies to
    `str`, and fails within the configured timeout instead of hanging when
    Redis is down.
    """
    return Redis(
        host=settings.redis_host,
        port=settings.redis_port,
        db=settings.redis_db,
        password=settings.redis_password or None,
        decode_responses=True,
        socket_connect_timeout=settings.redis_timeout_seconds,
        socket_timeout=settings.redis_timeout_seconds,
    )


class JobStore:
    """Create, claim and finish job records in Redis, always with a TTL."""

    def __init__(self, redis: Redis, ttl_seconds: int) -> None:
        """Keep the Redis client and job-record lifetime, and register scripts.

        Called by the API/worker factories (or integration tests) with a client
        and TTL in seconds. Registering a script only prepares it locally; it
        is sent to Redis on first use.
        """
        self.redis = redis
        self.ttl_seconds = ttl_seconds
        self._claim = redis.register_script(_CLAIM_SCRIPT)
        self._complete = redis.register_script(_COMPLETE_SCRIPT)
        self._fail = redis.register_script(_FAIL_SCRIPT)
        self._release = redis.register_script(_RELEASE_SCRIPT)
        self._renew = redis.register_script(_RENEW_SCRIPT)

    async def create(self, record: NewJobRecord) -> None:
        """Write a new QUEUED job record together with its expiry.

        Called by `JobService.submit` after the image is saved. HSET and EXPIRE
        run in one MULTI/EXEC transaction, so a record never exists without a
        TTL (important because Redis is configured with `noeviction`). Raises
        `JobStoreError` if Redis is unreachable or rejects the write.
        """
        key = job_key(record.job_id)
        try:
            async with self.redis.pipeline(transaction=True) as pipeline:
                pipeline.hset(key, mapping=record.to_redis_fields())
                pipeline.expire(key, self.ttl_seconds)
                await pipeline.execute()
        except (RedisError, OSError) as exc:
            raise JobStoreError("Could not create the job record in Redis.") from exc

    async def get(self, job_id: UUID) -> dict[str, str] | None:
        """Read a job's full Redis hash, or None if it does not exist.

        Called by `JobService.get_status` with a job ID. HGETALL is a single
        atomic read, so the fields always belong to one consistent state.
        Returns None for unknown or expired jobs; raises `JobStoreError` if
        Redis cannot be reached.
        """
        try:
            fields = await self.redis.hgetall(job_key(job_id))
        except (RedisError, OSError) as exc:
            raise JobStoreError("Could not read the job record from Redis.") from exc
        return fields or None

    async def delete(self, job_id: UUID) -> None:
        """Remove a job record; succeeds even if it no longer exists.

        Called by `JobService.submit` only when the job was definitely not
        queued. Raises `JobStoreError` if Redis cannot be reached.
        """
        try:
            await self.redis.delete(job_key(job_id))
        except (RedisError, OSError) as exc:
            raise JobStoreError("Could not delete the job record from Redis.") from exc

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
        """Atomically decide whether this delivery may process the job.

        Called by the worker's `JobProcessor` with the job ID, a token unique to
        this attempt, the lease length, the attempt limit, the current time
        (for `updated_at`) and the error to store if attempts are exhausted.
        Counts the attempt *before* processing, so a worker crash still counts.
        Returns a `ClaimResult`; raises `JobStoreError` if Redis fails.
        """
        reply = await self._run(
            self._claim,
            job_id,
            [token, lease_seconds, max_attempts, now.isoformat(), self.ttl_seconds, exhausted_error],
        )
        outcome, attempts = reply
        return ClaimResult(ClaimOutcome(outcome), int(attempts))

    async def complete(
        self, job_id: UUID, *, token: str, predictions: list[PredictionItem], now: datetime
    ) -> TransitionOutcome:
        """Store predictions and mark the job COMPLETED, if we still hold the lease.

        Called by `JobProcessor` after successful inference with the claim
        token, validated predictions and current time. Returns the outcome so
        the worker knows whether to ACK; raises `JobStoreError` if Redis fails
        (the worker then must not ACK).
        """
        result_json = json.dumps([item.model_dump() for item in predictions])
        reply = await self._run(
            self._complete, job_id, [token, result_json, now.isoformat(), self.ttl_seconds]
        )
        return TransitionOutcome(reply)

    async def fail(
        self, job_id: UUID, *, token: str, error: str, now: datetime
    ) -> TransitionOutcome:
        """Mark the job FAILED with a public error message, if we hold the lease.

        Called by `JobProcessor` for permanent errors or the final failed
        attempt. Returns the outcome; raises `JobStoreError` if Redis fails.
        """
        reply = await self._run(self._fail, job_id, [token, error, now.isoformat(), self.ttl_seconds])
        return TransitionOutcome(reply)

    async def release_for_retry(
        self, job_id: UUID, *, token: str, error: str, now: datetime
    ) -> TransitionOutcome:
        """Return a PROCESSING job to QUEUED after a temporary error.

        Called by `JobProcessor` before it NACKs the message for redelivery;
        records `last_error` and clears the lease so the next delivery can
        claim immediately. Returns the outcome; raises `JobStoreError` if Redis
        fails.
        """
        reply = await self._run(
            self._release, job_id, [token, error, now.isoformat(), self.ttl_seconds]
        )
        return TransitionOutcome(reply)

    async def renew_lease(self, job_id: UUID, *, token: str, lease_seconds: int) -> RenewResult:
        """Extend this worker's lease on a PROCESSING job, if it still owns it.

        Called by the worker's lease heartbeat (M3.3) with the job ID, the
        token from `claim` and the lease length. On success the lease ends
        `lease_seconds` after Redis' current time; nothing else in the record
        changes. Returns a `RenewResult` (OK, possibly `late`; or MISSING,
        ALREADY_FINISHED or LEASE_LOST, in which case nothing was written and a
        missing record is never recreated). Raises `ValueError` for a
        non-positive lease and `JobStoreError` if Redis fails.
        """
        if lease_seconds <= 0:
            raise ValueError(f"lease_seconds must be greater than zero, got {lease_seconds}.")
        reply = await self._run(self._renew, job_id, [token, lease_seconds])
        if reply == "LATE":
            return RenewResult(TransitionOutcome.OK, late=True)
        return RenewResult(TransitionOutcome(reply))

    async def close(self) -> None:
        """Close the Redis client's connections.

        Called by FastAPI lifespan shutdown and the worker on exit; returns nothing.
        """
        await self.redis.aclose()

    async def _run(self, script, job_id: UUID, args: list):
        """Execute a registered Lua script for one job key.

        Called by `claim`, `complete`, `fail`, `release_for_retry` and
        `renew_lease`; returns
        the script's reply or raises `JobStoreError` on any Redis/network error.
        """
        try:
            return await script(keys=[job_key(job_id)], args=args)
        except (RedisError, OSError) as exc:
            raise JobStoreError("Redis job-state update failed.") from exc
