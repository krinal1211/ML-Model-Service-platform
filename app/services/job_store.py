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

Recovery fields (M3.4, internal, never shown by the API): `recovered_at`
(Redis-clock time of the last recovery mark) and `recovery_count` (how many
times the job was marked). `mark_for_recovery` sets them when a QUEUED job
has been waiting too long or a PROCESSING job's lease expired long ago, so a
recovery sweep may republish its message; status, attempts, lease and
`updated_at` are never changed by marking.
"""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
import json
import math
from uuid import UUID

from redis.asyncio import Redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff
from redis.exceptions import RedisError, ResponseError

from app.core.config import Settings
from app.schemas.job import JobStatus
from app.schemas.prediction import PredictionItem

JOB_KEY_PREFIX = "job:"


class JobStoreError(RuntimeError):
    """Raised when Redis cannot complete a job-record operation."""


class JobRecordUnreadableError(JobStoreError):
    """Raised when a `job:*` key exists but is not a readable job hash.

    Unlike its parent (Redis unreachable), this concerns one key only, so a
    recovery sweep can skip that key and carry on.
    """


# Fields a recovery sweep needs from a record: enough to choose the recovery
# kind and its observed value, and to rebuild the original job message.
RECOVERY_READ_FIELDS = ("status", "updated_at", "lease_token", "image_ref", "content_type", "created_at")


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


class RecoveryKind(StrEnum):
    """Which stuck state a recovery mark expects the job to still be in."""

    QUEUED = "QUEUED"  # Waiting too long: its message may never have been queued or was lost.
    PROCESSING = "PROCESSING"  # Lease expired long ago: no delivery seems to be reclaiming it.


class RecoveryMarkOutcome(StrEnum):
    """Result of `JobStore.mark_for_recovery`: marked, or why not."""

    MARKED = "MARKED"  # Recovery fields written; the caller may republish the job.
    MISSING = "MISSING"  # No record (expired or removed); nothing recreated.
    FINISHED = "FINISHED"  # COMPLETED or FAILED: nothing to recover.
    STATE_CHANGED = "STATE_CHANGED"  # Status, updated_at or lease token differs from what was observed.
    NOT_STALE = "NOT_STALE"  # QUEUED, but not waiting long enough yet.
    LEASE_ACTIVE = "LEASE_ACTIVE"  # PROCESSING, and the lease has not been expired for the grace period.
    RECENTLY_RECOVERED = "RECENTLY_RECOVERED"  # Marked too recently to be marked again.
    INVALID_RECORD = "INVALID_RECORD"  # updated_at or lease_expires_at cannot be read as a time.


@dataclass(frozen=True)
class RecoveryMarkResult:
    """What `JobStore.mark_for_recovery` decided.

    `recovery_count` is the job's count after the call: incremented when
    MARKED, otherwise the stored value (0 if never marked or missing).
    """

    outcome: RecoveryMarkOutcome
    recovery_count: int = 0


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

# M3.4 recovery mark. ARGV: kind (QUEUED or PROCESSING), observed value
# (updated_at for QUEUED, lease_token for PROCESSING), threshold seconds (how
# long QUEUED must have waited, or how long ago the lease must have expired),
# re-mark interval seconds, ttl. Returns {outcome, recovery_count}.
# Every check and the write happen in this one script, so a worker's claim or
# transition can never slip between "is it still stuck?" and "mark it".
# All times are compared with Redis' own clock (TIME). updated_at is the ISO
# 8601 string written by the API/worker, parsed here into epoch seconds.
# Writes only recovered_at and recovery_count; status, attempts, lease fields
# and updated_at are untouched. EXPIRE ... GT only ever lengthens the TTL
# (and leaves a key without TTL alone). A missing record is never recreated.
_MARK_RECOVERY_SCRIPT = """
local function epoch_from_iso(text)
  if not text then return nil end
  local y, mo, d, h, mi, s, frac, zone = string.match(text,
    '^(%d%d%d%d)%-(%d%d)%-(%d%d)T(%d%d):(%d%d):(%d%d)(%.?%d*)(.*)$')
  if not y then return nil end
  local offset
  if zone == 'Z' then
    offset = 0
  else
    local sign, oh, om = string.match(zone, '^([%+%-])(%d%d):(%d%d)$')
    if not sign then return nil end
    offset = tonumber(oh) * 3600 + tonumber(om) * 60
    if sign == '-' then offset = -offset end
  end
  y, mo, d = tonumber(y), tonumber(mo), tonumber(d)
  if mo <= 2 then y = y - 1 end
  local era = math.floor(y / 400)
  local yoe = y - era * 400
  local doy = math.floor((153 * ((mo + 9) % 12) + 2) / 5) + d - 1
  local days = era * 146097 + yoe * 365 + math.floor(yoe / 4) - math.floor(yoe / 100) + doy - 719468
  local fraction = 0
  if frac ~= '' and frac ~= '.' then fraction = tonumber('0' .. frac) end
  return days * 86400 + tonumber(h) * 3600 + tonumber(mi) * 60 + tonumber(s) + fraction - offset
end

if redis.call('EXISTS', KEYS[1]) == 0 then return {'MISSING', '0'} end
local f = redis.call('HMGET', KEYS[1], 'status', 'updated_at', 'lease_token',
  'lease_expires_at', 'recovered_at', 'recovery_count')
local status = f[1]
local count = tonumber(f[6] or '0') or 0
if status == 'COMPLETED' or status == 'FAILED' then return {'FINISHED', tostring(count)} end
if status ~= ARGV[1] then return {'STATE_CHANGED', tostring(count)} end
local t = redis.call('TIME')
local now = tonumber(t[1]) + tonumber(t[2]) / 1000000
local threshold = tonumber(ARGV[3])
if ARGV[1] == 'QUEUED' then
  if f[2] ~= ARGV[2] then return {'STATE_CHANGED', tostring(count)} end
  local updated = epoch_from_iso(f[2])
  if not updated then return {'INVALID_RECORD', tostring(count)} end
  if now - updated < threshold then return {'NOT_STALE', tostring(count)} end
elseif ARGV[1] == 'PROCESSING' then
  if f[3] ~= ARGV[2] then return {'STATE_CHANGED', tostring(count)} end
  local lease = tonumber(f[4] or '')
  if not lease then return {'INVALID_RECORD', tostring(count)} end
  if now - lease < threshold then return {'LEASE_ACTIVE', tostring(count)} end
else
  return redis.error_reply('unknown recovery kind')
end
local recovered = tonumber(f[5] or '')
if recovered and now - recovered < tonumber(ARGV[4]) then
  return {'RECENTLY_RECOVERED', tostring(count)}
end
count = count + 1
redis.call('HSET', KEYS[1], 'recovered_at', string.format('%.6f', now), 'recovery_count', tostring(count))
redis.call('EXPIRE', KEYS[1], tonumber(ARGV[5]), 'GT')
return {'MARKED', tostring(count)}
"""


def job_key(job_id: UUID) -> str:
    """Build the Redis key that holds one job's record.

    Called by `JobStore` methods with a job ID; returns `"job:<job_id>"`.
    """
    return f"{JOB_KEY_PREFIX}{job_id}"


def create_redis_client(settings: Settings) -> Redis:
    """Build the async Redis client used by the API and the worker.

    Called by the app's job-service factory, the worker and the maintenance
    process with settings; returns a client that connects lazily on first
    use and decodes replies to `str`. It makes one connection attempt per
    call (no client-side retries), so an unreachable Redis fails within about
    `REDIS_TIMEOUT_SECONDS` instead of after redis-py's default 11 attempts
    with backoff (about 27 s on Windows). Callers already retry at a higher
    level (worker requeue delay, heartbeat and sweep intervals, API 503), and
    re-sending a Lua write whose reply timed out could apply it twice.
    """
    return Redis(
        host=settings.redis_host,
        port=settings.redis_port,
        db=settings.redis_db,
        password=settings.redis_password or None,
        decode_responses=True,
        socket_connect_timeout=settings.redis_timeout_seconds,
        socket_timeout=settings.redis_timeout_seconds,
        retry=Retry(NoBackoff(), 0),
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
        self._mark_recovery = redis.register_script(_MARK_RECOVERY_SCRIPT)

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

    async def mark_for_recovery(
        self,
        job_id: UUID,
        *,
        kind: RecoveryKind,
        observed: str,
        threshold_seconds: float,
        remark_interval_seconds: float,
    ) -> RecoveryMarkResult:
        """Atomically mark a stuck job so a recovery sweep may republish it (M3.4).

        Called by the (future) recovery sweep after it read a job's hash and
        judged it stuck. The Lua script re-checks everything at once, against
        Redis' clock, so the sweep's own reading is never trusted for safety:

        - `kind=QUEUED`: `observed` is the `updated_at` the sweep read. Marks
          only if the job is still QUEUED with exactly that `updated_at`, and
          it was written at least `threshold_seconds` ago.
        - `kind=PROCESSING`: `observed` is the `lease_token` the sweep read.
          Marks only if the job is still PROCESSING under that token and the
          lease expired at least `threshold_seconds` ago (the grace period).

        In both cases the job must not have been marked within the last
        `remark_interval_seconds`; marking itself changes neither `updated_at`
        nor the lease, so without this the same job would be marked on every
        sweep. On success `recovered_at` (Redis time) and `recovery_count` are
        set and the TTL is extended to at least the store's TTL, never
        shortened; status, attempts, lease and `updated_at` stay unchanged.
        Returns a `RecoveryMarkResult`; raises `ValueError` for invalid
        arguments (before calling Redis) and `JobStoreError` if Redis fails.
        """
        kind = RecoveryKind(kind)
        if not observed:
            raise ValueError("observed must be the non-empty updated_at or lease_token that was read.")
        for name, value in (
            ("threshold_seconds", threshold_seconds),
            ("remark_interval_seconds", remark_interval_seconds),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite number >= 0, got {value}.")
        outcome, count = await self._run(
            self._mark_recovery,
            job_id,
            [kind.value, observed, threshold_seconds, remark_interval_seconds, self.ttl_seconds],
        )
        return RecoveryMarkResult(RecoveryMarkOutcome(outcome), int(count))

    async def scan_job_ids(
        self, cursor: int = 0, *, count: int = 100, match: str = f"{JOB_KEY_PREFIX}*"
    ) -> tuple[int, list[UUID]]:
        """Run one Redis SCAN step over job keys and return (next cursor, job IDs).

        Called repeatedly by the recovery sweep, starting at cursor 0 and
        stopping when Redis returns cursor 0 again. SCAN (unlike KEYS) never
        blocks Redis; each step returns roughly `count` keys, a key may appear
        in more than one step, and keys created or expiring meanwhile may or
        may not appear. `match` must stay under the `job:` prefix (tests use a
        narrower pattern to stay isolated). Keys whose suffix is not a UUID
        are skipped. Raises `ValueError` for a bad pattern or count and
        `JobStoreError` if Redis fails.
        """
        if not match.startswith(JOB_KEY_PREFIX):
            raise ValueError(f"match must start with {JOB_KEY_PREFIX!r}, got {match!r}.")
        if count <= 0:
            raise ValueError(f"count must be greater than zero, got {count}.")
        try:
            next_cursor, keys = await self.redis.scan(cursor=cursor, match=match, count=count)
        except (RedisError, OSError) as exc:
            raise JobStoreError("Could not scan job records in Redis.") from exc
        job_ids = []
        for key in keys:
            try:
                job_ids.append(UUID(key.removeprefix(JOB_KEY_PREFIX)))
            except ValueError:
                continue
        return int(next_cursor), job_ids

    async def get_recovery_fields(self, job_id: UUID) -> dict[str, str] | None:
        """Read only the fields a recovery sweep needs, or None if the job is gone.

        Called by the recovery sweep for each scanned job ID. Uses one HMGET of
        `RECOVERY_READ_FIELDS` (not HGETALL), so large results are never
        loaded. Returns a dict of the fields that exist, or None when the
        record expired or was removed after the scan. Raises
        `JobRecordUnreadableError` if the key is not a hash, and
        `JobStoreError` if Redis fails.
        """
        try:
            values = await self.redis.hmget(job_key(job_id), list(RECOVERY_READ_FIELDS))
        except ResponseError as exc:
            raise JobRecordUnreadableError(f"Key for job {job_id} is not a job record.") from exc
        except (RedisError, OSError) as exc:
            raise JobStoreError("Could not read the job record from Redis.") from exc
        fields = {name: value for name, value in zip(RECOVERY_READ_FIELDS, values) if value is not None}
        return fields if "status" in fields else None

    async def close(self) -> None:
        """Close the Redis client's connections.

        Called by FastAPI lifespan shutdown and the worker on exit; returns nothing.
        """
        await self.redis.aclose()

    async def _run(self, script, job_id: UUID, args: list):
        """Execute a registered Lua script for one job key.

        Called by `claim`, `complete`, `fail`, `release_for_retry`,
        `renew_lease` and `mark_for_recovery`; returns
        the script's reply or raises `JobStoreError` on any Redis/network error.
        """
        try:
            return await script(keys=[job_key(job_id)], args=args)
        except (RedisError, OSError) as exc:
            raise JobStoreError("Redis job-state update failed.") from exc
