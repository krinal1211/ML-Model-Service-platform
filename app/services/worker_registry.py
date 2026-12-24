"""Redis registry of gRPC inference workers (M4.4).

Each worker reports itself every few seconds with a heartbeat
(`worker_id`, `address`, `active_jobs`, `capacity`). The registry stores the
latest report so a scheduler can find healthy workers and pick the least
loaded one. Nothing here talks to RabbitMQ or touches job records.

Redis layout (all keys share an optional prefix, used by tests to isolate
themselves):

| Key | Type | Contents |
|---|---|---|
| `worker:{worker_id}` | hash, TTL | worker_id, address, active_jobs, capacity, state, registered_at_ms, last_heartbeat_ms |
| `workers:index` | sorted set, TTL | member worker_id, score last_heartbeat_ms (lists workers without SCAN) |
| `worker_address:{address}` | string, TTL | worker_id that currently owns the address |

Every heartbeat runs one Lua script, so the duplicate-ID check, the address
ownership change, the record update and the index update happen as one
uninterruptible step. All timestamps come from Redis' own clock (`TIME`), so
every reader agrees on how old a heartbeat is.

Health (`classify`): a worker is HEALTHY when its last heartbeat is at most
`healthy_timeout` old and its capacity is above zero; DRAINING when it is fresh
but reports capacity 0 (shutting down, accepts no new work); UNRESPONSIVE when
its heartbeat is older than the timeout. The record itself disappears
`record_ttl` after the last heartbeat (3 x timeout by default), and stale index
entries are pruned by later heartbeats and ignored by readers.

Conflicts:
- Duplicate worker ID: a heartbeat for an ID whose *fresh* record has a
  different address is refused (`DUPLICATE_ID`); worker IDs are meant to be
  unique per process start, so this is a misconfiguration.
- Address reuse: a new worker ID reporting an address owned by another ID wins
  (only one process can bind a port, so the newer one is the live one); the
  old ID's record and index entry are removed in the same script.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.core.config import Settings

logger = logging.getLogger(__name__)

WORKER_KEY = "worker:"
WORKER_INDEX_KEY = "workers:index"
WORKER_ADDRESS_KEY = "worker_address:"

STATE_ACTIVE = "active"
STATE_DRAINING = "draining"

MAX_WORKER_ID_LENGTH = 128
MAX_ADDRESS_LENGTH = 255
MAX_UINT32 = 2**32 - 1
RECORD_TTL_FACTOR = 3
_WORKER_ID_PATTERN = re.compile(r"[A-Za-z0-9._:-]+")
_UNSPECIFIED_HOSTS = {"0.0.0.0", "::", "[::]"}

RECORD_FIELDS = (
    "worker_id",
    "address",
    "active_jobs",
    "capacity",
    "state",
    "registered_at_ms",
    "last_heartbeat_ms",
)


# --- Lua scripts -------------------------------------------------------------
# KEYS[1] worker hash, KEYS[2] index, KEYS[3] address key.
# ARGV: worker_id, address, active_jobs, capacity, state, record_ttl_ms,
#       healthy_timeout_ms, worker key prefix, address key prefix.
# Keys of *other* workers (the previous owner of an address, the previous
# address of this worker) are built from the prefixes inside the script; this
# is fine on the single Redis instance the project uses (not Redis Cluster).

_HEARTBEAT_SCRIPT = """
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local id, address = ARGV[1], ARGV[2]
local ttl_ms, timeout_ms = tonumber(ARGV[6]), tonumber(ARGV[7])
local worker_prefix, address_prefix = ARGV[8], ARGV[9]

local registered_at = nil
local previous = redis.call('HMGET', KEYS[1], 'address', 'last_heartbeat_ms', 'registered_at_ms')
if previous[1] then
  if previous[1] ~= address then
    local last = tonumber(previous[2] or '0')
    if now - last <= timeout_ms then
      return {'DUPLICATE_ID', tostring(now), previous[1], ''}
    end
    -- stale record of this ID under another address: start afresh
    local old_address_key = address_prefix .. previous[1]
    if redis.call('GET', old_address_key) == id then redis.call('DEL', old_address_key) end
    redis.call('DEL', KEYS[1])
  else
    registered_at = previous[3]
  end
end

local replaced = ''
local owner = redis.call('GET', KEYS[3])
if owner and owner ~= id then
  local owner_key = worker_prefix .. owner
  local owner_address = redis.call('HGET', owner_key, 'address')
  if owner_address == address or not owner_address then
    redis.call('DEL', owner_key)
    redis.call('ZREM', KEYS[2], owner)
    replaced = owner
  end
end

local outcome = 'UPDATED'
if not registered_at then
  outcome = 'REGISTERED'
  registered_at = tostring(now)
end
redis.call('HSET', KEYS[1],
  'worker_id', id, 'address', address, 'active_jobs', ARGV[3], 'capacity', ARGV[4],
  'state', ARGV[5], 'registered_at_ms', registered_at, 'last_heartbeat_ms', tostring(now))
redis.call('PEXPIRE', KEYS[1], ttl_ms)
redis.call('SET', KEYS[3], id, 'PX', ttl_ms)
redis.call('ZADD', KEYS[2], now, id)
redis.call('ZREMRANGEBYSCORE', KEYS[2], '-inf', '(' .. tostring(now - ttl_ms))
redis.call('PEXPIRE', KEYS[2], ttl_ms)
return {outcome, tostring(now), '', replaced}
"""

# KEYS[1] index. ARGV: record_ttl_ms, worker key prefix. Read-only snapshot:
# Redis time plus every indexed record that still exists (missing hashes,
# i.e. stale index entries, are skipped).
_LIST_SCRIPT = """
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local ids = redis.call('ZRANGEBYSCORE', KEYS[1], tostring(now - tonumber(ARGV[1])), '+inf')
local result = {tostring(now)}
for _, id in ipairs(ids) do
  local fields = redis.call('HGETALL', ARGV[2] .. id)
  if #fields > 0 then table.insert(result, fields) end
end
return result
"""

# KEYS[1] worker hash. Read-only: Redis time plus the record (possibly empty).
_GET_SCRIPT = """
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
return {tostring(now), redis.call('HGETALL', KEYS[1])}
"""


# --- Errors and results ------------------------------------------------------


class WorkerRegistryError(RuntimeError):
    """Base class for worker-registry errors."""


class WorkerRegistryValidationError(WorkerRegistryError, ValueError):
    """A heartbeat or argument is invalid; Redis was not contacted.

    The future WorkerManager maps it to INVALID_ARGUMENT; retrying the same
    heartbeat cannot succeed.
    """


class WorkerRegistryUnavailableError(WorkerRegistryError):
    """Redis could not be reached or failed; retrying later may succeed.

    The future WorkerManager maps it to UNAVAILABLE.
    """


class WorkerRecordUnreadableError(WorkerRegistryError):
    """A stored worker record is missing fields or has non-numeric values."""


class HeartbeatOutcome(StrEnum):
    """What a heartbeat did: created a record, refreshed one, or was refused."""

    REGISTERED = "REGISTERED"
    UPDATED = "UPDATED"
    DUPLICATE_ID = "DUPLICATE_ID"


class WorkerHealth(StrEnum):
    """Health of a registered worker, as decided by `classify`."""

    HEALTHY = "HEALTHY"
    DRAINING = "DRAINING"
    UNRESPONSIVE = "UNRESPONSIVE"


@dataclass(frozen=True)
class HeartbeatResult:
    """Outcome of `WorkerRegistry.record_heartbeat`.

    `heartbeat_ms` is the Redis time of the heartbeat. `conflicting_address`
    is set for DUPLICATE_ID (the address the fresh record already has);
    `replaced_worker_id` names an older worker whose address was taken over.
    """

    outcome: HeartbeatOutcome
    heartbeat_ms: int
    conflicting_address: str | None = None
    replaced_worker_id: str | None = None

    @property
    def accepted(self) -> bool:
        """True when the heartbeat was stored (REGISTERED or UPDATED)."""
        return self.outcome is not HeartbeatOutcome.DUPLICATE_ID


@dataclass(frozen=True)
class WorkerRecord:
    """One worker's stored registry record (times are Redis-clock milliseconds)."""

    worker_id: str
    address: str
    active_jobs: int
    capacity: int
    state: str
    registered_at_ms: int
    last_heartbeat_ms: int

    @classmethod
    def from_fields(cls, fields: Mapping[str, str]) -> WorkerRecord:
        """Build a record from a Redis hash; raise `WorkerRecordUnreadableError` if malformed.

        Called by the registry's read methods with the decoded hash fields.
        """
        try:
            return cls(
                worker_id=fields["worker_id"],
                address=fields["address"],
                active_jobs=int(fields["active_jobs"]),
                capacity=int(fields["capacity"]),
                state=fields["state"],
                registered_at_ms=int(fields["registered_at_ms"]),
                last_heartbeat_ms=int(fields["last_heartbeat_ms"]),
            )
        except (KeyError, ValueError) as exc:
            raise WorkerRecordUnreadableError(f"Worker record is unreadable: {exc!r}") from exc


@dataclass(frozen=True)
class WorkerSnapshot:
    """A worker record together with its health and heartbeat age at read time."""

    record: WorkerRecord
    health: WorkerHealth
    heartbeat_age_ms: int


@dataclass(frozen=True)
class RegistrySettings:
    """Validated registry timing.

    `heartbeat_interval_seconds`: how often workers report (3 s).
    `healthy_timeout_seconds`: a heartbeat older than this makes the worker
    UNRESPONSIVE (10 s); must exceed two intervals so one lost heartbeat is
    tolerated. `record_ttl_seconds`: how long a record survives its last
    heartbeat (30 s); must exceed the timeout so unresponsive workers stay
    visible for a while. Raises `ValueError` for invalid combinations.
    """

    heartbeat_interval_seconds: float = 3.0
    healthy_timeout_seconds: float = 10.0
    record_ttl_seconds: float = 30.0

    def __post_init__(self) -> None:
        """Reject non-positive values and inconsistent timing."""
        if self.heartbeat_interval_seconds <= 0:
            raise ValueError("heartbeat interval must be positive.")
        if self.healthy_timeout_seconds <= 2 * self.heartbeat_interval_seconds:
            raise ValueError("healthy timeout must be more than two heartbeat intervals.")
        if self.record_ttl_seconds <= self.healthy_timeout_seconds:
            raise ValueError("record TTL must be longer than the healthy timeout.")

    @property
    def healthy_timeout_ms(self) -> int:
        """Healthy timeout in milliseconds, as used by the scripts and `classify`."""
        return int(self.healthy_timeout_seconds * 1000)

    @property
    def record_ttl_ms(self) -> int:
        """Record TTL in milliseconds."""
        return int(self.record_ttl_seconds * 1000)

    @classmethod
    def from_settings(cls, config: Settings) -> RegistrySettings:
        """Build registry timing from `Settings`; the record TTL is 3 x the timeout."""
        timeout = float(config.worker_heartbeat_timeout_seconds)
        return cls(
            heartbeat_interval_seconds=float(config.worker_heartbeat_interval_seconds),
            healthy_timeout_seconds=timeout,
            record_ttl_seconds=timeout * RECORD_TTL_FACTOR,
        )


# --- Pure helpers ------------------------------------------------------------


def classify(record: WorkerRecord, now_ms: int, healthy_timeout_ms: int) -> WorkerHealth:
    """Decide a worker's health from its record and the current Redis time.

    Called by the registry's read methods (and tests with fixed times). An old
    heartbeat wins over everything else (UNRESPONSIVE); a fresh worker with
    capacity 0 or state "draining" is DRAINING; otherwise HEALTHY. A full
    worker (active_jobs == capacity) is still HEALTHY: choosing between busy
    workers is the scheduler's job.
    """
    if now_ms - record.last_heartbeat_ms > healthy_timeout_ms:
        return WorkerHealth.UNRESPONSIVE
    if record.capacity == 0 or record.state == STATE_DRAINING:
        return WorkerHealth.DRAINING
    return WorkerHealth.HEALTHY


def validate_worker_id(worker_id: str) -> None:
    """Raise `WorkerRegistryValidationError` unless `worker_id` is a safe, non-empty identifier.

    Allowed: letters, digits and `.`, `_`, `:`, `-`, up to 128 characters, so
    the ID can be embedded in a Redis key without surprises.
    """
    if not isinstance(worker_id, str) or not worker_id:
        raise WorkerRegistryValidationError("worker_id must not be empty.")
    if len(worker_id) > MAX_WORKER_ID_LENGTH:
        raise WorkerRegistryValidationError(f"worker_id must be at most {MAX_WORKER_ID_LENGTH} characters.")
    if not _WORKER_ID_PATTERN.fullmatch(worker_id):
        raise WorkerRegistryValidationError("worker_id may only contain letters, digits and . _ : -")


def validate_address(address: str) -> None:
    """Raise `WorkerRegistryValidationError` unless `address` is a dialable `host:port`.

    The port must be 1-65535 and the host non-empty, without whitespace, and
    not a wildcard such as 0.0.0.0 (which no client can dial). IPv6 hosts use
    brackets, e.g. `[::1]:50051`.
    """
    if not isinstance(address, str) or not address:
        raise WorkerRegistryValidationError("address must not be empty.")
    if len(address) > MAX_ADDRESS_LENGTH or any(ch.isspace() for ch in address):
        raise WorkerRegistryValidationError("address must be a host:port without spaces.")
    host, separator, port = address.rpartition(":")
    if not separator or not host or not port.isdigit() or not 1 <= int(port) <= 65535:
        raise WorkerRegistryValidationError("address must be host:port with a port between 1 and 65535.")
    if host in _UNSPECIFIED_HOSTS:
        raise WorkerRegistryValidationError("address must name a reachable host, not a wildcard address.")
    if ":" in host and not (host.startswith("[") and host.endswith("]")):
        raise WorkerRegistryValidationError("IPv6 addresses must be written as [host]:port.")


def validate_load(active_jobs: int, capacity: int) -> None:
    """Raise `WorkerRegistryValidationError` for impossible load figures.

    Both values must be integers in the uint32 range. `active_jobs` may not
    exceed `capacity`, except when capacity is 0: a draining worker still
    finishing calls reports capacity 0 with active jobs, which is valid.
    """
    for name, value in (("active_jobs", active_jobs), ("capacity", capacity)):
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= MAX_UINT32:
            raise WorkerRegistryValidationError(f"{name} must be an integer between 0 and {MAX_UINT32}.")
    if capacity > 0 and active_jobs > capacity:
        raise WorkerRegistryValidationError("active_jobs must not exceed capacity.")


def _text(value) -> str:
    """Return a Redis reply item as `str` (decoding bytes if the client does not)."""
    return value.decode() if isinstance(value, bytes) else str(value)


def _pairs(flat: list) -> dict[str, str]:
    """Turn a flat HGETALL reply `[k1, v1, k2, v2, ...]` into a dict."""
    items = [_text(item) for item in flat]
    return dict(zip(items[0::2], items[1::2]))


# --- Registry ----------------------------------------------------------------


class WorkerRegistry:
    """Store worker heartbeats in Redis and report which workers are healthy.

    Used by the WorkerManager (writes) and later the scheduler (reads). Takes
    an async Redis client (normally from `create_redis_client`), validated
    `RegistrySettings` and an optional key prefix (tests use a unique one).
    """

    def __init__(self, redis: Redis, settings: RegistrySettings | None = None, *, key_prefix: str = "") -> None:
        """Keep the client, timing and key names, and register the Lua scripts."""
        self.redis = redis
        self.settings = settings or RegistrySettings()
        self.key_prefix = key_prefix
        self._worker_prefix = f"{key_prefix}{WORKER_KEY}"
        self._address_prefix = f"{key_prefix}{WORKER_ADDRESS_KEY}"
        self.index_key = f"{key_prefix}{WORKER_INDEX_KEY}"
        self._heartbeat = redis.register_script(_HEARTBEAT_SCRIPT)
        self._list = redis.register_script(_LIST_SCRIPT)
        self._get = redis.register_script(_GET_SCRIPT)

    def worker_key(self, worker_id: str) -> str:
        """Return the Redis key of one worker's record."""
        return f"{self._worker_prefix}{worker_id}"

    def address_key(self, address: str) -> str:
        """Return the Redis key that records which worker owns `address`."""
        return f"{self._address_prefix}{address}"

    async def record_heartbeat(self, worker_id: str, address: str, active_jobs: int, capacity: int) -> HeartbeatResult:
        """Validate and store one heartbeat atomically; return what happened.

        Called by the WorkerManager for each `Heartbeat` RPC. The first
        heartbeat of an ID registers it; later ones update load, state and
        `last_heartbeat_ms` and refresh the TTLs. Capacity 0 is stored as state
        "draining". Raises `WorkerRegistryValidationError` before contacting
        Redis for invalid input, and `WorkerRegistryUnavailableError` when
        Redis fails. A refused duplicate ID is a result, not an exception.
        """
        validate_worker_id(worker_id)
        validate_address(address)
        validate_load(active_jobs, capacity)
        state = STATE_DRAINING if capacity == 0 else STATE_ACTIVE
        reply = await self._call(
            self._heartbeat,
            keys=[self.worker_key(worker_id), self.index_key, self.address_key(address)],
            args=[
                worker_id, address, active_jobs, capacity, state,
                self.settings.record_ttl_ms, self.settings.healthy_timeout_ms,
                self._worker_prefix, self._address_prefix,
            ],
        )
        try:
            outcome, now_ms, conflicting, replaced = (_text(item) for item in reply)
            result = HeartbeatResult(
                outcome=HeartbeatOutcome(outcome),
                heartbeat_ms=int(now_ms),
                conflicting_address=conflicting or None,
                replaced_worker_id=replaced or None,
            )
        except (TypeError, ValueError) as exc:
            raise WorkerRegistryError(f"Unexpected heartbeat script reply: {reply!r}") from exc
        if result.replaced_worker_id:
            logger.info("Worker %s took over address %s from %s.", worker_id, address, result.replaced_worker_id)
        return result

    async def list_workers(self) -> list[WorkerSnapshot]:
        """Return every worker whose record still exists, with its health, sorted by worker ID.

        One atomic read: Redis time plus all indexed records. Index entries
        whose record already expired are skipped; an unreadable record is
        logged and skipped. Raises `WorkerRegistryUnavailableError` if Redis fails.
        """
        reply = await self._call(self._list, keys=[self.index_key], args=[self.settings.record_ttl_ms, self._worker_prefix])
        now_ms = int(_text(reply[0]))
        snapshots = []
        for flat in reply[1:]:
            fields = _pairs(flat)
            try:
                record = WorkerRecord.from_fields(fields)
            except WorkerRecordUnreadableError:
                logger.warning("Skipping unreadable worker record %r.", fields.get("worker_id", "?"))
                continue
            snapshots.append(self._snapshot(record, now_ms))
        return sorted(snapshots, key=lambda snapshot: snapshot.record.worker_id)

    async def list_healthy(self) -> list[WorkerSnapshot]:
        """Return only HEALTHY workers (fresh heartbeat, capacity above zero)."""
        return [snapshot for snapshot in await self.list_workers() if snapshot.health is WorkerHealth.HEALTHY]

    async def get(self, worker_id: str) -> WorkerSnapshot | None:
        """Return one worker's snapshot, or None if it has no record (never registered or expired).

        Raises `WorkerRegistryValidationError` for an invalid ID,
        `WorkerRecordUnreadableError` for a malformed record and
        `WorkerRegistryUnavailableError` if Redis fails.
        """
        validate_worker_id(worker_id)
        reply = await self._call(self._get, keys=[self.worker_key(worker_id)], args=[])
        now_ms = int(_text(reply[0]))
        fields = _pairs(reply[1])
        if not fields:
            return None
        return self._snapshot(WorkerRecord.from_fields(fields), now_ms)

    async def close(self) -> None:
        """Close the Redis client's connections (called by the owning process on exit)."""
        await self.redis.aclose()

    def _snapshot(self, record: WorkerRecord, now_ms: int) -> WorkerSnapshot:
        """Wrap a record with its health and heartbeat age at `now_ms`."""
        return WorkerSnapshot(
            record=record,
            health=classify(record, now_ms, self.settings.healthy_timeout_ms),
            heartbeat_age_ms=max(0, now_ms - record.last_heartbeat_ms),
        )

    @staticmethod
    async def _call(script, *, keys: list[str], args: list):
        """Run a registered script, turning Redis/network failures into `WorkerRegistryUnavailableError`."""
        try:
            return await script(keys=keys, args=args)
        except (RedisError, OSError) as exc:
            raise WorkerRegistryUnavailableError("Worker registry is unavailable (Redis error).") from exc
