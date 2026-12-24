"""Tests for `app/services/worker_registry.py` (M4.4b).

Unit tests (no Redis) cover health classification, input validation, timing
settings, record parsing and error mapping with a fake client. Live tests run
the real Lua scripts against the configured Redis under a unique key prefix
(`test:workers:<random>:`) and delete only that prefix afterwards, so real
data is never touched; they are skipped when Redis is down. Expiry tests use
sub-second timings and poll on the Redis clock instead of fixed sleeps.
"""

import asyncio
import socket
from uuid import uuid4

import pytest
from redis.asyncio import Redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff
from redis.exceptions import ConnectionError as RedisConnectionError

from app.core.config import Settings, settings
from app.services.job_store import create_redis_client
from app.services.worker_registry import (
    HeartbeatOutcome,
    HeartbeatResult,
    RegistrySettings,
    WorkerHealth,
    WorkerRecord,
    WorkerRecordUnreadableError,
    WorkerRegistry,
    WorkerRegistryError,
    WorkerRegistryUnavailableError,
    WorkerRegistryValidationError,
    classify,
    validate_address,
    validate_load,
    validate_worker_id,
)

ADDRESS_A = "127.0.0.1:50051"
ADDRESS_B = "127.0.0.1:50052"
FAST = RegistrySettings(heartbeat_interval_seconds=0.1, healthy_timeout_seconds=0.3, record_ttl_seconds=0.9)


def record(**overrides) -> WorkerRecord:
    """Return a worker record with sensible defaults, overriding any field."""
    values = dict(
        worker_id="w1", address=ADDRESS_A, active_jobs=1, capacity=16, state="active",
        registered_at_ms=1_000, last_heartbeat_ms=10_000,
    )
    values.update(overrides)
    return WorkerRecord(**values)


# --- Unit tests --------------------------------------------------------------


@pytest.mark.parametrize(
    ("now_ms", "overrides", "expected"),
    [
        (10_000, {}, WorkerHealth.HEALTHY),
        (20_000, {}, WorkerHealth.HEALTHY),  # exactly at the timeout
        (20_001, {}, WorkerHealth.UNRESPONSIVE),
        (10_500, {"capacity": 0, "state": "draining"}, WorkerHealth.DRAINING),
        (10_500, {"capacity": 0, "state": "draining", "active_jobs": 3}, WorkerHealth.DRAINING),
        (30_000, {"capacity": 0, "state": "draining"}, WorkerHealth.UNRESPONSIVE),
        (10_500, {"active_jobs": 16}, WorkerHealth.HEALTHY),  # full but alive
    ],
)
def test_classify(now_ms, overrides, expected):
    """Old heartbeats are UNRESPONSIVE, fresh capacity-0 workers DRAINING, others HEALTHY."""
    assert classify(record(**overrides), now_ms, healthy_timeout_ms=10_000) is expected


@pytest.mark.parametrize("worker_id", ["", "has space", "x" * 129, "slash/no", "star*"])
def test_invalid_worker_ids_are_rejected(worker_id):
    """Empty, too long or unsafe worker IDs raise a validation error."""
    with pytest.raises(WorkerRegistryValidationError):
        validate_worker_id(worker_id)


def test_valid_worker_ids_are_accepted():
    """Typical generated IDs (host-pid-hex) pass validation."""
    for worker_id in ("laptop-1234-a1b2c3d4", "w.1_2:3", "x" * 128):
        validate_worker_id(worker_id)


@pytest.mark.parametrize(
    "address",
    ["", "localhost", "host:", ":50051", "host:0", "host:70000", "host:port", "0.0.0.0:50051",
     "[::]:50051", "::1:50051", "a b:1"],
)
def test_invalid_addresses_are_rejected(address):
    """Addresses without a valid port, wildcard hosts or bare IPv6 hosts are refused."""
    with pytest.raises(WorkerRegistryValidationError):
        validate_address(address)


def test_valid_addresses_are_accepted():
    """IPv4, host names and bracketed IPv6 addresses pass validation."""
    for address in (ADDRESS_A, "worker-1.local:443", "[::1]:50051"):
        validate_address(address)


@pytest.mark.parametrize(
    ("active", "capacity", "valid"),
    [
        (0, 16, True), (16, 16, True), (17, 16, False),
        (5, 0, True),  # draining worker still finishing calls
        (-1, 4, False), (0, -1, False), (0, 2**32, False), (True, 4, False), (1.5, 4, False),
    ],
)
def test_load_validation(active, capacity, valid):
    """active_jobs may exceed capacity only when capacity is 0 (draining)."""
    if valid:
        validate_load(active, capacity)
    else:
        with pytest.raises(WorkerRegistryValidationError):
            validate_load(active, capacity)


def test_validation_error_is_a_value_error_and_distinct_from_unavailable():
    """Validation and Redis failures are separate subclasses of the registry error."""
    assert issubclass(WorkerRegistryValidationError, ValueError)
    assert issubclass(WorkerRegistryValidationError, WorkerRegistryError)
    assert issubclass(WorkerRegistryUnavailableError, WorkerRegistryError)
    assert not issubclass(WorkerRegistryUnavailableError, WorkerRegistryValidationError)


def test_registry_settings_defaults_and_from_settings():
    """Defaults are 3 s / 10 s / 30 s, and the TTL is derived as 3 x timeout."""
    default = RegistrySettings()
    assert (default.heartbeat_interval_seconds, default.healthy_timeout_seconds, default.record_ttl_seconds) == (3, 10, 30)
    assert (default.healthy_timeout_ms, default.record_ttl_ms) == (10_000, 30_000)
    derived = RegistrySettings.from_settings(
        Settings(worker_heartbeat_interval_seconds=2, worker_heartbeat_timeout_seconds=7)
    )
    assert (derived.heartbeat_interval_seconds, derived.healthy_timeout_seconds, derived.record_ttl_seconds) == (2, 7, 21)
    assert (settings.worker_heartbeat_interval_seconds, settings.worker_heartbeat_timeout_seconds) == (3, 10)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"heartbeat_interval_seconds": 0},
        {"heartbeat_interval_seconds": 5, "healthy_timeout_seconds": 10},  # not > 2 intervals
        {"healthy_timeout_seconds": 10, "record_ttl_seconds": 10},
    ],
)
def test_invalid_registry_settings_are_rejected(kwargs):
    """Non-positive interval, too-short timeout or TTL not above the timeout raise ValueError."""
    with pytest.raises(ValueError):
        RegistrySettings(**kwargs)


def test_record_parsing_rejects_missing_or_non_numeric_fields():
    """A malformed hash raises `WorkerRecordUnreadableError`."""
    good = {"worker_id": "w", "address": ADDRESS_A, "active_jobs": "1", "capacity": "4", "state": "active",
            "registered_at_ms": "1", "last_heartbeat_ms": "2"}
    assert WorkerRecord.from_fields(good).capacity == 4
    with pytest.raises(WorkerRecordUnreadableError):
        WorkerRecord.from_fields({**good, "capacity": "many"})
    with pytest.raises(WorkerRecordUnreadableError):
        WorkerRecord.from_fields({k: v for k, v in good.items() if k != "address"})


def test_heartbeat_result_accepted():
    """Only DUPLICATE_ID results are not accepted."""
    assert HeartbeatResult(HeartbeatOutcome.REGISTERED, 1).accepted
    assert HeartbeatResult(HeartbeatOutcome.UPDATED, 1).accepted
    assert not HeartbeatResult(HeartbeatOutcome.DUPLICATE_ID, 1, conflicting_address=ADDRESS_B).accepted


class FakeRedis:
    """Minimal async Redis stand-in: every registered script returns `reply` or raises `error`."""

    def __init__(self, *, reply=None, error: Exception | None = None) -> None:
        """Remember the scripted reply or error and count script calls."""
        self.reply = reply
        self.error = error
        self.calls = 0

    def register_script(self, source):
        """Return an async callable that plays the scripted outcome."""

        async def run(keys, args):
            """Record the call, then raise the error or return the reply."""
            self.calls += 1
            if self.error is not None:
                raise self.error
            return self.reply

        return run

    async def aclose(self):
        """Nothing to close."""


@pytest.mark.parametrize("error", [RedisConnectionError("down"), OSError("socket")])
def test_redis_failures_become_unavailable_errors(error):
    """Redis and socket errors from every operation surface as `WorkerRegistryUnavailableError`."""
    registry = WorkerRegistry(FakeRedis(error=error))

    async def scenario():
        """Call each registry operation against the failing client."""
        for call in (
            registry.record_heartbeat("w1", ADDRESS_A, 0, 4),
            registry.list_workers(),
            registry.list_healthy(),
            registry.get("w1"),
        ):
            with pytest.raises(WorkerRegistryUnavailableError):
                await call

    asyncio.run(scenario())


def test_invalid_heartbeat_never_contacts_redis():
    """Validation happens before Redis: a bad heartbeat makes no script call."""
    fake = FakeRedis(error=AssertionError("must not be called"))
    registry = WorkerRegistry(fake)

    async def scenario():
        """Send heartbeats that fail validation."""
        for args in (("", ADDRESS_A, 0, 4), ("w1", "0.0.0.0:1", 0, 4), ("w1", ADDRESS_A, 5, 4)):
            with pytest.raises(WorkerRegistryValidationError):
                await registry.record_heartbeat(*args)

    asyncio.run(scenario())
    assert fake.calls == 0


def test_unexpected_script_reply_is_a_registry_error():
    """A reply the registry does not understand raises the base registry error."""
    registry = WorkerRegistry(FakeRedis(reply=["SOMETHING", "1", "", ""]))
    with pytest.raises(WorkerRegistryError):
        asyncio.run(registry.record_heartbeat("w1", ADDRESS_A, 0, 4))


# --- Live Redis tests --------------------------------------------------------


async def redis_is_reachable() -> bool:
    """Return True when the configured Redis answers an authenticated PING."""
    client = create_redis_client(settings)
    try:
        return bool(await client.ping())
    except Exception:
        return False
    finally:
        await client.aclose()


@pytest.fixture
def require_redis() -> None:
    """Skip the test when Redis is not running."""
    if not asyncio.run(redis_is_reachable()):
        pytest.skip("Redis is not reachable (start it with `docker compose up -d`).")


async def make_registry(registry_settings: RegistrySettings | None = None) -> WorkerRegistry:
    """Create a registry on the real Redis under a fresh, unique test prefix."""
    return WorkerRegistry(
        create_redis_client(settings), registry_settings or RegistrySettings(),
        key_prefix=f"test:workers:{uuid4().hex}:",
    )


async def cleanup(registry: WorkerRegistry) -> None:
    """Delete every key under the registry's unique test prefix, then close the client."""
    try:
        keys = [key async for key in registry.redis.scan_iter(match=f"{registry.key_prefix}*", count=100)]
        if keys:
            await registry.redis.delete(*keys)
    finally:
        await registry.close()


def run_live(scenario, registry_settings: RegistrySettings | None = None):
    """Run `scenario(registry)` against a fresh prefixed registry and always clean up."""

    async def wrapper():
        """Create the registry, run the scenario, delete the test keys."""
        registry = await make_registry(registry_settings)
        try:
            return await scenario(registry)
        finally:
            await cleanup(registry)

    return asyncio.run(wrapper())


async def wait_until(condition, timeout: float = 5.0, step: float = 0.05):
    """Poll the async `condition()` until it returns a truthy value or `timeout` passes.

    The registry's reads use the Redis clock, so this waits on Redis time
    rather than assuming a fixed sleep is long enough.
    """
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        value = await condition()
        if value:
            return value
        assert asyncio.get_running_loop().time() < deadline, "condition not reached in time"
        await asyncio.sleep(step)


def test_registration_then_update(require_redis):
    """First heartbeat registers; the next updates load and time but keeps registered_at."""

    async def scenario(registry: WorkerRegistry):
        """Register w1, update it, and inspect the stored record and TTLs."""
        first = await registry.record_heartbeat("w1", ADDRESS_A, 0, 16)
        assert first.outcome is HeartbeatOutcome.REGISTERED and first.accepted
        await asyncio.sleep(0.01)
        second = await registry.record_heartbeat("w1", ADDRESS_A, 5, 16)
        assert second.outcome is HeartbeatOutcome.UPDATED and second.heartbeat_ms >= first.heartbeat_ms

        snapshot = await registry.get("w1")
        assert snapshot.health is WorkerHealth.HEALTHY
        assert snapshot.record == WorkerRecord(
            worker_id="w1", address=ADDRESS_A, active_jobs=5, capacity=16, state="active",
            registered_at_ms=first.heartbeat_ms, last_heartbeat_ms=second.heartbeat_ms,
        )
        redis = registry.redis
        for key in (registry.worker_key("w1"), registry.address_key(ADDRESS_A), registry.index_key):
            assert 0 < await redis.pttl(key) <= 30_000
        assert await redis.get(registry.address_key(ADDRESS_A)) == "w1"
        assert await redis.zscore(registry.index_key, "w1") == second.heartbeat_ms
        assert [s.record.worker_id for s in await registry.list_healthy()] == ["w1"]
        assert await registry.get("unknown") is None

    run_live(scenario)


def test_draining_heartbeat_is_accepted_but_not_healthy(require_redis):
    """capacity=0 with active jobs is stored as draining and excluded from healthy workers."""

    async def scenario(registry: WorkerRegistry):
        """Register two workers, then drain one."""
        await registry.record_heartbeat("w1", ADDRESS_A, 2, 16)
        await registry.record_heartbeat("w2", ADDRESS_B, 0, 16)
        result = await registry.record_heartbeat("w1", ADDRESS_A, 3, 0)
        assert result.outcome is HeartbeatOutcome.UPDATED

        snapshot = await registry.get("w1")
        assert (snapshot.health, snapshot.record.state, snapshot.record.active_jobs) == (WorkerHealth.DRAINING, "draining", 3)
        assert [s.record.worker_id for s in await registry.list_workers()] == ["w1", "w2"]
        assert [s.record.worker_id for s in await registry.list_healthy()] == ["w2"]

    run_live(scenario)


def test_duplicate_id_with_different_address_is_refused_while_fresh(require_redis):
    """A fresh record keeps its address; once stale, the ID may re-register elsewhere."""

    async def scenario(registry: WorkerRegistry):
        """Collide on w1, then retry after the healthy timeout."""
        first = await registry.record_heartbeat("w1", ADDRESS_A, 1, 4)
        refused = await registry.record_heartbeat("w1", ADDRESS_B, 0, 4)
        assert refused.outcome is HeartbeatOutcome.DUPLICATE_ID and not refused.accepted
        assert refused.conflicting_address == ADDRESS_A
        snapshot = await registry.get("w1")
        assert (snapshot.record.address, snapshot.record.last_heartbeat_ms) == (ADDRESS_A, first.heartbeat_ms)
        assert await registry.redis.exists(registry.address_key(ADDRESS_B)) == 0

        await wait_until(lambda: _health_is(registry, "w1", WorkerHealth.UNRESPONSIVE))
        moved = await registry.record_heartbeat("w1", ADDRESS_B, 0, 4)
        assert moved.outcome is HeartbeatOutcome.REGISTERED
        snapshot = await registry.get("w1")
        assert snapshot.record.address == ADDRESS_B and snapshot.health is WorkerHealth.HEALTHY
        assert await registry.redis.exists(registry.address_key(ADDRESS_A)) == 0
        assert await registry.redis.get(registry.address_key(ADDRESS_B)) == "w1"

    run_live(scenario, FAST)


async def _health_is(registry: WorkerRegistry, worker_id: str, health: WorkerHealth) -> bool:
    """Return True when `worker_id`'s current health (on the Redis clock) is `health`."""
    snapshot = await registry.get(worker_id)
    return snapshot is not None and snapshot.health is health


def test_new_worker_id_takes_over_an_address(require_redis):
    """A restarted worker (new ID, same address) replaces the old ID's record and index entry."""

    async def scenario(registry: WorkerRegistry):
        """Register old, then new on the same address."""
        await registry.record_heartbeat("old-worker", ADDRESS_A, 3, 16)
        await registry.record_heartbeat("other", ADDRESS_B, 0, 16)
        result = await registry.record_heartbeat("new-worker", ADDRESS_A, 0, 16)
        assert result.outcome is HeartbeatOutcome.REGISTERED
        assert result.replaced_worker_id == "old-worker"

        assert await registry.get("old-worker") is None
        assert await registry.redis.zscore(registry.index_key, "old-worker") is None
        assert await registry.redis.get(registry.address_key(ADDRESS_A)) == "new-worker"
        assert [s.record.worker_id for s in await registry.list_workers()] == ["new-worker", "other"]

    run_live(scenario)


def test_worker_becomes_unresponsive_then_expires_and_is_pruned(require_redis):
    """No heartbeats: HEALTHY → UNRESPONSIVE after the timeout → record gone after the TTL; index pruned."""

    async def scenario(registry: WorkerRegistry):
        """Let w1 go silent while w2 keeps reporting."""
        await registry.record_heartbeat("w1", ADDRESS_A, 0, 4)

        async def w2_reports_and_w1_is(health):
            """Send one w2 heartbeat and check w1's health."""
            await registry.record_heartbeat("w2", ADDRESS_B, 0, 4)
            return await _health_is(registry, "w1", health)

        await wait_until(lambda: w2_reports_and_w1_is(WorkerHealth.UNRESPONSIVE))
        listed = {s.record.worker_id: s.health for s in await registry.list_workers()}
        assert listed == {"w1": WorkerHealth.UNRESPONSIVE, "w2": WorkerHealth.HEALTHY}
        assert [s.record.worker_id for s in await registry.list_healthy()] == ["w2"]

        async def w1_gone_and_pruned():
            """Keep w2 alive until w1's record expired and a heartbeat pruned its index entry."""
            await registry.record_heartbeat("w2", ADDRESS_B, 0, 4)
            return await registry.get("w1") is None and await registry.redis.zscore(registry.index_key, "w1") is None

        await wait_until(w1_gone_and_pruned)
        assert [s.record.worker_id for s in await registry.list_workers()] == ["w2"]
        assert await registry.redis.exists(registry.address_key(ADDRESS_A)) == 0

    run_live(scenario, FAST)


def test_stale_index_entries_and_unreadable_records_are_skipped(require_redis):
    """Index entries without a record, and malformed records, never appear in listings."""

    async def scenario(registry: WorkerRegistry):
        """Plant a ghost index entry and a broken record next to a real worker."""
        result = await registry.record_heartbeat("w1", ADDRESS_A, 0, 4)
        await registry.redis.zadd(registry.index_key, {"ghost": result.heartbeat_ms, "broken": result.heartbeat_ms})
        await registry.redis.hset(registry.worker_key("broken"), mapping={"worker_id": "broken", "capacity": "x"})
        assert [s.record.worker_id for s in await registry.list_workers()] == ["w1"]
        with pytest.raises(WorkerRecordUnreadableError):
            await registry.get("broken")

    run_live(scenario)


def test_concurrent_heartbeats_are_atomic(require_redis):
    """Many simultaneous heartbeats leave one consistent owner per address and one registration per ID."""

    async def scenario(registry: WorkerRegistry):
        """Race one worker against itself, then five IDs for one address."""
        results = await asyncio.gather(*(registry.record_heartbeat("solo", ADDRESS_B, i % 4, 4) for i in range(30)))
        outcomes = [r.outcome for r in results]
        assert outcomes.count(HeartbeatOutcome.REGISTERED) == 1
        assert outcomes.count(HeartbeatOutcome.UPDATED) == 29

        ids = [f"racer-{n}" for n in range(5)]
        await asyncio.gather(*(registry.record_heartbeat(ids[i % 5], ADDRESS_A, 0, 4) for i in range(50)))
        owner = await registry.redis.get(registry.address_key(ADDRESS_A))
        existing = [worker_id for worker_id in ids if await registry.redis.exists(registry.worker_key(worker_id))]
        assert existing == [owner]
        members = set(await registry.redis.zrange(registry.index_key, 0, -1))
        assert members == {owner, "solo"}
        assert {s.record.worker_id for s in await registry.list_workers()} == {owner, "solo"}

    run_live(scenario)


def free_port() -> int:
    """Return a localhost port that nothing is listening on."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_unreachable_redis_is_reported_as_unavailable():
    """A closed port gives `WorkerRegistryUnavailableError`, not a hang (no Redis needed).

    The client disables redis-py's default connection retries, so the test
    checks the registry's error mapping in about one connect timeout; with the
    default retry policy each call takes several timeouts on Windows.
    """

    async def scenario():
        """Heartbeat and list against a port with no server."""
        client = Redis(
            host="127.0.0.1", port=free_port(), socket_connect_timeout=1, socket_timeout=1, retry=Retry(NoBackoff(), 0)
        )
        registry = WorkerRegistry(client)
        try:
            with pytest.raises(WorkerRegistryUnavailableError):
                await registry.record_heartbeat("w1", ADDRESS_A, 0, 4)
            with pytest.raises(WorkerRegistryUnavailableError):
                await registry.list_healthy()
        finally:
            await registry.close()

    asyncio.run(scenario())
