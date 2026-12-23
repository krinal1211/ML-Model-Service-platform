"""Unit tests for `JobStore.renew_lease` (M3.3) and `mark_for_recovery` (M3.4) without Redis.

The real Lua behaviour is tested against Redis in
`test_job_infrastructure_integration.py`. Here a fake Redis client checks how
`renew_lease` calls its script and maps replies and errors, and the fake
worker store (used by worker tests) is checked to follow the same rules.
Fingerprints also pin the existing claim/transition/renewal scripts so lease
and recovery work cannot change them by accident. The recovery script's Lua
behaviour is tested against the real Redis in the integration tests.
"""

import asyncio
import hashlib
import math
import socket
import time
from uuid import UUID

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import RedisError

from app.core.config import Settings
import app.services.job_store as job_store_module
from app.services.job_store import (
    JobStore,
    JobStoreError,
    RecoveryKind,
    RecoveryMarkOutcome,
    RecoveryMarkResult,
    RenewResult,
    TransitionOutcome,
    create_redis_client,
    job_key,
)
from job_fakes import FakeWorkerJobStore

JOB_ID = UUID("3f2a6c1e-8b4d-4f0a-9c2e-1d5b7a9e0f11")


class FakeScript:
    """Registered-script stand-in that records calls and returns a preset reply."""

    def __init__(self, source: str) -> None:
        """Remember the Lua source; start with no calls and reply "OK".

        Called by `FakeRedis.register_script`.
        """
        self.source = source
        self.calls: list[dict] = []
        self.reply: object = "OK"

    async def __call__(self, *, keys: list[str], args: list) -> object:
        """Record the keys and args, then return the reply or raise it.

        Called by `JobStore._run`.
        """
        self.calls.append({"keys": keys, "args": args})
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


class FakeRedis:
    """Redis client stand-in that only supports `register_script`."""

    def __init__(self) -> None:
        """Start with no registered scripts.

        Called by tests.
        """
        self.scripts: dict[str, FakeScript] = {}

    def register_script(self, source: str) -> FakeScript:
        """Return a fake script for the Lua source.

        Called by `JobStore.__init__` once per script.
        """
        self.scripts[source] = FakeScript(source)
        return self.scripts[source]


def renew_script(redis: FakeRedis) -> FakeScript:
    """Return the fake script registered for `_RENEW_SCRIPT`.

    Called by tests after building a `JobStore`.
    """
    return redis.scripts[job_store_module._RENEW_SCRIPT]


# --- Existing scripts stay unchanged -----------------------------------------


@pytest.mark.parametrize(
    ("name", "sha1"),
    [
        ("_CLAIM_SCRIPT", "bbf248be24aee38961db88a152e7daab781d5849"),
        ("_TRANSITION_GUARD", "661d30892dae46f90844d0c7b19061c9956a6b6a"),
        ("_COMPLETE_SCRIPT", "47c7a2929b2b89823eb1864908ee2fcccb96b555"),
        ("_FAIL_SCRIPT", "e5deef400cd4a2fef96b4e1b839c04ee40bc837d"),
        ("_RELEASE_SCRIPT", "cf2251bd13939df37e02202512b125d4d8cc0ffa"),
        ("_RENEW_SCRIPT", "04853b1ddf2395e94386c8e98388c12bf3cd4b50"),
    ],
)
def test_existing_lua_scripts_are_unchanged(name: str, sha1: str) -> None:
    """Pin the claim, guard, complete, fail, release and renew scripts as of commit 49bd21b.

    Called by pytest per script; a failure means an existing atomic state
    transition was edited and must be reviewed deliberately.
    """
    source = getattr(job_store_module, name)

    assert hashlib.sha1(source.encode()).hexdigest() == sha1


def test_renew_script_reuses_the_transition_guard() -> None:
    """Verify renewal applies exactly the same ownership check as complete/fail/release.

    Called by pytest; asserts the script starts with `_TRANSITION_GUARD` and
    writes only `lease_expires_at` (one HSET, no EXPIRE, no status change).
    """
    script = job_store_module._RENEW_SCRIPT
    body = script.removeprefix(job_store_module._TRANSITION_GUARD)

    assert script.startswith(job_store_module._TRANSITION_GUARD)
    assert body.count("HSET") == 1 and "'lease_expires_at'" in body
    assert "EXPIRE" not in body and "'status'" not in body and "'attempts'" not in body


# --- JobStore.renew_lease call and reply mapping -----------------------------


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("OK", RenewResult(TransitionOutcome.OK, late=False)),
        ("LATE", RenewResult(TransitionOutcome.OK, late=True)),
        ("LEASE_LOST", RenewResult(TransitionOutcome.LEASE_LOST)),
        ("ALREADY_FINISHED", RenewResult(TransitionOutcome.ALREADY_FINISHED)),
        ("MISSING", RenewResult(TransitionOutcome.MISSING)),
    ],
)
def test_renew_lease_maps_script_replies(reply: str, expected: RenewResult) -> None:
    """Verify each script reply becomes the right `RenewResult`.

    Called by pytest per reply; also asserts the job key and the
    (token, lease seconds) arguments sent to the script.
    """
    redis = FakeRedis()
    store = JobStore(redis, ttl_seconds=3600)
    renew_script(redis).reply = reply

    result = asyncio.run(store.renew_lease(JOB_ID, token="token-1", lease_seconds=30))

    assert result == expected
    assert renew_script(redis).calls == [{"keys": [job_key(JOB_ID)], "args": ["token-1", 30]}]


def test_renew_lease_reports_redis_failure_as_job_store_error() -> None:
    """Verify a Redis error surfaces as `JobStoreError`, like the other transitions.

    Called by pytest with a script that raises a connection error.
    """
    redis = FakeRedis()
    store = JobStore(redis, ttl_seconds=3600)
    renew_script(redis).reply = RedisConnectionError("down")

    with pytest.raises(JobStoreError):
        asyncio.run(store.renew_lease(JOB_ID, token="token-1", lease_seconds=30))


@pytest.mark.parametrize("lease_seconds", [0, -5])
def test_renew_lease_refuses_non_positive_lease_without_calling_redis(lease_seconds: int) -> None:
    """Verify a zero or negative lease is rejected before reaching Redis.

    Called by pytest per invalid value.
    """
    redis = FakeRedis()
    store = JobStore(redis, ttl_seconds=3600)

    with pytest.raises(ValueError, match="lease_seconds"):
        asyncio.run(store.renew_lease(JOB_ID, token="token-1", lease_seconds=lease_seconds))
    assert renew_script(redis).calls == []


# --- FakeWorkerJobStore.renew_lease mirrors the Lua rules --------------------


def renew(store: FakeWorkerJobStore, token: str, lease_seconds: int = 30) -> RenewResult:
    """Run the fake store's `renew_lease` synchronously.

    Called by fake-store tests.
    """
    return asyncio.run(store.renew_lease(JOB_ID, token=token, lease_seconds=lease_seconds))


def test_fake_renews_for_the_lease_holder_and_changes_only_the_expiry() -> None:
    """Verify the correct token extends the lease from the fake clock, nothing else.

    Called by pytest; asserts OK (not late) and every other field unchanged.
    """
    store = FakeWorkerJobStore()
    store.add(JOB_ID, status="PROCESSING", attempts=2, lease_token="mine", lease_expires_at=20.0, extra="x")
    store.now = 10.0
    before = dict(store.records[JOB_ID])

    result = renew(store, "mine", 30)

    assert result == RenewResult(TransitionOutcome.OK, late=False)
    after = store.records[JOB_ID]
    assert after.pop("lease_expires_at") == 40.0
    before.pop("lease_expires_at")
    assert after == before


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({"status": "PROCESSING", "lease_token": "other", "lease_expires_at": 50.0}, TransitionOutcome.LEASE_LOST),
        ({"status": "QUEUED"}, TransitionOutcome.LEASE_LOST),
        ({"status": "COMPLETED"}, TransitionOutcome.ALREADY_FINISHED),
        ({"status": "FAILED"}, TransitionOutcome.ALREADY_FINISHED),
    ],
    ids=["wrong-token", "queued", "completed", "failed"],
)
def test_fake_refuses_renewal_it_does_not_own(fields: dict, expected: TransitionOutcome) -> None:
    """Verify wrong token, QUEUED, COMPLETED and FAILED records are left untouched.

    Called by pytest per state; asserts the outcome and an identical record.
    """
    store = FakeWorkerJobStore()
    store.add(JOB_ID, attempts=1, **fields)
    before = dict(store.records[JOB_ID])

    assert renew(store, "mine") == RenewResult(expected)
    assert store.records[JOB_ID] == before


def test_fake_missing_record_is_not_recreated() -> None:
    """Verify renewing an unknown job reports MISSING and creates nothing.

    Called by pytest.
    """
    store = FakeWorkerJobStore()

    assert renew(store, "mine") == RenewResult(TransitionOutcome.MISSING)
    assert store.records == {}


def test_fake_late_renewal_succeeds_only_while_the_token_still_owns_the_job() -> None:
    """Verify an expired lease is renewed (late) until another worker claims the job.

    Called by pytest; first the expired-but-unclaimed lease is renewed with
    `late=True`, then after a takeover the old token gets LEASE_LOST and the
    new owner's lease is untouched.
    """
    store = FakeWorkerJobStore()
    store.add(JOB_ID, status="PROCESSING", attempts=1, lease_token="mine", lease_expires_at=30.0)
    store.now = 31.0

    assert renew(store, "mine") == RenewResult(TransitionOutcome.OK, late=True)
    assert store.records[JOB_ID]["lease_expires_at"] == 61.0

    store.now = 62.0  # expired again; this time another worker claims it
    store.records[JOB_ID].update(lease_token="new-owner", attempts=2, lease_expires_at=92.0)
    assert renew(store, "mine") == RenewResult(TransitionOutcome.LEASE_LOST)
    assert store.records[JOB_ID]["lease_expires_at"] == 92.0


def test_fake_renewal_failure_can_be_injected() -> None:
    """Verify worker tests can simulate Redis failing during a renewal.

    Called by pytest; asserts the injected error is raised once.
    """
    store = FakeWorkerJobStore()
    store.add(JOB_ID, status="PROCESSING", lease_token="mine", lease_expires_at=30.0)
    store.failures["renew"] = JobStoreError("down")

    with pytest.raises(JobStoreError):
        renew(store, "mine")
    assert renew(store, "mine").outcome is TransitionOutcome.OK


# --- JobStore.mark_for_recovery (M3.4a) --------------------------------------


def mark_script(redis: FakeRedis) -> FakeScript:
    """Return the fake script registered for `_MARK_RECOVERY_SCRIPT`.

    Called by recovery-mark tests after building a `JobStore`.
    """
    return redis.scripts[job_store_module._MARK_RECOVERY_SCRIPT]


def mark(store: JobStore, **overrides) -> RecoveryMarkResult:
    """Call `mark_for_recovery` with valid QUEUED defaults, overridden per test.

    Called by recovery-mark unit tests; returns the result.
    """
    options = {
        "kind": RecoveryKind.QUEUED,
        "observed": "2026-12-22T10:00:00+00:00",
        "threshold_seconds": 300,
        "remark_interval_seconds": 300,
        **overrides,
    }
    return asyncio.run(store.mark_for_recovery(JOB_ID, **options))


def test_mark_script_writes_only_the_recovery_fields() -> None:
    """Verify the recovery script never touches status, attempts, lease or updated_at.

    Called by pytest; inspects the Lua source: exactly one HSET (of
    recovered_at and recovery_count), no HDEL, an EXPIRE that can only
    lengthen the TTL (GT), and the time taken from Redis TIME.
    """
    script = job_store_module._MARK_RECOVERY_SCRIPT
    hset_lines = [line for line in script.splitlines() if "'HSET'" in line]

    assert len(hset_lines) == 1
    assert "'recovered_at'" in hset_lines[0] and "'recovery_count'" in hset_lines[0]
    for field in ("'status'", "'attempts'", "'lease_token'", "'lease_expires_at'", "'updated_at'"):
        assert field not in hset_lines[0]
    assert "HDEL" not in script and "'DEL'" not in script
    assert "redis.call('EXPIRE', KEYS[1], tonumber(ARGV[5]), 'GT')" in script
    assert "redis.call('TIME')" in script
    assert not script.startswith(job_store_module._TRANSITION_GUARD)


@pytest.mark.parametrize("outcome", list(RecoveryMarkOutcome))
def test_mark_for_recovery_maps_every_script_reply(outcome: RecoveryMarkOutcome) -> None:
    """Verify each script outcome and count becomes the matching `RecoveryMarkResult`.

    Called by pytest per outcome.
    """
    redis = FakeRedis()
    store = JobStore(redis, ttl_seconds=3600)
    mark_script(redis).reply = [outcome.value, "2"]

    assert mark(store) == RecoveryMarkResult(outcome, recovery_count=2)


@pytest.mark.parametrize(
    ("kind", "observed", "threshold"),
    [(RecoveryKind.QUEUED, "2026-12-22T10:00:00+00:00", 300), (RecoveryKind.PROCESSING, "token-1", 60)],
)
def test_mark_for_recovery_sends_kind_observed_value_thresholds_and_ttl(
    kind: RecoveryKind, observed: str, threshold: int
) -> None:
    """Verify the job key and (kind, observed, threshold, interval, ttl) arguments.

    Called by pytest for a QUEUED and a PROCESSING candidate.
    """
    redis = FakeRedis()
    store = JobStore(redis, ttl_seconds=3600)
    mark_script(redis).reply = ["MARKED", "1"]

    mark(store, kind=kind, observed=observed, threshold_seconds=threshold, remark_interval_seconds=120)

    assert mark_script(redis).calls == [
        {"keys": [job_key(JOB_ID)], "args": [kind.value, observed, threshold, 120, 3600]}
    ]


@pytest.mark.parametrize(
    "overrides",
    [
        {"kind": "COMPLETED"},
        {"observed": ""},
        {"threshold_seconds": -1},
        {"threshold_seconds": math.inf},
        {"threshold_seconds": math.nan},
        {"remark_interval_seconds": -0.5},
        {"remark_interval_seconds": math.inf},
    ],
    ids=["unknown-kind", "empty-observed", "negative-threshold", "infinite-threshold",
         "nan-threshold", "negative-interval", "infinite-interval"],
)
def test_mark_for_recovery_rejects_invalid_arguments_without_calling_redis(overrides: dict) -> None:
    """Verify bad arguments raise `ValueError` before any script runs.

    Called by pytest per invalid argument.
    """
    redis = FakeRedis()
    store = JobStore(redis, ttl_seconds=3600)

    with pytest.raises(ValueError):
        mark(store, **overrides)
    assert mark_script(redis).calls == []


def test_mark_for_recovery_reports_redis_failure_as_job_store_error() -> None:
    """Verify a Redis error surfaces as `JobStoreError`, like the other operations.

    Called by pytest with a script that raises a connection error.
    """
    redis = FakeRedis()
    store = JobStore(redis, ttl_seconds=3600)
    mark_script(redis).reply = RedisConnectionError("down")

    with pytest.raises(JobStoreError):
        mark(store)


# --- JobStore.scan_job_ids / get_recovery_fields (M3.4b) ----------------------


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [({"match": "*"}, "match"), ({"match": "other:*"}, "match"), ({"count": 0}, "count")],
    ids=["everything", "foreign-prefix", "zero-count"],
)
def test_scan_job_ids_refuses_patterns_outside_job_keys_and_bad_counts(kwargs: dict, message: str) -> None:
    """Verify SCAN is never run over non-job keys or with a non-positive COUNT.

    Called by pytest per invalid argument; the fake client has no `scan`, so
    reaching Redis would fail differently.
    """
    store = JobStore(FakeRedis(), ttl_seconds=3600)

    with pytest.raises(ValueError, match=message):
        asyncio.run(store.scan_job_ids(0, **kwargs))


def test_recovery_read_fields_never_include_large_or_secret_fields() -> None:
    """Verify the sweep's HMGET reads what it needs and never the result payload.

    Called by pytest.
    """
    assert job_store_module.RECOVERY_READ_FIELDS == (
        "status", "updated_at", "lease_token", "image_ref", "content_type", "created_at",
    )


# --- create_redis_client: bounded connection failures ----------------------


def test_create_redis_client_disables_client_side_retries_and_keeps_options() -> None:
    """Verify the shared client makes one attempt per call and keeps its options.

    Called by pytest without connecting. Asserts that the pool's retry policy
    allows 0 retries (redis-py 8's default is 10 with backoff, about 27 s to
    fail on Windows), while host, port, db, both timeouts and `str` decoding
    still come from `Settings` exactly as before.
    """
    settings = Settings(redis_host="127.0.0.1", redis_port=6390, redis_db=3, redis_timeout_seconds=2)
    client = create_redis_client(settings)
    try:
        options = client.connection_pool.connection_kwargs
        assert options["retry"].get_retries() == 0
        assert (options["host"], options["port"], options["db"]) == ("127.0.0.1", 6390, 3)
        assert options["socket_connect_timeout"] == 2
        assert options["socket_timeout"] == 2
        assert options["decode_responses"] is True
    finally:
        asyncio.run(client.aclose())


def test_create_redis_client_fails_fast_when_redis_is_unreachable() -> None:
    """Verify an unreachable Redis fails within about the configured timeout.

    Called by pytest; needs no Redis. Points the real factory at a free local
    port with a 1 s timeout and pings once. Expects a `RedisError` in under
    3 s (one attempt; Windows may take about 2 s to refuse), which would fail
    if the default 11-attempt retry policy came back (about 15 s here).
    """
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    client = create_redis_client(Settings(redis_host="127.0.0.1", redis_port=port, redis_timeout_seconds=1))

    async def scenario() -> float:
        """Ping the unreachable server once and return the elapsed seconds.

        Called by `asyncio.run`; asserts that the failure is a `RedisError`
        and always closes the client.
        """
        started = time.perf_counter()
        try:
            with pytest.raises(RedisError):
                await client.ping()
            return time.perf_counter() - started
        finally:
            await client.aclose()

    elapsed = asyncio.run(scenario())
    print(f"unreachable Redis failed after {elapsed:.2f} s")
    assert elapsed < 3.0
