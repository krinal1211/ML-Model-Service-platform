"""Unit tests for `JobStore.renew_lease` (M3.3 lease renewal) without Redis.

The real Lua behaviour is tested against Redis in
`test_job_infrastructure_integration.py`. Here a fake Redis client checks how
`renew_lease` calls its script and maps replies and errors, and the fake
worker store (used by worker tests) is checked to follow the same rules.
Fingerprints also pin the existing claim/transition scripts so lease work
cannot change them by accident.
"""

import asyncio
import hashlib
from uuid import UUID

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

import app.services.job_store as job_store_module
from app.services.job_store import (
    JobStore,
    JobStoreError,
    RenewResult,
    TransitionOutcome,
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
    ],
)
def test_existing_lua_scripts_are_unchanged(name: str, sha1: str) -> None:
    """Pin the claim, guard, complete, fail and release scripts as of M3.2.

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
