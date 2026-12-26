"""Tests for `app/services/rate_limiter.py` (M3R, phase R-a).

Unit tests (no Redis) cover argument validation, the `Retry-After` rounding,
the key lifetime and the error mapping with a fake client. Live tests run the
real Lua script on Redis DB 15 (the project's test database; development data
is in DB 0) under a unique key prefix per test (`test:rate_limit:<random>:`),
and delete only that prefix afterwards, also when the test fails. They are
skipped when Redis is not running. Refill is tested without sleeping: the
test writes a bucket whose timestamp lies a known time in the past on the
Redis clock, then lets the script refill it.
"""

import asyncio
from dataclasses import replace
import socket
import time
from uuid import uuid4

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from app.core.config import Settings, settings
from app.services.job_store import create_redis_client
from app.services.rate_limiter import (
    KEY_TTL_MARGIN_MS,
    RATE_LIMIT_KEY_PREFIX,
    RateLimitDecision,
    RateLimiter,
    RateLimiterUnavailableError,
    retry_after_seconds,
)

TEST_REDIS_DB = 15
CAPACITY = 10
REFILL_PER_SECOND = 2.0
# Refill so slow (one token per 1,000 s) that it cannot add a whole token
# during a test, for checks that must not depend on how fast the laptop is.
NO_REFILL = 0.001


# --- Unit tests --------------------------------------------------------------


class FakeScript:
    """Stand-in for a registered redis-py script: returns a fixed reply or raises."""

    def __init__(self, reply=None, error: Exception | None = None) -> None:
        """Keep the reply or error to produce and count the calls."""
        self.reply = reply
        self.error = error
        self.calls = 0

    async def __call__(self, keys=None, args=None):
        """Return the configured reply or raise the configured error."""
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.reply


class FakeRedis:
    """Minimal async Redis double: hands out one `FakeScript` and records `aclose`."""

    def __init__(self, script: FakeScript) -> None:
        """Keep the script that `register_script` will return."""
        self.script = script
        self.closed = False

    def register_script(self, source: str) -> FakeScript:
        """Return the fake script regardless of the Lua source."""
        return self.script

    async def aclose(self) -> None:
        """Remember that the limiter closed its client."""
        self.closed = True


@pytest.mark.parametrize("capacity", [0, -1, 1.5, "10", True, None])
def test_invalid_capacity_is_rejected(capacity) -> None:
    """Capacity must be a whole number of at least 1 (booleans and strings are refused)."""
    with pytest.raises(ValueError, match="capacity"):
        RateLimiter(FakeRedis(FakeScript()), capacity, REFILL_PER_SECOND)


@pytest.mark.parametrize("rate", [0, -2, float("inf"), float("nan"), "2", True, None])
def test_invalid_refill_rate_is_rejected(rate) -> None:
    """The refill rate must be a positive, finite number."""
    with pytest.raises(ValueError, match="refill_per_second"):
        RateLimiter(FakeRedis(FakeScript()), CAPACITY, rate)


@pytest.mark.parametrize(
    ("retry_ms", "expected"),
    [(0, 1), (1, 1), (500, 1), (999, 1), (1000, 1), (1001, 2), (4995, 5), (10_000, 10)],
)
def test_retry_after_rounds_up_to_whole_seconds_and_is_at_least_one(retry_ms: int, expected: int) -> None:
    """`Retry-After` never tells a client to come back too early, and is never 0."""
    assert retry_after_seconds(retry_ms) == expected


def test_key_lifetime_is_full_refill_time_plus_margin() -> None:
    """10 tokens at 2/s refill in 5 s, so the key lives 6 s; the key name uses the prefix."""
    limiter = RateLimiter(FakeRedis(FakeScript()), CAPACITY, REFILL_PER_SECOND)
    assert limiter.key_ttl_ms == 5000 + KEY_TTL_MARGIN_MS == 6000
    assert limiter.key("10.0.0.1") == f"{RATE_LIMIT_KEY_PREFIX}10.0.0.1" == "rate_limit:10.0.0.1"
    assert RateLimiter(FakeRedis(FakeScript()), 1, 3).key_ttl_ms == 334 + KEY_TTL_MARGIN_MS


@pytest.mark.parametrize("client_id", ["", None, 42])
def test_empty_client_id_is_rejected_before_redis(client_id) -> None:
    """An empty or non-string client ID raises `ValueError` without calling Redis."""
    script = FakeScript(reply=[1, 0, "9"])
    limiter = RateLimiter(FakeRedis(script), CAPACITY, REFILL_PER_SECOND)
    with pytest.raises(ValueError, match="client_id"):
        asyncio.run(limiter.consume(client_id))
    assert script.calls == 0


@pytest.mark.parametrize(
    "error", [RedisConnectionError("refused"), TimeoutError("socket timeout"), ConnectionResetError("reset")]
)
def test_redis_failure_is_reported_as_unavailable(error: Exception) -> None:
    """Redis and network errors become `RateLimiterUnavailableError` (the API answers 503)."""
    limiter = RateLimiter(FakeRedis(FakeScript(error=error)), CAPACITY, REFILL_PER_SECOND)
    with pytest.raises(RateLimiterUnavailableError) as caught:
        asyncio.run(limiter.consume("10.0.0.1"))
    assert caught.value.__cause__ is error


@pytest.mark.parametrize("reply", [None, [], [1, 0], ["x", 0, "1"]])
def test_unexpected_script_reply_is_reported_as_unavailable(reply) -> None:
    """A malformed reply never turns into an "allowed" decision (fail-closed)."""
    limiter = RateLimiter(FakeRedis(FakeScript(reply=reply)), CAPACITY, REFILL_PER_SECOND)
    with pytest.raises(RateLimiterUnavailableError):
        asyncio.run(limiter.consume("10.0.0.1"))


def test_script_reply_is_mapped_to_a_decision_and_close_closes_the_client() -> None:
    """Allowed replies give `retry_after_seconds` 0; denied ones are rounded up from ms."""
    allowed = RateLimiter(FakeRedis(FakeScript(reply=[1, 0, "8.5"])), CAPACITY, REFILL_PER_SECOND)
    assert asyncio.run(allowed.consume("a")) == RateLimitDecision(True, 0, 8.5)
    redis = FakeRedis(FakeScript(reply=[0, 1250, "0.25"]))
    denied = RateLimiter(redis, CAPACITY, REFILL_PER_SECOND)
    assert asyncio.run(denied.consume("a")) == RateLimitDecision(False, 2, 0.25)
    asyncio.run(denied.close())
    assert redis.closed


# --- Live Redis tests (DB 15) ----------------------------------------------------


def isolated_settings() -> Settings:
    """Return the application settings pointed at Redis DB 15, everything else unchanged."""
    return replace(settings, redis_db=TEST_REDIS_DB)


async def redis_is_reachable() -> bool:
    """Return True when Redis DB 15 answers an authenticated PING (writes nothing)."""
    client = create_redis_client(isolated_settings())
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


async def prefix_keys(limiter: RateLimiter) -> list[str]:
    """Return every key under the limiter's unique test prefix."""
    return [key async for key in limiter.redis.scan_iter(match=f"{limiter.key_prefix}*", count=100)]


async def cleanup(limiter: RateLimiter) -> None:
    """Delete every key under the limiter's unique test prefix, then close its client."""
    try:
        keys = await prefix_keys(limiter)
        if keys:
            await limiter.redis.delete(*keys)
    finally:
        await limiter.close()


def run_live(scenario, *, capacity: int = CAPACITY, refill_per_second: float = REFILL_PER_SECOND, prefix: str | None = None):
    """Run `scenario(limiter)` on a fresh limiter in Redis DB 15 and always delete its keys.

    Called by the live tests. The limiter uses the real `create_redis_client`
    factory (production timeouts) and a unique prefix, or `prefix` when the
    caller needs to know it. Cleanup runs in `finally`, so it also happens
    when the scenario fails.
    """

    async def wrapper():
        """Create the limiter, check it uses DB 15, run the scenario, delete the test keys."""
        limiter = RateLimiter(
            create_redis_client(isolated_settings()),
            capacity,
            refill_per_second,
            key_prefix=prefix or f"test:rate_limit:{uuid4().hex}:",
        )
        try:
            assert limiter.redis.connection_pool.connection_kwargs["db"] == TEST_REDIS_DB
            return await scenario(limiter)
        finally:
            await cleanup(limiter)

    return asyncio.run(wrapper())


async def redis_now_us(limiter: RateLimiter) -> int:
    """Return the Redis server clock in microseconds (the clock the script uses)."""
    seconds, microseconds = await limiter.redis.time()
    return int(seconds) * 1_000_000 + int(microseconds)


async def set_bucket(limiter: RateLimiter, client_id: str, tokens: float, age_us: int) -> None:
    """Store a bucket holding `tokens`, last updated `age_us` microseconds ago on the Redis clock."""
    key = limiter.key(client_id)
    await limiter.redis.hset(key, mapping={"tokens": str(tokens), "ts_us": str(await redis_now_us(limiter) - age_us)})
    await limiter.redis.pexpire(key, limiter.key_ttl_ms)


async def stored_tokens(limiter: RateLimiter, client_id: str) -> float:
    """Return the token level currently stored in Redis for `client_id`."""
    return float(await limiter.redis.hget(limiter.key(client_id), "tokens"))


def test_fresh_bucket_allows_exactly_capacity_requests(require_redis) -> None:
    """A new client gets exactly 10 requests in a burst, each taking one token."""

    async def scenario(limiter: RateLimiter):
        """Spend the full bucket of a fresh client and watch the level fall."""
        started = time.perf_counter()
        decisions = [await limiter.consume("198.51.100.1") for _ in range(CAPACITY)]
        elapsed = time.perf_counter() - started
        assert all(decision.allowed for decision in decisions)
        assert all(decision.retry_after_seconds == 0 for decision in decisions)
        # Each request takes one token; refill during the burst adds at most 2/s x elapsed.
        for index, decision in enumerate(decisions):
            expected = CAPACITY - 1 - index
            assert expected <= decision.remaining_tokens <= expected + REFILL_PER_SECOND * elapsed + 1e-9
        assert elapsed < 0.5, f"burst took {elapsed:.3f} s; refill would add a token"

    run_live(scenario)


def test_request_after_the_burst_is_denied_with_retry_after(require_redis) -> None:
    """The 11th request is denied; at 2 tokens/s the next token is under 1 s away."""

    async def scenario(limiter: RateLimiter):
        """Spend 10 tokens, then check the denied 11th and that denial took nothing."""
        started = time.perf_counter()
        for _ in range(CAPACITY):
            assert (await limiter.consume("198.51.100.2")).allowed
        eleventh = await limiter.consume("198.51.100.2")
        assert time.perf_counter() - started < 0.5, "burst too slow for an exact check"
        assert eleventh == RateLimitDecision(False, 1, eleventh.remaining_tokens)
        assert 0 <= eleventh.remaining_tokens < 1
        assert await stored_tokens(limiter, "198.51.100.2") == pytest.approx(eleventh.remaining_tokens)

    run_live(scenario)


@pytest.mark.parametrize(
    ("tokens", "rate", "expected_retry_after"),
    [(0.0, 2.0, 1), (0.0, 0.1, 10), (0.5, 0.1, 5), (0.9, 0.1, 1)],
)
def test_retry_after_matches_the_time_to_the_next_token(require_redis, tokens, rate, expected_retry_after) -> None:
    """Retry-After = ceil((1 - tokens) / rate) seconds, computed on the Redis clock."""

    async def scenario(limiter: RateLimiter):
        """Store a nearly empty bucket updated just now and ask for one token."""
        await set_bucket(limiter, "198.51.100.3", tokens, age_us=0)
        decision = await limiter.consume("198.51.100.3")
        assert not decision.allowed
        assert decision.retry_after_seconds == expected_retry_after
        # A few round trips pass between storing the bucket and the call; allow 0.2 s of refill.
        assert tokens <= decision.remaining_tokens < tokens + rate * 0.2

    run_live(scenario, refill_per_second=rate)


def test_refill_is_proportional_to_elapsed_redis_time(require_redis) -> None:
    """1 s at 2/s refills exactly 2 tokens; 0.25 s refills half a token (not enough)."""

    async def scenario(limiter: RateLimiter):
        """Backdate empty buckets by known amounts and let the script refill them."""
        await set_bucket(limiter, "one-second", 0.0, age_us=1_000_000)
        refilled = await limiter.consume("one-second")
        assert refilled.allowed
        # 2 refilled - 1 taken, plus at most 0.2 s of refill from the round trips in between.
        assert 1.0 <= refilled.remaining_tokens < 1.0 + REFILL_PER_SECOND * 0.2

        await set_bucket(limiter, "quarter-second", 0.0, age_us=250_000)
        partial = await limiter.consume("quarter-second")
        assert not partial.allowed
        assert partial.retry_after_seconds == 1
        assert 0.5 <= partial.remaining_tokens < 0.5 + REFILL_PER_SECOND * 0.2

    run_live(scenario)


def test_bucket_never_holds_more_than_capacity(require_redis) -> None:
    """However long a client was idle, the bucket refills only up to 10 tokens."""

    async def scenario(limiter: RateLimiter):
        """Backdate buckets by an hour, including one already full, and check the cap."""
        for client_id, tokens in (("empty-hour-ago", 0.0), ("full-hour-ago", float(CAPACITY))):
            await set_bucket(limiter, client_id, tokens, age_us=3_600_000_000)
            decision = await limiter.consume(client_id)
            assert decision == RateLimitDecision(True, 0, float(CAPACITY - 1))
            assert await stored_tokens(limiter, client_id) == CAPACITY - 1
        # A fresh bucket also starts at exactly the capacity, never above it.
        assert (await limiter.consume("fresh")).remaining_tokens == CAPACITY - 1

    run_live(scenario)


def test_stored_timestamp_is_an_exact_whole_number_of_microseconds(require_redis) -> None:
    """`ts_us` is stored as plain digits, never scientific notation, and never rounded.

    Lua's `tostring` would store a 16-digit microsecond time with 14
    significant digits (e.g. "1.7666784001235e+15"). The first check stores a
    bucket whose timestamp lies in the future, with non-zero final digits:
    the script keeps that timestamp unchanged (no refill when the clock seems
    to go backwards) and must write back exactly the same digits. The second
    check shows a newly written timestamp is plain digits and lies between two
    readings of the Redis clock taken around the call.
    """

    async def scenario(limiter: RateLimiter):
        """Round-trip a future timestamp exactly, then check a freshly written one."""
        future_ts = await redis_now_us(limiter) + 60_000_000 + 123_457
        key = limiter.key("future-timestamp")
        await limiter.redis.hset(key, mapping={"tokens": "5", "ts_us": str(future_ts)})
        decision = await limiter.consume("future-timestamp")
        assert decision == RateLimitDecision(True, 0, 4.0)  # no refill from a future timestamp
        assert await limiter.redis.hget(key, "ts_us") == str(future_ts)

        before = await redis_now_us(limiter)
        await limiter.consume("fresh-timestamp")
        after = await redis_now_us(limiter)
        stored = await limiter.redis.hget(limiter.key("fresh-timestamp"), "ts_us")
        assert stored.isdigit(), f"ts_us not a plain integer: {stored!r}"
        assert before <= int(stored) <= after

    run_live(scenario)


def test_concurrent_requests_never_overspend_tokens(require_redis) -> None:
    """Exactly 10 of 50 simultaneous requests for one client are allowed."""

    async def scenario(limiter: RateLimiter):
        """Fire 50 consume calls at once (several pool connections) and count."""
        decisions = await asyncio.gather(*(limiter.consume("203.0.113.7") for _ in range(50)))
        allowed = [decision for decision in decisions if decision.allowed]
        denied = [decision for decision in decisions if not decision.allowed]
        assert len(allowed) == CAPACITY
        assert len(denied) == 50 - CAPACITY
        assert all(decision.retry_after_seconds >= 1 for decision in denied)
        assert 0 <= await stored_tokens(limiter, "203.0.113.7") < 1

    run_live(scenario, refill_per_second=NO_REFILL)


def test_clients_have_independent_buckets(require_redis) -> None:
    """Emptying one client's bucket does not affect another client."""

    async def scenario(limiter: RateLimiter):
        """Drain client A, then give client B its full burst, then re-check A."""
        for _ in range(CAPACITY):
            assert (await limiter.consume("192.0.2.10")).allowed
        assert not (await limiter.consume("192.0.2.10")).allowed
        assert all([(await limiter.consume("192.0.2.11")).allowed for _ in range(CAPACITY)])
        assert not (await limiter.consume("192.0.2.10")).allowed
        assert sorted(await prefix_keys(limiter)) == sorted([limiter.key("192.0.2.10"), limiter.key("192.0.2.11")])

    run_live(scenario, refill_per_second=NO_REFILL)


def test_bucket_key_lifetime_is_bounded(require_redis) -> None:
    """Every call sets the key's lifetime to the full-refill time plus 1 s (6 s here)."""

    async def scenario(limiter: RateLimiter):
        """Consume once (allowed) and once more after draining (denied), checking PTTL each time."""
        key = limiter.key("192.0.2.20")
        await limiter.consume("192.0.2.20")
        assert limiter.key_ttl_ms - 1000 < await limiter.redis.pttl(key) <= limiter.key_ttl_ms == 6000
        for _ in range(CAPACITY):
            await limiter.consume("192.0.2.20")
        assert not (await limiter.consume("192.0.2.20")).allowed
        assert limiter.key_ttl_ms - 1000 < await limiter.redis.pttl(key) <= limiter.key_ttl_ms

    run_live(scenario)


def test_idle_bucket_key_expires_and_restarts_full(require_redis) -> None:
    """A key expires after its lifetime; the next request starts a new, full bucket."""

    async def scenario(limiter: RateLimiter):
        """Use a 1-token bucket (1.1 s lifetime), wait on Redis for the key to vanish, retry."""
        key = limiter.key("192.0.2.30")
        assert limiter.key_ttl_ms == 1100
        assert (await limiter.consume("192.0.2.30")).allowed
        assert not (await limiter.consume("192.0.2.30")).allowed
        deadline = time.monotonic() + 5.0
        while await limiter.redis.exists(key):
            assert time.monotonic() < deadline, "bucket key did not expire"
            await asyncio.sleep(0.1)
        assert (await limiter.consume("192.0.2.30")) == RateLimitDecision(True, 0, 0.0)

    run_live(scenario, capacity=1, refill_per_second=10.0)


def free_port() -> int:
    """Return a localhost port that nothing is listening on."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_unreachable_redis_raises_unavailable_within_the_timeout() -> None:
    """A closed port gives `RateLimiterUnavailableError` in about one timeout (no Redis needed).

    Uses the real factory with the production timeout (2 s by default): the
    client makes one attempt, so the failure must arrive within the timeout
    plus a margin (Windows takes about 2 s to refuse a closed local port).
    """
    timeout = settings.redis_timeout_seconds
    client = create_redis_client(replace(settings, redis_host="127.0.0.1", redis_port=free_port(), redis_db=TEST_REDIS_DB))
    limiter = RateLimiter(client, CAPACITY, REFILL_PER_SECOND)

    async def scenario() -> float:
        """Consume once against the closed port, return the elapsed seconds and close."""
        started = time.perf_counter()
        try:
            with pytest.raises(RateLimiterUnavailableError):
                await limiter.consume("192.0.2.40")
            return time.perf_counter() - started
        finally:
            await limiter.close()

    elapsed = asyncio.run(scenario())
    print(f"unreachable Redis reported after {elapsed:.2f} s (timeout {timeout} s)")
    assert elapsed < timeout + 1.5


def test_test_keys_are_deleted_even_when_a_scenario_fails(require_redis) -> None:
    """`run_live` cleans up its prefix after a failing scenario (no leftovers in DB 15)."""
    prefix = f"test:rate_limit:{uuid4().hex}:"

    async def failing(limiter: RateLimiter):
        """Create two bucket keys, then fail on purpose."""
        await limiter.consume("192.0.2.50")
        await limiter.consume("192.0.2.51")
        assert len(await prefix_keys(limiter)) == 2
        raise AssertionError("deliberate failure")

    with pytest.raises(AssertionError, match="deliberate failure"):
        run_live(failing, prefix=prefix)

    async def leftovers() -> list[str]:
        """List the keys still under the failed test's prefix."""
        client = create_redis_client(isolated_settings())
        try:
            return [key async for key in client.scan_iter(match=f"{prefix}*", count=100)]
        finally:
            await client.aclose()

    assert asyncio.run(leftovers()) == []
