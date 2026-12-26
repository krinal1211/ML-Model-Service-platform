"""Redis token-bucket rate limiter for the API edge (M3R).

Each client (the API will use the client IP) owns one bucket of at most
`capacity` tokens that refills continuously at `refill_per_second` tokens per
second. A request costs one token; without a whole token it is denied, and
the caller is told how many seconds to wait (`Retry-After`). This module only
decides; the HTTP layer (a later M3R step) turns a decision into a 429 or a
503 response. Nothing here imports torch, FastAPI or RabbitMQ.

Redis layout (one small hash per client; tests use a unique key prefix):

| Key | Type | Contents |
|---|---|---|
| `rate_limit:{client_id}` | hash, TTL | `tokens` (decimal string), `ts_us` (Redis time of the last update, microseconds) |

Every decision runs one Lua script, so reading the bucket, refilling it,
taking a token and writing it back happen as one uninterruptible step: two
concurrent requests can never spend the same token. Time comes from Redis'
own clock (`TIME`), so several API processes share one clock and the API
host's clock does not matter. A bucket that has not been touched for
`key_ttl_ms` would be full again anyway, so it simply expires; idle clients
cost no Redis memory.
"""

from dataclasses import dataclass
import math

from redis.asyncio import Redis
from redis.exceptions import RedisError

RATE_LIMIT_KEY_PREFIX = "rate_limit:"

# Extra lifetime after the time a bucket needs to refill completely, so a key
# never expires while it could still hold less than a full bucket.
KEY_TTL_MARGIN_MS = 1000

# KEYS[1] bucket hash. ARGV: capacity, refill rate (tokens per second), key
# lifetime in ms. Returns {allowed (1/0), retry_ms, tokens left (string)}.
# Tokens are returned as a string because Redis truncates Lua numbers to
# integers in replies. Microsecond timestamps (about 1.8e15, 16 digits) are
# exact in Lua doubles, but Lua's `tostring` keeps only 14 significant digits
# (for example "1.7666784001235e+15"), which would round the stored time by up
# to about 50 us. The timestamp is therefore stored with string.format('%.0f'),
# an exact decimal integer string. If the clock seems to go backwards, the
# bucket is not refilled and the stored timestamp is kept, so no tokens are
# ever created from the past.
_TOKEN_BUCKET_SCRIPT = """
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000000 + tonumber(t[2])
local capacity = tonumber(ARGV[1])
local rate = tonumber(ARGV[2])
local ttl_ms = tonumber(ARGV[3])

local stored = redis.call('HMGET', KEYS[1], 'tokens', 'ts_us')
local tokens = tonumber(stored[1])
local ts = tonumber(stored[2])
if tokens == nil or ts == nil then
  tokens = capacity
  ts = now
end
if now > ts then
  tokens = math.min(capacity, tokens + (now - ts) * rate / 1000000)
  ts = now
end

local allowed = 0
local retry_ms = 0
if tokens >= 1 then
  tokens = tokens - 1
  allowed = 1
else
  retry_ms = math.ceil((1 - tokens) * 1000 / rate)
end

redis.call('HSET', KEYS[1], 'tokens', tostring(tokens), 'ts_us', string.format('%.0f', ts))
redis.call('PEXPIRE', KEYS[1], ttl_ms)
return {allowed, retry_ms, tostring(tokens)}
"""


class RateLimiterUnavailableError(RuntimeError):
    """Redis could not be reached or answered with an error, so no decision was made.

    Raised by `RateLimiter.consume`. The HTTP layer maps it to 503
    (fail-closed): a request is never let through without a decision.
    """


@dataclass(frozen=True)
class RateLimitDecision:
    """The outcome of one `RateLimiter.consume` call.

    `allowed` says whether the request may proceed. `retry_after_seconds` is 0
    when allowed and otherwise the whole seconds (at least 1) until the next
    token, for the HTTP `Retry-After` header. `remaining_tokens` is the
    bucket's level after this request (fractional while refilling); it is
    informational, for logs and tests.
    """

    allowed: bool
    retry_after_seconds: int
    remaining_tokens: float


def retry_after_seconds(retry_ms: int) -> int:
    """Convert the script's wait in milliseconds into a `Retry-After` value.

    Called by `RateLimiter.consume` for denied requests. `Retry-After` takes
    whole seconds, so the wait is rounded up (never telling a client to come
    back too early) and is at least 1, because 0 would invite an immediate
    retry that is denied again.
    """
    return max(1, math.ceil(retry_ms / 1000))


class RateLimiter:
    """Atomic per-client token buckets in Redis.

    Built by the API (wired in a later M3R step) with an async Redis client
    from `create_redis_client`, the bucket capacity and the refill rate, and
    an optional key prefix (tests use a unique one). `consume` is called once
    per rate-limited request; `close` releases the client at shutdown.
    """

    def __init__(
        self,
        redis: Redis,
        capacity: int,
        refill_per_second: float,
        *,
        key_prefix: str = RATE_LIMIT_KEY_PREFIX,
    ) -> None:
        """Validate the bucket settings, keep the client and register the Lua script.

        Called by the API factory (later) or tests. `capacity` must be a whole
        number of at least 1 and `refill_per_second` must be positive; both
        raise `ValueError` otherwise, before Redis is contacted. Registering
        the script only prepares it locally; it reaches Redis on first use.
        """
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError(f"capacity must be an integer of at least 1, got {capacity!r}.")
        if isinstance(refill_per_second, bool) or not isinstance(refill_per_second, (int, float)) or not (
            math.isfinite(refill_per_second) and refill_per_second > 0
        ):
            raise ValueError(f"refill_per_second must be a positive number, got {refill_per_second!r}.")
        self.redis = redis
        self.capacity = capacity
        self.refill_per_second = float(refill_per_second)
        self.key_prefix = key_prefix
        self._bucket = redis.register_script(_TOKEN_BUCKET_SCRIPT)

    @property
    def key_ttl_ms(self) -> int:
        """Lifetime of a bucket key after its last use, in milliseconds.

        The time an empty bucket needs to refill completely, plus a 1 s
        margin. After that the bucket would be full again, so letting the key
        expire changes no decision. Sent to the Lua script on every call.
        """
        return math.ceil(self.capacity / self.refill_per_second * 1000) + KEY_TTL_MARGIN_MS

    def key(self, client_id: str) -> str:
        """Return the Redis key of one client's bucket."""
        return f"{self.key_prefix}{client_id}"

    async def consume(self, client_id: str) -> RateLimitDecision:
        """Try to take one token from `client_id`'s bucket and return the decision.

        Called once per rate-limited request with the client identity (the
        client IP in the API). A new or expired bucket starts full. Raises
        `ValueError` for an empty client ID and `RateLimiterUnavailableError`
        when Redis fails or times out. The client is built without retries,
        so a reply that timed out is never re-sent and cannot spend two
        tokens; redis-py's reload after an unknown-script error is safe
        because the failed call did not run.
        """
        if not isinstance(client_id, str) or not client_id:
            raise ValueError("client_id must be a non-empty string.")
        try:
            reply = await self._bucket(
                keys=[self.key(client_id)],
                args=[self.capacity, self.refill_per_second, self.key_ttl_ms],
            )
        except (RedisError, OSError) as exc:
            raise RateLimiterUnavailableError("Rate limiter is unavailable (Redis error).") from exc
        try:
            allowed, retry_ms, tokens = int(reply[0]), int(reply[1]), float(reply[2])
        except (TypeError, ValueError, IndexError) as exc:
            raise RateLimiterUnavailableError(f"Unexpected rate-limit script reply: {reply!r}") from exc
        if allowed:
            return RateLimitDecision(allowed=True, retry_after_seconds=0, remaining_tokens=tokens)
        return RateLimitDecision(
            allowed=False, retry_after_seconds=retry_after_seconds(retry_ms), remaining_tokens=tokens
        )

    async def close(self) -> None:
        """Close the Redis client's connections (called by the owning process at shutdown)."""
        await self.redis.aclose()
