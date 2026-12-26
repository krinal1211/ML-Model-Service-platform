"""HTTP rate limiting for the submission routes (M3R).

`RateLimitMiddleware` is a pure ASGI middleware that asks the Redis token
bucket in `app.services.rate_limiter` for a token before `POST /v1/jobs` or
`POST /v1/predict` runs. It works at the ASGI layer, before FastAPI reads the
multipart body, so a denied client never uploads its image into the app.

Behaviour:

* Only `(POST, /v1/jobs)` and `(POST, /v1/predict)` are limited. `/health`,
  `GET /v1/jobs/{job_id}` and every other route pass straight through.
* The client is `scope["client"][0]`, the TCP peer address as the ASGI server
  reports it. `X-Forwarded-For` is never read here. All requests from one IP
  share one bucket, so traffic arriving through `kubectl port-forward` or a
  local Docker Compose port mapping may all share a single bucket.
* Allowed requests continue unchanged. Denied requests get HTTP 429 with a
  JSON `detail` and a `Retry-After` header in whole seconds.
* Fail-closed: if Redis is unreachable, or the lifespan never stored the
  limiter state, the limited routes answer HTTP 503. With rate limiting
  enabled, `/v1/predict` therefore depends on Redis too.
* When `RATE_LIMIT_ENABLED=false`, no limiter Redis client exists and the
  middleware lets every request through without touching Redis.

`app.main.lifespan` calls `create_rate_limit_state` at startup, stores the
result as `app.state.rate_limit` and closes it at shutdown. The middleware
reads that state through `scope["app"]` on every request.
"""

from collections.abc import Awaitable, Callable, MutableMapping
from dataclasses import dataclass
import logging
from typing import Any

from starlette.responses import JSONResponse

from app.core.config import Settings
from app.services.job_store import create_redis_client
from app.services.rate_limiter import RateLimiter, RateLimiterUnavailableError

logger = logging.getLogger(__name__)

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

# (HTTP method, exact path) pairs that consume a token.
LIMITED_ROUTES = frozenset({("POST", "/v1/jobs"), ("POST", "/v1/predict")})

# Bucket name used when the ASGI server does not report a client address.
UNKNOWN_CLIENT_ID = "unknown"

UNAVAILABLE_DETAIL = "Rate limiting is temporarily unavailable. Please retry."


@dataclass(frozen=True)
class RateLimitState:
    """Rate-limit configuration and resources for one application lifetime.

    Built by `create_rate_limit_state` during `app.main.lifespan` and stored as
    `app.state.rate_limit`; read by `RateLimitMiddleware` on each request.
    `enabled` mirrors `RATE_LIMIT_ENABLED`; `limiter` is the Redis token
    bucket when enabled and `None` when disabled.
    """

    enabled: bool
    limiter: RateLimiter | None = None

    @classmethod
    def from_settings(cls, settings: Settings) -> "RateLimitState":
        """Build the state described by the rate-limit settings.

        Called by `create_rate_limit_state` with the application settings.
        Disabled returns a state with no limiter and creates no Redis client.
        Enabled creates the limiter's own lazy Redis client (no network I/O
        until the first request) and a `RateLimiter` using
        `RATE_LIMIT_CAPACITY` and `RATE_LIMIT_REFILL_PER_SECOND`.
        """
        if not settings.rate_limit_enabled:
            return cls(enabled=False, limiter=None)
        limiter = RateLimiter(
            create_redis_client(settings),
            settings.rate_limit_capacity,
            settings.rate_limit_refill_per_second,
        )
        return cls(enabled=True, limiter=limiter)

    async def close(self) -> None:
        """Release the limiter's Redis connections, if a limiter exists.

        Called by `app.main.lifespan` at shutdown; takes no input, returns
        nothing, and does nothing when rate limiting is disabled.
        """
        if self.limiter is not None:
            await self.limiter.close()


def create_rate_limit_state(settings: Settings) -> RateLimitState:
    """Create the rate-limit state for one application lifetime.

    Called by `app.main.lifespan` with the application settings; returns the
    `RateLimitState` to store on `app.state.rate_limit`. This is the single
    seam tests patch (see `tests/conftest.py`) to keep the default test run
    free of a real limiter.

    It also logs the effective setting once per application start. The app
    configures no Python logging, so under uvicorn only WARNING and above are
    printed: the disabled case is a WARNING so that an unprotected API is
    visible in the console; the enabled case is INFO.
    """
    state = RateLimitState.from_settings(settings)
    if state.enabled:
        logger.info(
            "Rate limiting enabled: capacity %d, refill %s token(s)/s per client IP.",
            settings.rate_limit_capacity,
            settings.rate_limit_refill_per_second,
        )
    else:
        logger.warning(
            "Rate limiting is DISABLED (RATE_LIMIT_ENABLED=false): POST /v1/jobs and "
            "POST /v1/predict are not limited and the limiter uses no Redis."
        )
    return state


def is_limited(scope: Scope) -> bool:
    """Tell whether an ASGI request must consume a rate-limit token.

    Called by `RateLimitMiddleware` with the request scope; returns True only
    for HTTP requests whose method and exact path are in `LIMITED_ROUTES`.
    """
    if scope.get("type") != "http":
        return False
    return (scope.get("method", ""), scope.get("path", "")) in LIMITED_ROUTES


def client_id_for(scope: Scope) -> str:
    """Return the bucket name for the request's client.

    Called by `RateLimitMiddleware` with the request scope; returns the TCP
    peer host from `scope["client"]`, or `UNKNOWN_CLIENT_ID` when the server
    reports none. Request headers such as `X-Forwarded-For` are ignored.
    """
    client = scope.get("client")
    if client and client[0]:
        return str(client[0])
    return UNKNOWN_CLIENT_ID


class RateLimitMiddleware:
    """Pure ASGI middleware enforcing the token bucket on submission routes.

    Registered once by `app.main` with `app.add_middleware`. For each limited
    request it reads `app.state.rate_limit`, consumes one token for the
    client IP, and either forwards the request unchanged, answers 429 with
    `Retry-After`, or answers 503 when the limiter is unavailable.
    """

    def __init__(self, app: ASGIApp) -> None:
        """Wrap the next ASGI application in the stack.

        Called by Starlette when it builds the middleware stack; `app` is the
        inner application that receives allowed and unlimited requests.
        """
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Handle one ASGI connection, limiting only the submission routes.

        Called by the ASGI server through Starlette with the standard
        `scope`, `receive` and `send`. Unlimited requests and allowed limited
        requests are passed to the inner app untouched; denied and
        unavailable ones are answered here without reading the body.
        """
        if not is_limited(scope):
            await self.app(scope, receive, send)
            return

        app = scope.get("app")
        state = getattr(getattr(app, "state", None), "rate_limit", None)
        if state is None:
            logger.error("Rate-limit state is missing; rejecting %s %s.", scope["method"], scope["path"])
            await unavailable_response()(scope, receive, send)
            return

        if not state.enabled:
            await self.app(scope, receive, send)
            return

        if state.limiter is None:
            logger.error("Rate limiting is enabled but no limiter exists; rejecting request.")
            await unavailable_response()(scope, receive, send)
            return

        try:
            decision = await state.limiter.consume(client_id_for(scope))
        except RateLimiterUnavailableError as exc:
            logger.warning("Rate limiter unavailable; rejecting request: %s", exc)
            await unavailable_response()(scope, receive, send)
            return

        if not decision.allowed:
            await rate_limited_response(decision.retry_after_seconds)(scope, receive, send)
            return

        await self.app(scope, receive, send)


def rate_limited_response(retry_after_seconds: int) -> JSONResponse:
    """Build the HTTP 429 response for a client whose bucket is empty.

    Called by `RateLimitMiddleware` with the whole seconds until one token is
    available (at least 1); returns a JSON `detail` with a `Retry-After`
    header carrying the same number.
    """
    unit = "second" if retry_after_seconds == 1 else "seconds"
    return JSONResponse(
        {"detail": f"Rate limit exceeded. Retry after {retry_after_seconds} {unit}."},
        status_code=429,
        headers={"Retry-After": str(retry_after_seconds)},
    )


def unavailable_response() -> JSONResponse:
    """Build the fail-closed HTTP 503 response.

    Called by `RateLimitMiddleware` when Redis is unreachable or the limiter
    state is missing; takes no input and returns a JSON `detail`, matching
    the `{"detail": ...}` shape of the other API errors.
    """
    return JSONResponse({"detail": UNAVAILABLE_DETAIL}, status_code=503)
