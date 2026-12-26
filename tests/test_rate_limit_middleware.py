"""Tests for the M3R rate-limit middleware, its state and its app wiring.

Four groups:

1. Middleware behaviour on a small standalone FastAPI app with fake
   limiters stored directly on `app.state.rate_limit` (torch-free, no Redis).
2. `RateLimitState` construction from settings (no network I/O).
3. Wiring in the real `app.main` application, which overrides the autouse
   fixture in `tests/conftest.py` inside each test. `app.main` imports the
   model code, so it is imported lazily by those tests only.
4. The full configuration chain (real factory inside the real lifespan):
   disabled mode never contacting Redis, enabled mode failing closed, the
   startup log, and one live test on Redis DB 15 (skipped without Redis).
"""

import asyncio
import logging
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
import time
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest
from redis.asyncio import Redis

from app.api import rate_limit
from app.api.rate_limit import (
    LIMITED_ROUTES,
    UNAVAILABLE_DETAIL,
    UNKNOWN_CLIENT_ID,
    RateLimitMiddleware,
    RateLimitState,
)
from app.core.config import settings
from app.services.rate_limiter import (
    RateLimitDecision,
    RateLimiter,
    RateLimiterUnavailableError,
)

# Captured at import, before the conftest fixture replaces the module attribute.
REAL_CREATE_RATE_LIMIT_STATE = rate_limit.create_rate_limit_state

# TestClient reports this peer host in `scope["client"]`.
TESTCLIENT_HOST = "testclient"


class FakeLimiter:
    """In-memory stand-in for `RateLimiter` used by the middleware tests.

    Created by tests with a `mode` of "allow", "deny" or "unavailable" and an
    optional retry-after; `consume` records each client ID and answers
    accordingly, and `close` records that it was called.
    """

    def __init__(self, mode: str = "allow", retry_after: int = 1) -> None:
        """Store the fake's behaviour and empty call records.

        Called by tests with the mode and the retry-after for denials.
        """
        self.mode = mode
        self.retry_after = retry_after
        self.client_ids: list[str] = []
        self.closed = False

    async def consume(self, client_id: str) -> RateLimitDecision:
        """Record the client and return or raise according to the mode.

        Called by `RateLimitMiddleware` with the bucket name; returns an
        allowed or denied decision, or raises `RateLimiterUnavailableError`.
        """
        self.client_ids.append(client_id)
        if self.mode == "unavailable":
            raise RateLimiterUnavailableError("simulated Redis outage")
        if self.mode == "deny":
            return RateLimitDecision(False, self.retry_after, 0.0)
        return RateLimitDecision(True, 0, 9.0)

    async def close(self) -> None:
        """Record that the application closed the limiter.

        Called by `RateLimitState.close` at lifespan shutdown; returns nothing.
        """
        self.closed = True


def build_test_app(state: RateLimitState | None) -> tuple[FastAPI, dict[str, int]]:
    """Build a minimal app with the middleware and the real route shapes.

    Called by the group-1 tests with the state to store (or None to leave it
    missing); returns the app and a dict counting how often each route ran.
    The routes mirror the real paths and methods but do no work.
    """
    app = FastAPI()
    app.add_middleware(RateLimitMiddleware)
    calls = {"jobs": 0, "predict": 0, "status": 0, "health": 0}
    if state is not None:
        app.state.rate_limit = state

    @app.post("/v1/jobs")
    async def submit_job() -> dict[str, str]:
        """Count a job submission. Called by TestClient through the middleware."""
        calls["jobs"] += 1
        return {"route": "jobs"}

    @app.post("/v1/predict")
    def predict() -> dict[str, str]:
        """Count a prediction. Called by TestClient through the middleware."""
        calls["predict"] += 1
        return {"route": "predict"}

    @app.get("/v1/jobs/{job_id}")
    async def job_status(job_id: str) -> dict[str, str]:
        """Count a status lookup. Called by TestClient through the middleware."""
        calls["status"] += 1
        return {"job_id": job_id}

    @app.get("/health")
    async def health() -> dict[str, str]:
        """Count a health check. Called by TestClient through the middleware."""
        calls["health"] += 1
        return {"status": "ok"}

    return app, calls


def enabled(limiter: FakeLimiter) -> RateLimitState:
    """Wrap a fake limiter in an enabled state.

    Called by tests with the fake; returns the state for `app.state.rate_limit`.
    """
    return RateLimitState(enabled=True, limiter=limiter)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Group 1: middleware behaviour (standalone app, fake limiters)
# ---------------------------------------------------------------------------


def test_limited_routes_are_exactly_the_two_submission_endpoints() -> None:
    """Verify only `POST /v1/jobs` and `POST /v1/predict` are limited.

    Called by pytest with no input; asserts the exact route set.
    """
    assert LIMITED_ROUTES == {("POST", "/v1/jobs"), ("POST", "/v1/predict")}


@pytest.mark.parametrize(("path", "route"), [("/v1/jobs", "jobs"), ("/v1/predict", "predict")])
def test_allowed_request_reaches_the_route_unchanged(path: str, route: str) -> None:
    """Verify an allowed request is forwarded and its response is untouched.

    Called by pytest with each limited path; asserts the route ran once, its
    body came back, no Retry-After was added and the limiter saw the client.
    """
    limiter = FakeLimiter("allow")
    app, calls = build_test_app(enabled(limiter))

    response = TestClient(app).post(path)

    assert response.status_code == 200
    assert response.json() == {"route": route}
    assert "retry-after" not in response.headers
    assert calls[route] == 1
    assert limiter.client_ids == [TESTCLIENT_HOST]


@pytest.mark.parametrize(("path", "route"), [("/v1/jobs", "jobs"), ("/v1/predict", "predict")])
def test_denied_request_gets_429_with_retry_after_and_route_never_runs(
    path: str, route: str
) -> None:
    """Verify an empty bucket answers 429 before the route runs.

    Called by pytest with each limited path; asserts status 429, the JSON
    detail, the Retry-After header and zero route calls.
    """
    limiter = FakeLimiter("deny", retry_after=1)
    app, calls = build_test_app(enabled(limiter))

    response = TestClient(app).post(path, files={"file": ("x.png", b"data", "image/png")})

    assert response.status_code == 429
    assert response.headers["retry-after"] == "1"
    assert response.json() == {"detail": "Rate limit exceeded. Retry after 1 second."}
    assert calls[route] == 0


def test_denied_message_uses_plural_seconds() -> None:
    """Verify the 429 detail and header for a multi-second wait.

    Called by pytest with no input; asserts "5 seconds" and `Retry-After: 5`.
    """
    app, _calls = build_test_app(enabled(FakeLimiter("deny", retry_after=5)))

    response = TestClient(app).post("/v1/jobs")

    assert response.headers["retry-after"] == "5"
    assert response.json() == {"detail": "Rate limit exceeded. Retry after 5 seconds."}


@pytest.mark.parametrize(("path", "route"), [("/v1/jobs", "jobs"), ("/v1/predict", "predict")])
def test_unavailable_limiter_fails_closed_with_503(path: str, route: str) -> None:
    """Verify a Redis outage blocks the limited routes with 503.

    Called by pytest with each limited path; asserts 503, the JSON detail, no
    Retry-After header and zero route calls.
    """
    app, calls = build_test_app(enabled(FakeLimiter("unavailable")))

    response = TestClient(app).post(path)

    assert response.status_code == 503
    assert response.json() == {"detail": UNAVAILABLE_DETAIL}
    assert "retry-after" not in response.headers
    assert calls[route] == 0


def test_missing_state_fails_closed_on_limited_routes_only() -> None:
    """Verify a missing `app.state.rate_limit` gives 503 but spares other routes.

    Called by pytest with no input; asserts 503 on `POST /v1/jobs` and normal
    answers on `/health` and the status route.
    """
    app, calls = build_test_app(None)
    client = TestClient(app)

    assert client.post("/v1/jobs").status_code == 503
    assert client.get("/health").status_code == 200
    assert client.get("/v1/jobs/abc").status_code == 200
    assert calls == {"jobs": 0, "predict": 0, "status": 1, "health": 1}


def test_enabled_state_without_limiter_fails_closed() -> None:
    """Verify an inconsistent enabled state with no limiter answers 503.

    Called by pytest with no input; asserts 503 and that the route never ran.
    """
    app, calls = build_test_app(RateLimitState(enabled=True, limiter=None))

    assert TestClient(app).post("/v1/predict").status_code == 503
    assert calls["predict"] == 0


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/health"),
        ("GET", "/v1/jobs/abc"),
        ("GET", "/v1/jobs"),
        ("GET", "/v1/predict"),
        ("PUT", "/v1/jobs"),
        ("POST", "/v1/jobs/abc"),
        ("POST", "/v1/predict/extra"),
        ("POST", "/health"),
    ],
)
def test_exempt_paths_and_methods_never_touch_the_limiter(method: str, path: str) -> None:
    """Verify only the exact limited method and path pairs consume tokens.

    Called by pytest with a method and path outside `LIMITED_ROUTES`; asserts
    the limiter (which would deny) was never asked and no 429 was returned.
    """
    limiter = FakeLimiter("deny")
    app, _calls = build_test_app(enabled(limiter))

    response = TestClient(app).request(method, path)

    assert response.status_code != 429
    assert limiter.client_ids == []


def test_disabled_state_bypasses_limiting_completely() -> None:
    """Verify `RATE_LIMIT_ENABLED=false` lets every request through.

    Called by pytest with no input; sends 25 submissions (more than the
    default capacity of 10) and asserts every one reached the route.
    """
    app, calls = build_test_app(RateLimitState(enabled=False, limiter=None))
    client = TestClient(app)

    statuses = [client.post("/v1/jobs").status_code for _ in range(25)]

    assert statuses == [200] * 25
    assert calls["jobs"] == 25


def test_x_forwarded_for_is_ignored() -> None:
    """Verify a forged `X-Forwarded-For` header cannot choose the bucket.

    Called by pytest with no input; asserts the limiter received the TCP peer
    host reported by the ASGI server, not the header value.
    """
    limiter = FakeLimiter("allow")
    app, _calls = build_test_app(enabled(limiter))

    TestClient(app).post("/v1/jobs", headers={"X-Forwarded-For": "203.0.113.9"})

    assert limiter.client_ids == [TESTCLIENT_HOST]


def make_scope(app: FastAPI, client: tuple[str, int] | None) -> dict[str, Any]:
    """Build a minimal ASGI HTTP scope for `POST /v1/jobs`.

    Called by the direct-ASGI tests with the app (for `scope["app"]`) and the
    client tuple or None; returns the scope dict.
    """
    return {
        "type": "http",
        "method": "POST",
        "path": "/v1/jobs",
        "headers": [],
        "client": client,
        "app": app,
    }


def run_middleware(scope: dict[str, Any], *, fail_on_receive: bool = False) -> tuple[list, list]:
    """Run `RateLimitMiddleware` once over a hand-made scope.

    Called by the direct-ASGI tests with the scope; the inner app only
    records that it ran. With `fail_on_receive`, reading the request body
    raises. Returns (inner-app calls, sent ASGI messages).
    """
    inner_calls: list[dict[str, Any]] = []
    sent: list[dict[str, Any]] = []

    async def inner(inner_scope, receive, send) -> None:
        """Record the forwarded scope. Called by the middleware when it lets a request through."""
        inner_calls.append(inner_scope)

    async def receive() -> dict[str, Any]:
        """Supply an empty body, or fail if the test forbids reading it."""
        if fail_on_receive:
            raise AssertionError("the request body must not be read")
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict[str, Any]) -> None:
        """Collect each ASGI message the middleware sends."""
        sent.append(message)

    asyncio.run(RateLimitMiddleware(inner)(scope, receive, send))
    return inner_calls, sent


def test_missing_client_address_uses_the_unknown_bucket() -> None:
    """Verify requests without `scope["client"]` share the "unknown" bucket.

    Called by pytest with no input; asserts the limiter saw `UNKNOWN_CLIENT_ID`
    and the request was forwarded.
    """
    limiter = FakeLimiter("allow")
    app, _calls = build_test_app(enabled(limiter))

    inner_calls, _sent = run_middleware(make_scope(app, None))

    assert limiter.client_ids == [UNKNOWN_CLIENT_ID]
    assert len(inner_calls) == 1


def test_denied_request_body_is_never_read() -> None:
    """Verify a denial is answered without receiving the upload body.

    Called by pytest with no input; the receive callable fails if used, and
    the test asserts a 429 start message and no forwarding.
    """
    app, _calls = build_test_app(enabled(FakeLimiter("deny", retry_after=2)))

    inner_calls, sent = run_middleware(make_scope(app, ("10.0.0.5", 4000)), fail_on_receive=True)

    assert inner_calls == []
    assert sent[0]["status"] == 429
    assert (b"retry-after", b"2") in sent[0]["headers"]


@pytest.mark.parametrize("scope_type", ["lifespan", "websocket"])
def test_non_http_scopes_pass_through(scope_type: str) -> None:
    """Verify lifespan and websocket connections are forwarded untouched.

    Called by pytest with a scope type; asserts the inner app ran and the
    limiter was never asked.
    """
    limiter = FakeLimiter("deny")
    app, _calls = build_test_app(enabled(limiter))
    scope = {"type": scope_type, "app": app, "path": "/v1/jobs", "method": "POST"}

    inner_calls, sent = run_middleware(scope)

    assert len(inner_calls) == 1
    assert sent == []
    assert limiter.client_ids == []


# ---------------------------------------------------------------------------
# Group 2: RateLimitState construction from settings
# ---------------------------------------------------------------------------


def test_enabled_settings_build_a_real_limiter_without_network_io() -> None:
    """Verify the enabled state wraps a `RateLimiter` with the configured bucket.

    Called by pytest with no input; builds the state from settings pointing
    at an unused port (the client connects lazily, so nothing is contacted),
    asserts capacity, refill and client type, then closes it.
    """
    configured = replace(
        settings,
        rate_limit_enabled=True,
        rate_limit_capacity=7,
        rate_limit_refill_per_second=3,
        redis_port=1,
    )

    state = REAL_CREATE_RATE_LIMIT_STATE(configured)

    try:
        assert state.enabled is True
        assert isinstance(state.limiter, RateLimiter)
        assert state.limiter.capacity == 7
        assert state.limiter.refill_per_second == 3.0
        assert isinstance(state.limiter.redis, Redis)
    finally:
        asyncio.run(state.close())


def test_disabled_settings_create_no_redis_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify the disabled state never builds a limiter Redis client.

    Called by pytest with monkeypatch; makes `create_redis_client` fail if
    called, then asserts a disabled state with no limiter and a safe close.
    """

    def forbidden(_settings) -> None:
        """Fail the test if the disabled path tries to create a Redis client."""
        raise AssertionError("disabled rate limiting must not create a Redis client")

    monkeypatch.setattr(rate_limit, "create_redis_client", forbidden)

    state = REAL_CREATE_RATE_LIMIT_STATE(replace(settings, rate_limit_enabled=False))

    assert state == RateLimitState(enabled=False, limiter=None)
    asyncio.run(state.close())


def test_conftest_fixture_disables_rate_limiting_by_default() -> None:
    """Verify the autouse fixture replaced the lifespan seam for this test.

    Called by pytest with no input; asserts the patched factory returns a
    disabled state even though the real default is enabled.
    """
    assert rate_limit.create_rate_limit_state is not REAL_CREATE_RATE_LIMIT_STATE
    assert rate_limit.create_rate_limit_state(settings) == RateLimitState(enabled=False)


# ---------------------------------------------------------------------------
# Group 3: wiring in the real application (app.main)
# ---------------------------------------------------------------------------


@pytest.fixture
def real_app(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[tuple[Any, Any, Any, Path]]:
    """Prepare `app.main` with a fake job service and no real model.

    Called by pytest with monkeypatch and a temporary folder; imports
    `app.main` lazily, patches its service factories, and yields the module,
    the fake store, the fake publisher and the storage folder. Each test then
    patches `rate_limit.create_rate_limit_state` itself and opens the client.
    """
    import app.main as main_module
    from app.services.image_storage import LocalImageStorage
    from app.services.job_service import JobService
    from job_fakes import FakeJobStore, FakePublisher

    store = FakeJobStore()
    publisher = FakePublisher()
    service = JobService(
        storage=LocalImageStorage(tmp_path),
        store=store,
        publisher=publisher,
        max_upload_bytes=4096,
    )
    monkeypatch.setattr(main_module, "create_inference_service", lambda: object())
    monkeypatch.setattr(main_module, "create_job_service", lambda: service)
    yield main_module, store, publisher, tmp_path


def use_state(monkeypatch: pytest.MonkeyPatch, state: RateLimitState) -> None:
    """Make the next application lifespan store `state` as its rate-limit state.

    Called by group-3 tests with monkeypatch and the state; overrides the
    conftest patch of `rate_limit.create_rate_limit_state`.
    """
    monkeypatch.setattr(rate_limit, "create_rate_limit_state", lambda _settings: state)


def png_upload() -> dict[str, tuple[str, bytes, str]]:
    """Return a small valid PNG multipart file field for `POST /v1/jobs`.

    Called by group-3 tests with no input; uses the shared job test helper.
    """
    from job_fakes import make_png_bytes

    return {"file": ("upload.png", make_png_bytes(), "image/png")}


def test_app_registers_the_middleware_exactly_once(real_app) -> None:
    """Verify `app.main` adds `RateLimitMiddleware` once and only once.

    Called by pytest with the real-app fixture; counts the user middleware.
    """
    main_module, _store, _publisher, _tmp = real_app

    classes = [entry.cls for entry in main_module.app.user_middleware]

    assert classes.count(RateLimitMiddleware) == 1


def test_real_app_denied_submission_returns_429_without_calling_the_route(
    real_app, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify a denial in the real app stops `POST /v1/jobs` before the service.

    Called by pytest with the real-app fixture; asserts 429 with Retry-After,
    no stored record, no published message and no saved image.
    """
    main_module, store, publisher, storage_dir = real_app
    limiter = FakeLimiter("deny", retry_after=3)
    use_state(monkeypatch, enabled(limiter))

    with TestClient(main_module.app) as client:
        response = client.post("/v1/jobs", files=png_upload())

    assert response.status_code == 429
    assert response.headers["retry-after"] == "3"
    assert limiter.client_ids == [TESTCLIENT_HOST]
    assert store.records == {} and publisher.attempts == []
    assert list(storage_dir.iterdir()) == []


def test_real_app_allowed_submission_is_accepted(real_app, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify an allowed request in the real app reaches the jobs route.

    Called by pytest with the real-app fixture; asserts 202 and one published
    message.
    """
    main_module, _store, publisher, _tmp = real_app
    use_state(monkeypatch, enabled(FakeLimiter("allow")))

    with TestClient(main_module.app) as client:
        response = client.post("/v1/jobs", files=png_upload())

    assert response.status_code == 202
    assert len(publisher.attempts) == 1


def test_real_app_unreachable_redis_returns_503_on_predict(
    real_app, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify fail-closed behaviour with a real limiter whose Redis is down.

    Called by pytest with the real-app fixture; the state is built by the real
    factory against an unused local port with a 1-second timeout. Asserts
    `POST /v1/predict` answers 503 quickly, `/health` still answers 200, and
    the inference service (a bare object) was never used.
    """
    main_module, _store, _publisher, _tmp = real_app
    unreachable = replace(
        settings, rate_limit_enabled=True, redis_host="127.0.0.1", redis_port=1, redis_timeout_seconds=1
    )
    use_state(monkeypatch, REAL_CREATE_RATE_LIMIT_STATE(unreachable))

    with TestClient(main_module.app) as client:
        started = time.monotonic()
        response = client.post("/v1/predict", files=png_upload())
        elapsed = time.monotonic() - started
        health = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"detail": UNAVAILABLE_DETAIL}
    assert elapsed < 5
    assert health.status_code == 200


def test_lifespan_stores_then_closes_and_clears_the_state(
    real_app, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify the lifespan owns the rate-limit state for the app's lifetime.

    Called by pytest with the real-app fixture; asserts the state is on
    `app.state` while serving, then closed and cleared after shutdown, and
    that the job service was still closed.
    """
    main_module, store, publisher, _tmp = real_app
    limiter = FakeLimiter("allow")
    state = enabled(limiter)
    use_state(monkeypatch, state)

    with TestClient(main_module.app):
        assert main_module.app.state.rate_limit is state
        assert limiter.closed is False

    assert limiter.closed is True
    assert main_module.app.state.rate_limit is None
    assert store.closed and publisher.closed


def test_default_test_run_leaves_the_real_app_unlimited(real_app) -> None:
    """Verify the conftest fixture keeps existing API tests unlimited.

    Called by pytest with the real-app fixture and no state override; sends
    12 submissions (more than the default capacity of 10) and asserts all
    were accepted with a disabled state in place.
    """
    main_module, _store, publisher, _tmp = real_app

    with TestClient(main_module.app) as client:
        assert main_module.app.state.rate_limit == RateLimitState(enabled=False)
        statuses = [client.post("/v1/jobs", files=png_upload()).status_code for _ in range(12)]

    assert statuses == [202] * 12
    assert len(publisher.attempts) == 12


# ---------------------------------------------------------------------------
# Group 4: full configuration chain and live Redis (M3R Phase B regressions)
#
# These tests let the real `create_rate_limit_state` run inside the real
# lifespan, with the settings `app.main` passes to it replaced, so the whole
# path settings -> lifespan -> state -> middleware -> route is exercised.
# ---------------------------------------------------------------------------


class FakeInferenceService:
    """Stand-in for `InferenceService` that answers `/v1/predict` without a model.

    Installed by the group-4 tests through `create_inference_service`; counts
    calls and returns one fixed prediction with the attributes the route reads.
    """

    def __init__(self) -> None:
        """Start with no recorded predictions. Called by the group-4 tests."""
        self.calls = 0

    def predict(self, _image: Any) -> list[Any]:
        """Return one fixed prediction for any upload.

        Called by the `/v1/predict` route with the upload; returns a list with
        one object carrying `label` and `score`.
        """
        from types import SimpleNamespace

        self.calls += 1
        return [SimpleNamespace(label="pinwheel", score=0.5)]


def run_real_lifespan_with(
    monkeypatch: pytest.MonkeyPatch, main_module: Any, configured: Any
) -> FakeInferenceService:
    """Make the next app start use the real rate-limit factory with `configured`.

    Called by group-4 tests with monkeypatch, the `app.main` module and the
    settings to pass to the factory. Restores the real
    `create_rate_limit_state` (undoing the conftest patch), replaces the
    settings `app.main.lifespan` hands to it, and installs a fake inference
    service, which it returns.
    """
    service = FakeInferenceService()
    monkeypatch.setattr(rate_limit, "create_rate_limit_state", REAL_CREATE_RATE_LIMIT_STATE)
    monkeypatch.setattr(main_module, "settings", configured)
    monkeypatch.setattr(main_module, "create_inference_service", lambda: service)
    return service


def forbid_redis(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record any attempt to create a limiter Redis client, consume or connect.

    Called by the disabled-mode tests with monkeypatch; patches the limiter's
    Redis factory, `RateLimiter.consume` and redis-py's async connection
    `connect` to record the attempt and fail. Returns the list of recorded
    attempts, which the test asserts is empty.
    """
    import redis.asyncio.connection as redis_connection

    attempts: list[str] = []

    def no_client(_settings: Any) -> None:
        """Record and refuse a limiter Redis client creation."""
        attempts.append("create_redis_client")
        raise AssertionError("disabled rate limiting must not create a Redis client")

    async def no_consume(self: Any, client_id: str) -> None:
        """Record and refuse a token request."""
        attempts.append(f"consume:{client_id}")
        raise AssertionError("disabled rate limiting must not consume tokens")

    async def no_connect(self: Any) -> None:
        """Record and refuse any Redis connection attempt."""
        attempts.append("connect")
        raise AssertionError("disabled rate limiting must not connect to Redis")

    monkeypatch.setattr(rate_limit, "create_redis_client", no_client)
    monkeypatch.setattr(RateLimiter, "consume", no_consume)
    monkeypatch.setattr(redis_connection.AbstractConnection, "connect", no_connect)
    return attempts


def test_disabled_rate_limiting_never_contacts_redis_even_when_it_is_down(
    real_app, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify `RATE_LIMIT_ENABLED=false` bypasses Redis through the whole app.

    Called by pytest with the real-app fixture; the settings say disabled and
    point Redis at an unreachable port, and any limiter Redis client, token
    request or Redis connection is recorded. Asserts 12 valid predictions
    (more than the default capacity) and a job submission succeed, `/health`
    answers 200, no Redis attempt was recorded, the disabled warning was
    logged and shutdown leaves the state cleared.
    """
    main_module, _store, publisher, _tmp = real_app
    configured = replace(settings, rate_limit_enabled=False, redis_host="127.0.0.1", redis_port=1)
    service = run_real_lifespan_with(monkeypatch, main_module, configured)
    attempts = forbid_redis(monkeypatch)
    caplog.set_level(logging.INFO, logger="app.api.rate_limit")

    with TestClient(main_module.app) as client:
        assert main_module.app.state.rate_limit == RateLimitState(enabled=False, limiter=None)
        predictions = [client.post("/v1/predict", files=png_upload()) for _ in range(12)]
        job = client.post("/v1/jobs", files=png_upload())
        health = client.get("/health")

    assert [response.status_code for response in predictions] == [200] * 12
    assert predictions[0].json() == {"predictions": [{"label": "pinwheel", "score": 0.5}]}
    assert service.calls == 12
    assert job.status_code == 202 and len(publisher.attempts) == 1
    assert health.status_code == 200
    assert attempts == []
    assert main_module.app.state.rate_limit is None
    warnings = [r for r in caplog.records if r.name == "app.api.rate_limit" and r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "DISABLED" in warnings[0].getMessage()


def test_enabled_rate_limiting_with_redis_down_fails_closed_through_the_lifespan(
    real_app, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify enabled mode built by the lifespan answers 503 when Redis is down.

    Called by pytest with the real-app fixture; the settings say enabled and
    point Redis at an unreachable port with a 1 s timeout. Asserts both
    limited routes answer the limiter's 503 without reaching the routes,
    `/health` answers 200, and the enabled setting was logged at INFO.
    """
    main_module, _store, publisher, _tmp = real_app
    configured = replace(
        settings, rate_limit_enabled=True, redis_host="127.0.0.1", redis_port=1, redis_timeout_seconds=1
    )
    service = run_real_lifespan_with(monkeypatch, main_module, configured)
    caplog.set_level(logging.INFO, logger="app.api.rate_limit")

    with TestClient(main_module.app) as client:
        assert isinstance(main_module.app.state.rate_limit.limiter, RateLimiter)
        predict = client.post("/v1/predict", files=png_upload())
        job = client.post("/v1/jobs", files=png_upload())
        health = client.get("/health")

    assert predict.status_code == 503 and predict.json() == {"detail": UNAVAILABLE_DETAIL}
    assert job.status_code == 503 and job.json() == {"detail": UNAVAILABLE_DETAIL}
    assert service.calls == 0 and publisher.attempts == []
    assert health.status_code == 200
    infos = [r.getMessage() for r in caplog.records if r.name == "app.api.rate_limit" and r.levelno == logging.INFO]
    assert any("Rate limiting enabled" in message for message in infos)


@pytest.mark.parametrize(
    ("enabled_setting", "level", "text"),
    [(False, logging.WARNING, "DISABLED"), (True, logging.INFO, "capacity 7, refill 3")],
)
def test_factory_logs_the_effective_setting_once(
    caplog: pytest.LogCaptureFixture, enabled_setting: bool, level: int, text: str
) -> None:
    """Verify the state factory logs whether rate limiting is on.

    Called by pytest with the setting and the expected level and text; builds
    the state with the real factory (no network I/O), asserts exactly one
    log record at that level containing the text, then closes the state.
    """
    caplog.set_level(logging.INFO, logger="app.api.rate_limit")
    configured = replace(
        settings,
        rate_limit_enabled=enabled_setting,
        rate_limit_capacity=7,
        rate_limit_refill_per_second=3,
        redis_port=1,
    )

    state = REAL_CREATE_RATE_LIMIT_STATE(configured)

    try:
        records = [r for r in caplog.records if r.name == "app.api.rate_limit"]
        assert len(records) == 1
        assert records[0].levelno == level and text in records[0].getMessage()
    finally:
        asyncio.run(state.close())


# Live Redis (DB 15 only, unique key prefix, keys deleted in `finally`).

LIVE_REDIS_DB = 15


def live_settings() -> Any:
    """Return the application settings pointed at the test database, DB 15.

    Called by the live test and its helpers with no input.
    """
    return replace(settings, redis_db=LIVE_REDIS_DB)


def run_on_test_redis(operation: Any) -> Any:
    """Run one async operation with a fresh DB 15 client, then close the client.

    Called by the live test with an async function taking the client; returns
    its result. A fresh client per call keeps each one inside its own event
    loop, separate from the limiter's client inside the TestClient loop.
    """
    from app.services.job_store import create_redis_client

    async def scenario() -> Any:
        """Open the client, run the operation and always close the client."""
        client = create_redis_client(live_settings())
        try:
            # Guard: never touch any database but the test database.
            assert client.connection_pool.connection_kwargs.get("db") == LIVE_REDIS_DB
            return await operation(client)
        finally:
            await client.aclose()

    return asyncio.run(scenario())


@pytest.fixture
def live_redis() -> None:
    """Skip the test unless the Redis test database answers PING.

    Called by pytest for the live test; returns nothing.
    """

    async def ping(client: Any) -> bool:
        """Return whether Redis answers PING."""
        return bool(await client.ping())

    try:
        run_on_test_redis(ping)
    except Exception as exc:  # any connection problem means "not available here"
        pytest.skip(f"Redis is not reachable ({type(exc).__name__}); start it with `docker compose up -d`.")


def test_live_bucket_through_the_app_limits_ignores_forwarded_headers_and_expires(
    real_app, monkeypatch: pytest.MonkeyPatch, live_redis: None
) -> None:
    """Verify the real limiter on real Redis inside the real application.

    Called by pytest with the real-app fixture when Redis DB 15 is reachable.
    Uses a capacity-2, 2-token/s bucket under a unique test prefix. Each
    request carries a different forged `X-Forwarded-For`; asserts two jobs
    are accepted, the third request (to `/v1/predict`, sharing the bucket) is
    429 with `Retry-After: 1`, `/health` stays 200, only the `testclient`
    bucket exists with a bounded lifetime, the key expires on its own, and a
    fresh bucket then accepts a request. Deletes the prefix's keys in `finally`.
    """
    from uuid import uuid4

    from app.services.job_store import create_redis_client

    main_module, _store, publisher, _tmp = real_app
    prefix = f"test:rate_limit:{uuid4().hex}:"
    limiter = RateLimiter(create_redis_client(live_settings()), 2, 2, key_prefix=prefix)
    use_state(monkeypatch, RateLimitState(enabled=True, limiter=limiter))
    bucket_key = prefix + TESTCLIENT_HOST

    async def keys_and_ttl(client: Any) -> tuple[list[str], int]:
        """Return the prefix's keys and the bucket key's remaining lifetime in ms."""
        keys = [key async for key in client.scan_iter(match=prefix + "*", count=100)]
        return sorted(keys), await client.pttl(bucket_key)

    async def delete_prefix(client: Any) -> None:
        """Delete only this test's keys."""
        keys = [key async for key in client.scan_iter(match=prefix + "*", count=100)]
        if keys:
            await client.delete(*keys)

    try:
        with TestClient(main_module.app) as client:
            first = client.post("/v1/jobs", files=png_upload(), headers={"X-Forwarded-For": "203.0.113.1"})
            second = client.post("/v1/jobs", files=png_upload(), headers={"X-Forwarded-For": "203.0.113.2"})
            third = client.post("/v1/predict", files=png_upload(), headers={"X-Forwarded-For": "203.0.113.3"})
            health = client.get("/health")
            keys, ttl_ms = run_on_test_redis(keys_and_ttl)

            assert [first.status_code, second.status_code] == [202, 202]
            assert third.status_code == 429
            assert third.headers["retry-after"] == "1"
            assert third.json() == {"detail": "Rate limit exceeded. Retry after 1 second."}
            assert health.status_code == 200
            assert keys == [bucket_key]
            assert 0 < ttl_ms <= limiter.key_ttl_ms == 2000

            deadline = time.monotonic() + limiter.key_ttl_ms / 1000 + 3
            while run_on_test_redis(keys_and_ttl)[0] and time.monotonic() < deadline:
                time.sleep(0.2)
            assert run_on_test_redis(keys_and_ttl)[0] == []

            after_expiry = client.post("/v1/jobs", files=png_upload(), headers={"X-Forwarded-For": "198.51.100.7"})
            assert after_expiry.status_code == 202
            assert run_on_test_redis(keys_and_ttl)[0] == [bucket_key]
        assert len(publisher.attempts) == 3
    finally:
        run_on_test_redis(delete_prefix)
