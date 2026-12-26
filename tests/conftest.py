"""Shared pytest fixtures for the whole test suite.

M3R: the FastAPI lifespan builds a Redis token-bucket limiter for
`POST /v1/jobs` and `POST /v1/predict`. Existing API tests run the real
lifespan and send many requests from one TestClient address, so a live
limiter would make them depend on Redis and on request pacing. The autouse
fixture below gives every test a disabled limiter instead. Rate-limit tests
in `tests/test_rate_limit_middleware.py` override it explicitly.

This module imports only `app.api.rate_limit`, which is torch-free, so it
does not load the model for tests that never touch the API.
"""

import pytest

from app.api import rate_limit


@pytest.fixture(autouse=True)
def disable_rate_limiting(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every application lifespan use a disabled rate limiter.

    Applied automatically to each test by pytest. Patches
    `app.api.rate_limit.create_rate_limit_state`, the seam `app.main.lifespan`
    calls, to return `RateLimitState(enabled=False)` so no limiter Redis
    client is created and no request is limited. Tests that need a real or
    fake limiter patch the same attribute again inside the test.
    """
    monkeypatch.setattr(
        rate_limit,
        "create_rate_limit_state",
        lambda settings: rate_limit.RateLimitState(enabled=False, limiter=None),
    )
