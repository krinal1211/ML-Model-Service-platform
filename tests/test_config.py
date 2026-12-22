"""Unit tests for configuration helpers and secret handling."""

import pytest

from app.core.config import Settings, env_int


def test_settings_repr_hides_passwords() -> None:
    """Verify printing settings never reveals Redis or RabbitMQ passwords.

    Called by pytest with no input; asserts the secret values are absent from
    `repr`, then returns nothing.
    """
    configured = Settings(redis_password="redis-secret-value", rabbitmq_password="mq-secret-value")

    text = repr(configured)

    assert "redis-secret-value" not in text
    assert "mq-secret-value" not in text


def test_env_int_uses_default_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify missing or blank variables fall back to the default.

    Called by pytest with monkeypatch; asserts the default is returned.
    """
    monkeypatch.delenv("TEST_LIMIT", raising=False)
    assert env_int("TEST_LIMIT", 7) == 7
    monkeypatch.setenv("TEST_LIMIT", "  ")
    assert env_int("TEST_LIMIT", 7) == 7


def test_env_int_parses_value(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify a numeric variable overrides the default.

    Called by pytest with monkeypatch; asserts the parsed integer.
    """
    monkeypatch.setenv("TEST_LIMIT", "3600")
    assert env_int("TEST_LIMIT", 7) == 3600


@pytest.mark.parametrize("raw_value", ["ten", "0", "-5"])
def test_env_int_rejects_invalid_values(monkeypatch: pytest.MonkeyPatch, raw_value: str) -> None:
    """Verify non-numeric or non-positive values fail with the variable's name.

    Called by pytest with monkeypatch and a bad value; asserts `ValueError`
    mentioning `TEST_LIMIT`.
    """
    monkeypatch.setenv("TEST_LIMIT", raw_value)
    with pytest.raises(ValueError, match="TEST_LIMIT"):
        env_int("TEST_LIMIT", 7)
