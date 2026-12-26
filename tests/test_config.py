"""Unit tests for configuration helpers and secret handling."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

from app.core.config import Settings, env_bool, env_int

PROJECT_ROOT = Path(__file__).resolve().parents[1]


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


# M3R: rate-limit settings. `Settings` reads the environment when
# `app.core.config` is imported, so these tests import it in a fresh Python
# process with a controlled environment instead of reloading it in-process.

RATE_LIMIT_VARIABLES = ("RATE_LIMIT_ENABLED", "RATE_LIMIT_CAPACITY", "RATE_LIMIT_REFILL_PER_SECOND")


def load_rate_limit_settings(**overrides: str) -> subprocess.CompletedProcess[str]:
    """Import the settings in a new interpreter and print the rate-limit values.

    Called by the M3R config tests with environment overrides (variable name to
    raw value). All three rate-limit variables start blank, which the helpers
    treat as "use the default" and which stops `load_dotenv` (`override=False`)
    from filling them from a local `.env`; the overrides are applied on top.
    Returns the finished process, whose stdout is `enabled capacity refill`
    when the import succeeded.
    """
    env = dict(os.environ)
    env.update({name: "" for name in RATE_LIMIT_VARIABLES})
    env.update(overrides)
    code = (
        "from app.core.config import settings as s; "
        "print(s.rate_limit_enabled, s.rate_limit_capacity, s.rate_limit_refill_per_second)"
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_rate_limit_defaults_are_enabled_ten_tokens_two_per_second() -> None:
    """Verify the approved M3R defaults when no rate-limit variable is set.

    Called by pytest with no input; asserts the limiter is enabled with
    capacity 10 and a refill of 2 tokens per second.
    """
    result = load_rate_limit_settings()

    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["True", "10", "2"]


def test_rate_limit_settings_read_overrides() -> None:
    """Verify all three rate-limit variables override the defaults.

    Called by pytest with no input; asserts disabled, capacity 25 and refill 5
    are read from the environment.
    """
    result = load_rate_limit_settings(
        RATE_LIMIT_ENABLED="false", RATE_LIMIT_CAPACITY="25", RATE_LIMIT_REFILL_PER_SECOND="5"
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["False", "25", "5"]


@pytest.mark.parametrize("raw_value", ["0", "off", "no"])
def test_rate_limit_can_be_disabled(raw_value: str) -> None:
    """Verify the accepted false spellings of `RATE_LIMIT_ENABLED` disable it.

    Called by pytest with one raw value; asserts `rate_limit_enabled` is False.
    """
    result = load_rate_limit_settings(RATE_LIMIT_ENABLED=raw_value)

    assert result.returncode == 0, result.stderr
    assert result.stdout.split()[0] == "False"


@pytest.mark.parametrize(
    ("name", "raw_value"),
    [
        ("RATE_LIMIT_CAPACITY", "0"),
        ("RATE_LIMIT_CAPACITY", "-1"),
        ("RATE_LIMIT_CAPACITY", "1.5"),
        ("RATE_LIMIT_CAPACITY", "ten"),
        ("RATE_LIMIT_REFILL_PER_SECOND", "0"),
        ("RATE_LIMIT_REFILL_PER_SECOND", "-2"),
        ("RATE_LIMIT_REFILL_PER_SECOND", "0.5"),
        ("RATE_LIMIT_ENABLED", "maybe"),
    ],
)
def test_invalid_rate_limit_settings_stop_startup(name: str, raw_value: str) -> None:
    """Verify invalid rate-limit values fail the settings import by name.

    Called by pytest with a variable name and a bad raw value; asserts the
    import fails with a `ValueError` that names the variable.
    """
    result = load_rate_limit_settings(**{name: raw_value})

    assert result.returncode != 0
    assert "ValueError" in result.stderr
    assert name in result.stderr


# M3R Phase B: direct tests of the boolean parser behind RATE_LIMIT_ENABLED.


@pytest.mark.parametrize("raw_value", ["true", "1", "yes", "on", "TRUE", "True", " true ", "On"])
def test_env_bool_accepts_true_spellings(monkeypatch: pytest.MonkeyPatch, raw_value: str) -> None:
    """Verify every accepted "on" spelling parses to True, case and spaces ignored.

    Called by pytest with one raw value; asserts True even with default False.
    """
    monkeypatch.setenv("TEST_SWITCH", raw_value)

    assert env_bool("TEST_SWITCH", False) is True


@pytest.mark.parametrize("raw_value", ["false", "0", "no", "off", "FALSE", "False", " false ", "Off"])
def test_env_bool_accepts_false_spellings(monkeypatch: pytest.MonkeyPatch, raw_value: str) -> None:
    """Verify every accepted "off" spelling parses to False, case and spaces ignored.

    Called by pytest with one raw value; asserts False even with default True.
    """
    monkeypatch.setenv("TEST_SWITCH", raw_value)

    assert env_bool("TEST_SWITCH", True) is False


@pytest.mark.parametrize("default", [True, False])
def test_env_bool_uses_default_when_unset_or_blank(monkeypatch: pytest.MonkeyPatch, default: bool) -> None:
    """Verify an unset or blank variable falls back to the default.

    Called by pytest with each default; asserts it is returned in both cases.
    """
    monkeypatch.delenv("TEST_SWITCH", raising=False)
    assert env_bool("TEST_SWITCH", default) is default
    monkeypatch.setenv("TEST_SWITCH", "   ")
    assert env_bool("TEST_SWITCH", default) is default


@pytest.mark.parametrize("raw_value", ["maybe", "2", "-1", "enabled", "f", "t"])
def test_env_bool_rejects_other_values_by_name(monkeypatch: pytest.MonkeyPatch, raw_value: str) -> None:
    """Verify any other value is refused with an error naming the variable.

    Called by pytest with one invalid raw value; asserts `ValueError` that
    mentions `TEST_SWITCH`.
    """
    monkeypatch.setenv("TEST_SWITCH", raw_value)

    with pytest.raises(ValueError, match="TEST_SWITCH"):
        env_bool("TEST_SWITCH", True)
