"""Unit tests for the RabbitMQ job topology (M3.1 dead-lettering).

No broker needed: a fake channel records every declaration and binding, and
can simulate RabbitMQ's PRECONDITION_FAILED answer for an existing queue or
exchange whose settings differ.
"""

import asyncio
from datetime import datetime, timezone
import os
from uuid import uuid4

from aio_pika.exceptions import ChannelPreconditionFailed
import pytest

from app.core.config import Settings, settings
from app.schemas.job import JobMessage
import app.services.job_queue as job_queue_module
from app.services.job_queue import (
    JobPublishFailedError,
    JobPublisher,
    JobTopology,
    JobTopologyMismatchError,
    declare_job_topology,
)

TOPOLOGY = JobTopology(
    exchange="jobs",
    queue="jobs.main",
    routing_key="main",
    dead_letter_exchange="jobs.dlx",
    dead_letter_queue="jobs.dead",
    dead_letter_routing_key="main.dead",
    dead_letter_max_length=10000,
)


class FakeExchange:
    """Declared exchange stand-in; only its name matters."""

    def __init__(self, name: str) -> None:
        """Remember the exchange name.

        Called by `FakeChannel.declare_exchange`.
        """
        self.name = name


class FakeQueue:
    """Declared queue stand-in that logs its bindings on the channel."""

    def __init__(self, name: str, log: list) -> None:
        """Remember the queue name and the channel's call log.

        Called by `FakeChannel.declare_queue`.
        """
        self.name = name
        self.log = log

    async def bind(self, exchange: FakeExchange, routing_key: str) -> None:
        """Record a binding of this queue to an exchange.

        Called by `declare_job_topology`.
        """
        self.log.append(("bind", self.name, exchange.name, routing_key))


class FakeChannel:
    """Channel stand-in recording declarations; can reject one object as incompatible."""

    def __init__(self, conflict: str | None = None) -> None:
        """Start with an empty log; `conflict` names an object RabbitMQ refuses.

        Called by tests with an optional queue or exchange name.
        """
        self.conflict = conflict
        self.log: list[tuple] = []
        self.is_closed = False

    def _refuse_if_conflicting(self, name: str) -> None:
        """Raise PRECONDITION_FAILED like RabbitMQ does for unequal settings.

        Called by the declare methods with the object name.
        """
        if name == self.conflict:
            self.is_closed = True  # RabbitMQ closes the channel on this error.
            raise ChannelPreconditionFailed(
                f"PRECONDITION_FAILED - inequivalent arg 'x-dead-letter-exchange' for queue '{name}'"
            )

    async def declare_exchange(self, name: str, type, *, durable: bool) -> FakeExchange:
        """Record an exchange declaration.

        Called by `declare_job_topology`; returns a fake exchange.
        """
        self.log.append(("exchange", name, getattr(type, "value", type), durable))
        self._refuse_if_conflicting(name)
        return FakeExchange(name)

    async def declare_queue(self, name: str, *, durable: bool, arguments: dict) -> FakeQueue:
        """Record a queue declaration with its arguments.

        Called by `declare_job_topology`; returns a fake queue.
        """
        self.log.append(("queue", name, durable, dict(arguments)))
        self._refuse_if_conflicting(name)
        return FakeQueue(name, self.log)

    async def queue_delete(self, name: str, **kwargs) -> None:
        """Record a queue deletion (the code under test must never call this).

        Called by nobody in correct code.
        """
        self.log.append(("queue_delete", name))

    async def exchange_delete(self, name: str, **kwargs) -> None:
        """Record an exchange deletion (the code under test must never call this).

        Called by nobody in correct code.
        """
        self.log.append(("exchange_delete", name))


def declare(channel: FakeChannel, topology: JobTopology = TOPOLOGY):
    """Run `declare_job_topology` synchronously.

    Called by tests with a fake channel; returns the main exchange.
    """
    return asyncio.run(declare_job_topology(channel, topology))


def entries(channel: FakeChannel, kind: str) -> list[tuple]:
    """Return logged entries of one kind ("exchange", "queue", "bind", ...).

    Called by tests to inspect what was declared.
    """
    return [entry for entry in channel.log if entry[0] == kind]


# --- Declarations ------------------------------------------------------------


def test_dead_letter_exchange_is_durable_direct() -> None:
    """Verify the DLX is declared as a durable direct exchange.

    Called by pytest; asserts the exchange declaration for the DLX name.
    """
    channel = FakeChannel()

    declare(channel)

    assert ("exchange", "jobs.dlx", "direct", True) in entries(channel, "exchange")


def test_dead_letter_queue_is_durable_classic_capped_and_drops_oldest() -> None:
    """Verify the DLQ is durable, classic, max 10,000 messages, overflow drop-head.

    Called by pytest; asserts the exact DLQ arguments.
    """
    channel = FakeChannel()

    declare(channel)

    assert ("queue", "jobs.dead", True, {
        "x-queue-type": "classic",
        "x-max-length": 10000,
        "x-overflow": "drop-head",
    }) in entries(channel, "queue")


def test_dead_letter_queue_is_bound_to_dlx_with_dead_letter_routing_key() -> None:
    """Verify the DLQ receives exactly what is published to the DLX with its key.

    Called by pytest; asserts the binding.
    """
    channel = FakeChannel()

    declare(channel)

    assert ("bind", "jobs.dead", "jobs.dlx", "main.dead") in entries(channel, "bind")


def test_main_queue_dead_letters_to_dlx_with_dead_letter_routing_key() -> None:
    """Verify the main queue keeps its M2 settings and adds the dead-letter target.

    Called by pytest; asserts durable classic arguments plus
    `x-dead-letter-exchange` and `x-dead-letter-routing-key`, and the M2 binding.
    """
    channel = FakeChannel()

    exchange = declare(channel)

    assert ("queue", "jobs.main", True, {
        "x-queue-type": "classic",
        "x-dead-letter-exchange": "jobs.dlx",
        "x-dead-letter-routing-key": "main.dead",
    }) in entries(channel, "queue")
    assert ("exchange", "jobs", "direct", True) in entries(channel, "exchange")
    assert ("bind", "jobs.main", "jobs", "main") in entries(channel, "bind")
    assert exchange.name == "jobs"


def test_dead_letter_path_is_declared_before_main_queue() -> None:
    """Verify a rejected message can never find its DLX missing.

    Called by pytest; asserts the DLX, DLQ and DLQ binding come before the
    main queue declaration.
    """
    channel = FakeChannel()

    declare(channel)

    position = {entry[:2]: index for index, entry in enumerate(channel.log)}
    main_queue = position[("queue", "jobs.main")]
    assert position[("exchange", "jobs.dlx")] < main_queue
    assert position[("queue", "jobs.dead")] < main_queue
    assert position[("bind", "jobs.dead")] < main_queue


def test_topology_from_settings_uses_configured_names() -> None:
    """Verify the API and worker build the same topology from settings.

    Called by pytest; asserts every field maps to its setting.
    """
    topology = JobTopology.from_settings(settings)

    assert topology == JobTopology(
        exchange=settings.job_exchange,
        queue=settings.job_queue,
        routing_key=settings.job_routing_key,
        dead_letter_exchange=settings.job_dead_letter_exchange,
        dead_letter_queue=settings.job_dead_letter_queue,
        dead_letter_routing_key=settings.job_dead_letter_routing_key,
        dead_letter_max_length=settings.job_dead_letter_max_length,
    )


@pytest.mark.parametrize(
    ("field", "variable", "expected"),
    [
        ("job_dead_letter_exchange", "JOB_DEAD_LETTER_EXCHANGE", "ml.jobs.dlx"),
        ("job_dead_letter_queue", "JOB_DEAD_LETTER_QUEUE", "ml.jobs.dead"),
        ("job_dead_letter_routing_key", "JOB_DEAD_LETTER_ROUTING_KEY", "image_classification.dead"),
        ("job_dead_letter_max_length", "JOB_DEAD_LETTER_MAX_LENGTH", 10000),
    ],
)
def test_dead_letter_defaults(field: str, variable: str, expected) -> None:
    """Verify the documented default names and DLQ length.

    Called by pytest per setting; skipped when the environment overrides it.
    """
    if os.getenv(variable):
        pytest.skip(f"{variable} is overridden in this environment.")
    assert Settings.__dataclass_fields__[field].default == expected


# --- Incompatible existing objects -------------------------------------------


def test_incompatible_main_queue_raises_clear_migration_error_without_deleting() -> None:
    """Verify an M2 queue without dead-letter arguments is reported, never deleted.

    Called by pytest with a channel that refuses the main queue; asserts the
    error names the queue and the `--if-empty` command, and no delete happened.
    """
    channel = FakeChannel(conflict="jobs.main")

    with pytest.raises(JobTopologyMismatchError) as caught:
        declare(channel)

    message = str(caught.value)
    assert caught.value.kind == "queue" and caught.value.name == "jobs.main"
    assert "rabbitmqctl delete_queue jobs.main --if-empty" in message
    assert "NOT changed or deleted" in message and "PRECONDITION_FAILED" in message
    assert not entries(channel, "queue_delete") and not entries(channel, "exchange_delete")


def test_incompatible_exchange_is_reported_as_exchange() -> None:
    """Verify a conflicting exchange gets an exchange-specific message.

    Called by pytest with a channel that refuses the DLX.
    """
    channel = FakeChannel(conflict="jobs.dlx")

    with pytest.raises(JobTopologyMismatchError) as caught:
        declare(channel)

    assert caught.value.kind == "exchange" and "delete_queue" not in str(caught.value)
    assert not entries(channel, "exchange_delete")


class FakeConnection:
    """Connection stand-in that hands out one fake channel."""

    def __init__(self, channel: FakeChannel) -> None:
        """Hold the channel to return.

        Called by the publisher test.
        """
        self._channel = channel
        self.is_closed = False

    async def channel(self, **kwargs) -> FakeChannel:
        """Return the fake channel.

        Called by `JobPublisher._get_exchange`.
        """
        return self._channel

    async def close(self) -> None:
        """Mark the connection closed.

        Called by `JobPublisher._reset_unlocked`.
        """
        self.is_closed = True


def test_publisher_reports_incompatible_queue_as_definite_failure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify the API logs the migration steps and treats the publish as not queued.

    Called by pytest with `aio_pika.connect` replaced by a fake whose channel
    refuses the main queue; asserts `JobPublishFailedError` (so the route
    answers 503 and cleanup is safe), an ERROR log with the command, a closed
    connection and no deletion.
    """
    channel = FakeChannel(conflict="jobs.main")
    connection = FakeConnection(channel)

    async def fake_connect(**_options) -> FakeConnection:
        """Return the fake connection instead of reaching RabbitMQ.

        Called by `JobPublisher._get_exchange`.
        """
        return connection

    monkeypatch.setattr(job_queue_module.aio_pika, "connect", fake_connect)
    publisher = JobPublisher(
        host="127.0.0.1",
        port=5672,
        virtualhost="/",
        login="user",
        password="secret",
        topology=TOPOLOGY,
        connect_timeout_seconds=1,
        confirm_timeout_seconds=1,
    )
    job_id = uuid4()
    message = JobMessage(
        job_id=job_id,
        image_ref=f"{job_id}.png",
        content_type="image/png",
        submitted_at=datetime.now(timezone.utc),
    )

    with caplog.at_level("ERROR", logger=job_queue_module.__name__):
        with pytest.raises(JobPublishFailedError, match="incompatible"):
            asyncio.run(publisher.publish(message))

    assert any("delete_queue jobs.main --if-empty" in record.getMessage() for record in caplog.records)
    assert connection.is_closed
    assert not entries(channel, "queue_delete")
