"""Unit tests for the RabbitMQ job topology and the M3.2 delayed-copy publisher.

No broker needed: a fake channel records every declaration and binding, and
can simulate RabbitMQ's PRECONDITION_FAILED answer for an existing queue or
exchange whose settings differ.
"""

import asyncio
from datetime import datetime, timezone
import os
from uuid import uuid4

import aio_pika
from aio_pika.exceptions import ChannelPreconditionFailed, DeliveryError
from pamqp.commands import Basic
import pytest

from app.core.config import Settings, env_int_list, settings
from app.schemas.job import JobMessage
import app.services.job_queue as job_queue_module
from app.services.job_queue import (
    DelayedCopyPublisher,
    JobPublishFailedError,
    JobPublisher,
    JobPublishUncertainError,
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
    delay_queue_prefix="jobs.delay",
    delays_ms=(5000, 15000),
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
        delay_queue_prefix=settings.job_delay_queue_prefix,
        delays_ms=tuple(sorted({*settings.job_retry_delays_ms, settings.job_busy_delay_ms})),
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


# --- M3.2 delay queues -------------------------------------------------------


def test_delay_queues_are_durable_classic_with_fixed_ttl_back_to_main_exchange() -> None:
    """Verify each delay queue's TTL and its dead-letter route back to the main queue.

    Called by pytest; asserts one durable classic queue per delay whose
    expired messages are dead-lettered to the main exchange ("jobs") with the
    main routing key ("main"), i.e. straight back onto the main job queue.
    """
    channel = FakeChannel()

    declare(channel)

    for delay_ms in (5000, 15000):
        assert ("queue", f"jobs.delay.{delay_ms}ms", True, {
            "x-queue-type": "classic",
            "x-message-ttl": delay_ms,
            "x-dead-letter-exchange": "jobs",
            "x-dead-letter-routing-key": "main",
        }) in entries(channel, "queue")


def test_delay_queues_are_not_bound_to_any_exchange() -> None:
    """Verify delay queues rely on the default exchange, with no extra bindings.

    Called by pytest; asserts the only bindings are the M3.1 DLQ and main
    queue bindings, so nothing published to "jobs" can land in a delay queue.
    """
    channel = FakeChannel()

    declare(channel)

    assert entries(channel, "bind") == [
        ("bind", "jobs.dead", "jobs.dlx", "main.dead"),
        ("bind", "jobs.main", "jobs", "main"),
    ]


def test_delay_queues_are_declared_after_the_main_path() -> None:
    """Verify delay queues come last, after the exchange they expire into.

    Called by pytest; asserts every delay queue is declared after the main
    exchange, main queue and main binding, in ascending delay order.
    """
    channel = FakeChannel()

    declare(channel)

    position = {entry[:2]: index for index, entry in enumerate(channel.log)}
    main_binding = position[("bind", "jobs.main")]
    assert main_binding < position[("queue", "jobs.delay.5000ms")] < position[("queue", "jobs.delay.15000ms")]
    assert position[("exchange", "jobs")] < main_binding


def test_main_queue_and_dlq_arguments_are_unchanged_by_delay_queues() -> None:
    """Verify M3.2 needs no migration of the existing M3.1 queues.

    Called by pytest; asserts the main queue and DLQ arguments are exactly
    the M3.1 ones (any change would make RabbitMQ refuse the declaration).
    """
    assert TOPOLOGY.main_queue_arguments() == {
        "x-queue-type": "classic",
        "x-dead-letter-exchange": "jobs.dlx",
        "x-dead-letter-routing-key": "main.dead",
    }
    assert TOPOLOGY.dead_letter_queue_arguments() == {
        "x-queue-type": "classic",
        "x-max-length": 10000,
        "x-overflow": "drop-head",
    }


def test_delay_queue_name_contains_the_delay() -> None:
    """Verify queue names encode the delay, so changing a delay never conflicts.

    Called by pytest; asserts the "<prefix>.<delay>ms" naming.
    """
    assert TOPOLOGY.delay_queue_name(5000) == "jobs.delay.5000ms"
    assert TOPOLOGY.delay_queue_name(15000) == "jobs.delay.15000ms"


def test_from_settings_declares_each_retry_and_busy_delay_once() -> None:
    """Verify the busy delay shares a queue with an equal retry delay.

    Called by pytest with settings whose busy delay (5000) equals the first
    retry delay; asserts one queue per distinct delay, sorted ascending.
    """
    custom = Settings(job_retry_delays_ms=(15000, 5000), job_busy_delay_ms=5000)
    assert JobTopology.from_settings(custom).delays_ms == (5000, 15000)

    separate = Settings(job_retry_delays_ms=(5000, 15000), job_busy_delay_ms=2000)
    assert JobTopology.from_settings(separate).delays_ms == (2000, 5000, 15000)


@pytest.mark.parametrize(
    ("field", "variable", "expected"),
    [
        ("job_delay_queue_prefix", "JOB_DELAY_QUEUE_PREFIX", "ml.jobs.delay"),
        ("job_retry_delays_ms", "JOB_RETRY_DELAYS_MS", (5000, 15000)),
        ("job_busy_delay_ms", "JOB_BUSY_DELAY_MS", 5000),
    ],
)
def test_delay_defaults(field: str, variable: str, expected) -> None:
    """Verify the documented delay defaults: 5 s and 15 s retries, 5 s busy delay.

    Called by pytest per setting; skipped when the environment overrides it.
    """
    if os.getenv(variable):
        pytest.skip(f"{variable} is overridden in this environment.")
    assert Settings.__dataclass_fields__[field].default == expected


def test_default_topology_declares_the_two_delay_queues() -> None:
    """Verify the default names "ml.jobs.delay.5000ms" and "ml.jobs.delay.15000ms".

    Called by pytest; skipped when any delay setting is overridden.
    """
    if any(os.getenv(name) for name in ("JOB_DELAY_QUEUE_PREFIX", "JOB_RETRY_DELAYS_MS", "JOB_BUSY_DELAY_MS")):
        pytest.skip("Delay settings are overridden in this environment.")
    topology = JobTopology.from_settings(Settings())

    assert [topology.delay_queue_name(delay) for delay in topology.delays_ms] == [
        "ml.jobs.delay.5000ms",
        "ml.jobs.delay.15000ms",
    ]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, (5000, 15000)), ("", (5000, 15000)), ("1000", (1000,)), (" 2000 , 8000 ", (2000, 8000))],
)
def test_env_int_list_parses_comma_separated_delays(
    monkeypatch: pytest.MonkeyPatch, raw: str | None, expected: tuple[int, ...]
) -> None:
    """Verify delay lists are parsed from the environment, falling back to the default.

    Called by pytest with a raw environment value (None = unset).
    """
    if raw is None:
        monkeypatch.delenv("TEST_DELAYS_MS", raising=False)
    else:
        monkeypatch.setenv("TEST_DELAYS_MS", raw)

    assert env_int_list("TEST_DELAYS_MS", (5000, 15000)) == expected


@pytest.mark.parametrize("raw", ["5000,abc", "5000,,15000", "0", "5000,-1"])
def test_env_int_list_rejects_invalid_delays(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    """Verify a bad delay list fails clearly at startup, naming the variable.

    Called by pytest with an invalid raw value.
    """
    monkeypatch.setenv("TEST_DELAYS_MS", raw)

    with pytest.raises(ValueError, match="TEST_DELAYS_MS"):
        env_int_list("TEST_DELAYS_MS", (5000, 15000))


def test_incompatible_delay_queue_is_reported_without_deleting() -> None:
    """Verify an existing delay queue with other arguments is reported, never deleted.

    Called by pytest with a channel that refuses the 15000 ms delay queue;
    asserts a queue mismatch error naming it and no deletion.
    """
    channel = FakeChannel(conflict="jobs.delay.15000ms")

    with pytest.raises(JobTopologyMismatchError) as caught:
        declare(channel)

    assert caught.value.kind == "queue" and caught.value.name == "jobs.delay.15000ms"
    assert not entries(channel, "queue_delete")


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


# --- M3.2 delayed-copy publisher ---------------------------------------------


class RecordingExchange:
    """Default-exchange stand-in that records publishes or raises a preset error."""

    def __init__(self, error: Exception | None = None) -> None:
        """Start with no publishes; `error` is raised by every publish if given.

        Called by `PublishChannel`.
        """
        self.error = error
        self.published: list[dict] = []

    async def publish(self, message, *, routing_key: str, mandatory: bool, timeout: float) -> None:
        """Record the message and publish options, then raise the preset error if any.

        Called by `publish_confirmed`.
        """
        self.published.append(
            {"message": message, "routing_key": routing_key, "mandatory": mandatory, "timeout": timeout}
        )
        if self.error is not None:
            raise self.error


class PublishChannel:
    """Publishing channel stand-in exposing `default_exchange`."""

    def __init__(self, error: Exception | None = None) -> None:
        """Create an open channel whose default exchange raises `error` if given.

        Called by `PublishConnection.channel`.
        """
        self.default_exchange = RecordingExchange(error)
        self.is_closed = False


class PublishConnection:
    """Connection stand-in that records channel options and hands out channels."""

    def __init__(self, error: Exception | None = None, fail_open: bool = False) -> None:
        """Remember the publish error for new channels and whether opening fails.

        Called by delayed-publisher tests.
        """
        self.error = error
        self.fail_open = fail_open
        self.opened: list[dict] = []
        self.channels: list[PublishChannel] = []

    async def channel(self, **options) -> PublishChannel:
        """Record the channel options and return a new channel (or fail).

        Called by `DelayedCopyPublisher._get_channel`.
        """
        self.opened.append(options)
        if self.fail_open:
            raise ConnectionError("connection closed")
        self.channels.append(PublishChannel(self.error))
        return self.channels[-1]


def publish_copy(connection: PublishConnection, delay_ms: int = 15000, message_id: str | None = "job-1") -> None:
    """Run `DelayedCopyPublisher.publish_copy` synchronously with the test topology.

    Called by delayed-publisher tests with a fake connection.
    """
    publisher = DelayedCopyPublisher(connection, TOPOLOGY, confirm_timeout_seconds=5)
    asyncio.run(publisher.publish_copy(b'{"job": 1}', message_id, delay_ms))


def test_delayed_copy_is_fresh_persistent_and_routed_by_queue_name() -> None:
    """Verify the copy's route, confirm options and content (body/message_id only).

    Called by pytest; asserts a separate channel opened with
    `publisher_confirms=True, on_return_raises=True`, a mandatory publish on
    the default exchange with the delay queue name as routing key, and a
    persistent JSON message with the same body and `message_id` and no headers.
    """
    connection = PublishConnection()

    publish_copy(connection)

    assert connection.opened == [{"publisher_confirms": True, "on_return_raises": True}]
    [sent] = connection.channels[0].default_exchange.published
    assert (sent["routing_key"], sent["mandatory"], sent["timeout"]) == ("jobs.delay.15000ms", True, 5)
    message = sent["message"]
    assert message.body == b'{"job": 1}' and message.message_id == "job-1"
    assert message.delivery_mode == aio_pika.DeliveryMode.PERSISTENT
    assert message.content_type == "application/json"
    assert not message.headers  # nothing copied, in particular no x-death


@pytest.mark.parametrize(
    "error",
    [
        DeliveryError(None, Basic.Nack(delivery_tag=1)),
        DeliveryError(None, Basic.Return(reply_code=312, reply_text="NO_ROUTE", routing_key="jobs.delay.15000ms")),
    ],
    ids=["broker-nack", "unroutable-return"],
)
def test_rejected_or_unroutable_copy_is_a_definite_failure(error: Exception) -> None:
    """Verify a broker Nack or an unroutable return raises `JobPublishFailedError`.

    Called by pytest with each delivery error the confirm channel can raise.
    """
    with pytest.raises(JobPublishFailedError):
        publish_copy(PublishConnection(error))


@pytest.mark.parametrize("error", [asyncio.TimeoutError(), ConnectionError("lost")], ids=["timeout", "lost"])
def test_unconfirmed_copy_is_uncertain(error: Exception) -> None:
    """Verify a confirm timeout or lost connection raises `JobPublishUncertainError`.

    Called by pytest; the copy may have been stored, so the caller must not ACK.
    """
    with pytest.raises(JobPublishUncertainError):
        publish_copy(PublishConnection(error))


def test_undeclared_delay_is_refused_before_publishing() -> None:
    """Verify a delay without a declared queue fails without opening a channel.

    Called by pytest with 7000 ms, which the test topology does not declare.
    """
    connection = PublishConnection()

    with pytest.raises(JobPublishFailedError, match="7000"):
        publish_copy(connection, delay_ms=7000)

    assert connection.opened == []


def test_channel_open_failure_is_a_definite_failure() -> None:
    """Verify failing to open the publishing channel means nothing was sent.

    Called by pytest with a connection that cannot open channels.
    """
    with pytest.raises(JobPublishFailedError, match="channel"):
        publish_copy(PublishConnection(fail_open=True))


def test_closed_publishing_channel_is_reopened() -> None:
    """Verify a closed publishing channel is replaced on the next copy.

    Called by pytest; publishes twice with the first channel closed in between
    and asserts a second channel was opened and used.
    """
    connection = PublishConnection()
    publisher = DelayedCopyPublisher(connection, TOPOLOGY, confirm_timeout_seconds=5)

    async def scenario() -> None:
        """Publish, close the channel, publish again.

        Called by `asyncio.run`.
        """
        await publisher.publish_copy(b"{}", "job-1", 5000)
        connection.channels[0].is_closed = True
        await publisher.publish_copy(b"{}", "job-1", 5000)

    asyncio.run(scenario())

    assert len(connection.channels) == 2
    assert len(connection.channels[1].default_exchange.published) == 1
