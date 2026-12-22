"""RabbitMQ topology for jobs, and publishing with publisher confirms.

Topology (declared idempotently by both the API and the worker):

    producer --(image_classification)--> exchange "ml.jobs" (direct, durable)
        --> queue "ml.jobs.image_classification" (classic, durable,
            dead-letter exchange "ml.jobs.dlx")

    worker reject(requeue=False)
        --(image_classification.dead)--> exchange "ml.jobs.dlx" (direct, durable)
        --> queue "ml.jobs.dead" (classic, durable, max 10,000, drop oldest)

    delayed retry copy --(default exchange, key = queue name)-->
        queue "ml.jobs.delay.5000ms" / "ml.jobs.delay.15000ms" (classic, durable,
            fixed x-message-ttl, no consumers)
        --(on expiry: dead-lettered to "ml.jobs" with key image_classification)-->
        main job queue again

Every publish failure is classified so the caller knows whether cleanup is safe:
- `JobPublishFailedError`: the message was definitely NOT queued.
- `JobPublishUncertainError`: the message MAY have been queued.
"""

import asyncio
from dataclasses import dataclass
import logging
from typing import Self

import aio_pika
from aio_pika.abc import AbstractChannel, AbstractConnection, AbstractExchange, AbstractQueue
from aio_pika.exceptions import ChannelPreconditionFailed, DeliveryError

from app.core.config import Settings
from app.schemas.job import JobMessage

logger = logging.getLogger(__name__)

# Docker Compose container name, used only in the migration instruction text.
RABBITMQ_CONTAINER = "ml-serving-rabbitmq"


@dataclass(frozen=True)
class JobTopology:
    """Names and limits of every exchange and queue used for jobs."""

    exchange: str
    queue: str
    routing_key: str
    dead_letter_exchange: str
    dead_letter_queue: str
    dead_letter_routing_key: str
    dead_letter_max_length: int
    delay_queue_prefix: str
    delays_ms: tuple[int, ...]

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        """Build the topology from application settings.

        Called by `create_job_publisher` and the worker's `consume` with the
        settings; returns the topology both processes must agree on. One delay
        queue is declared for every distinct retry delay and the busy delay,
        in ascending order (5000 ms and 15000 ms by default).
        """
        return cls(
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

    def delay_queue_name(self, delay_ms: int) -> str:
        """Return the name of the delay queue for one delay, e.g. "ml.jobs.delay.5000ms".

        Called by `declare_job_topology` (and later by the worker's retry
        publisher) with a delay in milliseconds. Putting the delay in the name
        means changing a delay creates a new queue instead of conflicting with
        the arguments of an existing one.
        """
        return f"{self.delay_queue_prefix}.{delay_ms}ms"

    def delay_queue_arguments(self, delay_ms: int) -> dict[str, str | int]:
        """Return the arguments of the delay queue for one delay.

        Called by `declare_job_topology` with a delay in milliseconds. Every
        message in the queue expires after the same fixed TTL, so the oldest
        message is always the first to expire (no head-of-line blocking), and
        RabbitMQ dead-letters it back to the main job exchange with the main
        routing key, which puts it on the main job queue again.
        """
        return {
            "x-queue-type": "classic",
            "x-message-ttl": delay_ms,
            "x-dead-letter-exchange": self.exchange,
            "x-dead-letter-routing-key": self.routing_key,
        }

    def main_queue_arguments(self) -> dict[str, str]:
        """Return the arguments of the main job queue.

        Called by `declare_job_topology` with no input. Rejected messages are
        sent to the dead-letter exchange with the dead-letter routing key.
        """
        return {
            "x-queue-type": "classic",
            "x-dead-letter-exchange": self.dead_letter_exchange,
            "x-dead-letter-routing-key": self.dead_letter_routing_key,
        }

    def dead_letter_queue_arguments(self) -> dict[str, str | int]:
        """Return the arguments of the dead-letter queue.

        Called by `declare_job_topology` with no input. The length cap with
        `drop-head` discards the oldest dead letters first, so the DLQ can
        never grow until it triggers RabbitMQ's memory alarm.
        """
        return {
            "x-queue-type": "classic",
            "x-max-length": self.dead_letter_max_length,
            "x-overflow": "drop-head",
        }


class JobTopologyMismatchError(RuntimeError):
    """An existing exchange or queue was declared with different settings.

    RabbitMQ cannot change a queue's arguments in place. The application never
    deletes or recreates queues by itself; the message explains the manual
    migration instead.
    """

    def __init__(self, kind: str, name: str, broker_reason: str) -> None:
        """Build a clear, actionable error for one incompatible object.

        Called by `declare_job_topology` with the object kind ("queue" or
        "exchange"), its name and RabbitMQ's PRECONDITION_FAILED text.
        """
        if kind == "queue":
            action = (
                f"Stop the API and all workers, confirm the queue is empty, then run "
                f"`docker exec {RABBITMQ_CONTAINER} rabbitmqctl delete_queue {name} --if-empty` "
                f"(add `--vhost <vhost>` if not using '/') and restart the API and workers "
                f"so the queue is recreated with the new arguments."
            )
        else:
            action = (
                f"Check that no other application uses this exchange name, then remove it "
                f"manually with rabbitmqctl or the management UI and restart the API and workers."
            )
        super().__init__(
            f"RabbitMQ {kind} '{name}' already exists with different settings "
            f"({broker_reason}). It was NOT changed or deleted. {action}"
        )
        self.kind = kind
        self.name = name


class JobPublishError(RuntimeError):
    """Base class for job publication failures."""


class JobPublishFailedError(JobPublishError):
    """The message was definitely not queued (safe to clean up and retry)."""


class JobPublishUncertainError(JobPublishError):
    """The message may have been queued (must not delete the job's data)."""


class JobPublisher:
    """Publish job messages to RabbitMQ over one lazily opened connection."""

    def __init__(
        self,
        *,
        host: str,
        port: int,
        virtualhost: str,
        login: str,
        password: str,
        topology: JobTopology,
        connect_timeout_seconds: float,
        confirm_timeout_seconds: float,
    ) -> None:
        """Store connection and topology settings without connecting yet.

        Called by `create_job_publisher` (or integration tests) with broker
        details and the job topology; no network I/O happens until the first
        publish, so the API can start while RabbitMQ is down and recover later
        without a restart.
        """
        self._connection_options = {
            "host": host,
            "port": port,
            "virtualhost": virtualhost,
            "login": login,
            "password": password,
            "timeout": connect_timeout_seconds,
        }
        self.topology = topology
        self.confirm_timeout_seconds = confirm_timeout_seconds
        self._connection: AbstractConnection | None = None
        self._channel: AbstractChannel | None = None
        self._exchange: AbstractExchange | None = None
        self._lock = asyncio.Lock()

    async def publish(self, message: JobMessage) -> None:
        """Publish one persistent job message and wait for the broker's confirm.

        Called by `JobService.submit` with a validated message. Returns only
        after RabbitMQ confirms it stored the message. Raises
        `JobPublishFailedError` when nothing was sent or the broker explicitly
        rejected/could not route it, and `JobPublishUncertainError` when the
        outcome is unknown (confirm timeout or connection lost after sending).
        """
        exchange = await self._get_exchange()
        amqp_message = build_job_amqp_message(
            message.model_dump_json().encode("utf-8"), str(message.job_id)
        )
        try:
            await publish_confirmed(
                exchange,
                amqp_message,
                routing_key=self.topology.routing_key,
                timeout=self.confirm_timeout_seconds,
            )
        except JobPublishUncertainError:
            await self._reset()
            raise

    async def close(self) -> None:
        """Close the RabbitMQ connection if one is open.

        Called by FastAPI lifespan shutdown with no input; returns nothing.
        """
        async with self._lock:
            await self._reset_unlocked()

    async def _get_exchange(self) -> AbstractExchange:
        """Return a ready exchange, (re)connecting and declaring topology if needed.

        Called by `publish` before sending. Raises `JobPublishFailedError` when
        the broker cannot be reached or the existing topology is incompatible
        (the migration instruction is logged); nothing has been sent then.
        """
        async with self._lock:
            if self._exchange is not None and self._channel is not None and not self._channel.is_closed:
                return self._exchange
            await self._reset_unlocked()
            try:
                self._connection = await aio_pika.connect(**self._connection_options)
                self._channel = await self._connection.channel(
                    publisher_confirms=True, on_return_raises=True
                )
                self._exchange = await declare_job_topology(self._channel, self.topology)
            except JobTopologyMismatchError as exc:
                logger.error("%s", exc)
                await self._reset_unlocked()
                raise JobPublishFailedError(
                    "RabbitMQ job topology is incompatible; see the API log for the migration steps."
                ) from exc
            except Exception as exc:
                await self._reset_unlocked()
                raise JobPublishFailedError("RabbitMQ is not reachable.") from exc
            return self._exchange

    async def _reset(self) -> None:
        """Drop the current connection so the next publish reconnects.

        Called by `publish` after an uncertain failure; returns nothing.
        """
        async with self._lock:
            await self._reset_unlocked()

    async def _reset_unlocked(self) -> None:
        """Close and forget the connection; the caller must hold `_lock`.

        Called by `_get_exchange`, `_reset` and `close`; close errors are
        logged and ignored because the connection is being discarded anyway.
        """
        connection = self._connection
        self._connection = self._channel = self._exchange = None
        if connection is not None and not connection.is_closed:
            try:
                await connection.close()
            except Exception:
                logger.warning("Ignoring error while closing RabbitMQ connection.", exc_info=True)


def build_job_amqp_message(body: bytes, message_id: str | None) -> aio_pika.Message:
    """Build a fresh persistent JSON job message with no headers.

    Called by `JobPublisher.publish` (new jobs) and `DelayedCopyPublisher`
    (retry copies) with the JSON body and the job ID as `message_id`; returns
    the message to publish. Headers are never set, so broker-added headers of
    an earlier delivery (such as `x-death`) are never carried into a copy.
    """
    return aio_pika.Message(
        body=body,
        content_type="application/json",
        delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
        message_id=message_id,
    )


async def publish_confirmed(
    exchange: AbstractExchange, message: aio_pika.Message, *, routing_key: str, timeout: float
) -> None:
    """Publish one mandatory message and wait for the broker's confirm.

    Called by `JobPublisher.publish` and `DelayedCopyPublisher.publish_copy`
    with an exchange on a channel opened with `publisher_confirms=True` and
    `on_return_raises=True`. Returns only after RabbitMQ confirmed it stored
    the message. Raises `JobPublishFailedError` when the broker answered Nack
    or returned the message as unroutable (definitely not queued), and
    `JobPublishUncertainError` on a timeout or connection/channel loss (it may
    have been queued).
    """
    try:
        await exchange.publish(message, routing_key=routing_key, mandatory=True, timeout=timeout)
    except DeliveryError as exc:
        # Broker answered Nack, or returned the message as unroutable
        # (PublishError is a DeliveryError subclass): not queued.
        raise JobPublishFailedError("RabbitMQ rejected the job message.") from exc
    except Exception as exc:
        # Timeout or connection/channel loss after the frames may have been
        # sent: we cannot know whether the broker stored the message.
        raise JobPublishUncertainError("RabbitMQ did not confirm the job message.") from exc


class DelayedCopyPublisher:
    """Publish confirmed retry copies of job messages into the delay queues.

    Used by the worker. The copy goes through RabbitMQ's default exchange with
    the delay queue's name as routing key; when its TTL expires, the delay
    queue dead-letters it back to the main job queue. The worker ACKs the
    original delivery only after this publisher returns (confirm received).
    """

    def __init__(
        self, connection: AbstractConnection, topology: JobTopology, confirm_timeout_seconds: float
    ) -> None:
        """Store the worker's connection and topology; no channel is opened yet.

        Called by the worker's `consume` with its open connection (whose
        topology, including the delay queues, is already declared), the job
        topology and the confirm timeout.
        """
        self._connection = connection
        self.topology = topology
        self.confirm_timeout_seconds = confirm_timeout_seconds
        self._channel: AbstractChannel | None = None

    async def publish_copy(self, body: bytes, message_id: str | None, delay_ms: int) -> None:
        """Publish a fresh copy of a job message into the delay queue for `delay_ms`.

        Called by the worker's `handle_delivery` with the original delivery's
        body and `message_id` (never its headers) and one of the topology's
        delays. Returns after the broker's confirm. Raises
        `JobPublishFailedError` if the delay is not one of the declared delay
        queues, the channel cannot be opened, or the copy was rejected or
        unroutable (not queued); raises `JobPublishUncertainError` if the
        confirm did not arrive (it may have been queued).
        """
        if delay_ms not in self.topology.delays_ms:
            raise JobPublishFailedError(f"No delay queue is declared for {delay_ms} ms.")
        channel = await self._get_channel()
        await publish_confirmed(
            channel.default_exchange,
            build_job_amqp_message(body, message_id),
            routing_key=self.topology.delay_queue_name(delay_ms),
            timeout=self.confirm_timeout_seconds,
        )

    async def _get_channel(self) -> AbstractChannel:
        """Return the publishing channel, opening a new one if needed.

        Called by `publish_copy`. The channel is separate from the consuming
        channel and has `on_return_raises=True`, so an unroutable copy raises
        instead of looking like a success. If a previous channel was closed,
        a new one is opened on the same connection. Raises
        `JobPublishFailedError` if that fails (nothing was sent).
        """
        if self._channel is None or self._channel.is_closed:
            try:
                self._channel = await self._connection.channel(
                    publisher_confirms=True, on_return_raises=True
                )
            except Exception as exc:
                self._channel = None
                raise JobPublishFailedError("Could not open the RabbitMQ publishing channel.") from exc
        return self._channel


async def declare_job_topology(channel: AbstractChannel, topology: JobTopology) -> AbstractExchange:
    """Declare the dead-letter path, the main job path and the delay queues.

    Called by `JobPublisher` and the worker's `consume` with an open channel
    and the topology. The dead-letter exchange and queue are declared first,
    so a rejected message always has a destination; the delay queues come
    last, after the main exchange they expire into. Delay queues need no
    binding: copies are published to them through RabbitMQ's default
    exchange, which routes by queue name. Declarations are
    idempotent, so every process can run this safely. Raises
    `JobTopologyMismatchError` (never deletes anything) if an object exists
    with different settings. Returns the main exchange used for publishing.
    """
    dead_letter_exchange = await _declare_exchange(channel, topology.dead_letter_exchange)
    dead_letter_queue = await _declare_queue(
        channel, topology.dead_letter_queue, topology.dead_letter_queue_arguments()
    )
    await dead_letter_queue.bind(dead_letter_exchange, routing_key=topology.dead_letter_routing_key)

    exchange = await _declare_exchange(channel, topology.exchange)
    queue = await _declare_queue(channel, topology.queue, topology.main_queue_arguments())
    await queue.bind(exchange, routing_key=topology.routing_key)

    for delay_ms in topology.delays_ms:
        await _declare_queue(
            channel, topology.delay_queue_name(delay_ms), topology.delay_queue_arguments(delay_ms)
        )
    return exchange


async def _declare_exchange(channel: AbstractChannel, name: str) -> AbstractExchange:
    """Declare one durable direct exchange, translating a settings conflict.

    Called by `declare_job_topology` with a channel and exchange name; returns
    the exchange or raises `JobTopologyMismatchError`.
    """
    try:
        return await channel.declare_exchange(name, aio_pika.ExchangeType.DIRECT, durable=True)
    except ChannelPreconditionFailed as exc:
        raise JobTopologyMismatchError("exchange", name, str(exc)) from exc


async def _declare_queue(
    channel: AbstractChannel, name: str, arguments: dict[str, str | int]
) -> AbstractQueue:
    """Declare one durable queue, translating an argument conflict.

    Called by `declare_job_topology` with a channel, queue name and arguments;
    returns the queue or raises `JobTopologyMismatchError` with the migration
    instruction (RabbitMQ answers PRECONDITION_FAILED for unequal arguments).
    """
    try:
        return await channel.declare_queue(name, durable=True, arguments=arguments)
    except ChannelPreconditionFailed as exc:
        raise JobTopologyMismatchError("queue", name, str(exc)) from exc


def create_job_publisher(settings: Settings) -> JobPublisher:
    """Build the publisher from application settings.

    Called by the app's job-service factory with settings; returns an
    unconnected `JobPublisher`.
    """
    return JobPublisher(
        host=settings.rabbitmq_host,
        port=settings.rabbitmq_port,
        virtualhost=settings.rabbitmq_vhost,
        login=settings.rabbitmq_user,
        password=settings.rabbitmq_password,
        topology=JobTopology.from_settings(settings),
        connect_timeout_seconds=settings.rabbitmq_connect_timeout_seconds,
        confirm_timeout_seconds=settings.publish_confirm_timeout_seconds,
    )
