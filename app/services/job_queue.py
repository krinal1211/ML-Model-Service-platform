"""RabbitMQ publishing of job messages with publisher confirms.

Topology (declared idempotently by the API now and by the worker in Step 3):

    producer --(routing key)--> exchange "ml.jobs" (direct, durable)
                                   --> queue "ml.jobs.image_classification"
                                       (classic, durable)

Every failure is classified so the caller knows whether cleanup is safe:
- `JobPublishFailedError`: the message was definitely NOT queued.
- `JobPublishUncertainError`: the message MAY have been queued.
"""

import asyncio
import logging

import aio_pika
from aio_pika.abc import AbstractChannel, AbstractConnection, AbstractExchange
from aio_pika.exceptions import DeliveryError

from app.core.config import Settings
from app.schemas.job import JobMessage

logger = logging.getLogger(__name__)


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
        exchange_name: str,
        queue_name: str,
        routing_key: str,
        connect_timeout_seconds: float,
        confirm_timeout_seconds: float,
    ) -> None:
        """Store connection and topology settings without connecting yet.

        Called by `create_job_publisher` (or integration tests) with broker
        details; no network I/O happens until the first publish, so the API can
        start while RabbitMQ is down and recover later without a restart.
        """
        self._connection_options = {
            "host": host,
            "port": port,
            "virtualhost": virtualhost,
            "login": login,
            "password": password,
            "timeout": connect_timeout_seconds,
        }
        self.exchange_name = exchange_name
        self.queue_name = queue_name
        self.routing_key = routing_key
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
        amqp_message = aio_pika.Message(
            body=message.model_dump_json().encode("utf-8"),
            content_type="application/json",
            delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
            message_id=str(message.job_id),
        )
        try:
            await exchange.publish(
                amqp_message,
                routing_key=self.routing_key,
                mandatory=True,
                timeout=self.confirm_timeout_seconds,
            )
        except DeliveryError as exc:
            # Broker answered Nack, or returned the message as unroutable
            # (PublishError is a DeliveryError subclass): not queued.
            raise JobPublishFailedError("RabbitMQ rejected the job message.") from exc
        except Exception as exc:
            # Timeout or connection/channel loss after the frames may have been
            # sent: we cannot know whether the broker stored the message.
            await self._reset()
            raise JobPublishUncertainError(
                "RabbitMQ did not confirm the job message."
            ) from exc

    async def close(self) -> None:
        """Close the RabbitMQ connection if one is open.

        Called by FastAPI lifespan shutdown with no input; returns nothing.
        """
        async with self._lock:
            await self._reset_unlocked()

    async def _get_exchange(self) -> AbstractExchange:
        """Return a ready exchange, (re)connecting and declaring topology if needed.

        Called by `publish` before sending. Raises `JobPublishFailedError` when
        the broker cannot be reached; nothing has been sent at that point.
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
                self._exchange = await declare_job_topology(
                    self._channel, self.exchange_name, self.queue_name, self.routing_key
                )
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


async def declare_job_topology(
    channel: AbstractChannel, exchange_name: str, queue_name: str, routing_key: str
) -> AbstractExchange:
    """Declare the durable job exchange and queue and bind them together.

    Called by `JobPublisher` (and the worker in Step 3) with an open channel
    and names. Declarations are idempotent, so every process can run this
    safely. Returns the exchange used for publishing.
    """
    exchange = await channel.declare_exchange(
        exchange_name, aio_pika.ExchangeType.DIRECT, durable=True
    )
    queue = await channel.declare_queue(
        queue_name, durable=True, arguments={"x-queue-type": "classic"}
    )
    await queue.bind(exchange, routing_key=routing_key)
    return exchange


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
        exchange_name=settings.job_exchange,
        queue_name=settings.job_queue,
        routing_key=settings.job_routing_key,
        connect_timeout_seconds=settings.rabbitmq_connect_timeout_seconds,
        confirm_timeout_seconds=settings.publish_confirm_timeout_seconds,
    )
