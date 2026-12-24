"""RabbitMQ consumer that runs MobileNetV2 inference for queued jobs.

Run from the project root (with the containers up and `.env` present):

    python -m app.workers.inference_worker

The worker loads the existing classifier once, takes one message at a time
(prefetch=1), hands each body to `JobProcessor`, and then ACKs, requeues,
rejects or delays it (a delayed retry is a confirmed copy in a delay queue,
published before the original is ACKed). If the process stops mid-job (Ctrl+C, crash, `kill`), the
unacknowledged message is returned to the queue by RabbitMQ automatically.
"""

import asyncio
from collections.abc import Awaitable, Callable
import logging
from typing import Protocol

import aio_pika

from app.core.config import Settings, settings
from app.models.image_classification_model import MobileNetV2Classifier, configure_torch_threads
from app.services.image_storage import LocalImageStorage
from app.services.inference_service import InferenceService
from app.services.job_queue import (
    DelayedCopyPublisher,
    JobPublishError,
    JobTopology,
    JobTopologyMismatchError,
    declare_job_topology,
)
from app.services.job_store import JobStore, create_redis_client
from app.workers.job_processor import Action, Decision, JobProcessor
from app.workers.lease_heartbeat import HeartbeatTiming

logger = logging.getLogger(__name__)

PREFETCH_COUNT = 1
RECONNECT_DELAY_SECONDS = 5.0


class Delivery(Protocol):
    """The parts of an incoming RabbitMQ message the worker uses."""

    body: bytes
    message_id: str | None

    async def ack(self) -> None:
        """Remove the message from the queue."""

    async def nack(self, requeue: bool = True) -> None:
        """Return (or drop) the message without processing it."""

    async def reject(self, requeue: bool = False) -> None:
        """Refuse the message; without requeue RabbitMQ moves it to the dead-letter queue."""


class MessageProcessor(Protocol):
    """Anything that turns a message body into a `Decision` (e.g. `JobProcessor`)."""

    async def process(self, body: bytes) -> Decision:
        """Process one message body and return what to do with it."""


class DelayedPublisher(Protocol):
    """Anything that publishes a confirmed delayed copy (e.g. `DelayedCopyPublisher`)."""

    async def publish_copy(self, body: bytes, message_id: str | None, delay_ms: int) -> None:
        """Publish a fresh copy into the delay queue; return only after the confirm."""


async def handle_delivery(
    delivery: Delivery,
    processor: MessageProcessor,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    delayed_publisher: DelayedPublisher | None = None,
) -> Action:
    """Process one delivery and carry out the resulting ACK/NACK/REJECT/DELAY.

    Called by `consume` for every message (and by tests with fakes and an
    optional delayed publisher). An unexpected processor error is treated as
    "state unknown": the message is requeued after a delay and never ACKed.
    DELAY publishes a confirmed copy into the delay queue and only then ACKs
    the original; if the copy cannot be confirmed, the original is never
    ACKed but requeued after the intended delay (REQUEUE is returned then).
    Returns the action performed.
    """
    try:
        decision = await processor.process(delivery.body)
    except Exception:
        logger.exception("Unexpected worker error; requeueing message.")
        decision = Decision(Action.REQUEUE, "unexpected worker error", RECONNECT_DELAY_SECONDS)

    if decision.action is Action.ACK:
        await delivery.ack()
    elif decision.action is Action.REJECT:
        await delivery.reject(requeue=False)
    elif decision.action is Action.DELAY:
        if await publish_delayed_copy(delivery, decision, delayed_publisher):
            await delivery.ack()
        else:
            # Fallback (M2 behaviour): keep the original, wait the intended delay.
            await sleep(decision.delay_ms / 1000)
            await delivery.nack(requeue=True)
            return Action.REQUEUE
    else:
        # Waiting before the NACK avoids a tight redelivery loop; prefetch=1
        # means this worker takes no other message meanwhile.
        await sleep(decision.delay_seconds)
        await delivery.nack(requeue=True)
    return decision.action


async def publish_delayed_copy(
    delivery: Delivery, decision: Decision, delayed_publisher: DelayedPublisher | None
) -> bool:
    """Try to publish a confirmed delayed copy of a delivery; never raises.

    Called by `handle_delivery` for a DELAY decision with the delivery, the
    decision (its `delay_ms`) and the publisher. Only the body and
    `message_id` are passed on, so old headers such as `x-death` are never
    copied. Returns True only after the broker confirmed the copy; returns
    False (and logs why) when there is no publisher, the copy was rejected or
    unroutable, or the confirm is uncertain. The caller then keeps the
    original message instead of ACKing it.
    """
    if delayed_publisher is None:
        logger.error("No delayed publisher available; requeueing after %d ms instead.", decision.delay_ms)
        return False
    try:
        await delayed_publisher.publish_copy(delivery.body, delivery.message_id, decision.delay_ms)
    except JobPublishError as exc:
        logger.warning(
            "Message %s: delayed copy (%d ms) not confirmed (%s); requeueing after the delay instead.",
            delivery.message_id, decision.delay_ms, exc,
        )
        return False
    except Exception:
        logger.exception(
            "Message %s: unexpected error publishing delayed copy; requeueing after the delay instead.",
            delivery.message_id,
        )
        return False
    logger.info("Message %s: delayed copy confirmed in %d ms queue.", delivery.message_id, decision.delay_ms)
    return True


async def consume(config: Settings, processor: MessageProcessor) -> None:
    """Connect to RabbitMQ and process the job queue until cancelled.

    Called by `run_worker` with settings and a processor. Declares the same
    topology as the API (idempotent, including the dead-letter and delay
    queues), sets prefetch=1 so each worker holds at most one unacknowledged
    job, and handles messages one by one. Delayed retry copies are published
    on a separate confirm channel of the same connection; ACKs stay on the
    consuming channel. Returns or raises when the
    connection is lost; raises `JobTopologyMismatchError` if the existing
    queue needs migration. The caller reconnects.
    """
    connection = await aio_pika.connect(
        host=config.rabbitmq_host,
        port=config.rabbitmq_port,
        virtualhost=config.rabbitmq_vhost,
        login=config.rabbitmq_user,
        password=config.rabbitmq_password,
        timeout=config.rabbitmq_connect_timeout_seconds,
    )
    try:
        channel = await connection.channel()
        await channel.set_qos(prefetch_count=PREFETCH_COUNT)
        topology = JobTopology.from_settings(config)
        await declare_job_topology(channel, topology)
        delayed_publisher = DelayedCopyPublisher(
            connection, topology, config.publish_confirm_timeout_seconds
        )
        queue = await channel.get_queue(config.job_queue)
        logger.info("Worker consuming from %r (prefetch=%d).", config.job_queue, PREFETCH_COUNT)
        async with queue.iterator() as messages:
            async for message in messages:
                await handle_delivery(message, processor, delayed_publisher=delayed_publisher)
    finally:
        if not connection.is_closed:
            await connection.close()


def create_job_processor(config: Settings) -> tuple[JobProcessor, JobStore]:
    """Build the processor with the existing classifier, storage and Redis store.

    Called by `run_worker` once at startup; loads MobileNetV2 a single time
    (reusing `InferenceService` and `MobileNetV2Classifier` unchanged) and
    returns the processor plus the store so it can be closed on exit. The
    lease heartbeat timing is validated before the model is loaded, so bad
    lease settings fail at once with a `ValueError` naming the problem, and
    `TORCH_NUM_THREADS` is applied once before the model loads.
    """
    HeartbeatTiming(
        lease_seconds=config.job_lease_seconds,
        interval_seconds=config.job_lease_renew_interval_seconds,
        max_processing_seconds=config.job_max_processing_seconds,
    )
    configure_torch_threads(config.torch_num_threads)
    store = JobStore(create_redis_client(config), config.job_ttl_seconds)
    processor = JobProcessor(
        store=store,
        storage=LocalImageStorage(config.image_storage_dir),
        inference_service=InferenceService(MobileNetV2Classifier()),
        max_attempts=config.job_max_attempts,
        lease_seconds=config.job_lease_seconds,
        renew_interval_seconds=config.job_lease_renew_interval_seconds,
        max_processing_seconds=config.job_max_processing_seconds,
        retry_delays_ms=config.job_retry_delays_ms,
        busy_delay_ms=config.job_busy_delay_ms,
    )
    return processor, store


async def run_worker(config: Settings = settings) -> None:
    """Run the worker forever, reconnecting to RabbitMQ after connection loss.

    Called by `main` with settings. The model is loaded before connecting, so
    a reconnect never reloads it. An incompatible existing queue is logged
    as an error with the migration instruction (nothing is deleted), and the
    worker keeps retrying so it recovers once the migration is done. Closes
    Redis when the worker stops.
    """
    processor, store = create_job_processor(config)
    logger.info("Model loaded; images from %s.", config.image_storage_dir)
    try:
        while True:
            try:
                await consume(config, processor)
            except asyncio.CancelledError:
                raise
            except JobTopologyMismatchError as exc:
                logger.error("%s Retrying in %.0f s.", exc, RECONNECT_DELAY_SECONDS)
            except Exception:
                logger.warning(
                    "RabbitMQ connection failed or was lost; retrying in %.0f s.",
                    RECONNECT_DELAY_SECONDS,
                    exc_info=True,
                )
            await asyncio.sleep(RECONNECT_DELAY_SECONDS)
    finally:
        await store.close()


def main() -> None:
    """Command-line entry point: configure logging and run until Ctrl+C.

    Called by `python -m app.workers.inference_worker` with no arguments.
    Stopping mid-job is safe: the unacknowledged message is requeued.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        asyncio.run(run_worker())
    except KeyboardInterrupt:
        logger.info("Worker stopped.")


if __name__ == "__main__":
    main()
