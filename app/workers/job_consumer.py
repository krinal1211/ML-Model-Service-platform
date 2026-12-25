"""Torch-free RabbitMQ consumer loop shared by the job-processing processes.

`consume` connects to RabbitMQ, declares the job topology, takes one message
at a time (prefetch=1) and hands each body to a `MessageProcessor` (normally
`JobProcessor`); `handle_delivery` then ACKs, requeues, rejects or delays the
message (a delayed retry is a confirmed copy in a delay queue, published
before the original is ACKed). If the process stops mid-job, the
unacknowledged message is returned to the queue by RabbitMQ automatically.

Moved unchanged from `app.workers.inference_worker` (M4.5e), which still
re-exports these names; this module imports no torch, torchvision, PIL or
FastAPI, so a process that runs inference elsewhere can use it.

Metrics (M4 monitoring): `handle_delivery` counts each delivery once in
`ml_job_deliveries_total` and observes `ml_job_processing_seconds` (the time
spent in `processor.process`), both labelled with the action actually
carried out (a DELAY whose copy could not be confirmed counts as REQUEUE).
They are recorded only after the ACK/NACK/REJECT has completed; a delivery
interrupted before that (cancellation, lost channel) is not counted, and its
redelivery is counted when it is handled. The four action series are created
at import, so they are exported as 0 before the first delivery.
"""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
import logging
import time
from typing import Protocol

import aio_pika

from app.core.config import Settings
from app.core.metrics import JOB_DELIVERIES, JOB_PROCESSING_SECONDS
from app.services.job_queue import (
    DelayedCopyPublisher,
    JobPublishError,
    JobTopology,
    declare_job_topology,
)
from app.workers.job_processor import Action, Decision

logger = logging.getLogger(__name__)

PREFETCH_COUNT = 1
RECONNECT_DELAY_SECONDS = 5.0

# Export every action's series from the start (value 0), so Prometheus rates
# are correct from the first delivery. Bounded: one series per `Action`.
for _action in Action:
    JOB_DELIVERIES.labels(action=_action.value)
    JOB_PROCESSING_SECONDS.labels(action=_action.value)
del _action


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

    Once that action has completed, `record_delivery` counts it with the
    time `processor.process` took (the requeue wait and the ACK itself are
    not included). If the action raises or the task is cancelled first,
    nothing is recorded.
    """
    started = time.perf_counter()
    try:
        decision = await processor.process(delivery.body)
    except Exception:
        logger.exception("Unexpected worker error; requeueing message.")
        decision = Decision(Action.REQUEUE, "unexpected worker error", RECONNECT_DELAY_SECONDS)
    processing_seconds = time.perf_counter() - started

    performed = decision.action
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
            performed = Action.REQUEUE
    else:
        # Waiting before the NACK avoids a tight redelivery loop; prefetch=1
        # means this worker takes no other message meanwhile.
        await sleep(decision.delay_seconds)
        await delivery.nack(requeue=True)
    record_delivery(performed, processing_seconds)
    return performed


def record_delivery(action: Action, processing_seconds: float) -> None:
    """Count one handled delivery and observe its processing time, labelled by `action`.

    Called by `handle_delivery` exactly once per delivery, after its ACK,
    NACK, REJECT or confirmed delayed copy has completed, with the action
    actually performed and the seconds spent in `processor.process`.
    Returns nothing. The label is one of the four `Action` values, so the
    number of series stays fixed.
    """
    JOB_DELIVERIES.labels(action=action.value).inc()
    JOB_PROCESSING_SECONDS.labels(action=action.value).observe(processing_seconds)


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


async def consume(config: Settings, processor: MessageProcessor, *, stop: asyncio.Event | None = None) -> None:
    """Connect to RabbitMQ and process the job queue until cancelled (or until `stop`, if given).

    Called by `inference_worker.run_worker` with settings and a processor. Declares the same
    topology as the API (idempotent, including the dead-letter and delay
    queues), sets prefetch=1 so each worker holds at most one unacknowledged
    job, and handles messages one by one. Delayed retry copies are published
    on a separate confirm channel of the same connection; ACKs stay on the
    consuming channel. Returns or raises when the
    connection is lost; raises `JobTopologyMismatchError` if the existing
    queue needs migration. The caller reconnects.

    Without `stop` (the local inference worker) the loop is exactly the
    original one. With `stop` (the scheduler, M4.5e) the same deliveries are
    handled by `consume_until_stopped`, which stops taking new messages once
    `stop` is set but never interrupts the delivery being handled; the
    function then returns normally. A grace limit is the caller's job.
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
            if stop is None:
                async for message in messages:
                    await handle_delivery(message, processor, delayed_publisher=delayed_publisher)
            else:
                await consume_until_stopped(
                    messages,
                    lambda message: handle_delivery(message, processor, delayed_publisher=delayed_publisher),
                    stop,
                )
    finally:
        if not connection.is_closed:
            await connection.close()


async def cancel_and_wait(task: asyncio.Task) -> None:
    """Cancel `task` if it is still running and wait until it has finished; swallow its outcome.

    Called by `consume_until_stopped` for its helper tasks. The task's own
    `CancelledError` or exception is swallowed (it is irrelevant once the
    task is no longer wanted), but if the caller itself is being cancelled
    while waiting, that cancellation propagates.
    """
    if not task.done():
        task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        current = asyncio.current_task()
        if current is not None and current.cancelling():
            raise
    except Exception:
        pass


async def return_unstarted(delivery: Delivery) -> None:
    """Give back a delivery that arrived as shutdown began, without processing it; never raises.

    Called by `consume_until_stopped` when a message and the stop signal
    arrive together. NACK with requeue returns it to the queue at once; if
    that fails, it is still unacknowledged and RabbitMQ requeues it when the
    connection closes. It is never ACKed or processed here.
    """
    try:
        await delivery.nack(requeue=True)
    except Exception:
        logger.warning("Message %s: could not return it at shutdown; RabbitMQ requeues it on close.",
                       delivery.message_id, exc_info=True)
    else:
        logger.info("Message %s: arrived as shutdown began; returned to the queue unprocessed.", delivery.message_id)


async def consume_until_stopped(
    messages: AsyncIterator[Delivery],
    handle: Callable[[Delivery], Awaitable[object]],
    stop: asyncio.Event,
) -> None:
    """Handle deliveries one at a time until `stop` is set; never interrupt the one being handled.

    Called by `consume` (with the aio-pika queue iterator and a
    `handle_delivery` closure) and by tests with fakes. While idle it waits
    for the next message *or* `stop`. If `stop` wins, waiting for the next
    message is cancelled (aio-pika then cancels the consumer and returns any
    buffered message to the queue) and the function returns. A message that
    arrives together with `stop` is returned unprocessed (`return_unstarted`).
    Once a delivery has started, `handle` always runs to the end, including
    its ACK/NACK/REJECT or delayed-copy publishing, and `stop` is checked
    again only afterwards. Returns when the iterator ends (connection lost),
    exactly like the plain loop; only the caller's cancellation (for example
    after a grace period) can interrupt a delivery.
    """
    iterator = messages.__aiter__()
    while not stop.is_set():
        next_message = asyncio.ensure_future(iterator.__anext__())
        stopped = asyncio.ensure_future(stop.wait())
        try:
            await asyncio.wait({next_message, stopped}, return_when=asyncio.FIRST_COMPLETED)
        except BaseException:
            await cancel_and_wait(stopped)
            await cancel_and_wait(next_message)
            raise
        await cancel_and_wait(stopped)
        if not next_message.done():  # stop was set while idle
            await cancel_and_wait(next_message)
            return
        try:
            message = next_message.result()
        except StopAsyncIteration:
            return
        if stop.is_set():
            await return_unstarted(message)
            return
        await handle(message)
