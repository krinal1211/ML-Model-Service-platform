"""Tests for the torch-free RabbitMQ consumer module (M4.5e parts e1 and e3).

e1: the consumer code moved unchanged from `app.workers.inference_worker` to
`app.workers.job_consumer`. Its behaviour is still covered by the existing
`tests/test_inference_worker.py` (through the re-exports); these tests check
the move itself: the old module exposes the very same objects, the constants
are unchanged, the moved code logs under the new module name, and importing
the new module loads no ML or API stack.

e3: `consume(..., stop=...)` and `consume_until_stopped` stop taking new
messages once `stop` is set without interrupting the delivery in progress.
Checked with fake iterators and deliveries, with a fake aio-pika connection
for `consume`'s wiring, and live against RabbitMQ on a unique test topology
(skipped when RabbitMQ is unreachable).
"""

import asyncio
from dataclasses import replace
import inspect
import logging
import os
import subprocess
import sys
from types import SimpleNamespace
from uuid import uuid4

import aio_pika
import pytest

from app.core.config import PROJECT_ROOT, settings
from app.services.job_queue import JobTopology, declare_job_topology
from app.workers import inference_worker, job_consumer
from app.workers.job_consumer import consume, consume_until_stopped, handle_delivery
from app.workers.job_processor import Action, Decision

TEST_TIMEOUT_SECONDS = 10

MOVED_NAMES = (
    "Delivery",
    "MessageProcessor",
    "DelayedPublisher",
    "handle_delivery",
    "publish_delayed_copy",
    "consume",
    "PREFETCH_COUNT",
    "RECONNECT_DELAY_SECONDS",
)


@pytest.mark.parametrize("name", MOVED_NAMES)
def test_inference_worker_re_exports_the_same_object(name: str) -> None:
    """Verify `inference_worker.<name>` is the identical object defined in `job_consumer`.

    Called by pytest once per moved name. Identity (not equality) proves the
    old import path is a pure re-export, so existing callers and tests that
    import from `inference_worker` get exactly the moved implementation.
    """
    assert getattr(inference_worker, name) is getattr(job_consumer, name)
    assert name in inference_worker.__all__


@pytest.mark.parametrize("name", ["handle_delivery", "publish_delayed_copy", "consume"])
def test_moved_functions_are_defined_in_job_consumer(name: str) -> None:
    """Verify the moved functions now live in `app.workers.job_consumer`, not in the worker module.

    Called by pytest once per function; checks the defining module recorded
    on the function object.
    """
    assert getattr(job_consumer, name).__module__ == "app.workers.job_consumer"


def test_consumer_constants_are_unchanged() -> None:
    """Verify prefetch and the reconnect/requeue delay keep their pre-M4.5e values (1 and 5 s).

    Called by pytest; both values are part of the delivery semantics.
    """
    assert job_consumer.PREFETCH_COUNT == 1
    assert job_consumer.RECONNECT_DELAY_SECONDS == 5.0


def test_inference_worker_keeps_its_local_startup_functions() -> None:
    """Verify the local-inference entry points stay in `inference_worker` and were not moved.

    Called by pytest; `create_job_processor`, `run_worker` and `main` build and
    run the MobileNetV2 path and must keep their module.
    """
    for name in ("create_job_processor", "run_worker", "main"):
        assert getattr(inference_worker, name).__module__ == "app.workers.inference_worker"
        assert not hasattr(job_consumer, name)


class _Delivery:
    """Minimal `Delivery` fake that records the action taken on it."""

    def __init__(self) -> None:
        """Create a delivery with a fixed body and message ID and no recorded actions."""
        self.body = b"{}"
        self.message_id = "message-1"
        self.actions: list[tuple[str, bool | None]] = []

    async def ack(self) -> None:
        """Record an ACK."""
        self.actions.append(("ack", None))

    async def nack(self, requeue: bool = True) -> None:
        """Record a NACK and its requeue flag."""
        self.actions.append(("nack", requeue))

    async def reject(self, requeue: bool = False) -> None:
        """Record a REJECT and its requeue flag."""
        self.actions.append(("reject", requeue))


class _DelayingProcessor:
    """`MessageProcessor` fake that always asks for a 300 ms delay."""

    async def process(self, body: bytes) -> Decision:
        """Return a DELAY decision for any body."""
        return Decision(Action.DELAY, "test delay", delay_ms=300)


def test_moved_code_logs_under_the_job_consumer_logger(caplog: pytest.LogCaptureFixture) -> None:
    """Verify `handle_delivery`'s log lines now come from the `app.workers.job_consumer` logger.

    Called by pytest. A DELAY without a delayed publisher takes the existing
    fallback (log an error, sleep, NACK with requeue); the sleep is replaced
    so the test does not wait. This is why the integration tests' caplog
    settings name the new logger.
    """
    delivery = _Delivery()
    sleeps: list[float] = []

    async def no_sleep(seconds: float) -> None:
        """Record the requested sleep instead of waiting."""
        sleeps.append(seconds)

    with caplog.at_level("ERROR", logger="app.workers.job_consumer"):
        action = asyncio.run(job_consumer.handle_delivery(delivery, _DelayingProcessor(), sleep=no_sleep))

    assert action is Action.REQUEUE
    assert delivery.actions == [("nack", True)] and sleeps == [0.3]
    records = [r for r in caplog.records if "No delayed publisher available" in r.getMessage()]
    assert records and all(r.name == "app.workers.job_consumer" for r in records)


def test_job_consumer_never_imports_the_ml_or_api_stack() -> None:
    """Verify importing `app.workers.job_consumer` loads no torch, torchvision, PIL, FastAPI, Starlette or numpy.

    Called by pytest; runs in a fresh interpreter, because this test session
    has already imported torch for other tests. Also checks that none of the
    project's model, inference-service, preprocessing or local-worker modules
    is pulled in.
    """
    code = (
        "import sys\n"
        "import app.workers.job_consumer\n"
        "heavy = [m for m in sys.modules if m.split('.')[0] in ('torch', 'torchvision', 'PIL', 'fastapi', 'starlette', 'numpy')\n"
        "         or m in ('app.models.image_classification_model', 'app.services.inference_service',\n"
        "                  'app.services.image_preprocessing', 'app.workers.inference_worker')]\n"
        "print('HEAVY=' + ','.join(sorted(heavy)))\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=60,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )

    assert completed.returncode == 0, completed.stderr
    assert "HEAVY=\n" in completed.stdout


def test_inference_worker_still_loads_the_local_model_stack() -> None:
    """Verify the local worker module still imports torch (control for the test above).

    Called by pytest; runs in a fresh interpreter. Proves the subprocess check
    can see torch when it is imported, and that `inference_worker` still
    builds the unchanged local MobileNetV2 path.
    """
    code = (
        "import sys\n"
        "import app.workers.inference_worker\n"
        "print('TORCH=' + str('torch' in sys.modules))\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=120,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )

    assert completed.returncode == 0, completed.stderr
    assert "TORCH=True" in completed.stdout


# --- e3: stopping without interrupting the current delivery -----------------------------

END = object()  # put on a FakeIterator to end it (like a closed connection)


class FakeIterator:
    """Async iterator standing in for aio-pika's queue iterator, fed through an `asyncio.Queue`.

    Items are deliveries, `END` (raises `StopAsyncIteration`) or an exception
    instance (raised). Records how often a waiting `__anext__` was cancelled,
    which is the point where the real aio-pika iterator cancels its consumer
    and returns buffered messages. Also usable as `async with` (records closing).
    """

    def __init__(self, *items) -> None:
        """Queue the given items; nothing has been cancelled or closed yet."""
        self.items: asyncio.Queue = asyncio.Queue()
        for item in items:
            self.items.put_nowait(item)
        self.anext_cancelled = 0
        self.closed = False
        self.on_take = None  # optional callback run synchronously when an item is taken

    def __aiter__(self) -> "FakeIterator":
        """Return itself, like aio-pika's iterator."""
        return self

    async def __anext__(self):
        """Wait for the next item; raise `StopAsyncIteration` for `END`, re-raise exceptions."""
        try:
            item = await self.items.get()
        except asyncio.CancelledError:
            self.anext_cancelled += 1
            raise
        if self.on_take is not None:
            self.on_take(item)
        if item is END:
            raise StopAsyncIteration
        if isinstance(item, BaseException):
            raise item
        return item

    async def __aenter__(self) -> "FakeIterator":
        """Enter the iterator context."""
        return self

    async def __aexit__(self, *exc_info) -> None:
        """Record that the iterator context was left (aio-pika closes the consumer here)."""
        self.closed = True


class FakeDelivery:
    """Delivery fake recording ACK/NACK/REJECT; `ack_gate` makes `ack` wait (for ACK races)."""

    def __init__(self, message_id: str, events: list[str] | None = None, *, ack_gate: asyncio.Event | None = None) -> None:
        """Store the ID, a shared event list and an optional gate that delays `ack`."""
        self.body = message_id.encode()
        self.message_id = message_id
        self.events = events if events is not None else []
        self.ack_gate = ack_gate
        self.actions: list[tuple[str, bool | None]] = []
        self.nack_error: Exception | None = None

    async def ack(self) -> None:
        """Record the ACK once it has completed (after the optional gate)."""
        if self.ack_gate is not None:
            await self.ack_gate.wait()
        self.actions.append(("ack", None))
        self.events.append(f"ack {self.message_id}")

    async def nack(self, requeue: bool = True) -> None:
        """Record a NACK, or raise `nack_error` if set."""
        if self.nack_error is not None:
            raise self.nack_error
        self.actions.append(("nack", requeue))
        self.events.append(f"nack {self.message_id} requeue={requeue}")

    async def reject(self, requeue: bool = False) -> None:
        """Record a REJECT."""
        self.actions.append(("reject", requeue))
        self.events.append(f"reject {self.message_id}")


class GatedProcessor:
    """`MessageProcessor` fake: records start, waits for `gate` (if any), records the stored result, returns ACK.

    Mirrors `JobProcessor`'s order: the result is stored before the ACK
    decision is returned, so "stored" must always precede "ack".
    """

    def __init__(self, events: list[str], gate: asyncio.Event | None = None) -> None:
        """Keep the shared event list and the optional gate."""
        self.events = events
        self.gate = gate
        self.started = asyncio.Event()

    async def process(self, body: bytes) -> Decision:
        """Record the start, wait for the gate, record the stored result, and ask for an ACK."""
        name = body.decode()
        self.events.append(f"process {name}")
        self.started.set()
        try:
            if self.gate is not None:
                await self.gate.wait()
        except asyncio.CancelledError:
            self.events.append(f"process {name} cancelled")
            raise
        self.events.append(f"stored {name}")
        return Decision(Action.ACK, "done")


def run_bounded(coro):
    """Run `coro` with `asyncio.run`, failing after `TEST_TIMEOUT_SECONDS` instead of hanging."""
    return asyncio.run(asyncio.wait_for(coro, TEST_TIMEOUT_SECONDS))


def test_consume_until_stopped_returns_at_once_when_stopped_while_idle() -> None:
    """Verify an idle consumer stops as soon as `stop` is set: nothing handled, the wait for a message cancelled.

    Called by pytest; the iterator never yields a message.
    """
    events: list[str] = []
    iterator = FakeIterator()

    async def scenario() -> None:
        """Start the loop, set stop while it waits, and expect a prompt return."""
        stop = asyncio.Event()
        task = asyncio.create_task(consume_until_stopped(iterator, lambda d: handle_delivery(d, GatedProcessor(events)), stop))
        await asyncio.sleep(0.05)
        stop.set()
        await asyncio.wait_for(task, 1)

    run_bounded(scenario())
    assert events == [] and iterator.anext_cancelled == 1


def test_stop_during_a_delivery_lets_it_finish_and_ack_then_takes_no_new_message() -> None:
    """Verify the delivery in progress completes (result stored, then ACK) and the next queued message is untouched.

    Called by pytest. Two messages are queued; `stop` is set while the first
    is being processed. The second is never taken from the iterator, so it
    stays with RabbitMQ (aio-pika returns it to the queue on close).
    """
    events: list[str] = []
    first, second = FakeDelivery("m1", events), FakeDelivery("m2", events)
    iterator = FakeIterator(first, second)

    async def scenario() -> None:
        """Stop mid-delivery, release the processor, and expect a clean return."""
        gate, stop = asyncio.Event(), asyncio.Event()
        processor = GatedProcessor(events, gate)
        task = asyncio.create_task(consume_until_stopped(iterator, lambda d: handle_delivery(d, processor), stop))
        await processor.started.wait()
        stop.set()
        await asyncio.sleep(0.05)
        assert not task.done()  # still finishing the current delivery
        gate.set()
        await asyncio.wait_for(task, 1)

    run_bounded(scenario())
    assert events == ["process m1", "stored m1", "ack m1"]
    assert first.actions == [("ack", None)] and second.actions == []
    assert iterator.items.qsize() == 1  # m2 was never taken


def test_a_message_arriving_together_with_stop_is_returned_unprocessed(caplog) -> None:
    """Verify a delivery taken in the same moment `stop` is set is NACKed with requeue, never processed.

    Called by pytest. The fake iterator sets `stop` synchronously while
    handing out the message, so both waits finish together.
    """
    events: list[str] = []
    delivery = FakeDelivery("m1", events)
    iterator = FakeIterator(delivery)

    async def scenario() -> None:
        """Make the message and the stop signal arrive together."""
        stop = asyncio.Event()
        iterator.on_take = lambda item: stop.set()
        await consume_until_stopped(iterator, lambda d: handle_delivery(d, GatedProcessor(events)), stop)

    with caplog.at_level(logging.INFO, logger=job_consumer.__name__):
        run_bounded(scenario())
    assert events == ["nack m1 requeue=True"]
    assert "returned to the queue unprocessed" in caplog.text


def test_returning_an_unstarted_message_never_raises(caplog) -> None:
    """Verify a failing NACK at shutdown is only logged (RabbitMQ still requeues the unACKed message on close).

    Called by pytest with a delivery whose `nack` raises.
    """
    delivery = FakeDelivery("m1")
    delivery.nack_error = ConnectionError("channel closed")
    with caplog.at_level(logging.WARNING, logger=job_consumer.__name__):
        run_bounded(job_consumer.return_unstarted(delivery))
    assert delivery.actions == [] and "could not return it at shutdown" in caplog.text


def test_consume_until_stopped_ends_like_the_plain_loop() -> None:
    """Verify the end of the iterator returns normally and an iterator error propagates, as in `async for`.

    Called by pytest; the caller (the reconnect loop) treats both as before.
    """
    events: list[str] = []
    handle = lambda d: handle_delivery(d, GatedProcessor(events))  # noqa: E731
    run_bounded(consume_until_stopped(FakeIterator(FakeDelivery("m1", events), END), handle, asyncio.Event()))
    assert events == ["process m1", "stored m1", "ack m1"]
    with pytest.raises(ConnectionError, match="lost"):
        run_bounded(consume_until_stopped(FakeIterator(ConnectionError("lost")), handle, asyncio.Event()))


def test_cancellation_while_idle_propagates_and_cleans_up() -> None:
    """Verify cancelling the loop while it waits raises `CancelledError` and cancels the pending message wait.

    Called by pytest; this is how the scheduler's grace expiry reaches an
    idle consumer.
    """
    iterator = FakeIterator()

    async def scenario() -> None:
        """Cancel the waiting loop."""
        task = asyncio.create_task(consume_until_stopped(iterator, lambda d: None, asyncio.Event()))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    run_bounded(scenario())
    assert iterator.anext_cancelled == 1


def test_cancellation_during_processing_never_acks() -> None:
    """Verify cancelling during processing (the grace-expiry path) leaves the message unACKed.

    Called by pytest; the unACKed message is redelivered by RabbitMQ once the
    connection closes.
    """
    events: list[str] = []
    delivery = FakeDelivery("m1", events)

    async def scenario() -> None:
        """Cancel the loop while the processor waits forever."""
        processor = GatedProcessor(events, asyncio.Event())
        stop = asyncio.Event()
        task = asyncio.create_task(consume_until_stopped(FakeIterator(delivery), lambda d: handle_delivery(d, processor), stop))
        await processor.started.wait()
        stop.set()  # shutdown began; the delivery is protected from stop, not from cancellation
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    run_bounded(scenario())
    assert events == ["process m1", "process m1 cancelled"] and delivery.actions == []


def test_cancellation_during_the_ack_leaves_no_completed_ack() -> None:
    """Verify the ACK/grace race: if cancellation lands during `ack`, the result is stored but no ACK completed.

    Called by pytest. The ACK is held open while the loop is cancelled. The
    job's result was already stored, so the redelivered message later finds
    the job FINISHED and is simply ACKed; nothing is lost or computed twice.
    """
    events: list[str] = []
    delivery = FakeDelivery("m1", events, ack_gate=asyncio.Event())

    async def scenario() -> None:
        """Cancel the loop while its ACK is in progress."""
        stop = asyncio.Event()
        task = asyncio.create_task(consume_until_stopped(FakeIterator(delivery), lambda d: handle_delivery(d, GatedProcessor(events)), stop))
        while "stored m1" not in events:
            await asyncio.sleep(0)
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    run_bounded(scenario())
    assert events == ["process m1", "stored m1"] and delivery.actions == []


# --- e3: consume() wiring with a fake aio-pika connection ---------------------------------


class FakeChannel:
    """Fake consuming channel: records the prefetch and serves one queue whose iterator is given."""

    def __init__(self, iterator: FakeIterator) -> None:
        """Keep the iterator the queue will return."""
        self.iterator = iterator
        self.prefetch = None

    async def set_qos(self, prefetch_count: int) -> None:
        """Record the prefetch count."""
        self.prefetch = prefetch_count

    async def get_queue(self, name: str):
        """Return a queue object whose `iterator()` yields the fake iterator."""
        return SimpleNamespace(iterator=lambda: self.iterator)


class FakeConnection:
    """Fake aio-pika connection with one channel; records closing."""

    def __init__(self, channel: FakeChannel) -> None:
        """Keep the channel; the connection starts open."""
        self._channel = channel
        self.is_closed = False

    async def channel(self) -> FakeChannel:
        """Return the single fake channel."""
        return self._channel

    async def close(self) -> None:
        """Mark the connection closed."""
        self.is_closed = True


@pytest.fixture
def fake_broker(monkeypatch):
    """Patch `job_consumer`'s aio-pika connect, topology declaration and delayed publisher with fakes.

    Used by the `consume` wiring tests; returns a function that installs an
    iterator and gives back the fake connection and channel.
    """
    state = {}

    def install(iterator: FakeIterator):
        """Make the next `consume` call use `iterator`; return (connection, channel)."""
        channel = FakeChannel(iterator)
        connection = FakeConnection(channel)
        state["connection"] = connection

        async def connect(**kwargs):
            """Return the prepared fake connection."""
            return connection

        monkeypatch.setattr(job_consumer, "aio_pika", SimpleNamespace(connect=connect))

        async def declare(channel, topology):
            """Accept the topology declaration without a broker."""

        monkeypatch.setattr(job_consumer, "declare_job_topology", declare)
        monkeypatch.setattr(job_consumer, "DelayedCopyPublisher", lambda *args: None)
        return connection, channel

    return install


def test_consume_keeps_a_stop_free_default_for_the_local_worker() -> None:
    """Verify `stop` is keyword-only with default None, and the local worker still calls `consume` without it.

    Called by pytest; the local worker therefore runs the original loop.
    """
    parameter = inspect.signature(consume).parameters["stop"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY and parameter.default is None
    source = inspect.getsource(inference_worker.run_worker)
    assert "await consume(config, processor)" in source and "stop=" not in source


def test_consume_without_stop_handles_every_message_until_the_iterator_ends(fake_broker) -> None:
    """Verify the unchanged path: prefetch 1, every message handled in order, connection closed at the end.

    Called by pytest with a fake broker.
    """
    events: list[str] = []
    iterator = FakeIterator(FakeDelivery("m1", events), FakeDelivery("m2", events), END)
    connection, channel = fake_broker(iterator)
    run_bounded(consume(settings, GatedProcessor(events)))
    assert channel.prefetch == 1
    assert events == ["process m1", "stored m1", "ack m1", "process m2", "stored m2", "ack m2"]
    assert iterator.closed and connection.is_closed


def test_consume_with_stop_finishes_the_current_message_and_closes(fake_broker) -> None:
    """Verify `consume(..., stop=...)` finishes the delivery in progress, takes no other, and closes everything.

    Called by pytest with a fake broker; the processor sets `stop` while
    handling the first message, as a signal would.
    """
    events: list[str] = []
    second = FakeDelivery("m2", events)
    iterator = FakeIterator(FakeDelivery("m1", events), second)
    connection, _channel = fake_broker(iterator)

    async def scenario() -> None:
        """Run consume with a processor that triggers the stop mid-delivery."""
        stop = asyncio.Event()

        class StoppingProcessor(GatedProcessor):
            """Processor that sets `stop` as soon as it starts."""

            async def process(self, body: bytes) -> Decision:
                """Set stop, then process normally."""
                stop.set()
                return await super().process(body)

        await consume(settings, StoppingProcessor(events), stop=stop)

    run_bounded(scenario())
    assert events == ["process m1", "stored m1", "ack m1"] and second.actions == []
    assert iterator.closed and connection.is_closed


# --- e3: live RabbitMQ ------------------------------------------------------------------


def live_settings():
    """Return settings with a unique test topology (`ml.jobs.test.consumer.<hex>`); Redis is not used.

    Called by the live tests; nothing touches the development queues.
    """
    base = f"ml.jobs.test.consumer.{uuid4().hex}"
    return replace(
        settings,
        job_exchange=base, job_queue=base, job_routing_key="test",
        job_dead_letter_exchange=f"{base}.dlx", job_dead_letter_queue=f"{base}.dead",
        job_dead_letter_routing_key="test.dead", job_delay_queue_prefix=f"{base}.delay",
        job_retry_delays_ms=(300, 900), job_busy_delay_ms=300,
    )


def amqp_options(config) -> dict:
    """Return `aio_pika.connect` keyword arguments for the configured RabbitMQ."""
    return {
        "host": config.rabbitmq_host, "port": config.rabbitmq_port, "virtualhost": config.rabbitmq_vhost,
        "login": config.rabbitmq_user, "password": config.rabbitmq_password,
    }


@pytest.fixture
def live_broker():
    """Yield an admin helper for one unique test topology and delete that topology afterwards.

    Skips the test when RabbitMQ is unreachable. The helper declares the
    topology, publishes test messages and reads queue counts; cleanup runs
    even if the test fails.
    """
    config = live_settings()
    topology = JobTopology.from_settings(config)

    async def reachable() -> bool:
        """Return whether RabbitMQ accepts a connection."""
        try:
            connection = await aio_pika.connect(**amqp_options(config), timeout=3)
        except Exception:
            return False
        await connection.close()
        return True

    if not asyncio.run(reachable()):
        pytest.skip("RabbitMQ is not reachable; start it with `docker compose up -d`.")

    async def admin(action, *args):
        """Run one admin action on a fresh connection: 'declare', 'publish' names or 'counts'."""
        connection = await aio_pika.connect(**amqp_options(config), timeout=5)
        try:
            channel = await connection.channel()
            if action == "declare":
                await declare_job_topology(channel, topology)
            elif action == "publish":
                exchange = await channel.get_exchange(topology.exchange)
                for name in args:
                    await exchange.publish(aio_pika.Message(name.encode(), message_id=name), routing_key=topology.routing_key)
            elif action == "counts":
                queue = await channel.declare_queue(topology.queue, passive=True)
                return queue.declaration_result.message_count, queue.declaration_result.consumer_count
        finally:
            await connection.close()

    async def cleanup():
        """Delete the test topology's queues and exchanges."""
        connection = await aio_pika.connect(**amqp_options(config), timeout=5)
        try:
            channel = await connection.channel()
            for name in (topology.queue, topology.dead_letter_queue, *map(topology.delay_queue_name, topology.delays_ms)):
                await channel.queue_delete(name)
            for name in (topology.exchange, topology.dead_letter_exchange):
                await channel.exchange_delete(name)
        finally:
            await connection.close()

    try:
        yield SimpleNamespace(config=config, admin=admin)
    finally:
        asyncio.run(cleanup())


async def wait_for(condition, what: str, timeout: float = 5.0) -> None:
    """Poll the async `condition` every 50 ms until true; fail after `timeout` seconds naming `what`."""
    deadline = asyncio.get_running_loop().time() + timeout
    while not await condition():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError(f"Timed out waiting for {what}")
        await asyncio.sleep(0.05)


def test_live_stop_during_a_delivery_acks_it_and_leaves_the_next_message_queued(live_broker) -> None:
    """Live: stop while message 1 is processed; it is ACKed, message 2 stays in the queue, the consumer is gone.

    Called by pytest when RabbitMQ is reachable, on a unique test topology.
    Message 2 may already sit in aio-pika's buffer (prefetch 1 lets the
    broker send it after the ACK); it is returned, never processed.
    """
    events: list[str] = []

    async def scenario() -> None:
        """Publish two messages, stop mid-first, finish it, and check the queue."""
        await live_broker.admin("declare")
        await live_broker.admin("publish", "m1", "m2")
        gate, stop = asyncio.Event(), asyncio.Event()
        processor = GatedProcessor(events, gate)
        task = asyncio.create_task(consume(live_broker.config, processor, stop=stop))
        await asyncio.wait_for(processor.started.wait(), 5)
        stop.set()
        await asyncio.sleep(0.1)
        assert not task.done()
        gate.set()
        await asyncio.wait_for(task, 5)
        await wait_for(lambda: _counts_are(live_broker, (1, 0)), "one ready message and no consumer")

    run_bounded(scenario())
    assert events == ["process m1", "stored m1"]


def test_live_idle_stop_cancels_the_consumer_promptly(live_broker) -> None:
    """Live: with an empty queue, `stop` makes `consume` return within a second and removes the consumer.

    Called by pytest when RabbitMQ is reachable.
    """
    async def scenario() -> None:
        """Start consuming an empty queue, wait for the consumer, then stop."""
        await live_broker.admin("declare")
        stop = asyncio.Event()
        task = asyncio.create_task(consume(live_broker.config, GatedProcessor([]), stop=stop))
        await wait_for(lambda: _counts_are(live_broker, (0, 1)), "the consumer to register")
        stop.set()
        await asyncio.wait_for(task, 1)
        assert await live_broker.admin("counts") == (0, 0)

    run_bounded(scenario())


def test_live_cancellation_mid_delivery_returns_the_unacked_message(live_broker) -> None:
    """Live: cancelling `consume` during processing (the grace-expiry path) leaves the message in the queue.

    Called by pytest when RabbitMQ is reachable; the message is never ACKed,
    so RabbitMQ requeues it when the connection closes.
    """
    events: list[str] = []

    async def scenario() -> None:
        """Publish one message, cancel while it is processed, and check it is back."""
        await live_broker.admin("declare")
        await live_broker.admin("publish", "m1")
        processor = GatedProcessor(events, asyncio.Event())
        task = asyncio.create_task(consume(live_broker.config, processor, stop=asyncio.Event()))
        await asyncio.wait_for(processor.started.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await wait_for(lambda: _counts_are(live_broker, (1, 0)), "the unACKed message to be requeued")

    run_bounded(scenario())
    assert events == ["process m1", "process m1 cancelled"]


async def _counts_are(broker, expected: tuple[int, int]) -> bool:
    """Return whether the test queue's (ready messages, consumers) equals `expected`."""
    return await broker.admin("counts") == expected
