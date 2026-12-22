"""Integration tests against the real Redis and RabbitMQ from docker-compose.yml.

Tests that need the services are skipped automatically when they are not
reachable, so the suite still passes without Docker. They use unique,
temporary keys/exchanges/queues and delete them afterwards, so the real job
queue is never touched.
"""

import asyncio
from dataclasses import replace
from datetime import datetime, timezone
import json
import time
from types import SimpleNamespace
from uuid import uuid4

import aio_pika
import pytest

from app.core.config import settings
from app.schemas.job import JobMessage
from app.schemas.prediction import PredictionItem
from app.services.job_queue import (
    DelayedCopyPublisher,
    JobPublishFailedError,
    JobPublisher,
    JobTopology,
    JobTopologyMismatchError,
    declare_job_topology,
)
from app.services.job_store import (
    ClaimOutcome,
    JobStore,
    JobStoreError,
    NewJobRecord,
    TransitionOutcome,
    create_redis_client,
    job_key,
)
from app.workers.inference_worker import handle_delivery
from app.services.image_preprocessing import InvalidImageError
from app.services.image_storage import LocalImageStorage
from app.workers.job_processor import Action, Decision, JobProcessor
from job_fakes import make_png_bytes


async def redis_is_reachable() -> bool:
    """Check whether the configured Redis answers an authenticated PING.

    Called by the `require_redis` fixture with no input; returns True or False.
    """
    client = create_redis_client(settings)
    try:
        return bool(await client.ping())
    except Exception:
        return False
    finally:
        await client.aclose()


async def rabbitmq_is_reachable() -> bool:
    """Check whether the configured RabbitMQ accepts a login.

    Called by the `require_rabbitmq` fixture with no input; returns True or False.
    """
    try:
        connection = await aio_pika.connect(**rabbitmq_options(), timeout=3)
    except Exception:
        return False
    await connection.close()
    return True


def rabbitmq_options() -> dict:
    """Return connection keyword arguments for the configured RabbitMQ.

    Called by helpers and tests with no input; returns a dict for `aio_pika.connect`.
    """
    return {
        "host": settings.rabbitmq_host,
        "port": settings.rabbitmq_port,
        "virtualhost": settings.rabbitmq_vhost,
        "login": settings.rabbitmq_user,
        "password": settings.rabbitmq_password,
    }


@pytest.fixture
def require_redis() -> None:
    """Skip the test when Redis is not running.

    Called by pytest before Redis tests; returns nothing or skips.
    """
    if not asyncio.run(redis_is_reachable()):
        pytest.skip("Redis is not reachable (start it with `docker compose up -d`).")


@pytest.fixture
def require_rabbitmq() -> None:
    """Skip the test when RabbitMQ is not running.

    Called by pytest before RabbitMQ tests; returns nothing or skips.
    """
    if not asyncio.run(rabbitmq_is_reachable()):
        pytest.skip("RabbitMQ is not reachable (start it with `docker compose up -d`).")


def make_topology(
    suffix: str, dead_letter_max_length: int = 10000, delays_ms: tuple[int, ...] = (5000, 15000)
) -> JobTopology:
    """Build a unique, test-only topology (main, dead-letter and delay queues).

    Called by RabbitMQ tests with a random suffix, an optional DLQ cap and
    optional (short) delays; returns names that never collide with the real
    `ml.jobs` objects.
    """
    return JobTopology(
        exchange=f"ml.jobs.test.{suffix}",
        queue=f"ml.jobs.test.{suffix}",
        routing_key="test",
        dead_letter_exchange=f"ml.jobs.test.{suffix}.dlx",
        dead_letter_queue=f"ml.jobs.test.{suffix}.dead",
        dead_letter_routing_key="test.dead",
        dead_letter_max_length=dead_letter_max_length,
        delay_queue_prefix=f"ml.jobs.test.{suffix}.delay",
        delays_ms=delays_ms,
    )


async def delete_topology(connection, topology: JobTopology) -> None:
    """Remove every queue and exchange of a test topology.

    Called in `finally` blocks of RabbitMQ tests with an open admin
    connection; uses a fresh channel because a failed test may have closed one.
    """
    channel = await connection.channel()
    delay_queues = [topology.delay_queue_name(delay_ms) for delay_ms in topology.delays_ms]
    for queue_name in (topology.queue, topology.dead_letter_queue, *delay_queues):
        await channel.queue_delete(queue_name)
    for exchange_name in (topology.exchange, topology.dead_letter_exchange):
        await channel.exchange_delete(exchange_name)


def make_publisher(topology: JobTopology, port: int | None = None) -> JobPublisher:
    """Build a publisher for temporary test topology.

    Called by RabbitMQ tests with a test-only topology and an optional port
    override; returns an unconnected `JobPublisher`.
    """
    options = rabbitmq_options()
    return JobPublisher(
        host=options["host"],
        port=port or options["port"],
        virtualhost=options["virtualhost"],
        login=options["login"],
        password=options["password"],
        topology=topology,
        connect_timeout_seconds=2,
        confirm_timeout_seconds=5,
    )


def make_message() -> JobMessage:
    """Create a valid job message with a fresh job ID.

    Called by RabbitMQ tests with no input; returns the message.
    """
    job_id = uuid4()
    return JobMessage(
        job_id=job_id,
        image_ref=f"{job_id}.png",
        content_type="image/png",
        submitted_at=datetime.now(timezone.utc),
    )


def test_redis_create_writes_queued_hash_with_ttl(require_redis) -> None:
    """Verify `JobStore.create` writes all fields and a TTL atomically, and delete works.

    Called by pytest when Redis is reachable; asserts the hash contents, a TTL
    within (0, 3600], and removal by `delete`.
    """
    async def scenario() -> None:
        """Create, inspect and delete one test record.

        Called by `asyncio.run`; performs the assertions.
        """
        client = create_redis_client(settings)
        store = JobStore(client, ttl_seconds=3600)
        job_id = uuid4()
        key = job_key(job_id)
        try:
            await store.create(
                NewJobRecord(
                    job_id=job_id,
                    image_ref=f"{job_id}.png",
                    content_type="image/png",
                    created_at=datetime.now(timezone.utc),
                )
            )
            fields = await client.hgetall(key)
            ttl = await client.ttl(key)
            assert fields["status"] == "QUEUED" and fields["attempts"] == "0"
            assert fields["image_ref"] == f"{job_id}.png"
            assert 0 < ttl <= 3600
            await store.delete(job_id)
            assert await client.exists(key) == 0
        finally:
            await client.delete(key)
            await store.close()

    asyncio.run(scenario())


def test_redis_unreachable_raises_job_store_error() -> None:
    """Verify an unreachable Redis is reported as `JobStoreError`, not a hang.

    Called by pytest with no services needed; uses a closed local port.
    """
    async def scenario() -> None:
        """Attempt a create against port 1.

        Called by `asyncio.run`; performs the assertion.
        """
        from redis.asyncio import Redis

        store = JobStore(Redis(host="127.0.0.1", port=1, socket_connect_timeout=1), ttl_seconds=60)
        job_id = uuid4()
        try:
            with pytest.raises(JobStoreError):
                await store.create(
                    NewJobRecord(job_id, f"{job_id}.png", "image/png", datetime.now(timezone.utc))
                )
        finally:
            await store.close()

    asyncio.run(scenario())


def test_publish_is_confirmed_persistent_and_routed(require_rabbitmq) -> None:
    """Verify a confirmed publish lands in the bound queue as a persistent JSON message.

    Called by pytest when RabbitMQ is reachable; publishes to temporary
    topology, reads the message back, and deletes the topology.
    """
    async def scenario() -> None:
        """Publish one message, fetch it, and clean up.

        Called by `asyncio.run`; performs the assertions.
        """
        topology = make_topology(uuid4().hex)
        publisher = make_publisher(topology)
        message = make_message()
        admin = await aio_pika.connect(**rabbitmq_options())
        try:
            await publisher.publish(message)
            channel = await admin.channel()
            queue = await channel.get_queue(topology.queue)
            received = await queue.get(no_ack=True, timeout=5)
            assert json.loads(received.body) == json.loads(message.model_dump_json())
            assert received.delivery_mode == aio_pika.DeliveryMode.PERSISTENT
            assert received.message_id == str(message.job_id)
            assert received.content_type == "application/json"
        finally:
            await publisher.close()
            await delete_topology(admin, topology)
            await admin.close()

    asyncio.run(scenario())


def test_unroutable_publish_is_a_definite_failure(require_rabbitmq) -> None:
    """Verify a message the broker cannot route is reported as definitely not queued.

    Called by pytest when RabbitMQ is reachable; deletes the bound queue after
    the first publish, then asserts the next publish raises
    `JobPublishFailedError` (mandatory flag + returned message).
    """
    async def scenario() -> None:
        """Publish, remove the queue, publish again, and clean up.

        Called by `asyncio.run`; performs the assertions.
        """
        topology = make_topology(uuid4().hex)
        publisher = make_publisher(topology)
        admin = await aio_pika.connect(**rabbitmq_options())
        try:
            await publisher.publish(make_message())
            channel = await admin.channel()
            await channel.queue_delete(topology.queue)
            with pytest.raises(JobPublishFailedError):
                await publisher.publish(make_message())
        finally:
            await publisher.close()
            await delete_topology(admin, topology)
            await admin.close()

    asyncio.run(scenario())


def test_unreachable_broker_is_a_definite_failure() -> None:
    """Verify a broker that cannot be reached is reported as definitely not queued.

    Called by pytest with no services needed; uses a closed local port and
    asserts `JobPublishFailedError`.
    """
    async def scenario() -> None:
        """Attempt a publish against port 1.

        Called by `asyncio.run`; performs the assertion.
        """
        publisher = make_publisher(make_topology("unused"), port=1)
        try:
            with pytest.raises(JobPublishFailedError):
                await publisher.publish(make_message())
        finally:
            await publisher.close()

    asyncio.run(scenario())


# --- M3.1 dead-lettering against real RabbitMQ --------------------------------


async def get_with_wait(queue, timeout: float = 5.0):
    """Fetch one message, polling briefly because dead-lettering is asynchronous.

    Called by DLQ tests with a queue; returns the message (not yet acked) or
    None after `timeout` seconds.
    """
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        message = await queue.get(no_ack=False, fail=False)
        if message is not None or asyncio.get_running_loop().time() > deadline:
            return message
        await asyncio.sleep(0.1)


def test_rejected_message_is_dead_lettered_with_x_death(require_rabbitmq) -> None:
    """Verify reject(requeue=False) on the main queue lands the message in the DLQ.

    Called by pytest when RabbitMQ is reachable; declares temporary topology,
    publishes, rejects without requeue, and asserts the same body arrives in
    the DLQ with an `x-death` header naming the source queue and reason.
    """
    async def scenario() -> None:
        """Publish, reject, read from the DLQ, and clean up.

        Called by `asyncio.run`; performs the assertions.
        """
        topology = make_topology(uuid4().hex)
        publisher = make_publisher(topology)
        message = make_message()
        admin = await aio_pika.connect(**rabbitmq_options())
        try:
            await publisher.publish(message)
            channel = await admin.channel()
            delivered = await get_with_wait(await channel.get_queue(topology.queue))
            assert delivered is not None
            await delivered.reject(requeue=False)

            dead = await get_with_wait(await channel.get_queue(topology.dead_letter_queue))
            assert dead is not None
            await dead.ack()
            assert json.loads(dead.body) == json.loads(message.model_dump_json())
            assert dead.message_id == str(message.job_id)
            assert dead.delivery_mode == aio_pika.DeliveryMode.PERSISTENT
            death = dead.headers["x-death"][0]
            assert death["queue"] == topology.queue and death["reason"] == "rejected"
            main_queue = await channel.declare_queue(topology.queue, passive=True)
            assert main_queue.declaration_result.message_count == 0
        finally:
            await publisher.close()
            await delete_topology(admin, topology)
            await admin.close()

    asyncio.run(scenario())


def test_dead_letter_queue_drops_oldest_when_full(require_rabbitmq) -> None:
    """Verify the DLQ length cap discards the oldest dead letters first.

    Called by pytest when RabbitMQ is reachable; uses a cap of 2, sends three
    messages to the DLX and asserts only the two newest remain, in order.
    """
    async def scenario() -> None:
        """Fill the capped DLQ past its limit, read it back, and clean up.

        Called by `asyncio.run`; performs the assertions.
        """
        topology = make_topology(uuid4().hex, dead_letter_max_length=2)
        admin = await aio_pika.connect(**rabbitmq_options())
        try:
            channel = await admin.channel(publisher_confirms=True)
            await declare_job_topology(channel, topology)
            dlx = await channel.get_exchange(topology.dead_letter_exchange)
            for body in (b"first", b"second", b"third"):
                await dlx.publish(aio_pika.Message(body), routing_key=topology.dead_letter_routing_key)

            dead_queue = await channel.declare_queue(topology.dead_letter_queue, passive=True)
            assert dead_queue.declaration_result.message_count == 2
            bodies = [(await dead_queue.get(no_ack=True)).body for _ in range(2)]
            assert bodies == [b"second", b"third"]
        finally:
            await delete_topology(admin, topology)
            await admin.close()

    asyncio.run(scenario())


def test_incompatible_existing_queue_is_reported_and_kept(require_rabbitmq) -> None:
    """Verify an M2-style queue (no dead-letter arguments) is never deleted or changed.

    Called by pytest when RabbitMQ is reachable; pre-creates the test main
    queue with M2 arguments holding one message, then asserts both the
    topology declaration and the publisher fail clearly, and the queue and
    its message are still there afterwards.
    """
    async def scenario() -> None:
        """Create an old-style queue, try the M3.1 topology, verify, and clean up.

        Called by `asyncio.run`; performs the assertions.
        """
        topology = make_topology(uuid4().hex)
        publisher = make_publisher(topology)
        admin = await aio_pika.connect(**rabbitmq_options())
        try:
            setup = await admin.channel()
            await setup.declare_queue(
                topology.queue, durable=True, arguments={"x-queue-type": "classic"}
            )
            await setup.default_exchange.publish(aio_pika.Message(b"keep me"), routing_key=topology.queue)

            with pytest.raises(JobTopologyMismatchError) as caught:
                await declare_job_topology(await admin.channel(), topology)
            assert f"delete_queue {topology.queue} --if-empty" in str(caught.value)

            with pytest.raises(JobPublishFailedError):
                await publisher.publish(make_message())

            check = await admin.channel()
            existing = await check.declare_queue(topology.queue, passive=True)
            assert existing.declaration_result.message_count == 1
        finally:
            await publisher.close()
            await delete_topology(admin, topology)
            await admin.close()

    asyncio.run(scenario())


# --- M3.2 delay queues against real RabbitMQ ---------------------------------


def test_delay_queues_expire_back_to_main_queue_in_ttl_order(require_rabbitmq) -> None:
    """Verify delay queue TTLs and their dead-letter route back to the main queue.

    Called by pytest when RabbitMQ is reachable; uses an isolated test
    topology with short delays (400 ms and 1500 ms) so the real `ml.jobs`
    queues are never touched. Publishes one confirmed, mandatory copy to each
    delay queue through the default exchange (the long one first), and
    asserts: nothing reaches the main queue before its TTL; the short-delay
    copy returns first, then the long one, each unchanged, via the main
    exchange and routing key, with `x-death` reason "expired"; nothing is
    dead-lettered to the DLQ; and the delay queues end up empty.
    """
    async def scenario() -> None:
        """Publish to both delay queues, wait for expiry, check, and clean up.

        Called by `asyncio.run`; performs the assertions.
        """
        topology = make_topology(uuid4().hex, delays_ms=(400, 1500))
        short_queue, long_queue = (topology.delay_queue_name(delay) for delay in topology.delays_ms)
        admin = await aio_pika.connect(**rabbitmq_options())
        try:
            channel = await admin.channel(publisher_confirms=True, on_return_raises=True)
            await declare_job_topology(channel, topology)
            loop = asyncio.get_running_loop()
            started = loop.time()
            for body, queue_name in ((b"long", long_queue), (b"short", short_queue)):
                await channel.default_exchange.publish(
                    aio_pika.Message(
                        body,
                        message_id=body.decode(),
                        content_type="application/json",
                        delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
                    ),
                    routing_key=queue_name,
                    mandatory=True,
                    timeout=5,
                )

            main_queue = await channel.declare_queue(topology.queue, passive=True)
            assert main_queue.declaration_result.message_count == 0  # still waiting in delay queues

            arrivals = []
            for _ in range(2):
                delivered = await get_with_wait(await channel.get_queue(topology.queue), timeout=6)
                assert delivered is not None
                arrivals.append((delivered, loop.time() - started))
                await delivered.ack()

            (first, first_after), (second, second_after) = arrivals
            assert (first.body, second.body) == (b"short", b"long")
            assert first_after >= 0.35 and second_after >= 1.4
            for message, source in ((first, short_queue), (second, long_queue)):
                assert message.message_id == message.body.decode()
                assert message.delivery_mode == aio_pika.DeliveryMode.PERSISTENT
                assert message.exchange == topology.exchange and message.routing_key == topology.routing_key
                death = message.headers["x-death"][0]
                assert death["queue"] == source and death["reason"] == "expired"

            for queue_name in (short_queue, long_queue, topology.dead_letter_queue):
                remaining = await channel.declare_queue(queue_name, passive=True)
                assert remaining.declaration_result.message_count == 0
        finally:
            await delete_topology(admin, topology)
            await admin.close()

    asyncio.run(scenario())


def test_unroutable_delayed_copy_is_a_definite_failure(require_rabbitmq) -> None:
    """Verify a copy for a missing delay queue raises instead of looking confirmed.

    Called by pytest when RabbitMQ is reachable; declares an isolated test
    topology with only a 400 ms delay queue, then publishes with a publisher
    whose topology also lists 900 ms (never declared). Asserts
    `JobPublishFailedError` (the confirm channel's `on_return_raises=True`
    works), and that the same publisher still delivers a valid 400 ms copy.
    """
    async def scenario() -> None:
        """Publish to a missing and an existing delay queue, check, and clean up.

        Called by `asyncio.run`; performs the assertions.
        """
        topology = make_topology(uuid4().hex, delays_ms=(400,))
        admin = await aio_pika.connect(**rabbitmq_options())
        worker_connection = await aio_pika.connect(**rabbitmq_options())
        try:
            await declare_job_topology(await admin.channel(), topology)
            publisher_topology = replace(topology, delays_ms=(400, 900))
            publisher = DelayedCopyPublisher(worker_connection, publisher_topology, confirm_timeout_seconds=5)

            with pytest.raises(JobPublishFailedError):
                await publisher.publish_copy(b"{}", "job-1", 900)

            await publisher.publish_copy(b"{}", "job-1", 400)
            check = await admin.channel()
            delay_queue = await check.declare_queue(topology.delay_queue_name(400), passive=True)
            assert delay_queue.declaration_result.message_count == 1
        finally:
            await worker_connection.close()
            await delete_topology(admin, topology)
            await admin.close()

    asyncio.run(scenario())


class DelayProcessor:
    """Processor stand-in that always asks for a delayed retry."""

    def __init__(self, delay_ms: int) -> None:
        """Remember the delay to request.

        Called by the delayed-retry round-trip test.
        """
        self.delay_ms = delay_ms

    async def process(self, body: bytes) -> Decision:
        """Return a DELAY decision for any body.

        Called by `handle_delivery`.
        """
        return Decision(Action.DELAY, "retry later", delay_ms=self.delay_ms)


def test_delay_decision_round_trip_acks_after_confirm_with_fresh_headers(require_rabbitmq) -> None:
    """Verify a real delivery's DELAY: confirmed copy, ACK, return after TTL, fresh headers.

    Called by pytest when RabbitMQ is reachable; uses an isolated test
    topology (400 ms delay). A real job message is consumed from the main
    queue and handled by `handle_delivery` with a DELAY decision, twice in a
    row. Each time: the original is ACKed (the main queue is empty and has no
    unacked message), the copy comes back after the TTL with the same body and
    message_id, and its `x-death` has exactly one entry with count 1, proving
    the second copy did not carry the first copy's headers.
    """
    async def scenario() -> None:
        """Publish a job, delay it twice through the worker path, check, clean up.

        Called by `asyncio.run`; performs the assertions.
        """
        topology = make_topology(uuid4().hex, delays_ms=(400,))
        publisher = make_publisher(topology)
        message = make_message()
        admin = await aio_pika.connect(**rabbitmq_options())
        worker_connection = await aio_pika.connect(**rabbitmq_options())
        try:
            await publisher.publish(message)
            consumer = await worker_connection.channel()
            delayed = DelayedCopyPublisher(worker_connection, topology, confirm_timeout_seconds=5)
            processor = DelayProcessor(400)
            delivered = await get_with_wait(await consumer.get_queue(topology.queue))
            assert delivered is not None and "x-death" not in (delivered.headers or {})

            for _round in range(2):
                action = await handle_delivery(delivered, processor, delayed_publisher=delayed)
                assert action is Action.DELAY

                check = await admin.channel()
                main_queue = await check.declare_queue(topology.queue, passive=True)
                assert main_queue.declaration_result.message_count == 0  # original ACKed, copy waiting

                delivered = await get_with_wait(await consumer.get_queue(topology.queue), timeout=6)
                assert delivered is not None
                assert json.loads(delivered.body) == json.loads(message.model_dump_json())
                assert delivered.message_id == str(message.job_id)
                assert delivered.delivery_mode == aio_pika.DeliveryMode.PERSISTENT
                deaths = delivered.headers["x-death"]
                assert len(deaths) == 1
                assert deaths[0]["queue"] == topology.delay_queue_name(400)
                assert deaths[0]["reason"] == "expired" and deaths[0]["count"] == 1

            await delivered.ack()
            dead = await check.declare_queue(topology.dead_letter_queue, passive=True)
            assert dead.declaration_result.message_count == 0
        finally:
            await publisher.close()
            await worker_connection.close()
            await delete_topology(admin, topology)
            await admin.close()

    asyncio.run(scenario())


class FlakyInference:
    """Inference stand-in that fails a set number of times, then predicts "cat"."""

    def __init__(self, failures: int) -> None:
        """Remember how many calls must fail.

        Called by the live retry test.
        """
        self.failures = failures
        self.calls = 0

    def predict(self, image_bytes: bytes) -> list:
        """Raise a temporary error for the first calls, then return one prediction.

        Called by `JobProcessor` in a worker thread with image bytes.
        """
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError(f"temporary failure {self.calls}")
        return [SimpleNamespace(label="cat", score=0.9)]


@pytest.mark.parametrize(
    ("failures", "final_status"), [(2, "COMPLETED"), (3, "FAILED")], ids=["recovers", "dead-lettered"]
)
def test_live_retries_go_through_delay_queues(
    require_redis, require_rabbitmq, tmp_path, failures: int, final_status: str
) -> None:
    """Verify M3.2 end to end with real Redis Lua scripts and real delay queues.

    Called by pytest when both services are reachable, once for a job that
    succeeds on attempt 3 and once for a job that fails all three. Uses an
    isolated test topology with short delays (300 ms, then 900 ms) and a
    unique Redis key. Each delivery is handled by the real `JobProcessor` and
    `handle_delivery`. Asserts: attempts 1 and 2 are DELAYed with Redis
    already QUEUED, each copy returns no earlier than its delay, and attempt 3
    either completes (ACK) or is stored FAILED and lands once in the DLQ.
    """
    async def scenario() -> None:
        """Submit, run three deliveries through the worker path, check, clean up.

        Called by `asyncio.run`; performs the assertions.
        """
        topology = make_topology(uuid4().hex, delays_ms=(300, 900))
        publisher = make_publisher(topology)
        message = make_message()
        storage = LocalImageStorage(tmp_path)
        storage.save(message.job_id, "image/png", make_png_bytes())
        client = create_redis_client(settings)
        store = JobStore(client, ttl_seconds=600)
        admin = await aio_pika.connect(**rabbitmq_options())
        worker_connection = await aio_pika.connect(**rabbitmq_options())
        try:
            await store.create(
                NewJobRecord(message.job_id, message.image_ref, "image/png", datetime.now(timezone.utc))
            )
            processor = JobProcessor(
                store=store,
                storage=storage,
                inference_service=FlakyInference(failures),
                max_attempts=3,
                lease_seconds=30,
                retry_delays_ms=(300, 900),
                busy_delay_ms=300,
            )
            delayed = DelayedCopyPublisher(worker_connection, topology, confirm_timeout_seconds=5)
            consumer = await worker_connection.channel()
            loop = asyncio.get_running_loop()
            await publisher.publish(message)

            actions, gaps = [], []
            handled_at = None
            for _attempt in range(3):
                delivered = await get_with_wait(await consumer.get_queue(topology.queue), timeout=6)
                assert delivered is not None
                if handled_at is not None:
                    gaps.append(loop.time() - handled_at)
                actions.append(await handle_delivery(delivered, processor, delayed_publisher=delayed))
                handled_at = loop.time()
                if len(actions) < 3:
                    record = await store.get(message.job_id)
                    assert record["status"] == "QUEUED" and record["attempts"] == str(len(actions))

            record = await store.get(message.job_id)
            assert actions[:2] == [Action.DELAY, Action.DELAY]
            assert gaps[0] >= 0.25 and gaps[1] >= 0.85
            assert (record["status"], record["attempts"]) == (final_status, "3")

            check = await admin.channel()
            dead_queue = await check.declare_queue(topology.dead_letter_queue, passive=True)
            if final_status == "COMPLETED":
                assert actions[2] is Action.ACK
                assert dead_queue.declaration_result.message_count == 0
            else:
                assert actions[2] is Action.REJECT
                dead = await get_with_wait(dead_queue)
                assert dead is not None and dead.message_id == str(message.job_id)
                assert dead.headers["x-death"][0]["reason"] == "rejected"
                await dead.ack()
            for delay_ms in topology.delays_ms:
                queue = await check.declare_queue(topology.delay_queue_name(delay_ms), passive=True)
                assert queue.declaration_result.message_count == 0
            main_queue = await check.declare_queue(topology.queue, passive=True)
            assert main_queue.declaration_result.message_count == 0
        finally:
            await client.delete(job_key(message.job_id))
            await store.close()
            await publisher.close()
            await worker_connection.close()
            await delete_topology(admin, topology)
            await admin.close()

    asyncio.run(scenario())


# --- Worker state transitions (Lua scripts) against real Redis ---------------


async def with_test_job(scenario, *, ttl_seconds: int = 3600) -> None:
    """Run `scenario(store, client, job_id)` against a fresh QUEUED record, then clean up.

    Called by the Lua tests below with an async scenario; always deletes the
    test key and closes the client.
    """
    client = create_redis_client(settings)
    store = JobStore(client, ttl_seconds=ttl_seconds)
    job_id = uuid4()
    try:
        await store.create(
            NewJobRecord(job_id, f"{job_id}.png", "image/png", datetime.now(timezone.utc))
        )
        await scenario(store, client, job_id)
    finally:
        await client.delete(job_key(job_id))
        await store.close()


def claim_args(token: str, lease_seconds: int = 120) -> dict:
    """Return keyword arguments for `JobStore.claim` with a given token and lease.

    Called by the Lua tests; returns a dict.
    """
    return {
        "token": token,
        "lease_seconds": lease_seconds,
        "max_attempts": 3,
        "now": datetime.now(timezone.utc),
        "exhausted_error": "exhausted",
    }


async def wait_for_lease_expiry(client, key: str, timeout: float = 5.0) -> None:
    """Wait until Redis' own clock is past the stored `lease_expires_at`.

    Called by lease tests instead of a fixed sleep: Redis runs in the Docker
    VM, whose clock can lag the Windows clock under load, so only Redis
    `TIME` reliably says whether a lease has expired. Fails the test if the
    lease has not expired within `timeout` seconds.
    """
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        expires_at = float(await client.hget(key, "lease_expires_at"))
        seconds, micros = await client.time()
        redis_now = seconds + micros / 1_000_000
        if redis_now > expires_at:
            return
        assert asyncio.get_running_loop().time() < deadline, "lease did not expire on the Redis clock"
        await asyncio.sleep(min(0.1, expires_at - redis_now + 0.02))


def test_lua_claim_busy_complete_and_duplicate(require_redis) -> None:
    """Verify claim -> BUSY for a second worker -> COMPLETED -> FINISHED on redelivery.

    Called by pytest when Redis is reachable; also checks the stored result
    JSON, cleared lease fields and refreshed TTL.
    """
    async def scenario(store: JobStore, client, job_id) -> None:
        """Walk one job through a successful attempt and a duplicate delivery.

        Called by `with_test_job`; performs the assertions.
        """
        first = await store.claim(job_id, **claim_args("worker-a"))
        assert (first.outcome, first.attempts) == (ClaimOutcome.CLAIMED, 1)
        assert (await store.claim(job_id, **claim_args("worker-b"))).outcome is ClaimOutcome.BUSY

        items = [PredictionItem(label="tabby", score=0.5)]
        now = datetime.now(timezone.utc)
        assert await store.complete(job_id, token="worker-b", predictions=items, now=now) is TransitionOutcome.LEASE_LOST
        assert await store.complete(job_id, token="worker-a", predictions=items, now=now) is TransitionOutcome.OK

        fields = await client.hgetall(job_key(job_id))
        assert fields["status"] == "COMPLETED" and fields["attempts"] == "1"
        assert json.loads(fields["result"]) == [{"label": "tabby", "score": 0.5}]
        assert "lease_token" not in fields and "lease_expires_at" not in fields
        assert 0 < await client.ttl(job_key(job_id)) <= 3600
        assert (await store.claim(job_id, **claim_args("worker-c"))).outcome is ClaimOutcome.FINISHED
        assert await store.fail(job_id, token="worker-a", error="x", now=now) is TransitionOutcome.ALREADY_FINISHED

    asyncio.run(with_test_job(scenario))


def test_lua_release_retry_and_exhaustion(require_redis) -> None:
    """Verify release -> QUEUED, re-claim, and EXHAUSTED -> FAILED after three attempts.

    Called by pytest when Redis is reachable.
    """
    async def scenario(store: JobStore, client, job_id) -> None:
        """Use up all three attempts through releases.

        Called by `with_test_job`; performs the assertions.
        """
        now = datetime.now(timezone.utc)
        for attempt in (1, 2, 3):
            claim = await store.claim(job_id, **claim_args(f"t{attempt}"))
            assert (claim.outcome, claim.attempts) == (ClaimOutcome.CLAIMED, attempt)
            assert await store.release_for_retry(job_id, token=f"t{attempt}", error="Boom", now=now) is TransitionOutcome.OK
            fields = await client.hgetall(job_key(job_id))
            assert fields["status"] == "QUEUED" and fields["last_error"] == "Boom"

        exhausted = await store.claim(job_id, **claim_args("t4"))
        fields = await client.hgetall(job_key(job_id))
        assert (exhausted.outcome, exhausted.attempts) == (ClaimOutcome.EXHAUSTED, 3)
        assert (fields["status"], fields["error"]) == ("FAILED", "exhausted")

    asyncio.run(with_test_job(scenario))


def test_lua_expired_lease_is_reclaimable(require_redis) -> None:
    """Verify a crashed worker's job can be re-claimed once its lease expires.

    Called by pytest when Redis is reachable; uses a 1-second lease and waits
    on the Redis clock (not a fixed sleep) for it to expire.
    """
    async def scenario(store: JobStore, client, job_id) -> None:
        """Claim with a short lease, wait for expiry, claim again.

        Called by `with_test_job`; performs the assertions.
        """
        assert (await store.claim(job_id, **claim_args("crashed", lease_seconds=1))).outcome is ClaimOutcome.CLAIMED
        assert (await store.claim(job_id, **claim_args("next"))).outcome is ClaimOutcome.BUSY
        await wait_for_lease_expiry(client, job_key(job_id))
        reclaimed = await store.claim(job_id, **claim_args("next"))
        assert (reclaimed.outcome, reclaimed.attempts) == (ClaimOutcome.CLAIMED, 2)
        now = datetime.now(timezone.utc)
        assert await store.fail(job_id, token="crashed", error="x", now=now) is TransitionOutcome.LEASE_LOST

    asyncio.run(with_test_job(scenario))


def test_lua_missing_record_is_never_recreated(require_redis) -> None:
    """Verify claim/complete on an expired record report MISSING and write nothing.

    Called by pytest when Redis is reachable; important because a recreated
    key would have no TTL.
    """
    async def scenario() -> None:
        """Operate on a job ID that has no record.

        Called by `asyncio.run`; performs the assertions.
        """
        client = create_redis_client(settings)
        store = JobStore(client, ttl_seconds=60)
        job_id = uuid4()
        try:
            assert (await store.claim(job_id, **claim_args("t"))).outcome is ClaimOutcome.MISSING
            items = [PredictionItem(label="tabby", score=0.5)]
            now = datetime.now(timezone.utc)
            assert await store.complete(job_id, token="t", predictions=items, now=now) is TransitionOutcome.MISSING
            assert await client.exists(job_key(job_id)) == 0
        finally:
            await store.close()

    asyncio.run(scenario())


# --- M3.3 lease renewal (Lua) against real Redis -----------------------------


def test_lua_renew_extends_only_the_lease_of_the_holder(require_redis) -> None:
    """Verify the lease holder's renewal moves the expiry forward and changes nothing else.

    Called by pytest when Redis is reachable. Claims with a 2 s lease, renews
    for 30 s, and asserts: OK (not late); the new expiry is about Redis TIME +
    30 s; status, attempts, updated_at and lease_token are unchanged; the key's
    TTL was not reset; and a competing claim is still BUSY.
    """
    async def scenario(store: JobStore, client, job_id) -> None:
        """Claim, renew, and compare the record before and after.

        Called by `with_test_job`; performs the assertions.
        """
        key = job_key(job_id)
        assert (await store.claim(job_id, **claim_args("mine", lease_seconds=2))).outcome is ClaimOutcome.CLAIMED
        await client.expire(key, 500)  # distinctive TTL so a reset to 3600 would show
        before = await client.hgetall(key)
        ttl_before = await client.ttl(key)

        result = await store.renew_lease(job_id, token="mine", lease_seconds=30)

        after = await client.hgetall(key)
        seconds, micros = await client.time()
        redis_now = seconds + micros / 1_000_000
        assert (result.outcome, result.late) == (TransitionOutcome.OK, False)
        assert 29 <= float(after["lease_expires_at"]) - redis_now <= 30
        assert float(after["lease_expires_at"]) > float(before["lease_expires_at"])
        unchanged = ("status", "attempts", "updated_at", "lease_token", "created_at")
        assert {k: after[k] for k in unchanged} == {k: before[k] for k in unchanged}
        assert set(after) == set(before)
        assert 0 <= ttl_before - await client.ttl(key) <= 1  # TTL untouched
        assert (await store.claim(job_id, **claim_args("other"))).outcome is ClaimOutcome.BUSY

    asyncio.run(with_test_job(scenario))


def test_lua_renew_refuses_wrong_token_and_queued_jobs(require_redis) -> None:
    """Verify a non-holder gets LEASE_LOST and a QUEUED job is never revived.

    Called by pytest when Redis is reachable; asserts both records unchanged.
    """
    async def scenario(store: JobStore, client, job_id) -> None:
        """Renew a QUEUED job, then a claimed job with the wrong token.

        Called by `with_test_job`; performs the assertions.
        """
        key = job_key(job_id)
        queued = await client.hgetall(key)
        result = await store.renew_lease(job_id, token="mine", lease_seconds=30)
        assert result.outcome is TransitionOutcome.LEASE_LOST
        assert await client.hgetall(key) == queued and "lease_expires_at" not in queued

        await store.claim(job_id, **claim_args("owner"))
        claimed = await client.hgetall(key)
        result = await store.renew_lease(job_id, token="intruder", lease_seconds=30)
        assert result.outcome is TransitionOutcome.LEASE_LOST
        assert await client.hgetall(key) == claimed

    asyncio.run(with_test_job(scenario))


@pytest.mark.parametrize("final", ["complete", "fail", "release"])
def test_lua_renew_after_final_transition_writes_nothing(require_redis, final: str) -> None:
    """Verify a late heartbeat after complete/fail/release cannot change the record.

    Called by pytest per transition: COMPLETED and FAILED give
    ALREADY_FINISHED, a released (QUEUED) job gives LEASE_LOST; in every case
    no `lease_expires_at` reappears and the record is identical.
    """
    async def scenario(store: JobStore, client, job_id) -> None:
        """Claim, finish with one transition, then try to renew.

        Called by `with_test_job`; performs the assertions.
        """
        key = job_key(job_id)
        now = datetime.now(timezone.utc)
        await store.claim(job_id, **claim_args("mine"))
        if final == "complete":
            await store.complete(job_id, token="mine", predictions=[PredictionItem(label="tabby", score=0.5)], now=now)
        elif final == "fail":
            await store.fail(job_id, token="mine", error="x", now=now)
        else:
            await store.release_for_retry(job_id, token="mine", error="Boom", now=now)
        finished = await client.hgetall(key)

        result = await store.renew_lease(job_id, token="mine", lease_seconds=30)

        expected = TransitionOutcome.LEASE_LOST if final == "release" else TransitionOutcome.ALREADY_FINISHED
        assert result.outcome is expected
        assert await client.hgetall(key) == finished and "lease_expires_at" not in finished

    asyncio.run(with_test_job(scenario))


def test_lua_renew_missing_record_is_not_recreated(require_redis) -> None:
    """Verify renewing an expired/unknown job reports MISSING and creates no key.

    Called by pytest when Redis is reachable; a recreated key would have no TTL.
    """
    async def scenario() -> None:
        """Renew a job ID that has no record.

        Called by `asyncio.run`; performs the assertions.
        """
        client = create_redis_client(settings)
        store = JobStore(client, ttl_seconds=60)
        job_id = uuid4()
        try:
            result = await store.renew_lease(job_id, token="mine", lease_seconds=30)
            assert result.outcome is TransitionOutcome.MISSING
            assert await client.exists(job_key(job_id)) == 0
        finally:
            await store.close()

    asyncio.run(scenario())


def test_lua_late_renewal_only_while_the_token_still_owns_the_job(require_redis) -> None:
    """Verify an expired lease is renewed (late) unless another worker took the job.

    Called by pytest when Redis is reachable; uses 1 s leases and waits on the
    Redis clock (not a fixed sleep) for them to expire. First an
    expired but unclaimed lease is renewed with `late=True` and protects the
    job again (BUSY). Then, after it expires and another worker claims the
    job, the old token gets LEASE_LOST and the new owner's lease is untouched.
    """
    async def scenario(store: JobStore, client, job_id) -> None:
        """Expire, renew late, expire again, lose the job, try to renew.

        Called by `with_test_job`; performs the assertions.
        """
        key = job_key(job_id)
        await store.claim(job_id, **claim_args("mine", lease_seconds=1))
        await wait_for_lease_expiry(client, key)

        late = await store.renew_lease(job_id, token="mine", lease_seconds=1)
        assert (late.outcome, late.late) == (TransitionOutcome.OK, True)
        assert (await store.claim(job_id, **claim_args("other"))).outcome is ClaimOutcome.BUSY

        await wait_for_lease_expiry(client, key)
        taken = await store.claim(job_id, **claim_args("other", lease_seconds=30))
        assert (taken.outcome, taken.attempts) == (ClaimOutcome.CLAIMED, 2)
        owner_lease = await client.hget(key, "lease_expires_at")

        lost = await store.renew_lease(job_id, token="mine", lease_seconds=30)
        assert lost.outcome is TransitionOutcome.LEASE_LOST
        assert await client.hget(key, "lease_token") == "other"
        assert await client.hget(key, "lease_expires_at") == owner_lease

    asyncio.run(with_test_job(scenario))


class SlowLiveInference:
    """Inference stand-in that blocks its worker thread, then predicts or raises."""

    def __init__(self, seconds: float, error: Exception | None = None) -> None:
        """Remember how long to block and what to raise afterwards (if anything).

        Called by the live heartbeat tests.
        """
        self.seconds = seconds
        self.error = error

    def predict(self, image_bytes: bytes) -> list:
        """Sleep like a slow model in a worker thread, then return or raise.

        Called by `JobProcessor` through `asyncio.to_thread`.
        """
        time.sleep(self.seconds)
        if self.error is not None:
            raise self.error
        return [SimpleNamespace(label="cat", score=0.9)]


@pytest.mark.parametrize(
    ("error", "action", "final_status"),
    [(None, Action.ACK, "COMPLETED"), (RuntimeError("flaky"), Action.DELAY, "QUEUED"),
     (InvalidImageError("bad"), Action.REJECT, "FAILED")],
    ids=["completes", "temporary-error-delayed", "permanent-error-dead-lettered"],
)
def test_live_heartbeat_keeps_lease_through_inference_longer_than_the_lease(
    require_redis, tmp_path, error: Exception | None, action: Action, final_status: str
) -> None:
    """Verify with real Redis Lua scripts that a 2 s lease survives a 4 s inference.

    Called by pytest when Redis is reachable, using a unique test job and a
    temporary image folder (no RabbitMQ queues are touched). The processor
    runs with a 2 s lease renewed every 0.5 s. Once Redis' own clock is past
    the original lease, the stored expiry has moved forward and a competing
    claim gets BUSY. After inference the job reaches its usual state with
    attempt 1, through the existing decision path: completed (ACK), released
    for a delayed retry (DELAY 5000 ms, M3.2), or FAILED for the DLQ (REJECT,
    M3.1). No lease fields remain on finished jobs.
    """
    async def scenario() -> None:
        """Run the slow job, compete for it mid-inference, and check the outcome.

        Called by `asyncio.run`; performs the assertions.
        """
        message = make_message()
        storage = LocalImageStorage(tmp_path)
        storage.save(message.job_id, "image/png", make_png_bytes())
        client = create_redis_client(settings)
        store = JobStore(client, ttl_seconds=600)
        key = job_key(message.job_id)
        try:
            await store.create(
                NewJobRecord(message.job_id, message.image_ref, "image/png", datetime.now(timezone.utc))
            )
            processor = JobProcessor(
                store=store,
                storage=storage,
                inference_service=SlowLiveInference(4.0, error),
                max_attempts=3,
                lease_seconds=2,
                renew_interval_seconds=0.5,
                max_processing_seconds=30,
            )
            task = asyncio.create_task(processor.process(message.model_dump_json().encode()))
            await asyncio.sleep(0.3)
            first_expiry = float(await client.hget(key, "lease_expires_at"))
            while True:  # wait on the Redis clock until the original 2 s lease is over
                seconds, micros = await client.time()
                redis_now = seconds + micros / 1_000_000
                if redis_now > first_expiry + 0.3:
                    break
                assert not task.done(), "inference finished before the original lease expired"
                await asyncio.sleep(0.05)

            renewed_expiry = float(await client.hget(key, "lease_expires_at"))
            assert first_expiry < redis_now < renewed_expiry  # original lease passed, renewed one valid
            competing = await store.claim(
                message.job_id, token="competitor", lease_seconds=2, max_attempts=3,
                now=datetime.now(timezone.utc), exhausted_error="x",
            )
            assert competing.outcome is ClaimOutcome.BUSY

            decision = await task
            fields = await client.hgetall(key)
            assert decision.action is action
            assert (fields["status"], fields["attempts"]) == (final_status, "1")
            assert "lease_token" not in fields and "lease_expires_at" not in fields
            if action is Action.DELAY:
                assert decision.delay_ms == 5000
        finally:
            await client.delete(key)
            await store.close()

    asyncio.run(scenario())


def test_redis_get_returns_hash_or_none(require_redis) -> None:
    """Verify `JobStore.get` returns a real record's fields and None for unknown jobs.

    Called by pytest when Redis is reachable.
    """
    async def scenario(store: JobStore, client, job_id) -> None:
        """Read the fresh record and an unknown ID.

        Called by `with_test_job`; performs the assertions.
        """
        fields = await store.get(job_id)
        assert fields["status"] == "QUEUED" and fields["job_id"] == str(job_id)
        assert await store.get(uuid4()) is None

    asyncio.run(with_test_job(scenario))
