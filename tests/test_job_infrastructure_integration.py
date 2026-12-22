"""Integration tests against the real Redis and RabbitMQ from docker-compose.yml.

Tests that need the services are skipped automatically when they are not
reachable, so the suite still passes without Docker. They use unique,
temporary keys/exchanges/queues and delete them afterwards, so the real job
queue is never touched.
"""

import asyncio
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
import time
from types import SimpleNamespace
from uuid import UUID, uuid4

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
from app.services.job_recovery import JobRecoverySweep, RecoverySettings
from app.services.job_store import (
    ClaimOutcome,
    JobRecordUnreadableError,
    JobStore,
    JobStoreError,
    NewJobRecord,
    RecoveryKind,
    RecoveryMarkOutcome,
    TransitionOutcome,
    create_redis_client,
    job_key,
)
from app.workers.inference_worker import handle_delivery
from app.services.image_preprocessing import InvalidImageError
from app.services.image_storage import LocalImageStorage
from app.workers.job_processor import Action, Decision, JobProcessor
from app.workers.maintenance import MaintenanceComponents, run_maintenance
from job_fakes import FakePublisher, make_png_bytes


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


# --- M3.4a recovery marking (real Lua, isolated test keys) --------------------

RECOVERY_FIELDS = {"recovered_at", "recovery_count"}


async def redis_now(client) -> float:
    """Return the Redis server clock (`TIME`) in epoch seconds.

    Called by recovery tests: staleness and lease expiry are judged on this
    clock, which can differ from the Windows clock, so test timestamps are
    built from it instead of from `time.time()`.
    """
    seconds, micros = await client.time()
    return seconds + micros / 1_000_000


def iso_at(epoch: float, style: str = "utc") -> str:
    """Format an instant as an ISO 8601 `updated_at` string in a given style.

    Called by recovery tests. "utc" is what the API/worker write
    (`+00:00`, microseconds); the others write the same instant as "Z"
    without microseconds, or with +05:30 / -04:00 offsets, to exercise the
    script's timestamp parser.
    """
    instant = datetime.fromtimestamp(epoch, tz=timezone.utc)
    if style == "utc":
        return instant.isoformat()
    if style == "z-seconds":
        return instant.isoformat(timespec="seconds").replace("+00:00", "Z")
    offset = {"plus-0530": timedelta(hours=5, minutes=30), "minus-0400": timedelta(hours=-4)}[style]
    return instant.astimezone(timezone(offset)).isoformat()


async def make_stale_queued(client, job_id, age_seconds: float, style: str = "utc") -> str:
    """Set a test job's `updated_at` to `age_seconds` before Redis' now; return it.

    Called by QUEUED recovery tests to simulate a job waiting that long
    without sleeping.
    """
    updated_at = iso_at(await redis_now(client) - age_seconds, style)
    await client.hset(job_key(job_id), "updated_at", updated_at)
    return updated_at


def mark_queued(store: JobStore, job_id, observed: str, threshold: float = 300, interval: float = 300):
    """Return the coroutine marking a QUEUED candidate (observed updated_at).

    Called by recovery tests.
    """
    return store.mark_for_recovery(
        job_id, kind=RecoveryKind.QUEUED, observed=observed,
        threshold_seconds=threshold, remark_interval_seconds=interval,
    )


def mark_processing(store: JobStore, job_id, token: str, grace: float = 0, interval: float = 300):
    """Return the coroutine marking a PROCESSING candidate (observed lease_token).

    Called by recovery tests.
    """
    return store.mark_for_recovery(
        job_id, kind=RecoveryKind.PROCESSING, observed=token,
        threshold_seconds=grace, remark_interval_seconds=interval,
    )


def without_recovery_fields(fields: dict) -> dict:
    """Return a hash's fields minus `recovered_at` and `recovery_count`.

    Called by recovery tests to assert that marking changed nothing else.
    """
    return {name: value for name, value in fields.items() if name not in RECOVERY_FIELDS}


@pytest.mark.parametrize("style", ["utc", "z-seconds", "plus-0530", "minus-0400"])
def test_lua_mark_stale_queued_job_writes_only_recovery_fields(require_redis, style: str) -> None:
    """Verify a QUEUED job waiting past the threshold is marked, and only marked.

    Called by pytest per `updated_at` style (all denote the same instant).
    A job 200 s old is NOT_STALE for a 300 s threshold; at 400 s it is
    MARKED with count 1, `recovered_at` taken from Redis' clock, and every
    other field (status, attempts, updated_at...) byte-identical.
    """
    async def scenario(store: JobStore, client, job_id) -> None:
        """Check a fresh-enough and a stale timestamp, then the stored fields.

        Called by `with_test_job`; performs the assertions.
        """
        key = job_key(job_id)
        young = await make_stale_queued(client, job_id, 200, style)
        assert (await mark_queued(store, job_id, young)).outcome is RecoveryMarkOutcome.NOT_STALE

        observed = await make_stale_queued(client, job_id, 400, style)
        before = await client.hgetall(key)
        result = await mark_queued(store, job_id, observed)
        marked_at_or_before = await redis_now(client)

        assert (result.outcome, result.recovery_count) == (RecoveryMarkOutcome.MARKED, 1)
        after = await client.hgetall(key)
        assert without_recovery_fields(after) == before
        assert after["recovery_count"] == "1"
        assert marked_at_or_before - 2 < float(after["recovered_at"]) <= marked_at_or_before

    asyncio.run(with_test_job(scenario))


def test_lua_mark_refuses_fresh_changed_or_unreadable_queued_jobs(require_redis) -> None:
    """Verify fresh, changed-updated_at, wrong-kind and unparseable QUEUED jobs are left alone.

    Called by pytest; the record (including no recovery fields) must be
    identical after every refused attempt.
    """
    async def scenario(store: JobStore, client, job_id) -> None:
        """Try each refused case in turn.

        Called by `with_test_job`; performs the assertions.
        """
        key = job_key(job_id)
        fresh = await client.hget(key, "updated_at")  # just created by the API path
        assert (await mark_queued(store, job_id, fresh)).outcome is RecoveryMarkOutcome.NOT_STALE

        stale_seen = await make_stale_queued(client, job_id, 900)
        await make_stale_queued(client, job_id, 800)  # e.g. a worker released it meanwhile
        assert (await mark_queued(store, job_id, stale_seen)).outcome is RecoveryMarkOutcome.STATE_CHANGED

        current = await client.hget(key, "updated_at")
        wrong_kind = await mark_processing(store, job_id, current)
        assert wrong_kind.outcome is RecoveryMarkOutcome.STATE_CHANGED

        for unreadable in ("not-a-time", "2026-12-22T10:00:00"):  # the second has no UTC offset
            await client.hset(key, "updated_at", unreadable)
            result = await mark_queued(store, job_id, unreadable, threshold=0)
            assert result.outcome is RecoveryMarkOutcome.INVALID_RECORD

        assert not RECOVERY_FIELDS & set(await client.hgetall(key))

    asyncio.run(with_test_job(scenario))


def test_lua_mark_expired_processing_job_after_the_grace_period(require_redis) -> None:
    """Verify an expired lease is marked only once it is older than the grace period.

    Called by pytest; uses a 1 s lease and waits on the Redis clock. Just
    after expiry a 3600 s grace still gives LEASE_ACTIVE; grace 0 marks it.
    Status, attempts, token, lease expiry and updated_at stay identical.
    """
    async def scenario(store: JobStore, client, job_id) -> None:
        """Claim with a short lease, let it expire, then try both graces.

        Called by `with_test_job`; performs the assertions.
        """
        key = job_key(job_id)
        await store.claim(job_id, **claim_args("crashed-worker", lease_seconds=1))
        await wait_for_lease_expiry(client, key)

        within_grace = await mark_processing(store, job_id, "crashed-worker", grace=3600)
        assert within_grace.outcome is RecoveryMarkOutcome.LEASE_ACTIVE

        before = await client.hgetall(key)
        result = await mark_processing(store, job_id, "crashed-worker", grace=0)
        after = await client.hgetall(key)

        assert (result.outcome, result.recovery_count) == (RecoveryMarkOutcome.MARKED, 1)
        assert without_recovery_fields(after) == before
        assert (after["status"], after["attempts"], after["lease_token"]) == ("PROCESSING", "1", "crashed-worker")

    asyncio.run(with_test_job(scenario))


def test_lua_mark_refuses_live_lease_other_token_and_finished_jobs(require_redis) -> None:
    """Verify a valid lease, another worker's token, COMPLETED and FAILED are never marked.

    Called by pytest; each refused attempt must leave the record unchanged.
    """
    async def scenario(store: JobStore, client, job_id) -> None:
        """Walk the job through PROCESSING, COMPLETED and FAILED, trying to mark each.

        Called by `with_test_job`; performs the assertions.
        """
        key = job_key(job_id)
        await store.claim(job_id, **claim_args("live-worker", lease_seconds=30))
        before = await client.hgetall(key)
        assert (await mark_processing(store, job_id, "live-worker")).outcome is RecoveryMarkOutcome.LEASE_ACTIVE
        assert (await mark_processing(store, job_id, "old-token")).outcome is RecoveryMarkOutcome.STATE_CHANGED
        assert await client.hgetall(key) == before

        now = datetime.now(timezone.utc)
        await store.complete(job_id, token="live-worker", predictions=[], now=now)
        completed = await client.hgetall(key)
        updated_at = completed["updated_at"]
        assert (await mark_processing(store, job_id, "live-worker")).outcome is RecoveryMarkOutcome.FINISHED
        assert (await mark_queued(store, job_id, updated_at, threshold=0)).outcome is RecoveryMarkOutcome.FINISHED
        assert await client.hgetall(key) == completed

        await client.hset(key, "status", "FAILED")
        failed = await client.hgetall(key)
        assert (await mark_queued(store, job_id, updated_at, threshold=0)).outcome is RecoveryMarkOutcome.FINISHED
        assert await client.hgetall(key) == failed

    asyncio.run(with_test_job(scenario))


def test_lua_mark_missing_record_is_not_recreated(require_redis) -> None:
    """Verify marking an unknown/expired job reports MISSING and creates no key.

    Called by pytest when Redis is reachable.
    """
    async def scenario() -> None:
        """Mark a job ID that has no record, as both kinds.

        Called by `asyncio.run`; performs the assertions.
        """
        client = create_redis_client(settings)
        store = JobStore(client, ttl_seconds=60)
        job_id = uuid4()
        try:
            assert (await mark_queued(store, job_id, "x", threshold=0)).outcome is RecoveryMarkOutcome.MISSING
            assert (await mark_processing(store, job_id, "t")).outcome is RecoveryMarkOutcome.MISSING
            assert await client.exists(job_key(job_id)) == 0
        finally:
            await store.close()

    asyncio.run(scenario())


def test_lua_concurrent_marks_succeed_exactly_once(require_redis) -> None:
    """Verify that of ten simultaneous marks on separate connections exactly one wins.

    Called by pytest; models several sweeps (or sweep instances) racing for
    the same stale job. No lock is used: the script's atomic check-and-write
    alone must let one through and report RECENTLY_RECOVERED to the rest.
    """
    async def scenario(store: JobStore, client, job_id) -> None:
        """Race ten stores (own clients) against one stale QUEUED job.

        Called by `with_test_job`; performs the assertions.
        """
        observed = await make_stale_queued(client, job_id, 600)
        racers = [JobStore(create_redis_client(settings), ttl_seconds=3600) for _ in range(10)]
        try:
            results = await asyncio.gather(*(mark_queued(racer, job_id, observed) for racer in racers))
        finally:
            for racer in racers:
                await racer.close()

        outcomes = sorted(result.outcome.value for result in results)
        assert outcomes == ["MARKED"] + ["RECENTLY_RECOVERED"] * 9
        assert await client.hget(job_key(job_id), "recovery_count") == "1"

    asyncio.run(with_test_job(scenario))


@pytest.mark.parametrize("kind", [RecoveryKind.QUEUED, RecoveryKind.PROCESSING])
def test_lua_recovery_marker_blocks_an_immediate_second_mark(require_redis, kind: RecoveryKind) -> None:
    """Verify a fresh `recovered_at` prevents re-marking until the interval has passed.

    Called by pytest for both kinds. The second mark with a 300 s interval
    is RECENTLY_RECOVERED and writes nothing; with interval 0 (as if the
    interval had passed) the job is marked again and the count reaches 2.
    """
    async def scenario(store: JobStore, client, job_id) -> None:
        """Mark, retry immediately, then retry with no interval.

        Called by `with_test_job`; performs the assertions.
        """
        key = job_key(job_id)
        if kind is RecoveryKind.QUEUED:
            observed = await make_stale_queued(client, job_id, 600)
            attempt = lambda interval: mark_queued(store, job_id, observed, interval=interval)  # noqa: E731
        else:
            await store.claim(job_id, **claim_args("crashed-worker", lease_seconds=1))
            await wait_for_lease_expiry(client, key)
            attempt = lambda interval: mark_processing(store, job_id, "crashed-worker", interval=interval)  # noqa: E731

        assert (await attempt(300)).outcome is RecoveryMarkOutcome.MARKED
        after_first = await client.hgetall(key)
        second = await attempt(300)
        assert (second.outcome, second.recovery_count) == (RecoveryMarkOutcome.RECENTLY_RECOVERED, 1)
        assert await client.hgetall(key) == after_first

        third = await attempt(0)
        assert (third.outcome, third.recovery_count) == (RecoveryMarkOutcome.MARKED, 2)

    asyncio.run(with_test_job(scenario))


def test_lua_mark_extends_but_never_shortens_the_ttl(require_redis) -> None:
    """Verify marking raises a short TTL to the store TTL and leaves longer/no TTLs alone.

    Called by pytest with a 3600 s store TTL: a 100 s TTL becomes about
    3600 s, a 7200 s TTL stays about 7200 s, and a key without TTL keeps none.
    """
    async def scenario(store: JobStore, client, job_id) -> None:
        """Mark three times (interval 0) under different starting TTLs.

        Called by `with_test_job`; performs the assertions.
        """
        key = job_key(job_id)
        observed = await make_stale_queued(client, job_id, 600)

        await client.expire(key, 100)
        assert (await mark_queued(store, job_id, observed, interval=0)).outcome is RecoveryMarkOutcome.MARKED
        assert 3590 <= await client.ttl(key) <= 3600

        await client.expire(key, 7200)
        assert (await mark_queued(store, job_id, observed, interval=0)).outcome is RecoveryMarkOutcome.MARKED
        assert 7190 <= await client.ttl(key) <= 7200

        await client.persist(key)
        assert (await mark_queued(store, job_id, observed, interval=0)).outcome is RecoveryMarkOutcome.MARKED
        assert await client.ttl(key) == -1

    asyncio.run(with_test_job(scenario))


# --- M3.4b recovery sweep (real Redis/Lua; keys isolated by a random prefix) ----


def prefixed_job_ids(count: int) -> tuple[str, list[UUID]]:
    """Return a random 8-hex prefix and `count` job IDs starting with it.

    Called by live sweep tests: scanning `job:<prefix>*` sees only these
    test records, never real jobs in the development Redis.
    """
    prefix = uuid4().hex[:8]
    return prefix, [UUID(prefix + str(uuid4())[8:]) for _ in range(count)]


async def create_test_record(store: JobStore, job_id: UUID) -> None:
    """Create a QUEUED record exactly as the API does (image ref matching the job).

    Called by live sweep tests.
    """
    await store.create(NewJobRecord(job_id, f"{job_id}.png", "image/png", datetime.now(timezone.utc)))


def test_live_scan_pages_through_matching_job_keys_and_reads_only_needed_fields(require_redis) -> None:
    """Verify SCAN (COUNT 1, many pages) finds every prefixed job and the HMGET read is safe.

    Called by pytest when Redis is reachable. A non-UUID key under the
    prefix is skipped, a missing job reads as None, a non-hash key raises
    `JobRecordUnreadableError`, and the read never includes `result`.
    """
    async def scenario() -> None:
        """Create five records plus two odd keys, scan, read, clean up.

        Called by `asyncio.run`; performs the assertions.
        """
        client = create_redis_client(settings)
        store = JobStore(client, ttl_seconds=60)
        prefix, job_ids = prefixed_job_ids(5)
        odd_key, string_id = f"job:{prefix}-not-a-uuid", UUID(prefix + str(uuid4())[8:])
        try:
            for job_id in job_ids:
                await create_test_record(store, job_id)
            await client.hset(job_key(job_ids[0]), "result", "[1, 2, 3]")
            await client.set(odd_key, "x", ex=60)
            await client.set(job_key(string_id), "not a hash", ex=60)

            found, cursor, pages = [], 0, 0
            while True:
                cursor, page = await store.scan_job_ids(cursor, count=1, match=f"job:{prefix}*")
                found.extend(page)
                pages += 1
                if cursor == 0:
                    break
            assert set(found) == {*job_ids, string_id} and pages > 1

            fields = await store.get_recovery_fields(job_ids[0])
            assert fields["status"] == "QUEUED" and "result" not in fields
            assert await store.get_recovery_fields(uuid4()) is None
            with pytest.raises(JobRecordUnreadableError):
                await store.get_recovery_fields(string_id)
        finally:
            await client.delete(odd_key, job_key(string_id), *(job_key(job_id) for job_id in job_ids))
            await store.close()

    asyncio.run(scenario())


def test_live_sweep_republishes_only_stuck_jobs_once(require_redis) -> None:
    """Verify a real-Redis sweep republishes a stale QUEUED and an expired PROCESSING job only.

    Called by pytest when Redis is reachable; uses a recording fake
    publisher. A fresh QUEUED job, a live lease and a COMPLETED job are left
    alone; the stuck jobs keep status, attempts and lease; an immediate
    second sweep publishes nothing (RECENTLY_RECOVERED).
    """
    async def scenario() -> None:
        """Build five prefixed jobs in different states and sweep twice.

        Called by `asyncio.run`; performs the assertions.
        """
        client = create_redis_client(settings)
        store = JobStore(client, ttl_seconds=3600)
        prefix, (stale, fresh, crashed, live, done) = prefixed_job_ids(5)
        try:
            for job_id in (stale, fresh, crashed, live, done):
                await create_test_record(store, job_id)
            await make_stale_queued(client, stale, 400)
            await store.claim(crashed, **claim_args("crashed-worker", lease_seconds=1))
            await store.claim(live, **claim_args("live-worker", lease_seconds=30))
            await store.claim(done, **claim_args("done-worker", lease_seconds=30))
            await store.complete(done, token="done-worker", predictions=[], now=datetime.now(timezone.utc))
            await wait_for_lease_expiry(client, job_key(crashed))
            crashed_before = await client.hgetall(job_key(crashed))

            publisher = FakePublisher()
            sweep = JobRecoverySweep(store=store, publisher=publisher, settings=RecoverySettings(
                processing_grace_seconds=0, scan_count=2, scan_match=f"job:{prefix}*"))
            report = await sweep.sweep()

            assert sorted(str(message.job_id) for message in publisher.attempts) == sorted([str(stale), str(crashed)])
            assert (report.marked, report.published, report.stopped_early) == (2, 2, None)
            assert report.skipped == {"NOT_STALE": 1, "LEASE_ACTIVE": 1, "finished": 1}
            assert without_recovery_fields(await client.hgetall(job_key(crashed))) == crashed_before
            assert await client.hget(job_key(stale), "status") == "QUEUED"

            again = await sweep.sweep()
            assert again.published == 0 and again.skipped["RECENTLY_RECOVERED"] == 2
        finally:
            await client.delete(*(job_key(job_id) for job_id in (stale, fresh, crashed, live, done)))
            await store.close()

    asyncio.run(scenario())


def test_live_sweep_publishes_through_the_real_job_publisher(require_redis, require_rabbitmq) -> None:
    """Verify the republished message is the confirmed, persistent original, in an isolated queue.

    Called by pytest when Redis and RabbitMQ are reachable. The sweep uses
    the existing `JobPublisher` (confirms, mandatory, persistent) on a
    test-only topology; the queued message must carry the job ID as
    `message_id` and the same JSON body the API would have published.
    """
    async def scenario() -> None:
        """Make one stuck job, sweep with a real publisher, read the queue, clean up.

        Called by `asyncio.run`; performs the assertions.
        """
        client = create_redis_client(settings)
        store = JobStore(client, ttl_seconds=3600)
        prefix, (job_id,) = prefixed_job_ids(1)
        topology = make_topology(uuid4().hex[:8])
        publisher = make_publisher(topology)
        admin = await aio_pika.connect(**rabbitmq_options())
        try:
            await create_test_record(store, job_id)
            record = await client.hgetall(job_key(job_id))
            await make_stale_queued(client, job_id, 400)
            sweep = JobRecoverySweep(store=store, publisher=publisher,
                                     settings=RecoverySettings(scan_match=f"job:{prefix}*"))

            report = await sweep.sweep()
            assert (report.marked, report.published) == (1, 1)

            channel = await admin.channel()
            queue = await channel.declare_queue(topology.queue, passive=True)
            delivered = await queue.get(timeout=5)
            await delivered.ack()
            expected = JobMessage(job_id=job_id, image_ref=record["image_ref"],
                                  content_type=record["content_type"], submitted_at=record["created_at"])
            assert JobMessage.model_validate_json(delivered.body) == expected
            assert delivered.message_id == str(job_id)
            assert delivered.delivery_mode == aio_pika.DeliveryMode.PERSISTENT
            assert await queue.get(fail=False) is None
        finally:
            await publisher.close()
            await delete_topology(admin, topology)
            await admin.close()
            await client.delete(job_key(job_id))
            await store.close()

    asyncio.run(scenario())


# --- M3.4c maintenance process (real Redis/RabbitMQ, isolated keys and queues) ----


def stop_after_first_wait(stop: asyncio.Event):
    """Return a wait function that ends the maintenance loop after its first sweep.

    Called by live maintenance tests in place of the real interval wait.
    """
    async def wait(_stop: asyncio.Event, _timeout: float) -> None:
        """Request shutdown instead of waiting for the interval."""
        stop.set()

    return wait


async def make_stuck_jobs(store: JobStore, client, job_ids) -> None:
    """Create QUEUED records for `job_ids` that have waited 400 s on the Redis clock.

    Called by live maintenance tests.
    """
    for job_id in job_ids:
        await create_test_record(store, job_id)
        await make_stale_queued(client, job_id, 400)


def test_live_maintenance_loop_republishes_through_a_real_publisher_and_closes_it(
    require_redis, require_rabbitmq
) -> None:
    """Verify one maintenance run recovers a stuck job into an isolated queue and closes its clients.

    Called by pytest when Redis and RabbitMQ are reachable. The components
    are built like `create_maintenance` (real `JobStore`, real
    `JobPublisher`), only on a test topology and a prefixed key pattern.
    """
    async def scenario() -> None:
        """Run maintenance once, read the test queue, clean up.

        Called by `asyncio.run`; performs the assertions.
        """
        client = create_redis_client(settings)
        prefix, (job_id,) = prefixed_job_ids(1)
        topology = make_topology(uuid4().hex[:8])
        admin = await aio_pika.connect(**rabbitmq_options())
        store = JobStore(create_redis_client(settings), ttl_seconds=3600)
        publisher = make_publisher(topology)
        try:
            await make_stuck_jobs(store, client, [job_id])
            owned = MaintenanceComponents(
                sweep=JobRecoverySweep(store=store, publisher=publisher,
                                       settings=RecoverySettings(scan_match=f"job:{prefix}*")),
                store=store, publisher=publisher,
            )
            stop = asyncio.Event()
            sweeps = await run_maintenance(settings, stop=stop, components_factory=lambda _c: owned,
                                           wait=stop_after_first_wait(stop))

            assert sweeps == 1 and publisher._connection is None
            channel = await admin.channel()
            queue = await channel.declare_queue(topology.queue, passive=True)
            delivered = await queue.get(timeout=5)
            await delivered.ack()
            assert delivered.message_id == str(job_id)
            assert await client.hget(job_key(job_id), "recovery_count") == "1"
            assert await client.hget(job_key(job_id), "status") == "QUEUED"
        finally:
            await delete_topology(admin, topology)
            await admin.close()
            await client.delete(job_key(job_id))
            await client.aclose()

    asyncio.run(scenario())


def test_live_concurrent_maintenance_instances_republish_each_job_once(require_redis) -> None:
    """Verify three maintenance loops racing over 20 stuck jobs publish each exactly once.

    Called by pytest when Redis is reachable. No leader lock exists: the
    atomic Lua mark alone decides. Each instance has its own Redis client
    and a recording publisher; together they must publish 20 distinct jobs,
    and every record ends with recovery_count 1.
    """
    async def scenario() -> None:
        """Start three loops at once over the same prefixed jobs.

        Called by `asyncio.run`; performs the assertions.
        """
        client = create_redis_client(settings)
        setup_store = JobStore(client, ttl_seconds=3600)
        prefix, job_ids = prefixed_job_ids(20)
        publishers = [FakePublisher() for _ in range(3)]
        try:
            await make_stuck_jobs(setup_store, client, job_ids)

            async def instance(publisher: FakePublisher) -> int:
                """Run one maintenance instance for a single sweep."""
                store = JobStore(create_redis_client(settings), ttl_seconds=3600)
                owned = MaintenanceComponents(
                    sweep=JobRecoverySweep(store=store, publisher=publisher, settings=RecoverySettings(
                        scan_count=3, scan_match=f"job:{prefix}*")),
                    store=store, publisher=publisher,
                )
                stop = asyncio.Event()
                return await run_maintenance(settings, stop=stop, components_factory=lambda _c: owned,
                                             wait=stop_after_first_wait(stop))

            assert await asyncio.gather(*(instance(p) for p in publishers)) == [1, 1, 1]

            published = [message.job_id for p in publishers for message in p.attempts]
            assert len(published) == 20 and set(published) == set(job_ids)
            for job_id in job_ids:
                assert await client.hget(job_key(job_id), "recovery_count") == "1"
            assert all(p.closed for p in publishers)
        finally:
            await client.delete(*(job_key(job_id) for job_id in job_ids))
            await setup_store.close()

    asyncio.run(scenario())


def test_live_rabbitmq_outage_keeps_the_job_and_marker_and_the_loop_alive(require_redis) -> None:
    """Verify a real `JobPublisher` that cannot reach RabbitMQ leaves the job QUEUED with its marker.

    Called by pytest when Redis is reachable; the publisher points at a
    closed port, so `JobPublishFailedError` is raised for real. Two sweeps
    run: the first marks and fails to publish (sweep stopped early), the
    second sees RECENTLY_RECOVERED; status and attempts never change.
    """
    async def scenario() -> None:
        """Run two sweeps against a dead broker port.

        Called by `asyncio.run`; performs the assertions.
        """
        client = create_redis_client(settings)
        prefix, (job_id,) = prefixed_job_ids(1)
        store = JobStore(create_redis_client(settings), ttl_seconds=3600)
        publisher = make_publisher(make_topology(uuid4().hex[:8]), port=1)
        reports = []
        try:
            await make_stuck_jobs(store, client, [job_id])
            before = await client.hgetall(job_key(job_id))
            inner = JobRecoverySweep(store=store, publisher=publisher,
                                     settings=RecoverySettings(scan_match=f"job:{prefix}*"))

            class Recording:
                """Keep each report of the real sweep."""

                settings = inner.settings

                async def sweep(self):
                    """Run the real sweep and keep its report."""
                    reports.append(await inner.sweep())
                    return reports[-1]

            stop, calls = asyncio.Event(), {"n": 0}

            async def wait(_stop, _timeout):
                """Stop after the second sweep."""
                calls["n"] += 1
                if calls["n"] == 2:
                    stop.set()

            owned = MaintenanceComponents(sweep=Recording(), store=store, publisher=publisher)
            assert await run_maintenance(settings, stop=stop, components_factory=lambda _c: owned, wait=wait) == 2

            assert [(r.marked, r.publish_failures, r.stopped_early) for r in reports] == [
                (1, 1, "publish failed"), (0, 0, None)]
            assert reports[1].skipped == {"RECENTLY_RECOVERED": 1}
            after = await client.hgetall(job_key(job_id))
            assert without_recovery_fields(after) == before and after["recovery_count"] == "1"
        finally:
            await client.delete(job_key(job_id))
            await client.aclose()

    asyncio.run(scenario())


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
