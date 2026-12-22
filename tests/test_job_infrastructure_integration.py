"""Integration tests against the real Redis and RabbitMQ from docker-compose.yml.

Tests that need the services are skipped automatically when they are not
reachable, so the suite still passes without Docker. They use unique,
temporary keys/exchanges/queues and delete them afterwards, so the real job
queue is never touched.
"""

import asyncio
from datetime import datetime, timezone
import json
from uuid import uuid4

import aio_pika
import pytest

from app.core.config import settings
from app.schemas.job import JobMessage
from app.schemas.prediction import PredictionItem
from app.services.job_queue import (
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


def make_topology(suffix: str, dead_letter_max_length: int = 10000) -> JobTopology:
    """Build a unique, test-only topology (main + dead-letter path).

    Called by RabbitMQ tests with a random suffix and an optional DLQ cap;
    returns names that never collide with the real `ml.jobs` objects.
    """
    return JobTopology(
        exchange=f"ml.jobs.test.{suffix}",
        queue=f"ml.jobs.test.{suffix}",
        routing_key="test",
        dead_letter_exchange=f"ml.jobs.test.{suffix}.dlx",
        dead_letter_queue=f"ml.jobs.test.{suffix}.dead",
        dead_letter_routing_key="test.dead",
        dead_letter_max_length=dead_letter_max_length,
    )


async def delete_topology(connection, topology: JobTopology) -> None:
    """Remove every queue and exchange of a test topology.

    Called in `finally` blocks of RabbitMQ tests with an open admin
    connection; uses a fresh channel because a failed test may have closed one.
    """
    channel = await connection.channel()
    for queue_name in (topology.queue, topology.dead_letter_queue):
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

    Called by pytest when Redis is reachable; uses a 1-second lease.
    """
    async def scenario(store: JobStore, client, job_id) -> None:
        """Claim with a short lease, wait for expiry, claim again.

        Called by `with_test_job`; performs the assertions.
        """
        assert (await store.claim(job_id, **claim_args("crashed", lease_seconds=1))).outcome is ClaimOutcome.CLAIMED
        assert (await store.claim(job_id, **claim_args("next"))).outcome is ClaimOutcome.BUSY
        await asyncio.sleep(1.2)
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
