"""Live end-to-end tests of the remote inference pipeline (M4.5d3).

A job travels the real path: RabbitMQ delivery -> the real `consume()` loop
-> `JobProcessor` with `RemoteClassifier` -> `WorkerSelector` reading the
real Redis `WorkerRegistry` -> `InferenceClient` -> a real in-process gRPC
inference worker (`InferenceGrpcServicer` + `DynamicBatcher`) -> result in
Redis -> ACK. Only the model is fake: the batcher's predictor returns fixed
predictions, so no weights are loaded. The M4.5e tests at the end run the
same path through the real scheduler: `run_scheduler` with the components
built by the production `create_scheduler` factory (only the registry key
prefix is a test value). The four M3 tests at the end cover a worker that
dies during an active call (failover inside the same attempt, its late
result ignored), a consumer that crashes holding a job (redelivery to a
second consumer, which reclaims it after the lease), and dead-lettering of
a malformed message and of a job whose image is missing.

Isolation (nothing real is touched):

- Redis DB 15 (not the development DB). Job keys are random UUIDs and
  registry keys share a unique prefix; every test deletes exactly its own
  keys. Nothing is ever flushed.
- A unique RabbitMQ topology per test (main, dead-letter and delay queues
  named `ml.jobs.test.pipeline.<hex>...`), deleted afterwards.
- Images in pytest's temporary folder.

Every gRPC object lives on ONE shared event loop for the whole module
(`shared_event_loop`), because with grpcio 1.86.1 on Windows many
short-lived loops that create and release `grpc.aio` objects eventually
kill gRPC's poller thread. Tests skip when Redis or RabbitMQ is unreachable.
"""

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
import faulthandler
import json
import logging
from pathlib import Path
import sys
import threading
import time
from uuid import UUID, uuid4

import aio_pika
import pytest
from _pytest.faulthandler import fault_handler_stderr_fd_key

from fastapi.testclient import TestClient

import app.main as main_module
from app.core.clock import utc_now
from app.core.config import Settings, settings
from app.models.image_classification_model import BatchItemResult, ClassPrediction
from app.schemas.job import JobMessage
from app.schemas.prediction import PredictionItem
from app.services.image_storage import LocalImageStorage
from app.services.job_queue import JobPublisher, JobTopology, declare_job_topology
from app.services.job_service import JobService
from app.services.inference_client import DEFAULT_TIMEOUT_SECONDS
from app.services.job_store import JobStore, TransitionOutcome, create_redis_client, job_key
from app.services.remote_classifier import DEFAULT_MAX_WORKER_TRIES, InferenceClientPool, RemoteClassifier
from app.services.worker_registry import RegistrySettings, WorkerHealth, WorkerRegistry
from app.services.worker_selector import SelectorSettings, WorkerSelector
from app.workers.batcher import BatcherSettings
from app.workers.inference_server import (
    GrpcServerSettings,
    RunningWorkerServer,
    start_worker_server,
    stop_worker_server,
)
from app.workers import job_consumer
from app.workers.inference_worker import consume
from app.workers.worker_heartbeat import HeartbeatSenderSettings, create_heartbeat_sender
from app.workers.job_processor import ERROR_IMAGE_MISSING, JobProcessor
from app.workers.scheduler import SchedulerComponents, create_scheduler, run_scheduler
from app.workers.worker_manager import ManagerServerSettings, start_worker_manager, stop_worker_manager
from job_fakes import make_png_bytes

logger = logging.getLogger(__name__)

TEST_REDIS_DB = 15
SHORT_DELAYS_MS = (300, 900)  # retry delays: attempt 1, attempt 2+
NO_WORKER_DELAY_MS = 300  # "no worker" / BUSY delay; must be one of the declared delay queues
WAIT_TIMEOUT_SECONDS = 15.0
POLL_SECONDS = 0.05
WORKER_CAPACITY = 16
# The test's own Redis reads and cleanup wait longer than the pipeline's 2 s, so a
# short Redis stall cannot leak keys or fail an inspection. Pipeline clients keep 2 s.
INSPECTION_REDIS_TIMEOUT_SECONDS = 10
HANG_DUMP_SECONDS = 60  # dump every thread's stack if one test (or loop close) runs longer


# --- Hang diagnostics ------------------------------------------------------------


def _hang_dump_file(config: pytest.Config):
    """Return where a hang dump should be written: pytest's saved copy of the real stderr.

    Called by the two dump timers below. pytest's faulthandler plugin keeps a
    duplicate of the terminal's stderr descriptor (fd 2 itself is captured,
    and captured output is never shown for a run that hangs); fall back to
    `sys.__stderr__` if the plugin is disabled.
    """
    return config.stash.get(fault_handler_stderr_fd_key, None) or sys.__stderr__


@pytest.fixture(autouse=True)
def dump_stacks_if_hung(request):
    """Print all thread stacks if a test in this module runs over 60 s; cancel the timer afterwards.

    Used automatically for every test here. It only prints (`exit=False`):
    the test keeps running, so a hang still fails or times out as before and
    an exception is never hidden. pytest's own `faulthandler_timeout` is not
    configured in this project, so this is the only timer.
    """
    faulthandler.dump_traceback_later(HANG_DUMP_SECONDS, exit=False, file=_hang_dump_file(request.config))
    try:
        yield
    finally:
        faulthandler.cancel_dump_traceback_later()


# --- One event loop for the module -------------------------------------------

_RUNNER: asyncio.Runner | None = None


@pytest.fixture(scope="module", autouse=True)
def shared_event_loop(request):
    """Give every test in this module the same event loop (see the module docstring).

    Used automatically by pytest for this module; closes the loop at the end,
    under its own 60 s stack-dump timer because closing it shuts down gRPC.
    """
    global _RUNNER
    _RUNNER = asyncio.Runner()
    try:
        yield
    finally:
        faulthandler.dump_traceback_later(HANG_DUMP_SECONDS, exit=False, file=_hang_dump_file(request.config))
        try:
            _RUNNER.close()
        finally:
            faulthandler.cancel_dump_traceback_later()
            _RUNNER = None


def run_in_loop(coro):
    """Run `coro` to completion on the module's shared event loop and return its result.

    Called by tests in place of `asyncio.run`; exceptions propagate unchanged.
    """
    assert _RUNNER is not None, "shared_event_loop fixture is not active"
    return _RUNNER.run(coro)


# --- Service availability ----------------------------------------------------


def isolated_settings() -> Settings:
    """Return the application settings pointed at Redis DB 15 (everything else unchanged).

    Called by the availability check and `pipeline_settings`.
    """
    return replace(settings, redis_db=TEST_REDIS_DB)


def inspection_redis_client(config: Settings):
    """Create a Redis client for the test's own reads and cleanup only, with a 10 s socket timeout.

    Called by the availability check, `PipelineEnv` (inspection and key
    deletion) and the after-cleanup leftover checks. Same factory and DB as
    the pipeline, only the timeout differs. Never passed to `JobStore`,
    `WorkerRegistry`, `WorkerSelector`, `JobProcessor` or any app service,
    which keep the production timeout. The caller must close it.
    """
    return create_redis_client(replace(config, redis_timeout_seconds=INSPECTION_REDIS_TIMEOUT_SECONDS))


def assert_production_redis_timeout(client) -> None:
    """Fail unless a pipeline Redis client uses the unchanged production timeout (2 s by default).

    Called by the tests on the clients inside `JobStore` and `WorkerRegistry`,
    to prove the 10 s inspection timeout never leaked into the pipeline.
    """
    kwargs = client.connection_pool.connection_kwargs
    assert kwargs["socket_timeout"] == settings.redis_timeout_seconds == 2
    assert kwargs["socket_connect_timeout"] == settings.redis_timeout_seconds


def rabbitmq_options(config: Settings) -> dict:
    """Return `aio_pika.connect` keyword arguments for the configured RabbitMQ."""
    return {
        "host": config.rabbitmq_host,
        "port": config.rabbitmq_port,
        "virtualhost": config.rabbitmq_vhost,
        "login": config.rabbitmq_user,
        "password": config.rabbitmq_password,
    }


async def services_unavailable_reason() -> str | None:
    """Return why the live tests cannot run (Redis DB 15 or RabbitMQ unreachable), or None.

    Called by the `require_services` fixture. Only PINGs Redis and opens and
    closes one RabbitMQ connection; writes nothing.
    """
    config = isolated_settings()
    client = inspection_redis_client(config)  # a short stall must not turn into a silent skip
    try:
        await client.ping()
    except Exception as exc:
        return f"Redis DB {TEST_REDIS_DB} is not reachable ({type(exc).__name__}); start it with `docker compose up -d`."
    finally:
        await client.aclose()
    try:
        connection = await aio_pika.connect(**rabbitmq_options(config), timeout=3)
    except Exception as exc:
        return f"RabbitMQ is not reachable ({type(exc).__name__}); start it with `docker compose up -d`."
    await connection.close()
    return None


@pytest.fixture
def require_services() -> None:
    """Skip the test when Redis DB 15 or RabbitMQ is not reachable.

    Called by pytest before each live test; returns nothing or skips.
    """
    reason = run_in_loop(services_unavailable_reason())
    if reason is not None:
        pytest.skip(reason)


# --- Fake model behind the real batcher --------------------------------------


class FakeBatchPredictor:
    """Stand-in for `InferenceService.predict_batch`: fixed predictions per image, optional failures.

    `label` identifies the worker in its answers; `fail_batches` makes that
    many whole batches raise (the servicer reports INTERNAL). Counts images.
    """

    def __init__(self, label: str, *, fail_batches: int = 0) -> None:
        """Store the label and how many batches must fail.

        Called by tests when starting a worker.
        """
        self.label = label
        self.fail_batches = fail_batches
        self.batches: list[int] = []

    def predict_batch(self, images: list[bytes]) -> list[BatchItemResult]:
        """Return two predictions per image, or raise for the next scripted failing batch.

        Called by `DynamicBatcher` in a worker thread with the batch's images.
        """
        self.batches.append(len(images))
        if self.fail_batches > 0:
            self.fail_batches -= 1
            raise RuntimeError("scripted batch failure")
        return [
            BatchItemResult(
                predictions=[
                    ClassPrediction(class_id=1, label=self.label, score=0.75),
                    ClassPrediction(class_id=2, label="runner-up", score=0.25),
                ]
            )
            for _ in images
        ]


# --- Pipeline environment ------------------------------------------------------


def pipeline_settings(suffix: str, image_dir: Path) -> Settings:
    """Return settings for one isolated pipeline: DB 15, a unique topology and short delays.

    Called by `PipelineEnv`. `consume()` and `JobTopology.from_settings` read
    the topology from these fields, so the real loop runs against test
    queues only. Delay queues: 300 ms and 900 ms (the "no worker" delay is 300 ms).
    """
    base = f"ml.jobs.test.pipeline.{suffix}"
    return replace(
        isolated_settings(),
        image_storage_dir=image_dir,
        job_exchange=base,
        job_queue=base,
        job_routing_key="test",
        job_dead_letter_exchange=f"{base}.dlx",
        job_dead_letter_queue=f"{base}.dead",
        job_dead_letter_routing_key="test.dead",
        job_delay_queue_prefix=f"{base}.delay",
        job_retry_delays_ms=SHORT_DELAYS_MS,
        job_busy_delay_ms=NO_WORKER_DELAY_MS,
    )


async def wait_until(condition: Callable[[], Awaitable[bool]], what: str, timeout: float = WAIT_TIMEOUT_SECONDS) -> None:
    """Poll `condition` every 50 ms until it returns True; fail after `timeout` seconds.

    Called by tests to wait for asynchronous effects with an explicit
    deadline (never a fixed sleep); `what` names the condition in the failure.
    """
    deadline = time.monotonic() + timeout
    while True:
        if await condition():
            return
        if time.monotonic() >= deadline:
            raise AssertionError(f"Timed out after {timeout:.0f} s waiting for: {what}")
        await asyncio.sleep(POLL_SECONDS)


@dataclass
class QueueCounts:
    """Ready-message counts of a test topology's queues."""

    main: int
    dead: int
    delays: dict[int, int]


class PipelineEnv:
    """Everything one live pipeline test needs, with failure-safe cleanup.

    Use as `async with PipelineEnv(tmp_path) as env:`. Builds the isolated
    settings, the Redis job store, a registry under a unique key prefix, the
    selector, the client pool, the `RemoteClassifier` and the `JobProcessor`.
    Workers and the consumer are started by tests through its methods. On
    exit every cleanup step runs even if another fails; cleanup errors are
    logged and only raised when the test itself passed, so they never hide
    the test's own failure.
    """

    def __init__(self, tmp_path: Path) -> None:
        """Choose the unique names; nothing connects until `__aenter__`.

        Called by tests with pytest's temporary folder.
        """
        self.suffix = uuid4().hex
        self.image_dir = tmp_path / "images"
        self.image_dir.mkdir()
        self.config = pipeline_settings(self.suffix, self.image_dir)
        self.topology = JobTopology.from_settings(self.config)
        self.registry_prefix = f"test:pipeline:{self.suffix}:"
        self.storage = LocalImageStorage(self.image_dir)
        self.job_ids: list[UUID] = []
        self.workers: list[RunningWorkerServer] = []
        self.consumer_task: asyncio.Task | None = None
        self._cleanups: list[tuple[str, Callable[[], Awaitable[None]]]] = []

    def add_cleanup(self, name: str, step: Callable[[], Awaitable[None]]) -> None:
        """Register an async cleanup step; steps run in reverse order on exit.

        Called by this class and by tests for resources they create.
        """
        self._cleanups.append((name, step))

    async def __aenter__(self) -> "PipelineEnv":
        """Connect to Redis and RabbitMQ and build the remote processing stack.

        Called by `async with`. Each resource registers its cleanup as soon
        as it exists, so a failure half-way still cleans up what was built.
        """
        try:
            self.admin = await aio_pika.connect(**rabbitmq_options(self.config), timeout=5)
            self.add_cleanup("close admin connection", self.admin.close)
            self.add_cleanup("delete test topology", self._delete_topology)
            # Registered before the key deletions, so it closes after them.
            self.inspect_redis = inspection_redis_client(self.config)
            self.add_cleanup("close inspection Redis client", self.inspect_redis.aclose)
            self.redis = create_redis_client(self.config)
            self.add_cleanup("close job Redis client", self.redis.aclose)
            self.store = JobStore(self.redis, self.config.job_ttl_seconds)
            self.add_cleanup("delete test job keys", self._delete_job_keys)
            self.registry = WorkerRegistry(create_redis_client(self.config), RegistrySettings(), key_prefix=self.registry_prefix)
            self.add_cleanup("close registry Redis client", self.registry.close)
            self.add_cleanup("delete registry keys", self._delete_registry_keys)
            self.selector = WorkerSelector(self.registry, SelectorSettings(registry_cache_seconds=0))
            self.pool = InferenceClientPool.from_settings(self.config, timeout_seconds=10.0)
            self.add_cleanup("close client pool", self.pool.close)
            self.classifier = RemoteClassifier(self.selector, self.pool)
            self.processor = JobProcessor(
                store=self.store,
                storage=self.storage,
                classifier=self.classifier,
                max_attempts=self.config.job_max_attempts,
                lease_seconds=self.config.job_lease_seconds,
                renew_interval_seconds=self.config.job_lease_renew_interval_seconds,
                max_processing_seconds=self.config.job_max_processing_seconds,
                retry_delays_ms=self.config.job_retry_delays_ms,
                busy_delay_ms=self.config.job_busy_delay_ms,
            )
        except BaseException as exc:
            await self._run_cleanups(exc)
            raise
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> bool:
        """Run every cleanup step; never replace the test's own exception.

        Called by `async with`; returns False so a test failure propagates.
        """
        await self._run_cleanups(exc)
        return False

    async def _run_cleanups(self, original: BaseException | None) -> None:
        """Run all registered cleanup steps in reverse order, collecting their errors.

        Called on exit (or after a failed `__aenter__`). If the test failed,
        cleanup errors are only logged; if it passed, the first cleanup error
        is raised so a leak is never silent.
        """
        errors: list[tuple[str, BaseException]] = []
        while self._cleanups:
            name, step = self._cleanups.pop()
            try:
                await step()
            except BaseException as error:  # keep cleaning up whatever happens
                errors.append((name, error))
                logger.error("Cleanup step %r failed: %r", name, error)
        if errors and original is None:
            name, error = errors[0]
            raise AssertionError(f"Cleanup step {name!r} failed: {error!r}") from error

    # --- Workers and consumer ---------------------------------------------

    async def start_worker(self, predictor: FakeBatchPredictor) -> RunningWorkerServer:
        """Start a real gRPC inference worker (servicer + DynamicBatcher) on a free port.

        Called by tests; the worker uses the same message limits as
        production and is stopped during cleanup (or earlier by `stop_worker`).
        """
        server_settings = GrpcServerSettings(
            port=0,
            max_concurrent_rpcs=WORKER_CAPACITY,
            shutdown_grace_seconds=2.0,
            max_image_bytes=self.config.max_upload_bytes,
            max_message_bytes=self.config.grpc_max_message_bytes,
        )
        running = await start_worker_server(predictor, BatcherSettings(), server_settings)
        self.workers.append(running)
        self.add_cleanup(f"stop worker on port {running.port}", lambda: self.stop_worker(running))
        return running

    async def stop_worker(self, running: RunningWorkerServer) -> None:
        """Stop a worker gracefully; stopping one that is already stopped does nothing.

        Called by tests (to make a worker unavailable) and by cleanup.
        """
        if running in self.workers:
            self.workers.remove(running)
            await stop_worker_server(running, grace_seconds=2.0)

    @staticmethod
    def address_of(running: RunningWorkerServer) -> str:
        """Return the `host:port` a worker listens on."""
        return f"{running.host}:{running.port}"

    async def register(self, worker_id: str, running: RunningWorkerServer, *, active_jobs: int = 0) -> None:
        """Record one heartbeat for a worker directly in the test registry (fresh for 10 s).

        Called by tests that do not need the WorkerManager process path.
        """
        await self.registry.record_heartbeat(worker_id, self.address_of(running), active_jobs, WORKER_CAPACITY)

    def start_consumer(self) -> asyncio.Task:
        """Run the real `consume()` loop on the test topology as a background task.

        Called by tests; the task is cancelled and awaited during cleanup.
        """
        assert self.consumer_task is None, "consumer already started"
        self.consumer_task = asyncio.create_task(consume(self.config, self.processor), name=f"consumer-{self.suffix}")
        self.add_cleanup("stop consumer", self.stop_consumer)
        return self.consumer_task

    async def stop_consumer(self) -> None:
        """Cancel the consumer task and wait for it; safe to call again; a crash is raised.

        Called by tests (stopping the consumer closes its connection, so any
        message it had not ACKed returns to the queue and shows up in
        `queue_counts`) and by the cleanup registered in `start_consumer`.
        """
        task = self.consumer_task
        if task is None:
            return
        if not task.done():
            task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    # --- Inspection ---------------------------------------------------------

    async def queue_counts(self) -> QueueCounts:
        """Return the ready-message counts of the test topology's queues.

        Called by tests; uses passive declarations on a fresh admin channel,
        so nothing is created or changed.
        """
        channel = await self.admin.channel()
        try:
            async def count(name: str) -> int:
                """Return one queue's ready-message count."""
                queue = await channel.declare_queue(name, passive=True)
                return queue.declaration_result.message_count

            return QueueCounts(
                main=await count(self.topology.queue),
                dead=await count(self.topology.dead_letter_queue),
                delays={ms: await count(self.topology.delay_queue_name(ms)) for ms in self.topology.delays_ms},
            )
        finally:
            await channel.close()

    async def registry_keys(self) -> list[str]:
        """Return every Redis key under this test's registry prefix (SCAN, never KEYS).

        Uses the 10 s inspection client, not the registry's own client.
        """
        return [key async for key in self.inspect_redis.scan_iter(match=f"{self.registry_prefix}*", count=100)]

    async def read_job(self, job_id: UUID) -> dict[str, str] | None:
        """Return a job's Redis hash (as `JobStore.get` would), or None; for test checks only.

        Called by tests in place of `env.store.get`, so a short Redis stall
        does not fail a check: reads through the 10 s inspection client.
        """
        return await self.inspect_redis.hgetall(job_key(job_id)) or None

    # --- Cleanup steps --------------------------------------------------------

    async def _delete_job_keys(self) -> None:
        """Delete exactly the job records this test created (by key, never a flush).

        Uses the 10 s inspection client, so a short stall does not leak a key.
        """
        if self.job_ids:
            await self.inspect_redis.delete(*(job_key(job_id) for job_id in self.job_ids))

    async def _delete_registry_keys(self) -> None:
        """Delete every key under this test's unique registry prefix (via the inspection client)."""
        keys = await self.registry_keys()
        if keys:
            await self.inspect_redis.delete(*keys)

    async def _delete_topology(self) -> None:
        """Delete the test topology's queues and exchanges (they exist only for this test).

        Uses a fresh channel because a failed test may have closed one; a
        queue that was never declared is ignored by RabbitMQ.
        """
        channel = await self.admin.channel()
        try:
            for name in (self.topology.queue, self.topology.dead_letter_queue, *map(self.topology.delay_queue_name, self.topology.delays_ms)):
                await channel.queue_delete(name)
            for name in (self.topology.exchange, self.topology.dead_letter_exchange):
                await channel.exchange_delete(name)
        finally:
            await channel.close()


# --- Step 1: the scaffolding itself --------------------------------------------


def test_scaffolding_builds_an_isolated_pipeline_and_cleans_up(require_services, tmp_path: Path) -> None:
    """The environment uses DB 15 and a unique topology, sees a registered worker, and leaves nothing behind.

    Starts one worker, registers it directly, reserves and releases it
    through the selector, runs the real consumer until the test topology
    exists, then checks after cleanup that no test queue, registry key or
    job key remains and the worker port is closed.
    """

    async def scenario():
        """Build, exercise and tear down one environment; return what to check afterwards."""
        async with PipelineEnv(tmp_path) as env:
            assert env.config.redis_db == TEST_REDIS_DB
            assert_production_redis_timeout(env.store.redis)
            assert_production_redis_timeout(env.registry.redis)
            assert env.topology.queue.startswith("ml.jobs.test.pipeline.") and env.topology.delays_ms == SHORT_DELAYS_MS
            worker = await env.start_worker(FakeBatchPredictor("w"))
            await env.register("w1", worker)
            slot = await env.classifier.acquire()
            assert slot is not None and slot.worker_id == "w1"
            slot.release()
            assert env.selector.total_in_flight == 0
            env.start_consumer()

            async def topology_declared() -> bool:
                """True once the consumer has declared the test queues."""
                try:
                    counts = await env.queue_counts()
                except aio_pika.exceptions.ChannelClosed:
                    return False
                return counts == QueueCounts(main=0, dead=0, delays={300: 0, 900: 0})

            await wait_until(topology_declared, "consume() to declare the test topology")
            assert await env.registry_keys()
            names = (env.topology.queue, env.config, env.registry_prefix, env.address_of(worker))
        return names

    queue, config, prefix, address = run_in_loop(scenario())

    async def leftovers():
        """Check from fresh connections that nothing of the test remains."""
        client = inspection_redis_client(config)
        connection = await aio_pika.connect(**rabbitmq_options(config), timeout=5)
        try:
            keys = [key async for key in client.scan_iter(match=f"{prefix}*", count=100)]
            channel = await connection.channel()
            try:
                await channel.declare_queue(queue, passive=True)
                queue_exists = True
            except aio_pika.exceptions.ChannelClosed:
                queue_exists = False
            host, port = address.rsplit(":", 1)
            try:
                _, writer = await asyncio.wait_for(asyncio.open_connection(host, int(port)), timeout=3)
                writer.close()
                port_open = True
            except (OSError, asyncio.TimeoutError):
                port_open = False
            return keys, queue_exists, port_open
        finally:
            await connection.close()
            await client.aclose()

    keys, queue_exists, port_open = run_in_loop(leftovers())
    assert keys == []
    assert not queue_exists
    assert not port_open


# --- Step 2: API -> RabbitMQ -> consume() -> remote worker -> Redis -> API ---------


async def start_manager(env: PipelineEnv):
    """Start the real WorkerManager gRPC server on a free port, storing heartbeats under the test prefix.

    Called by test 1; the manager gets its own registry client (as the
    separate manager process does) and is stopped during cleanup, after the
    worker has sent its final draining heartbeat.
    """
    manager_registry = WorkerRegistry(create_redis_client(env.config), RegistrySettings(), key_prefix=env.registry_prefix)
    env.add_cleanup("close manager registry client", manager_registry.close)
    running = await start_worker_manager(manager_registry, ManagerServerSettings(port=0, shutdown_grace_seconds=1.0))
    env.add_cleanup("stop worker manager", lambda: stop_worker_manager(running, grace_seconds=1.0))
    return running


def attach_heartbeats(worker: RunningWorkerServer, manager_port: int):
    """Give a started worker the real heartbeat sender, exactly as `run_inference_server` does.

    Called by test 1. Uses the production factory (generated worker ID,
    advertised host + real port, capacity, the servicer's in-flight count) and
    starts it; `stop_worker_server` then drains and closes it during cleanup.
    """
    sender = create_heartbeat_sender(
        HeartbeatSenderSettings(manager_address=f"127.0.0.1:{manager_port}"),
        port=worker.port,
        capacity=WORKER_CAPACITY,
        active_jobs=lambda: worker.servicer.in_flight,
    )
    worker.heartbeat = sender
    sender.start()
    return sender


def single_use_id_factory(job_id: UUID) -> Callable[[], UUID]:
    """Return an `id_factory` that hands out `job_id` once and fails loudly if asked again.

    Called by `build_api_job_service` so a test knows its job ID before the
    POST (and cleanup can delete that exact key even if the POST fails). A
    second submission would be a test bug, so it raises instead of inventing an ID.
    """
    remaining = [job_id]

    def factory() -> UUID:
        """Return the pre-chosen job ID the first time; raise on any later call."""
        assert remaining, f"pre-chosen job ID {job_id} was already used by an earlier submission"
        return remaining.pop()

    return factory


def build_api_job_service(env: PipelineEnv, *, job_id: UUID | None = None) -> JobService:
    """Build the real `JobService` the API will use, pointed at DB 15 and the test topology only.

    Called before the app starts by the main end-to-end, failover,
    no-worker recovery and INTERNAL retry tests, with their `PipelineEnv`
    and (optionally) the pre-chosen job ID; returns the service. Same parts as
    `main.create_job_service` (real `LocalImageStorage`, `JobStore`,
    `JobPublisher`), but never the production exchange or the default DB. Its
    Redis client and RabbitMQ connection are created lazily on the
    TestClient's own event loop and closed by the app's lifespan shutdown.
    With `job_id`, the service assigns exactly that ID to its one submission.
    """
    config = env.config
    extra = {} if job_id is None else {"id_factory": single_use_id_factory(job_id)}
    return JobService(
        storage=LocalImageStorage(env.image_dir),
        store=JobStore(create_redis_client(config), config.job_ttl_seconds),
        publisher=JobPublisher(
            host=config.rabbitmq_host,
            port=config.rabbitmq_port,
            virtualhost=config.rabbitmq_vhost,
            login=config.rabbitmq_user,
            password=config.rabbitmq_password,
            topology=env.topology,
            connect_timeout_seconds=5,
            confirm_timeout_seconds=5,
        ),
        max_upload_bytes=config.max_upload_bytes,
        **extra,
    )


async def leftover_state(config: Settings, registry_prefix: str, job_ids: list[UUID], queue_names: list[str]):
    """Return (registry keys, job keys, queues) of a finished test that still exist.

    Called after `PipelineEnv` has exited, from fresh connections, to prove
    cleanup removed everything the test created. Reads with the 10 s
    inspection client.
    """
    client = inspection_redis_client(config)
    connection = await aio_pika.connect(**rabbitmq_options(config), timeout=5)
    try:
        registry_keys = [key async for key in client.scan_iter(match=f"{registry_prefix}*", count=100)]
        job_keys = [job_key(job_id) for job_id in job_ids if await client.exists(job_key(job_id))]
        queues = []
        for name in queue_names:
            channel = await connection.channel()
            try:
                await channel.declare_queue(name, passive=True)
                queues.append(name)
            except aio_pika.exceptions.ChannelClosed:
                pass
        return registry_keys, job_keys, queues
    finally:
        await connection.close()
        await client.aclose()


def test_api_job_is_classified_by_a_registered_remote_worker(require_services, tmp_path: Path, monkeypatch) -> None:
    """Main flow: POST /v1/jobs -> RabbitMQ -> real consume() -> remote worker over gRPC -> Redis -> GET.

    The worker is registered through the real WorkerManager by its real
    heartbeat sender. Asserts: the job completes on attempt 1 with the
    worker's predictions (via Redis and the API), the message was ACKed,
    nothing stays reserved or in flight, the image is deleted, the test
    queues are empty, and cleanup leaves no registry or job keys.
    """
    env = PipelineEnv(tmp_path)
    job_id = uuid4()  # the only ID: the API is given it, so cleanup knows the key even if the POST fails
    env.job_ids.append(job_id)
    api_service = build_api_job_service(env, job_id=job_id)
    # The API must use only the isolated service: no production exchange, no default DB, no model.
    assert api_service.publisher.topology == env.topology and env.topology.exchange != settings.job_exchange
    assert api_service.store.redis.connection_pool.connection_kwargs["db"] == TEST_REDIS_DB
    assert_production_redis_timeout(api_service.store.redis)
    monkeypatch.setattr(main_module, "create_inference_service", lambda: object())
    monkeypatch.setattr(main_module, "create_job_service", lambda: api_service)
    predictor = FakeBatchPredictor("remote-tabby")
    expected = [{"label": "remote-tabby", "score": 0.75}, {"label": "runner-up", "score": 0.25}]

    async def scenario(client: TestClient):
        """Run the whole flow on the shared loop; HTTP calls go through the TestClient's own loop in a thread."""
        async with env:
            manager = await start_manager(env)
            worker = await env.start_worker(predictor)
            sender = attach_heartbeats(worker, manager.port)

            async def worker_healthy() -> bool:
                """True once the manager has stored a fresh heartbeat for the worker."""
                snapshot = await env.registry.get(sender.worker_id)
                return snapshot is not None and snapshot.health is WorkerHealth.HEALTHY

            await wait_until(worker_healthy, "the worker to be HEALTHY through real heartbeats")
            snapshot = await env.registry.get(sender.worker_id)
            assert snapshot.record.address == env.address_of(worker)
            assert snapshot.record.capacity == WORKER_CAPACITY

            response = await asyncio.to_thread(
                client.post, "/v1/jobs", files={"file": ("cat.png", make_png_bytes(), "image/png")}
            )
            assert response.status_code == 202, response.text
            assert response.json()["job_id"] == str(job_id)  # the pre-chosen ID, not a new one
            assert response.json()["status"] == "QUEUED"
            image_path = env.image_dir / f"{job_id}.png"
            assert image_path.exists()
            assert (await env.queue_counts()).main == 1  # published to the test queue only

            env.start_consumer()

            async def job_completed() -> bool:
                """True once Redis shows the job COMPLETED."""
                record = await env.read_job(job_id)
                return record is not None and record["status"] == "COMPLETED"

            await wait_until(job_completed, "the job to be COMPLETED in Redis")

            async def nothing_in_flight() -> bool:
                """True once the worker has finished its call and the image is gone."""
                return worker.servicer.in_flight == 0 and not image_path.exists()

            await wait_until(nothing_in_flight, "the worker call to finish and the image to be deleted")
            record = await env.read_job(job_id)
            assert record["attempts"] == "1"
            assert env.selector.total_in_flight == 0
            assert predictor.batches == [1]

            api = await asyncio.to_thread(client.get, f"/v1/jobs/{job_id}")
            assert api.status_code == 200, api.text
            body = api.json()
            assert body["status"] == "COMPLETED" and body["job_id"] == str(job_id)
            assert body["predictions"] == expected
            assert body["error"] is None

            await env.stop_consumer()  # closing its connection would requeue an un-ACKed message
            counts = await env.queue_counts()
            assert counts == QueueCounts(main=0, dead=0, delays={ms: 0 for ms in SHORT_DELAYS_MS})
            names = [env.topology.queue, env.topology.dead_letter_queue, *map(env.topology.delay_queue_name, env.topology.delays_ms)]
        return names

    with TestClient(main_module.app) as client:
        queue_names = run_in_loop(scenario(client))

    registry_keys, job_keys, queues = run_in_loop(leftover_state(env.config, env.registry_prefix, env.job_ids, queue_names))
    assert registry_keys == [] and job_keys == [] and queues == []


# --- Step 3: a dead but still HEALTHY worker -> failover inside one attempt -------


def test_remote_worker_failure_fails_over_without_retrying_job(require_services, tmp_path: Path, monkeypatch, caplog) -> None:
    """Worker 1 is stopped but its registry record stays HEALTHY: the job fails over to worker 2 on attempt 1.

    Worker 1 is chosen first because it reports fewer active jobs (0 vs 1,
    same capacity), checked with a real `acquire()`. Its gRPC server is then
    stopped without a draining heartbeat, so only the call itself can reveal
    it. The real `RemoteClassifier.acquire` is wrapped (behaviour unchanged)
    to keep the slot it hands to `JobProcessor`, so the test can read which
    workers the job tried.
    """
    env = PipelineEnv(tmp_path)
    job_id = uuid4()  # the only ID: the API is given it, so cleanup knows the key even if the POST fails
    env.job_ids.append(job_id)
    api_service = build_api_job_service(env, job_id=job_id)
    assert api_service.publisher.topology == env.topology
    assert api_service.store.redis.connection_pool.connection_kwargs["db"] == TEST_REDIS_DB
    assert_production_redis_timeout(api_service.store.redis)
    monkeypatch.setattr(main_module, "create_inference_service", lambda: object())
    monkeypatch.setattr(main_module, "create_job_service", lambda: api_service)
    predictor_one = FakeBatchPredictor("worker-one")
    predictor_two = FakeBatchPredictor("worker-two")
    expected = [{"label": "worker-two", "score": 0.75}, {"label": "runner-up", "score": 0.25}]
    caplog.set_level(logging.INFO, logger="app.services.remote_classifier")

    async def scenario(client: TestClient):
        """Run the failover flow on the shared loop; HTTP calls go through the TestClient's loop in a thread."""
        async with env:
            env.start_consumer()
            worker_one = await env.start_worker(predictor_one)
            worker_two = await env.start_worker(predictor_two)

            async def register_both() -> None:
                """Record fresh heartbeats: worker 1 reports 0 active jobs, worker 2 reports 1."""
                await env.register("worker-one", worker_one, active_jobs=0)
                await env.register("worker-two", worker_two, active_jobs=1)

            await register_both()
            healthy = {snapshot.record.worker_id for snapshot in await env.registry.list_healthy()}
            assert healthy == {"worker-one", "worker-two"}

            probe = await env.classifier.acquire()  # the real selection rule, before anything fails
            assert probe is not None and probe.worker_id == "worker-one"
            probe.release()
            assert env.selector.total_in_flight == 0

            await env.stop_worker(worker_one)  # no draining heartbeat, registry entry untouched
            await register_both()  # fresh record (same loads), so worker 1 is still HEALTHY when the job runs
            before = await env.registry.get("worker-one")
            assert before.health is WorkerHealth.HEALTHY
            assert_production_redis_timeout(env.store.redis)
            assert_production_redis_timeout(env.registry.redis)

            slots = []
            real_acquire = env.classifier.acquire

            async def recording_acquire():
                """Call the real `acquire` unchanged and keep the slot it returns."""
                slot = await real_acquire()
                slots.append(slot)
                return slot

            monkeypatch.setattr(env.classifier, "acquire", recording_acquire)

            response = await asyncio.to_thread(
                client.post, "/v1/jobs", files={"file": ("cat.png", make_png_bytes(), "image/png")}
            )
            assert response.status_code == 202, response.text
            assert response.json()["job_id"] == str(job_id)  # the pre-chosen ID, not a new one
            image_path = env.image_dir / f"{job_id}.png"

            async def job_completed() -> bool:
                """True once Redis shows the job COMPLETED."""
                record = await env.read_job(job_id)
                return record is not None and record["status"] == "COMPLETED"

            await wait_until(job_completed, "the job to be COMPLETED in Redis after failover")

            async def settled() -> bool:
                """True once worker 2's call has finished and the image is gone."""
                return worker_two.servicer.in_flight == 0 and not image_path.exists()

            await wait_until(settled, "worker 2's call to finish and the image to be deleted")

            after = await env.registry.get("worker-one")
            assert after.health is WorkerHealth.HEALTHY  # still HEALTHY: only the failed call revealed it
            assert after.record.last_heartbeat_ms == before.record.last_heartbeat_ms  # nothing wrote to it

            assert len(slots) == 1 and slots[0].tried_worker_ids == ["worker-one", "worker-two"]
            failovers = [r.getMessage() for r in caplog.records if "failing over to worker" in r.getMessage()]
            assert failovers == [
                f"Job {job_id}: worker {env.address_of(worker_one)} failed (WorkerUnavailableError); "
                "failing over to worker worker-two."
            ]
            assert predictor_one.batches == [] and predictor_two.batches == [1]

            record = await env.read_job(job_id)
            assert record["status"] == "COMPLETED" and record["attempts"] == "1"
            assert env.selector.total_in_flight == 0

            api = await asyncio.to_thread(client.get, f"/v1/jobs/{job_id}")
            assert api.status_code == 200, api.text
            assert api.json()["status"] == "COMPLETED" and api.json()["predictions"] == expected

            await env.stop_consumer()  # an un-ACKed message would return to the queue here
            counts = await env.queue_counts()
            assert counts == QueueCounts(main=0, dead=0, delays={ms: 0 for ms in SHORT_DELAYS_MS})
            names = [env.topology.queue, env.topology.dead_letter_queue, *map(env.topology.delay_queue_name, env.topology.delays_ms)]
        return names

    with TestClient(main_module.app) as client:
        queue_names = run_in_loop(scenario(client))

    registry_keys, job_keys, queues = run_in_loop(leftover_state(env.config, env.registry_prefix, env.job_ids, queue_names))
    assert registry_keys == [] and job_keys == [] and queues == []


# --- Step 4: no worker -> delay-queue cycling without claiming -> worker appears ------


def test_job_waits_unclaimed_without_workers_then_completes_on_attempt_one(
    require_services, tmp_path: Path, monkeypatch, caplog
) -> None:
    """With no worker the job cycles through the real delay queue unclaimed; once one registers it completes on attempt 1.

    No worker exists at first, so `JobProcessor` returns DELAY without
    claiming and `handle_delivery` moves the message into the 300 ms delay
    queue (confirmed copy, then ACK). The test waits for three confirmed
    copies, which proves the delay queue re-delivered it, checks Redis is
    still QUEUED with 0 attempts and that `claim` was never called, then
    starts and registers a worker and checks the job completes exactly once.
    `JobStore.claim` is wrapped (behaviour unchanged) only to count calls.
    """
    env = PipelineEnv(tmp_path)
    job_id = uuid4()  # the only ID: the API is given it, so cleanup knows the key even if the POST fails
    env.job_ids.append(job_id)
    api_service = build_api_job_service(env, job_id=job_id)
    assert api_service.publisher.topology == env.topology
    assert api_service.store.redis.connection_pool.connection_kwargs["db"] == TEST_REDIS_DB
    assert_production_redis_timeout(api_service.store.redis)
    monkeypatch.setattr(main_module, "create_inference_service", lambda: object())
    monkeypatch.setattr(main_module, "create_job_service", lambda: api_service)
    predictor = FakeBatchPredictor("late-worker")
    expected = [{"label": "late-worker", "score": 0.75}, {"label": "runner-up", "score": 0.25}]
    caplog.set_level(logging.INFO, logger="app.workers.job_processor")
    caplog.set_level(logging.INFO, logger="app.workers.job_consumer")
    no_worker_line = f"Job {job_id}: no inference worker available; delaying without claiming."
    delayed_line = f"Message {job_id}: delayed copy confirmed in {NO_WORKER_DELAY_MS} ms queue."

    def logged(line: str) -> int:
        """Return how many captured log records have exactly this message."""
        return sum(1 for record in caplog.records if record.getMessage() == line)

    async def scenario(client: TestClient):
        """Run the no-worker-then-recovery flow on the shared loop; HTTP goes through the TestClient's loop in a thread."""
        async with env:
            assert env.config.job_busy_delay_ms == NO_WORKER_DELAY_MS
            assert_production_redis_timeout(env.store.redis)
            assert_production_redis_timeout(env.registry.redis)
            assert await env.registry.list_workers() == []  # no worker anywhere, not even an unhealthy one

            claims: list[UUID] = []
            real_claim = env.store.claim

            async def recording_claim(claim_job_id: UUID, **kwargs):
                """Call the real `JobStore.claim` unchanged and record that it was called."""
                claims.append(claim_job_id)
                return await real_claim(claim_job_id, **kwargs)

            monkeypatch.setattr(env.store, "claim", recording_claim)
            env.start_consumer()

            response = await asyncio.to_thread(
                client.post, "/v1/jobs", files={"file": ("cat.png", make_png_bytes(), "image/png")}
            )
            assert response.status_code == 202, response.text
            assert response.json()["job_id"] == str(job_id)  # the pre-chosen ID, not a new one
            image_path = env.image_dir / f"{job_id}.png"

            async def cycled_three_times() -> bool:
                """True once three delayed copies were confirmed (two of them after a delay-queue redelivery)."""
                return logged(delayed_line) >= 3

            await wait_until(cycled_three_times, "the job to pass through the no-worker delay queue three times")
            record = await env.read_job(job_id)
            assert record["status"] == "QUEUED" and record["attempts"] == "0"
            assert "lease_token" not in record  # never claimed, so never leased
            assert claims == []
            assert logged(no_worker_line) >= 3
            assert not [r for r in caplog.records if "instead" in r.getMessage()]  # no sleep+NACK fallback
            assert not [r for r in caplog.records if "requeueing" in r.getMessage()]
            assert image_path.exists()
            assert env.selector.total_in_flight == 0
            assert (await env.queue_counts()).dead == 0
            assert predictor.batches == []

            worker = await env.start_worker(predictor)
            await env.register("late-worker", worker)

            async def job_completed() -> bool:
                """True once Redis shows the job COMPLETED."""
                record = await env.read_job(job_id)
                return record is not None and record["status"] == "COMPLETED"

            await wait_until(job_completed, "the job to be COMPLETED once a worker is registered")

            async def settled() -> bool:
                """True once the worker's call has finished and the image is gone."""
                return worker.servicer.in_flight == 0 and not image_path.exists()

            await wait_until(settled, "the worker call to finish and the image to be deleted")
            record = await env.read_job(job_id)
            assert record["status"] == "COMPLETED" and record["attempts"] == "1"
            assert claims == [job_id]  # claimed exactly once, only after a worker was reserved
            assert predictor.batches == [1]
            assert env.selector.total_in_flight == 0

            api = await asyncio.to_thread(client.get, f"/v1/jobs/{job_id}")
            assert api.status_code == 200, api.text
            assert api.json()["status"] == "COMPLETED" and api.json()["predictions"] == expected

            await env.stop_consumer()  # an un-ACKed message (original or copy) would return to a queue here
            counts = await env.queue_counts()
            assert counts == QueueCounts(main=0, dead=0, delays={ms: 0 for ms in SHORT_DELAYS_MS})
            names = [env.topology.queue, env.topology.dead_letter_queue, *map(env.topology.delay_queue_name, env.topology.delays_ms)]
            return names, logged(delayed_line)

    with TestClient(main_module.app) as client:
        queue_names, delay_cycles = run_in_loop(scenario(client))

    registry_keys, job_keys, queues = run_in_loop(leftover_state(env.config, env.registry_prefix, env.job_ids, queue_names))
    assert registry_keys == [] and job_keys == [] and queues == []
    print(f"no-worker delay cycles before completion: {delay_cycles}")


# --- Step 5: remote INTERNAL -> temporary failure -> delayed retry, no failover --------


def test_remote_internal_error_is_retried_as_a_new_attempt_not_failed_over(
    require_services, tmp_path: Path, monkeypatch, caplog
) -> None:
    """A whole-batch failure (gRPC INTERNAL) is a failed attempt: retried after the delay, never failed over.

    Worker 1 (chosen first: 0 vs 1 reported active jobs) fails its first
    batch, which the servicer reports as INTERNAL and the client raises as
    `RemoteInferenceError` (`retry_elsewhere` False). A healthy worker 2 is
    registered, so a wrong failover would visibly finish the job on it within
    attempt 1. Instead the job must go back to QUEUED (attempt 1 counted),
    through the 300 ms retry delay queue, and complete on attempt 2.

    `RemoteClassifier.acquire` and `JobStore.claim` are wrapped (behaviour
    unchanged) to keep the slots and count claims. The second claim also
    waits, bounded, until the test has checked the between-attempts state,
    because that state only lasts about 300 ms; the pause is always released
    in a `finally`.
    """
    env = PipelineEnv(tmp_path)
    job_id = uuid4()  # the only ID: the API is given it, so cleanup knows the key even if the POST fails
    env.job_ids.append(job_id)
    api_service = build_api_job_service(env, job_id=job_id)
    assert api_service.publisher.topology == env.topology
    assert api_service.store.redis.connection_pool.connection_kwargs["db"] == TEST_REDIS_DB
    assert_production_redis_timeout(api_service.store.redis)
    monkeypatch.setattr(main_module, "create_inference_service", lambda: object())
    monkeypatch.setattr(main_module, "create_job_service", lambda: api_service)
    predictor_one = FakeBatchPredictor("worker-one", fail_batches=1)
    predictor_two = FakeBatchPredictor("worker-two")
    expected = [{"label": "worker-one", "score": 0.75}, {"label": "runner-up", "score": 0.25}]
    for name in ("app.workers.job_processor", "app.workers.job_consumer", "app.services.remote_classifier"):
        caplog.set_level(logging.INFO, logger=name)
    retry_delay_ms = SHORT_DELAYS_MS[0]
    delayed_line = f"Message {job_id}: delayed copy confirmed in {retry_delay_ms} ms queue."

    def messages() -> list[str]:
        """Return the text of every captured log record so far."""
        return [record.getMessage() for record in caplog.records]

    def lines_containing(*parts: str) -> list[str]:
        """Return captured log messages that contain every given substring."""
        return [message for message in messages() if all(part in message for part in parts)]

    async def scenario(client: TestClient):
        """Run the INTERNAL-then-retry flow on the shared loop; HTTP goes through the TestClient's loop in a thread."""
        async with env:
            assert env.config.job_busy_delay_ms == retry_delay_ms  # so the "other" 300 ms causes are ruled out by logs below
            assert_production_redis_timeout(env.store.redis)
            assert_production_redis_timeout(env.registry.redis)
            max_attempts = env.config.job_max_attempts
            assert max_attempts >= 2

            worker_one = await env.start_worker(predictor_one)
            worker_two = await env.start_worker(predictor_two)
            await env.register("worker-one", worker_one, active_jobs=0)
            await env.register("worker-two", worker_two, active_jobs=1)
            healthy = {snapshot.record.worker_id for snapshot in await env.registry.list_healthy()}
            assert healthy == {"worker-one", "worker-two"}

            probe = await env.classifier.acquire()  # the real selection rule
            assert probe is not None and probe.worker_id == "worker-one"
            probe.release()
            assert env.selector.total_in_flight == 0

            slots = []
            real_acquire = env.classifier.acquire

            async def recording_acquire():
                """Call the real `acquire` unchanged and keep the slot it returns."""
                slot = await real_acquire()
                slots.append(slot)
                return slot

            monkeypatch.setattr(env.classifier, "acquire", recording_acquire)

            claims: list[UUID] = []
            second_claim_started = asyncio.Event()
            release_second_claim = asyncio.Event()
            real_claim = env.store.claim

            async def recording_claim(claim_job_id: UUID, **kwargs):
                """Record the call; hold the second one (bounded) until the test releases it; then claim unchanged."""
                claims.append(claim_job_id)
                if len(claims) == 2:
                    second_claim_started.set()
                    await asyncio.wait_for(release_second_claim.wait(), timeout=WAIT_TIMEOUT_SECONDS)
                return await real_claim(claim_job_id, **kwargs)

            monkeypatch.setattr(env.store, "claim", recording_claim)
            env.start_consumer()

            response = await asyncio.to_thread(
                client.post, "/v1/jobs", files={"file": ("cat.png", make_png_bytes(), "image/png")}
            )
            assert response.status_code == 202, response.text
            assert response.json()["job_id"] == str(job_id)  # the pre-chosen ID, not a new one
            image_path = env.image_dir / f"{job_id}.png"

            async def second_claim_paused() -> bool:
                """True once the retried message has come back and reached the second claim."""
                return second_claim_started.is_set()

            try:
                await wait_until(second_claim_paused, "the retried message to reach its second claim")
                # Between attempts: attempt 1 counted, lease released, nothing failed over.
                record = await env.read_job(job_id)
                assert record["status"] == "QUEUED" and record["attempts"] == "1"
                assert record["last_error"] == "RemoteInferenceError"
                assert "lease_token" not in record
                assert claims == [job_id, job_id]  # the second one is the paused call
                assert predictor_one.batches == [1] and predictor_two.batches == []
                assert len(slots) == 2 and slots[0].tried_worker_ids == ["worker-one"]
                failed = lines_containing(f"Job {job_id}: attempt 1 failed: ", "RemoteInferenceError", "gRPC INTERNAL")
                assert len(failed) == 1, messages()
                assert len(lines_containing(f"Job {job_id}: attempt 1/{max_attempts} started.")) == 1
                assert messages().count(delayed_line) == 1  # the one retry copy, via the 300 ms queue
                assert not lines_containing("failing over to worker")
                assert not lines_containing("no inference worker available")
                assert not lines_containing("another worker holds the lease")
                assert not lines_containing("instead")  # no sleep+NACK fallback
                assert image_path.exists()  # kept for the retry
                assert env.selector.total_in_flight == 1  # the attempt-2 slot is reserved before claiming
                assert (await env.queue_counts()).dead == 0
            finally:
                release_second_claim.set()  # never leave the consumer stuck, even if a check above failed

            async def job_completed() -> bool:
                """True once Redis shows the job COMPLETED."""
                record = await env.read_job(job_id)
                return record is not None and record["status"] == "COMPLETED"

            await wait_until(job_completed, "the job to be COMPLETED on its second attempt")

            async def settled() -> bool:
                """True once both workers are idle and the image is gone."""
                return worker_one.servicer.in_flight == 0 and worker_two.servicer.in_flight == 0 and not image_path.exists()

            await wait_until(settled, "the worker calls to finish and the image to be deleted")
            record = await env.read_job(job_id)
            assert record["status"] == "COMPLETED" and record["attempts"] == "2"
            assert record["last_error"] == "RemoteInferenceError"  # existing behaviour: kept after completion
            assert claims == [job_id, job_id]
            assert predictor_one.batches == [1, 1] and predictor_two.batches == []  # fail, then success; never worker 2
            assert len(slots) == 2 and [slot.tried_worker_ids for slot in slots] == [["worker-one"], ["worker-one"]]
            assert len(lines_containing(f"Job {job_id}: attempt 2/{max_attempts} started.")) == 1
            assert messages().count(delayed_line) == 1
            assert not lines_containing("failing over to worker")
            assert env.selector.total_in_flight == 0

            api = await asyncio.to_thread(client.get, f"/v1/jobs/{job_id}")
            assert api.status_code == 200, api.text
            assert api.json()["status"] == "COMPLETED" and api.json()["predictions"] == expected

            await env.stop_consumer()  # an un-ACKed original or copy would return to a queue here
            counts = await env.queue_counts()
            assert counts == QueueCounts(main=0, dead=0, delays={ms: 0 for ms in SHORT_DELAYS_MS})
            names = [env.topology.queue, env.topology.dead_letter_queue, *map(env.topology.delay_queue_name, env.topology.delays_ms)]
            return names

    with TestClient(main_module.app) as client:
        queue_names = run_in_loop(scenario(client))

    registry_keys, job_keys, queues = run_in_loop(leftover_state(env.config, env.registry_prefix, env.job_ids, queue_names))
    assert registry_keys == [] and job_keys == [] and queues == []


# --- M4.5e: the same flow through the real scheduler factory ------------------------

SCHEDULER_TEST_GRACE_SECONDS = 10.0  # shutdown grace for these tests (production default: 35 s)
SCHEDULER_STOP_TIMEOUT_SECONDS = 20.0  # longest wait for the scheduler to stop before the test fails


class SchedulerRun:
    """The real scheduler (`run_scheduler` with `create_scheduler`'s components) on one test topology.

    Used by the M4.5e tests. The components come from the production
    factory; only the registry factory differs (same client and settings,
    plus the test's key prefix). The test records, in `events`: when the
    real `job_consumer.consume` starts and ends, every ACK (via
    `spy_acks`) and each `close` of the pool, registry and store (the real
    close still runs). Stopping is bounded and registered as a cleanup step.
    """

    def __init__(self, env: PipelineEnv) -> None:
        """Remember the environment; nothing runs until `start`.

        Called by the M4.5e tests after their workers are started.
        """
        self.env = env
        self.events: list[str] = []
        self.components: SchedulerComponents | None = None
        self.stop = asyncio.Event()
        self.task: asyncio.Task | None = None

    def registry_factory(self, config: Settings, registry_settings: RegistrySettings) -> WorkerRegistry:
        """Build the scheduler's registry like `worker_manager.create_registry`, under the test's key prefix.

        Called once by `create_scheduler` with the scheduler's config and
        `RegistrySettings.from_settings(config)`; returns the registry.
        """
        return WorkerRegistry(create_redis_client(config), registry_settings, key_prefix=self.env.registry_prefix)

    def components_factory(self, config: Settings) -> SchedulerComponents:
        """Call the real `create_scheduler`, keep its result and record each resource's close.

        Called once by `run_scheduler` at startup; returns the factory's
        components unchanged (only their `close` is wrapped to log the order).
        """
        components = create_scheduler(config, registry_factory=self.registry_factory)
        for name in ("pool", "registry", "store"):
            self._record_close(name, getattr(components, name))
        self.components = components
        return components

    def _record_close(self, name: str, resource) -> None:
        """Wrap `resource.close` so it appends `close <name>` and then runs the real close."""
        original = resource.close

        async def close() -> None:
            """Record the close, then close the real resource."""
            self.events.append(f"close {name}")
            await original()

        resource.close = close

    async def consume(self, config: Settings, processor, *, stop: asyncio.Event) -> None:
        """Run the real `job_consumer.consume` and record when it starts and ends.

        Passed to `run_scheduler` as `consume_fn`; arguments go through unchanged.
        """
        self.events.append("consumer started")
        try:
            await job_consumer.consume(config, processor, stop=stop)
        finally:
            self.events.append("consumer ended")

    def start(self) -> asyncio.Task:
        """Start `run_scheduler` on the test config as a background task; stopping it is a cleanup step.

        Called by the tests once their workers are registered.
        """
        self.task = asyncio.create_task(
            run_scheduler(
                self.env.config,
                stop=self.stop,
                components_factory=self.components_factory,
                consume_fn=self.consume,
                shutdown_grace_seconds=SCHEDULER_TEST_GRACE_SECONDS,
            ),
            name=f"scheduler-{self.env.suffix}",
        )
        self.env.add_cleanup("stop scheduler", self.shutdown)
        return self.task

    async def shutdown(self) -> None:
        """Set `stop` and wait up to 20 s for the scheduler to end; raise its crash; safe to call again.

        Called by the tests and by cleanup. A scheduler that does not stop is
        cancelled (with its own 10 s bound) and the test fails, so a hang
        never blocks the run.
        """
        if self.task is None:
            return
        self.stop.set()
        done, _ = await asyncio.wait({self.task}, timeout=SCHEDULER_STOP_TIMEOUT_SECONDS)
        if not done:
            self.task.cancel()
            await asyncio.wait({self.task}, timeout=10)
            raise AssertionError(f"The scheduler did not stop within {SCHEDULER_STOP_TIMEOUT_SECONDS:.0f} s of stop.")
        self.task.result()


def spy_acks(monkeypatch, env: PipelineEnv, job_id: UUID, events: list[str]) -> None:
    """Record, for every RabbitMQ ACK in this test, the job's Redis status at that moment.

    Called by the M4.5e tests before the scheduler starts. Wraps
    `aio_pika.IncomingMessage.ack` (restored by `monkeypatch`): it reads the
    job through the inspection client, appends `ack while <status>` to
    `events` and then sends the real ACK. Only the scheduler's consumer ACKs
    in these tests.
    """
    original = aio_pika.IncomingMessage.ack

    async def ack(self, multiple: bool = False) -> None:
        """Note the job's status, then ACK for real."""
        record = await env.read_job(job_id)
        events.append(f"ack while {None if record is None else record['status']}")
        await original(self, multiple)

    monkeypatch.setattr(aio_pika.IncomingMessage, "ack", ack)


async def main_queue_consumers(env: PipelineEnv) -> int:
    """Return how many consumers the test's main queue has (passive declare, changes nothing)."""
    channel = await env.admin.channel()
    try:
        queue = await channel.declare_queue(env.topology.queue, passive=True)
        return queue.declaration_result.consumer_count
    finally:
        await channel.close()


def assert_factory_wiring(env: PipelineEnv, components: SchedulerComponents) -> None:
    """Check the scheduler runs on exactly the factory's objects, with production defaults.

    Called by the M4.5e tests while the scheduler runs: the processor uses
    the factory's classifier and store, the classifier the factory's selector
    and pool, the selector the factory's registry (test prefix); the
    selector, pool, failover and Redis timeouts keep their production
    defaults; storage, DB and retry delays come from the test config.
    """
    assert isinstance(components.classifier, RemoteClassifier)
    assert components.processor.classifier is components.classifier
    assert components.processor.store is components.store
    assert components.classifier.selector is components.selector
    assert components.classifier.pool is components.pool
    assert components.selector.source is components.registry
    assert components.registry.key_prefix == env.registry_prefix
    assert components.registry.settings == RegistrySettings.from_settings(env.config)
    assert components.selector.settings == SelectorSettings()  # 1 s cache, limit 8: production defaults
    assert components.classifier.max_worker_tries == DEFAULT_MAX_WORKER_TRIES
    assert components.processor.storage.root == env.image_dir.resolve()
    assert components.processor.retry_delays_ms == SHORT_DELAYS_MS
    for client in (components.store.redis, components.registry.redis):
        assert client.connection_pool.connection_kwargs["db"] == TEST_REDIS_DB
        assert_production_redis_timeout(client)


def install_api(monkeypatch, env: PipelineEnv, job_id: UUID) -> None:
    """Point the FastAPI app at the isolated job service (DB 15, test topology, pre-chosen ID), without a model.

    Called by the M4.5e tests before the TestClient starts, as the M4.5d3 tests do.
    """
    api_service = build_api_job_service(env, job_id=job_id)
    assert api_service.publisher.topology == env.topology and env.topology.exchange != settings.job_exchange
    assert api_service.store.redis.connection_pool.connection_kwargs["db"] == TEST_REDIS_DB
    assert_production_redis_timeout(api_service.store.redis)
    monkeypatch.setattr(main_module, "create_inference_service", lambda: object())
    monkeypatch.setattr(main_module, "create_job_service", lambda: api_service)


async def submit_job(env: PipelineEnv, client: TestClient, job_id: UUID) -> Path:
    """POST one PNG through the API, check it is queued with the pre-chosen ID, and return the stored image path.

    Called by the M4.5e tests; the HTTP call runs in a thread (the TestClient has its own loop).
    """
    response = await asyncio.to_thread(client.post, "/v1/jobs", files={"file": ("cat.png", make_png_bytes(), "image/png")})
    assert response.status_code == 202, response.text
    assert response.json()["job_id"] == str(job_id) and response.json()["status"] == "QUEUED"
    image_path = env.image_dir / f"{job_id}.png"
    assert image_path.exists()
    assert (await env.queue_counts()).main == 1
    return image_path


async def job_status_is(env: PipelineEnv, job_id: UUID, status: str) -> bool:
    """Return True if the job's Redis record exists and has `status`."""
    record = await env.read_job(job_id)
    return record is not None and record["status"] == status


def test_api_job_completes_through_the_real_scheduler_factory(require_services, tmp_path: Path, monkeypatch) -> None:
    """M4.5e: POST /v1/jobs -> RabbitMQ -> `run_scheduler` with `create_scheduler`'s components -> remote worker -> Redis -> GET.

    The worker registers through the real WorkerManager and heartbeat
    sender. Asserts: the scheduler runs on the factory's selector, classifier
    and pool (production defaults); the job completes on attempt 1 with the
    worker's predictions; the ACK is sent only once Redis says COMPLETED; the
    image is deleted; no reservation or call is left; after shutdown the
    consumer has ended before the pool, registry and store close (in that
    order), the queues are empty with no consumer, and cleanup leaves no
    registry keys, job keys or test queues.
    """
    env = PipelineEnv(tmp_path)
    job_id = uuid4()
    env.job_ids.append(job_id)
    install_api(monkeypatch, env, job_id)
    predictor = FakeBatchPredictor("scheduled-tabby")
    expected = [{"label": "scheduled-tabby", "score": 0.75}, {"label": "runner-up", "score": 0.25}]
    run = SchedulerRun(env)
    spy_acks(monkeypatch, env, job_id, run.events)

    async def scenario(client: TestClient):
        """Run the flow on the shared loop; HTTP calls go through the TestClient's own loop in a thread."""
        async with env:
            manager = await start_manager(env)
            worker = await env.start_worker(predictor)
            sender = attach_heartbeats(worker, manager.port)

            async def worker_healthy() -> bool:
                """True once the manager has stored a fresh heartbeat for the worker."""
                snapshot = await env.registry.get(sender.worker_id)
                return snapshot is not None and snapshot.health is WorkerHealth.HEALTHY

            await wait_until(worker_healthy, "the worker to be HEALTHY through real heartbeats")
            image_path = await submit_job(env, client, job_id)

            run.start()
            await wait_until(lambda: job_status_is(env, job_id, "COMPLETED"), "the scheduler to complete the job in Redis")

            async def nothing_in_flight() -> bool:
                """True once the worker call is over, the ACK was sent and the image is gone."""
                return worker.servicer.in_flight == 0 and "ack while COMPLETED" in run.events and not image_path.exists()

            await wait_until(nothing_in_flight, "the call to finish, the ACK and the image deletion")
            components = run.components
            assert_factory_wiring(env, components)
            address = env.address_of(worker)
            assert components.pool.addresses == [address]  # the factory's pool made the call
            assert components.pool.get(address).timeout_seconds == DEFAULT_TIMEOUT_SECONDS
            assert components.selector.total_in_flight == 0 and components.selector.in_flight(sender.worker_id) == 0
            record = await env.read_job(job_id)
            assert record["attempts"] == "1"
            assert predictor.batches == [1]

            api = await asyncio.to_thread(client.get, f"/v1/jobs/{job_id}")
            assert api.status_code == 200, api.text
            body = api.json()
            assert body["status"] == "COMPLETED" and body["predictions"] == expected and body["error"] is None

            await run.shutdown()
            assert run.events == [
                "consumer started", "ack while COMPLETED", "consumer ended", "close pool", "close registry", "close store",
            ]
            assert components.pool.closed
            assert await env.queue_counts() == QueueCounts(main=0, dead=0, delays={ms: 0 for ms in SHORT_DELAYS_MS})
            assert await main_queue_consumers(env) == 0
            names = [env.topology.queue, env.topology.dead_letter_queue, *map(env.topology.delay_queue_name, env.topology.delays_ms)]
        return names

    with TestClient(main_module.app) as client:
        queue_names = run_in_loop(scenario(client))

    registry_keys, job_keys, queues = run_in_loop(leftover_state(env.config, env.registry_prefix, env.job_ids, queue_names))
    assert registry_keys == [] and job_keys == [] and queues == []


class GatedPredictor(FakeBatchPredictor):
    """`FakeBatchPredictor` that holds its batch until the test releases it (at most 15 s).

    `started` is set when a batch arrives; `release` lets it finish. Used by
    the shutdown-during-a-call test; the gate is always released in `finally`.
    """

    def __init__(self, label: str) -> None:
        """Create the two thread-safe events (the batcher calls from a worker thread)."""
        super().__init__(label)
        self.started = threading.Event()
        self.release = threading.Event()

    def predict_batch(self, images: list[bytes]) -> list[BatchItemResult]:
        """Signal the start, wait for the release, then answer like the plain fake; fail if never released.

        Called by `DynamicBatcher` in a worker thread.
        """
        self.started.set()
        if not self.release.wait(WAIT_TIMEOUT_SECONDS):
            raise RuntimeError("gate was never released")
        return super().predict_batch(images)


def test_scheduler_stop_during_a_remote_call_lets_the_job_finish_and_ack_before_closing(
    require_services, tmp_path: Path, monkeypatch, caplog
) -> None:
    """M4.5e: stop arrives while the factory-built scheduler waits on a remote call; the job still completes.

    The worker is registered by a direct heartbeat. The scheduler is told to
    stop while the worker holds the call; then the call is released.
    Asserts: the drain path was taken; the job completes on attempt 1 and is
    ACKed only after Redis says COMPLETED; the consumer ends before the pool,
    registry and store close; no reservation, call or image is left; the
    queues are empty with no consumer; and cleanup leaves nothing behind.
    """
    caplog.set_level(logging.INFO, logger="app.workers.scheduler")
    env = PipelineEnv(tmp_path)
    job_id = uuid4()
    env.job_ids.append(job_id)
    install_api(monkeypatch, env, job_id)
    predictor = GatedPredictor("drained-tabby")
    run = SchedulerRun(env)
    spy_acks(monkeypatch, env, job_id, run.events)

    async def scenario(client: TestClient):
        """Run the flow on the shared loop; the gate is released in `finally` so nothing can hang."""
        try:
            async with env:
                worker = await env.start_worker(predictor)
                await env.register("worker-drain", worker)
                image_path = await submit_job(env, client, job_id)

                run.start()

                async def call_held() -> bool:
                    """True once the worker is holding the job's call."""
                    return predictor.started.is_set() and worker.servicer.in_flight == 1

                await wait_until(call_held, "the worker to receive the job's call")
                assert await job_status_is(env, job_id, "PROCESSING")
                run.stop.set()
                await wait_until(
                    lambda: _logged(caplog, "Shutdown requested: finishing the current delivery (up to 10 s)."),
                    "the scheduler to start draining",
                )
                assert not run.task.done() and await job_status_is(env, job_id, "PROCESSING")
                assert "ack while COMPLETED" not in run.events

                predictor.release.set()
                await run.shutdown()
                components = run.components
                assert_factory_wiring(env, components)
                assert run.events == [
                    "consumer started", "ack while COMPLETED", "consumer ended", "close pool", "close registry", "close store",
                ]
                record = await env.read_job(job_id)
                assert record["status"] == "COMPLETED" and record["attempts"] == "1"
                assert components.selector.total_in_flight == 0 and worker.servicer.in_flight == 0
                assert not image_path.exists()
                assert components.pool.closed
                assert "grace period" not in caplog.text  # finished within the grace: never cancelled
                assert await env.queue_counts() == QueueCounts(main=0, dead=0, delays={ms: 0 for ms in SHORT_DELAYS_MS})
                assert await main_queue_consumers(env) == 0
                names = [env.topology.queue, env.topology.dead_letter_queue, *map(env.topology.delay_queue_name, env.topology.delays_ms)]
            return names
        finally:
            predictor.release.set()

    with TestClient(main_module.app) as client:
        queue_names = run_in_loop(scenario(client))

    registry_keys, job_keys, queues = run_in_loop(leftover_state(env.config, env.registry_prefix, env.job_ids, queue_names))
    assert registry_keys == [] and job_keys == [] and queues == []


async def _logged(caplog, text: str) -> bool:
    """Return True once `text` appears in the captured log (async so `wait_until` can poll it)."""
    return text in caplog.text


# --- M3: a worker dies during an active call -> failover inside one attempt ---------


async def kill_worker(env: PipelineEnv, running: RunningWorkerServer) -> None:
    """Stop a worker's gRPC server abruptly, like a crash, while its batcher may still be busy.

    Called by the mid-call failure test. Unlike `PipelineEnv.stop_worker`
    there is no NOT_SERVING phase, no drain and no draining heartbeat:
    `server.stop(None)` cancels every in-flight call at once, so the client
    sees the connection fail (UNAVAILABLE) and the registry record is left
    untouched. The worker is removed from `env.workers` (so the normal stop
    cleanup skips it) and closing its batcher is registered as a cleanup; the
    caller must release any gated predictor before that cleanup runs
    (`gate_released_on_exit` does).
    """
    env.workers.remove(running)
    env.add_cleanup(
        f"close killed worker's batcher (port {running.port})", lambda: running.batcher.close(timeout=2.0)
    )
    await running.server.stop(None)


@asynccontextmanager
async def gate_released_on_exit(predictor: GatedPredictor):
    """Release a gated predictor when the block exits, normally or by an exception.

    Used as the inner manager in `async with env, gate_released_on_exit(...)`,
    so it exits before `PipelineEnv` cleanup: a held inference thread is
    always freed before any worker or batcher is closed, and a failing
    assertion cannot make cleanup wait for the gate's timeout.
    """
    try:
        yield
    finally:
        predictor.release.set()


def test_worker_dying_during_an_active_call_fails_over_and_its_stale_result_is_ignored(
    require_services, tmp_path: Path, monkeypatch, caplog
) -> None:
    """M3: worker A dies while it holds the job's Predict call; worker B finishes the job on attempt 1.

    Worker A is chosen first (0 vs 1 reported active jobs, same capacity) and
    its gated predictor holds the batch, so the call is provably in progress
    on A. A is then killed (`kill_worker`: gRPC stopped at once, registry
    record still HEALTHY). Asserts: the client fails over to B within the same
    attempt (one claim, one OK completion, attempts 1); B's result is the only
    one stored; after A's held inference is released and finishes, the Redis
    record is unchanged and the API still returns B's result; no reservation,
    call, image, message or key is left. The gate is always released in a
    `finally`, so a failing assertion cannot leave a thread blocked.
    """
    env = PipelineEnv(tmp_path)
    job_id = uuid4()  # pre-chosen, so cleanup knows the key even if the POST fails
    env.job_ids.append(job_id)
    install_api(monkeypatch, env, job_id)
    predictor_a = GatedPredictor("worker-a")
    predictor_b = FakeBatchPredictor("worker-b")
    expected = [{"label": "worker-b", "score": 0.75}, {"label": "runner-up", "score": 0.25}]
    caplog.set_level(logging.INFO, logger="app.services.remote_classifier")

    async def scenario(client: TestClient):
        """Run the flow on the shared loop; A's gate is released before env cleanup and again in `finally`."""
        try:
            async with env, gate_released_on_exit(predictor_a):
                worker_a = await env.start_worker(predictor_a)
                worker_b = await env.start_worker(predictor_b)
                await env.register("worker-a", worker_a, active_jobs=0)
                await env.register("worker-b", worker_b, active_jobs=1)
                assert_production_redis_timeout(env.store.redis)
                assert_production_redis_timeout(env.registry.redis)

                slots, claims, completions = [], [], []
                real_acquire, real_claim, real_complete = env.classifier.acquire, env.store.claim, env.store.complete

                async def recording_acquire():
                    """Call the real `acquire` unchanged and keep the slot it returns."""
                    slot = await real_acquire()
                    slots.append(slot)
                    return slot

                async def recording_claim(claim_job_id: UUID, **kwargs):
                    """Record the claimed job ID, then claim unchanged."""
                    claims.append(claim_job_id)
                    return await real_claim(claim_job_id, **kwargs)

                async def recording_complete(complete_job_id: UUID, **kwargs):
                    """Complete unchanged and record the outcome Redis returned."""
                    outcome = await real_complete(complete_job_id, **kwargs)
                    completions.append(outcome.value)
                    return outcome

                monkeypatch.setattr(env.classifier, "acquire", recording_acquire)
                monkeypatch.setattr(env.store, "claim", recording_claim)
                monkeypatch.setattr(env.store, "complete", recording_complete)

                image_path = await submit_job(env, client, job_id)  # checks the message is queued first
                env.start_consumer()

                async def call_held_by_a() -> bool:
                    """True once worker A is holding the job's call inside its predictor."""
                    return predictor_a.started.is_set() and worker_a.servicer.in_flight == 1

                await wait_until(call_held_by_a, "worker A to receive and hold the job's call")
                record = await env.read_job(job_id)
                assert record["status"] == "PROCESSING" and record["attempts"] == "1"
                assert len(slots) == 1 and slots[0].worker_id == "worker-a"
                assert worker_b.servicer.in_flight == 0 and predictor_b.batches == []

                await kill_worker(env, worker_a)  # mid-call: no drain, no draining heartbeat

                await wait_until(lambda: job_status_is(env, job_id, "COMPLETED"), "worker B to complete the job")

                async def settled() -> bool:
                    """True once B's call has ended, the image is gone and the reservation is released."""
                    return (
                        worker_b.servicer.in_flight == 0
                        and not image_path.exists()
                        and env.selector.total_in_flight == 0
                    )

                await wait_until(settled, "worker B's call to end and the job to be cleaned up")

                assert worker_a.servicer.in_flight == 0  # the killed call was cancelled on A
                assert predictor_a.batches == []  # A's inference is still held: B's result came first
                assert predictor_b.batches == [1]
                assert slots[0].tried_worker_ids == ["worker-a", "worker-b"]
                failovers = [r.getMessage() for r in caplog.records if "failing over to worker" in r.getMessage()]
                assert failovers == [
                    f"Job {job_id}: worker {env.address_of(worker_a)} failed (WorkerUnavailableError); "
                    "failing over to worker worker-b."
                ]
                after_a = await env.registry.get("worker-a")
                assert after_a.health is WorkerHealth.HEALTHY  # only the failed call revealed the death

                assert claims == [job_id]  # one attempt, never re-claimed
                assert completions == ["OK"]  # exactly one completion was written
                completed = await env.read_job(job_id)
                assert completed["status"] == "COMPLETED" and completed["attempts"] == "1"
                assert json.loads(completed["result"]) == expected
                assert not {"error", "last_error", "lease_token", "lease_expires_at"} & completed.keys()

                # Let A's stale inference finish, and close A's batcher so its batch task has ended.
                predictor_a.release.set()
                await worker_a.batcher.close(timeout=2.0)  # returns once the stale batch task has ended
                assert predictor_a.batches == [1]  # A really produced a (stale) answer
                assert await env.read_job(job_id) == completed  # ...which changed nothing in Redis
                assert completions == ["OK"]

                api = await asyncio.to_thread(client.get, f"/v1/jobs/{job_id}")
                assert api.status_code == 200, api.text
                assert api.json()["status"] == "COMPLETED" and api.json()["predictions"] == expected

                await env.stop_consumer()  # an un-ACKed message would return to the queue here
                assert await env.queue_counts() == QueueCounts(main=0, dead=0, delays={ms: 0 for ms in SHORT_DELAYS_MS})
                names = [env.topology.queue, env.topology.dead_letter_queue, *map(env.topology.delay_queue_name, env.topology.delays_ms)]
            return names
        finally:
            predictor_a.release.set()

    with TestClient(main_module.app) as client:
        queue_names = run_in_loop(scenario(client))

    registry_keys, job_keys, queues = run_in_loop(leftover_state(env.config, env.registry_prefix, env.job_ids, queue_names))
    assert registry_keys == [] and job_keys == [] and queues == []


# --- M3: a consumer crashes holding an unACKed job -> a second consumer recovers it ----

KEEP_REGISTERED_SECONDS = 2.0  # re-register well inside the 10 s healthy timeout


def keep_worker_registered(env: PipelineEnv, worker_id: str, running: RunningWorkerServer) -> asyncio.Task:
    """Re-register a worker every 2 s in a background task, standing in for its heartbeat sender.

    Called by the consumer-crash test, whose lease wait (30 s) is longer than
    one heartbeat stays fresh (10 s). The task is cancelled and awaited by a
    registered cleanup step, before the worker itself is stopped.
    """
    async def loop() -> None:
        """Record a fresh heartbeat, then wait; repeat until cancelled."""
        while True:
            await env.register(worker_id, running)
            await asyncio.sleep(KEEP_REGISTERED_SECONDS)

    task = asyncio.create_task(loop(), name=f"keep-registered-{worker_id}")
    env.add_cleanup(f"stop re-registering {worker_id}", lambda: cancel_task(task))
    return task


async def cancel_task(task: asyncio.Task) -> None:
    """Cancel a background test task and wait for it; its cancellation is swallowed, a crash is raised.

    Called by cleanup steps of the consumer-crash test.
    """
    if not task.done():
        task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


@dataclass
class SecondConsumer:
    """Consumer B of the consumer-crash test: its own store handle, selector, pool and processor."""

    store: JobStore
    selector: WorkerSelector
    processor: JobProcessor
    task: asyncio.Task | None = None


def build_second_consumer(env: PipelineEnv) -> SecondConsumer:
    """Build a second, independent processing stack on the same Redis, registry and test topology.

    Called by the consumer-crash test, like a second scheduler process would
    be configured: same settings and lease timing as `env.processor`, but its
    own `JobStore` object, `WorkerSelector` (so its reservations are counted
    separately) and client pool (closed by a registered cleanup step).
    """
    store = JobStore(env.redis, env.config.job_ttl_seconds)
    selector = WorkerSelector(env.registry, SelectorSettings(registry_cache_seconds=0))
    pool = InferenceClientPool.from_settings(env.config, timeout_seconds=10.0)
    env.add_cleanup("close consumer B's client pool", pool.close)
    processor = JobProcessor(
        store=store,
        storage=env.storage,
        classifier=RemoteClassifier(selector, pool),
        max_attempts=env.config.job_max_attempts,
        lease_seconds=env.config.job_lease_seconds,
        renew_interval_seconds=env.config.job_lease_renew_interval_seconds,
        max_processing_seconds=env.config.job_max_processing_seconds,
        retry_delays_ms=env.config.job_retry_delays_ms,
        busy_delay_ms=env.config.job_busy_delay_ms,
    )
    return SecondConsumer(store=store, selector=selector, processor=processor)


def start_second_consumer(env: PipelineEnv, second: SecondConsumer) -> asyncio.Task:
    """Run the real `consume()` loop for consumer B as a background task; cancelled during cleanup.

    Called by the consumer-crash test once consumer A holds the job, so B can
    only ever receive it as a redelivery.
    """
    second.task = asyncio.create_task(consume(env.config, second.processor), name=f"consumer-b-{env.suffix}")
    env.add_cleanup("stop consumer B", lambda: cancel_task(second.task))
    return second.task


async def redis_time(env: PipelineEnv) -> float:
    """Return Redis' own clock (`TIME`) in seconds, the clock leases are compared with."""
    seconds, microseconds = await env.inspect_redis.time()
    return seconds + microseconds / 1_000_000


def test_consumer_crash_redelivers_the_job_to_a_second_consumer_that_reclaims_it_after_the_lease(
    require_services, tmp_path: Path, monkeypatch
) -> None:
    """M3: consumer A crashes holding an unACKed, claimed job; consumer B recovers it on attempt 2.

    A claims the job (attempt 1) and its remote call is held by a gated
    predictor, so the message stays unACKed. B is started only then. A is
    crashed by cancelling its consumer mid-call (its lease heartbeat stops,
    nothing is written, its connection closes). Asserts: RabbitMQ redelivers
    the message to B (`redelivered` set); B's claims are BUSY while A's
    unrenewed lease is active and B reclaims only after it expired (Redis
    clock), with the production 30 s lease; the job is COMPLETED on attempt 2
    with B's single result; writes with A's old lease token are refused and
    change nothing; no reservation, call, image, message, queue or key is
    left. The gate is released before env cleanup, even on failure.
    """
    env = PipelineEnv(tmp_path)
    job_id = uuid4()
    env.job_ids.append(job_id)
    install_api(monkeypatch, env, job_id)
    predictor = GatedPredictor("recovered-tabby")
    expected = [{"label": "recovered-tabby", "score": 0.75}, {"label": "runner-up", "score": 0.25}]

    async def scenario(client: TestClient):
        """Run the flow on the shared loop; the gate is released before env cleanup and again in `finally`."""
        try:
            async with env, gate_released_on_exit(predictor):
                lease_seconds = env.config.job_lease_seconds
                assert lease_seconds == settings.job_lease_seconds and env.processor.lease_seconds == lease_seconds
                worker = await env.start_worker(predictor)
                await env.register("worker-only", worker)
                keep_worker_registered(env, "worker-only", worker)
                second = build_second_consumer(env)

                deliveries: list[tuple[str, bool]] = []  # (consumer, redelivered flag)
                a_claims: list[tuple[str, int, str]] = []  # (outcome, attempts, token)
                a_completes: list[str] = []
                b_claims: list[dict] = []  # outcome, attempts, Redis time after, lease seen before
                b_completes: list[str] = []
                real_handle = job_consumer.handle_delivery
                real_claim_a, real_complete_a = env.store.claim, env.store.complete
                real_claim_b, real_complete_b = second.store.claim, second.store.complete

                async def recording_handle(delivery, processor, *args, **kwargs):
                    """Note which consumer got the delivery and its `redelivered` flag, then handle it unchanged."""
                    deliveries.append(("B" if processor is second.processor else "A", bool(delivery.redelivered)))
                    return await real_handle(delivery, processor, *args, **kwargs)

                async def claim_a(claim_job_id: UUID, **kwargs):
                    """Claim unchanged for consumer A and record the outcome and token."""
                    result = await real_claim_a(claim_job_id, **kwargs)
                    a_claims.append((result.outcome.value, result.attempts, kwargs["token"]))
                    return result

                async def complete_a(complete_job_id: UUID, **kwargs):
                    """Record that consumer A tried to complete (it must never get that far), then complete."""
                    a_completes.append("called")
                    return await real_complete_a(complete_job_id, **kwargs)

                async def claim_b(claim_job_id: UUID, **kwargs):
                    """Snapshot the lease, claim unchanged for consumer B, and record the outcome with Redis time."""
                    before = await env.read_job(claim_job_id)
                    result = await real_claim_b(claim_job_id, **kwargs)
                    b_claims.append({
                        "outcome": result.outcome.value,
                        "attempts": result.attempts,
                        "time_after": await redis_time(env),
                        "lease_before": (before.get("lease_token"), before.get("lease_expires_at")),
                    })
                    return result

                async def complete_b(complete_job_id: UUID, **kwargs):
                    """Complete unchanged for consumer B and record the outcome Redis returned."""
                    outcome = await real_complete_b(complete_job_id, **kwargs)
                    b_completes.append(outcome.value)
                    return outcome

                monkeypatch.setattr(job_consumer, "handle_delivery", recording_handle)
                monkeypatch.setattr(env.store, "claim", claim_a)
                monkeypatch.setattr(env.store, "complete", complete_a)
                monkeypatch.setattr(second.store, "claim", claim_b)
                monkeypatch.setattr(second.store, "complete", complete_b)

                image_path = await submit_job(env, client, job_id)  # checks the message is queued first
                env.start_consumer()  # consumer A

                async def a_holds_the_job() -> bool:
                    """True once A has claimed attempt 1 and the worker is holding A's call."""
                    return bool(a_claims) and predictor.started.is_set() and worker.servicer.in_flight == 1

                await wait_until(a_holds_the_job, "consumer A to claim the job and hold its remote call")
                assert [claim[:2] for claim in a_claims] == [("CLAIMED", 1)]
                a_token = a_claims[0][2]
                held = await env.read_job(job_id)
                assert held["status"] == "PROCESSING" and held["attempts"] == "1" and held["lease_token"] == a_token
                a_lease_expires_at = float(held["lease_expires_at"])
                assert (await env.queue_counts()).main == 0  # A holds the only message, unACKed

                start_second_consumer(env, second)

                async def two_consumers() -> bool:
                    """True once both A and B consume from the main queue."""
                    return await main_queue_consumers(env) == 2

                await wait_until(two_consumers, "consumer B to start consuming next to A")
                assert [d[0] for d in deliveries] == ["A"]  # B had nothing to receive yet

                await env.stop_consumer()  # A crashes mid-call: heartbeat stops, connection closes, nothing written
                assert env.consumer_task.done()
                crashed = await env.read_job(job_id)
                assert crashed["status"] == "PROCESSING" and crashed["lease_token"] == a_token
                assert float(crashed["lease_expires_at"]) == a_lease_expires_at  # A wrote nothing on the way out
                predictor.release.set()  # free the worker (A's call is gone; its batch result is dropped)

                async def b_tried_once() -> bool:
                    """True once B has received the redelivered message and tried to claim it."""
                    return bool(b_claims)

                await wait_until(b_tried_once, "RabbitMQ to redeliver the job to consumer B")
                assert deliveries[:2] == [("A", False), ("B", True)]  # the original message, redelivered to B
                first = b_claims[0]
                assert first["outcome"] == "BUSY" and first["time_after"] < a_lease_expires_at  # lease still active

                await wait_until(
                    lambda: job_status_is(env, job_id, "COMPLETED"),
                    "consumer B to reclaim the job after A's lease expired and complete it",
                    timeout=lease_seconds + WAIT_TIMEOUT_SECONDS,
                )

                async def settled() -> bool:
                    """True once B's call has ended, the image is gone and no reservation is held."""
                    return (
                        worker.servicer.in_flight == 0
                        and not image_path.exists()
                        and env.selector.total_in_flight == 0
                        and second.selector.total_in_flight == 0
                    )

                await wait_until(settled, "the job to be cleaned up after completion")

                # B: BUSY while A's lease lived (never renewed after the crash), then one claim of attempt 2.
                outcomes = [claim["outcome"] for claim in b_claims]
                assert outcomes[-1] == "CLAIMED" and set(outcomes[:-1]) == {"BUSY"} and len(outcomes) >= 2
                assert b_claims[-1]["attempts"] == 2
                assert b_claims[-1]["time_after"] >= a_lease_expires_at  # reclaimed only after expiry (Redis clock)
                assert all(claim["lease_before"] == (a_token, held["lease_expires_at"]) for claim in b_claims)
                b_deliveries = [flag for consumer, flag in deliveries if consumer == "B"]
                assert b_deliveries[0] is True and not any(b_deliveries[1:])  # later ones are B's delayed copies
                assert len(b_deliveries) == len(b_claims) and [d for d in deliveries if d[0] == "A"] == [("A", False)]

                # Exactly one final result, written by B.
                assert a_completes == [] and b_completes == ["OK"]
                assert predictor.batches == [1, 1]  # A's dropped batch, then B's
                completed = await env.read_job(job_id)
                assert completed["status"] == "COMPLETED" and completed["attempts"] == "2"
                assert json.loads(completed["result"]) == expected
                assert not {"error", "last_error", "lease_token", "lease_expires_at"} & completed.keys()

                # A stale writer with A's old token (a crashed process that wakes up late) changes nothing.
                now = utc_now()
                stale = [PredictionItem(label="stale-from-a", score=1.0)]
                assert await real_complete_a(job_id, token=a_token, predictions=stale, now=now) is TransitionOutcome.ALREADY_FINISHED
                assert await env.store.fail(job_id, token=a_token, error="stale", now=now) is TransitionOutcome.ALREADY_FINISHED
                assert await env.store.release_for_retry(job_id, token=a_token, error="stale", now=now) is TransitionOutcome.ALREADY_FINISHED
                renewed = await env.store.renew_lease(job_id, token=a_token, lease_seconds=lease_seconds)
                assert renewed.outcome is TransitionOutcome.ALREADY_FINISHED
                assert await env.read_job(job_id) == completed

                api = await asyncio.to_thread(client.get, f"/v1/jobs/{job_id}")
                assert api.status_code == 200, api.text
                assert api.json()["status"] == "COMPLETED" and api.json()["predictions"] == expected

                await cancel_task(second.task)  # an un-ACKed message would return to the queue here
                assert await env.queue_counts() == QueueCounts(main=0, dead=0, delays={ms: 0 for ms in SHORT_DELAYS_MS})
                assert await main_queue_consumers(env) == 0
                names = [env.topology.queue, env.topology.dead_letter_queue, *map(env.topology.delay_queue_name, env.topology.delays_ms)]
            return names
        finally:
            predictor.release.set()

    with TestClient(main_module.app) as client:
        queue_names = run_in_loop(scenario(client))

    registry_keys, job_keys, queues = run_in_loop(leftover_state(env.config, env.registry_prefix, env.job_ids, queue_names))
    assert registry_keys == [] and job_keys == [] and queues == []


# --- M3: dead-letter handling through the real consumer ------------------------------
# These tests use the isolated test topology, declared by the production
# `declare_job_topology` with the production queue arguments (asserted below).
# The real `ml.jobs.dead` is only counted with a passive declare, before and
# after, to prove its existing messages are never consumed, deleted or added to.


async def production_dead_letter_count(env: PipelineEnv) -> int:
    """Return the message count of the real dead-letter queue (`settings.job_dead_letter_queue`); changes nothing.

    Called by the DLQ tests before and after the scenario. Uses a passive
    declare on a fresh admin channel: it reads the count and never consumes,
    creates, modifies or deletes anything.
    """
    channel = await env.admin.channel()
    try:
        queue = await channel.declare_queue(settings.job_dead_letter_queue, passive=True)
        return queue.declaration_result.message_count
    finally:
        await channel.close()


def assert_production_queue_arguments(env: PipelineEnv) -> None:
    """Check the test topology's DLQ and main-queue dead-lettering use the production arguments.

    Called by the DLQ tests: only names differ from the real topology, so what
    the test DLQ receives is what `ml.jobs.dead` would receive.
    """
    production = JobTopology.from_settings(settings)
    assert env.topology.dead_letter_queue_arguments() == production.dead_letter_queue_arguments()
    main, production_main = env.topology.main_queue_arguments(), production.main_queue_arguments()
    assert main.keys() == production_main.keys() and main["x-queue-type"] == production_main["x-queue-type"]
    assert main["x-dead-letter-exchange"] == env.topology.dead_letter_exchange


def record_delivery_actions(monkeypatch, actions: list[str]) -> None:
    """Record the action `handle_delivery` carried out for every delivery of this test, in order.

    Called by the DLQ tests before the consumer starts. Wraps the module
    function the real `consume()` calls (restored by `monkeypatch`); each
    delivery is still handled unchanged, then its returned `Action` is noted.
    """
    real_handle = job_consumer.handle_delivery

    async def recording_handle(delivery, processor, *args, **kwargs):
        """Handle the delivery unchanged and note the action that was performed."""
        action = await real_handle(delivery, processor, *args, **kwargs)
        actions.append(action.value)
        return action

    monkeypatch.setattr(job_consumer, "handle_delivery", recording_handle)


async def take_test_dead_letters(env: PipelineEnv) -> list[aio_pika.abc.AbstractIncomingMessage]:
    """Remove and return every message in this test's own DLQ (never the real `ml.jobs.dead`).

    Called by the DLQ tests once the consumer has stopped, to inspect the
    dead letters; taking them also leaves the test DLQ empty before cleanup.
    """
    channel = await env.admin.channel()
    try:
        queue = await channel.get_queue(env.topology.dead_letter_queue)
        assert queue.name != settings.job_dead_letter_queue
        messages = []
        while (message := await queue.get(no_ack=True, fail=False)) is not None:
            messages.append(message)
        return messages
    finally:
        await channel.close()


def assert_rejected_once_from_main_queue(env: PipelineEnv, dead: aio_pika.abc.AbstractIncomingMessage) -> None:
    """Check a dead letter's `x-death` metadata: rejected once from the test's main job queue.

    Called by the DLQ tests for the single message found in the test DLQ.
    """
    deaths = dead.headers["x-death"]
    assert len(deaths) == 1, deaths
    death = deaths[0]
    assert death["queue"] == env.topology.queue
    assert death["reason"] == "rejected"
    assert death["count"] == 1
    assert death["exchange"] == env.topology.exchange
    assert list(death["routing-keys"]) == [env.topology.routing_key]
    assert dead.headers["x-first-death-queue"] == env.topology.queue
    assert dead.headers["x-first-death-reason"] == "rejected"
    assert dead.delivery_mode == aio_pika.DeliveryMode.PERSISTENT


def test_malformed_message_is_rejected_by_the_real_consumer_into_the_dead_letter_queue(
    require_services, tmp_path: Path, monkeypatch, caplog
) -> None:
    """M3: a malformed job message published to the job queue is dead-lettered once by the real consumer.

    The body is JSON with a valid `job_id` but without the other required
    fields, published persistently to the test job exchange like a real job.
    Asserts: the real `consume()` performs REJECT (logged as malformed); the
    test DLQ (production arguments) then holds exactly that one message, with
    the same body and message ID and `x-death` naming the main queue, reason
    "rejected", count 1; nothing reached Redis, the image folder, a worker or
    a delay queue; the real `ml.jobs.dead` count is unchanged; cleanup leaves
    no queue or key behind.
    """
    caplog.set_level(logging.INFO, logger="app.workers.job_processor")
    env = PipelineEnv(tmp_path)
    job_id = uuid4()
    env.job_ids.append(job_id)  # never created; listed so cleanup and the leftover check cover it
    body = json.dumps({"schema_version": 1, "job_id": str(job_id)}).encode("utf-8")
    message_id = f"malformed-{env.suffix}"
    actions: list[str] = []
    record_delivery_actions(monkeypatch, actions)

    async def scenario():
        """Run the flow on the shared loop; `PipelineEnv` cleans up even if an assertion fails."""
        async with env:
            assert_production_queue_arguments(env)
            production_before = await production_dead_letter_count(env)
            channel = await env.admin.channel(publisher_confirms=True)
            try:
                # The same idempotent declaration the API and the consumer make.
                exchange = await declare_job_topology(channel, env.topology)
                await exchange.publish(
                    aio_pika.Message(
                        body=body,
                        content_type="application/json",
                        delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
                        message_id=message_id,
                    ),
                    routing_key=env.topology.routing_key,
                    mandatory=True,
                )
            finally:
                await channel.close()
            assert (await env.queue_counts()).main == 1  # queued before any consumer runs
            env.start_consumer()

            async def rejected() -> bool:
                """True once the consumer has handled the delivery."""
                return bool(actions)

            await wait_until(rejected, "the real consumer to handle the malformed message")
            await wait_until(lambda: _dead_count_is(env, 1), "the malformed message to reach the test DLQ")
            await env.stop_consumer()  # nothing un-ACKed may come back now

            assert actions == ["REJECT"]
            assert await env.queue_counts() == QueueCounts(main=0, dead=1, delays={ms: 0 for ms in SHORT_DELAYS_MS})
            dead_letters = await take_test_dead_letters(env)
            assert len(dead_letters) == 1
            dead = dead_letters[0]
            assert dead.body == body and dead.message_id == message_id
            assert_rejected_once_from_main_queue(env, dead)
            assert caplog.text.count(f"Rejecting malformed job message ({len(body)} bytes).") == 1

            assert await env.read_job(job_id) is None  # never claimed or created
            assert env.selector.total_in_flight == 0  # no worker was reserved
            assert list(env.image_dir.iterdir()) == []
            assert await env.queue_counts() == QueueCounts(main=0, dead=0, delays={ms: 0 for ms in SHORT_DELAYS_MS})
            assert await production_dead_letter_count(env) == production_before
            names = [env.topology.queue, env.topology.dead_letter_queue, *map(env.topology.delay_queue_name, env.topology.delays_ms)]
        return names

    queue_names = run_in_loop(scenario())

    registry_keys, job_keys, queues = run_in_loop(leftover_state(env.config, env.registry_prefix, env.job_ids, queue_names))
    assert registry_keys == [] and job_keys == [] and queues == []


def test_job_whose_image_is_missing_is_failed_once_and_dead_lettered_without_retry(
    require_services, tmp_path: Path, monkeypatch, caplog
) -> None:
    """M3: a job submitted through the API whose image disappears is FAILED and dead-lettered once, never retried.

    The job goes through the normal `POST /v1/jobs` path (record QUEUED,
    image stored, confirmed publish); the stored image is then deleted before
    the real consumer starts. A healthy worker is registered (reserve-before-
    claim needs one) but must never be called. Asserts: one claim (attempt 1)
    and REJECT; Redis shows FAILED with the "image missing" message and no
    lease, retry or result fields; the test DLQ (production arguments) holds
    exactly the original job message with `x-death` rejected once; no delay
    queue received a retry copy; the API reports FAILED with the error; no
    reservation, call, image, queue or key is left; the real `ml.jobs.dead`
    count is unchanged.
    """
    for name in ("app.workers.job_processor", "app.workers.job_consumer"):
        caplog.set_level(logging.INFO, logger=name)
    env = PipelineEnv(tmp_path)
    job_id = uuid4()
    env.job_ids.append(job_id)
    install_api(monkeypatch, env, job_id)
    predictor = FakeBatchPredictor("never-called")
    actions: list[str] = []
    record_delivery_actions(monkeypatch, actions)

    async def scenario(client: TestClient):
        """Run the flow on the shared loop; `PipelineEnv` cleans up even if an assertion fails."""
        async with env:
            assert_production_queue_arguments(env)
            production_before = await production_dead_letter_count(env)
            worker = await env.start_worker(predictor)
            await env.register("worker-unused", worker)

            claims: list[tuple[str, int]] = []
            real_claim = env.store.claim

            async def recording_claim(claim_job_id: UUID, **kwargs):
                """Claim unchanged and record the outcome and attempt number."""
                result = await real_claim(claim_job_id, **kwargs)
                claims.append((result.outcome.value, result.attempts))
                return result

            monkeypatch.setattr(env.store, "claim", recording_claim)

            image_path = await submit_job(env, client, job_id)  # checks the message is queued first
            image_path.unlink()  # the image disappears before any consumer runs
            queued = await env.read_job(job_id)
            assert queued["status"] == "QUEUED" and queued["attempts"] == "0"
            env.start_consumer()

            async def handled() -> bool:
                """True once the consumer has handled the job's delivery."""
                return bool(actions)

            await wait_until(handled, "the real consumer to handle the job")
            await wait_until(lambda: _dead_count_is(env, 1), "the job message to reach the test DLQ")
            await env.stop_consumer()  # nothing un-ACKed may come back now

            assert actions == ["REJECT"]
            assert claims == [("CLAIMED", 1)]  # one attempt, never retried
            failed = await env.read_job(job_id)
            assert failed["status"] == "FAILED" and failed["attempts"] == "1"
            assert failed["error"] == ERROR_IMAGE_MISSING
            assert not {"lease_token", "lease_expires_at", "last_error", "result"} & failed.keys()
            assert caplog.text.count(f"Job {job_id}: image missing; failing permanently.") == 1
            assert "delayed copy" not in caplog.text  # no retry copy was ever published

            assert await env.queue_counts() == QueueCounts(main=0, dead=1, delays={ms: 0 for ms in SHORT_DELAYS_MS})
            dead_letters = await take_test_dead_letters(env)
            assert len(dead_letters) == 1
            dead = dead_letters[0]
            original = JobMessage.model_validate_json(dead.body)
            assert original.job_id == job_id and original.image_ref == image_path.name
            assert dead.message_id == str(job_id)
            assert_rejected_once_from_main_queue(env, dead)

            assert predictor.batches == [] and worker.servicer.in_flight == 0
            assert env.selector.total_in_flight == 0
            assert list(env.image_dir.iterdir()) == []
            api = await asyncio.to_thread(client.get, f"/v1/jobs/{job_id}")
            assert api.status_code == 200, api.text
            assert api.json()["status"] == "FAILED" and api.json()["error"] == ERROR_IMAGE_MISSING
            assert api.json()["predictions"] is None
            assert await env.read_job(job_id) == failed  # nothing changed after the REJECT
            assert await env.queue_counts() == QueueCounts(main=0, dead=0, delays={ms: 0 for ms in SHORT_DELAYS_MS})
            assert await production_dead_letter_count(env) == production_before
            names = [env.topology.queue, env.topology.dead_letter_queue, *map(env.topology.delay_queue_name, env.topology.delays_ms)]
        return names

    with TestClient(main_module.app) as client:
        queue_names = run_in_loop(scenario(client))

    registry_keys, job_keys, queues = run_in_loop(leftover_state(env.config, env.registry_prefix, env.job_ids, queue_names))
    assert registry_keys == [] and job_keys == [] and queues == []


async def _dead_count_is(env: PipelineEnv, expected: int) -> bool:
    """Return True if the test DLQ holds exactly `expected` ready messages (passive declare)."""
    return (await env.queue_counts()).dead == expected
