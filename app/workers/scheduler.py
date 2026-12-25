"""Torch-free job scheduler: consumes RabbitMQ jobs and runs them on remote gRPC workers (M4.5e).

Run from the project root (with the containers up, `.env` present, the
WorkerManager and at least one gRPC inference worker running):

    python -m app.workers.scheduler

It uses the same queue, Redis job records, leases, retries, delay queues and
dead-letter queue as `python -m app.workers.inference_worker`; only the place
where inference runs differs. For each message, `JobProcessor` first reserves
the least-loaded HEALTHY worker from the Redis worker registry
(`RemoteClassifier` + `WorkerSelector`), then claims the job, sends the image
over gRPC (`InferenceClientPool`), stores the result and lets the consumer
ACK. Run either this scheduler or the local inference worker against the
same queue, not both.

This process imports no torch, torchvision, PIL or FastAPI and loads no
model. On SIGINT/SIGTERM it stops taking new messages, lets the job it is
handling finish (result stored, then ACK) for up to
SCHEDULER_SHUTDOWN_GRACE_SECONDS (35 s by default), and only then cancels
it; a cancelled job is never ACKed, so RabbitMQ redelivers it. Its
connections are closed after the consumer has stopped.

Metrics (M4 monitoring): with SCHEDULER_METRICS_PORT set (0, the default,
disables it), the scheduler serves Prometheus metrics on
`http://METRICS_HOST:SCHEDULER_METRICS_PORT/metrics` from a background
thread: job deliveries and processing time (`job_consumer`) and end-to-end
job latency (`job_processor`). It starts before anything else is built, so a
busy port fails startup at once, and stops after everything else has closed.
"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import logging
import math
import sys

from app.core.config import Settings, settings
from app.core.metrics import MetricsServerError, start_metrics_server, stop_metrics_server, validate_metrics_address
from app.services.image_storage import LocalImageStorage
from app.services.job_queue import JobTopologyMismatchError
from app.services.job_store import JobStore, create_redis_client
from app.services.remote_classifier import InferenceClientPool, RemoteClassifier
from app.services.worker_registry import RegistrySettings, WorkerRegistry
from app.services.worker_selector import SelectorSettings, WorkerSelector
from app.workers.job_consumer import RECONNECT_DELAY_SECONDS, consume
from app.workers.job_processor import JobProcessor
from app.workers.lease_heartbeat import HeartbeatTiming
from app.workers.maintenance import install_stop_handlers, wait_for_stop
from app.workers.worker_manager import create_registry

# After the grace period, a cancelled consumer still closes its RabbitMQ
# iterator, which sends `basic.cancel` and waits for the reply. Against a
# broker that keeps the TCP connection open but answers nothing, that wait
# would last until aiormq's heartbeat detection (about 3 minutes). A second
# cancellation after this window aborts that call; aiormq then only queues a
# channel close, and `connection.close()` waits at most 2 s for its reader.
CANCEL_CLEANUP_SECONDS = 5.0

logger = logging.getLogger(__name__)

RegistryFactory = Callable[[Settings, RegistrySettings], WorkerRegistry]
ConsumeFunction = Callable[..., Awaitable[None]]  # consume(config, processor, *, stop)


@dataclass
class SchedulerComponents:
    """Everything one scheduler process owns, built once by `create_scheduler`.

    `processor` is what the consumer calls; `store`, `registry` and `pool`
    hold the process's Redis clients and gRPC channels and are closed by
    `close_components` on exit. `selector` and `classifier` are kept for
    logging and tests.
    """

    store: JobStore
    registry: WorkerRegistry
    selector: WorkerSelector
    pool: InferenceClientPool
    classifier: RemoteClassifier
    processor: JobProcessor


def create_scheduler(config: Settings, *, registry_factory: RegistryFactory = create_registry) -> SchedulerComponents:
    """Build the remote-inference processing stack from `config`; connects to nothing yet.

    Called by `run_scheduler` once at startup (tests pass their own
    `registry_factory`, e.g. one with a key prefix). Lease and registry
    timing are validated first, so invalid settings raise `ValueError` before
    any client is created. The registry reads the WorkerManager's keys (no
    prefix) with the same timing as the manager (`RegistrySettings.from_settings`);
    the selector and client pool use their code defaults (per-worker limit 8,
    1 s registry cache, 30 s call deadline, 2 worker tries per attempt).
    Redis clients and gRPC channels open lazily on first use.
    """
    HeartbeatTiming(
        lease_seconds=config.job_lease_seconds,
        interval_seconds=config.job_lease_renew_interval_seconds,
        max_processing_seconds=config.job_max_processing_seconds,
    )
    registry_settings = RegistrySettings.from_settings(config)
    store = JobStore(create_redis_client(config), config.job_ttl_seconds)
    registry = registry_factory(config, registry_settings)
    selector = WorkerSelector(registry, SelectorSettings())
    pool = InferenceClientPool.from_settings(config)
    classifier = RemoteClassifier(selector, pool)
    processor = JobProcessor(
        store=store,
        storage=LocalImageStorage(config.image_storage_dir),
        classifier=classifier,
        max_attempts=config.job_max_attempts,
        lease_seconds=config.job_lease_seconds,
        renew_interval_seconds=config.job_lease_renew_interval_seconds,
        max_processing_seconds=config.job_max_processing_seconds,
        retry_delays_ms=config.job_retry_delays_ms,
        busy_delay_ms=config.job_busy_delay_ms,
    )
    return SchedulerComponents(store, registry, selector, pool, classifier, processor)


async def close_components(components: SchedulerComponents) -> None:
    """Close the gRPC client pool, then the registry's and the job store's Redis clients; never raises.

    Called by `run_scheduler` on exit, only after the consumer has stopped,
    so no inference call is still using a channel (closing the pool under a
    running call would turn it into a failed attempt). Each resource is
    closed even if an earlier one fails; errors are only logged.
    """
    for name, close in (
        ("inference client pool", components.pool.close),
        ("worker registry", components.registry.close),
        ("job store", components.store.close),
    ):
        try:
            await close()
        except Exception:
            logger.warning("Ignoring error while closing the %s.", name, exc_info=True)


async def stop_task(task: asyncio.Task) -> None:
    """Cancel `task` (if still running) and wait until it has fully finished.

    Called by `run_scheduler` when it stops or is itself cancelled. The
    task's own `CancelledError` or failure is swallowed here (it was already
    logged or is irrelevant at shutdown); a cancellation of the caller while
    waiting still propagates.
    """
    if not task.done():
        task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        current = asyncio.current_task()
        if current is not None and current.cancelling():  # the caller itself was cancelled
            raise
    except Exception:
        pass


def validate_shutdown_grace(seconds: float) -> float:
    """Return the shutdown grace period if it is a finite number of seconds above 0; else raise `ValueError`.

    Called by `run_scheduler` before anything is built, so `main` reports a
    bad value (for example from a `Settings` built in code; `.env` values are
    already checked by `env_int`) as one line and exits 1.
    """
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"SCHEDULER_SHUTDOWN_GRACE_SECONDS must be greater than zero, got {seconds!r}.")
    return float(seconds)


async def drain_consumer(consumer: asyncio.Task, grace_seconds: float) -> None:
    """Wait up to `grace_seconds` for a stopping consumer to finish its current delivery, then cancel it.

    Called by `run_scheduler` after `stop` is set (the consumer has already
    stopped taking new messages). A delivery that finishes in time has been
    handled completely, including its ACK, REJECT or delayed copy. If the
    period expires, the consumer is cancelled: the unfinished job's message
    is never ACKed (the ACK happens only after the result is stored), so
    RabbitMQ redelivers it and the existing lease and BUSY rules apply. A
    consumer still running `CANCEL_CLEANUP_SECONDS` after that cancellation
    (its RabbitMQ close is waiting on a broker that does not answer) is
    cancelled a second time, which aborts that wait; then it is awaited to
    the end. If the caller is cancelled while waiting, the consumer is not
    cancelled here; `run_scheduler` does that.
    """
    if not consumer.done():
        logger.info("Shutdown requested: finishing the current delivery (up to %g s).", grace_seconds)
        done, _ = await asyncio.wait({consumer}, timeout=grace_seconds)
        if not done:
            logger.warning(
                "Shutdown grace period of %g s expired; cancelling the unfinished job. It is not ACKed: "
                "RabbitMQ redelivers it and the job's lease and retry rules apply.",
                grace_seconds,
            )
            consumer.cancel()
            cleanup_seconds = CANCEL_CLEANUP_SECONDS  # read at call time so tests can shorten it
            done, _ = await asyncio.wait({consumer}, timeout=cleanup_seconds)
            if not done:
                logger.warning(
                    "Consumer still closing %g s after cancellation (RabbitMQ not answering); cancelling it again.",
                    cleanup_seconds,
                )
            await stop_task(consumer)
            return
    if not consumer.cancelled() and consumer.exception() is not None:
        logger.warning("Consumer ended with an error during shutdown.", exc_info=consumer.exception())


async def run_scheduler(
    config: Settings = settings,
    *,
    stop: asyncio.Event | None = None,
    components_factory: Callable[[Settings], SchedulerComponents] = create_scheduler,
    consume_fn: ConsumeFunction = consume,
    reconnect_delay_seconds: float = RECONNECT_DELAY_SECONDS,
    shutdown_grace_seconds: float | None = None,
) -> None:
    """Consume the job queue with the remote processor until `stop` is set, reconnecting after failures.

    Called by `serve` (and by tests with their own stop event, factory,
    consume function, delay and grace). The grace period
    (`SCHEDULER_SHUTDOWN_GRACE_SECONDS` unless given) is validated first,
    then the components are built once and `consume` (from `job_consumer`)
    runs as a task with the same `stop` event. When the connection fails or
    is lost it logs why, exactly like the local worker (an incompatible queue
    is an error with the migration instruction, and nothing is deleted),
    waits `reconnect_delay_seconds` or until `stop`, and reconnects.

    Graceful shutdown: once `stop` is set the consumer takes no new message,
    and the delivery it is handling may finish within the grace period
    (`drain_consumer`); only then is it cancelled. If this coroutine itself
    is cancelled without `stop`, the consumer is cancelled at once. Either
    way the consumer is fully stopped before `close_components` runs.

    Metrics: the metrics address (METRICS_HOST, SCHEDULER_METRICS_PORT) is
    validated with the grace period (`ValueError`). If the port is not 0, the
    metrics server starts before the components are built (a busy port
    raises `MetricsServerError` with nothing built) and is stopped in a
    `finally` after the components are closed, on every exit path.
    """
    grace_seconds = validate_shutdown_grace(
        config.scheduler_shutdown_grace_seconds if shutdown_grace_seconds is None else shutdown_grace_seconds
    )
    validate_metrics_address(config.metrics_host, config.scheduler_metrics_port)
    stop = stop or asyncio.Event()
    metrics_port = start_metrics_server(config.metrics_host, config.scheduler_metrics_port)
    try:
        await _consume_until_stopped(
            config, stop, components_factory, consume_fn, reconnect_delay_seconds, grace_seconds
        )
    finally:
        if metrics_port is not None:
            stop_metrics_server()


async def _consume_until_stopped(
    config: Settings,
    stop: asyncio.Event,
    components_factory: Callable[[Settings], SchedulerComponents],
    consume_fn: ConsumeFunction,
    reconnect_delay_seconds: float,
    grace_seconds: float,
) -> None:
    """Build the components, consume with reconnects until `stop`, drain, then close everything.

    Called only by `run_scheduler`, with its validated grace period, while
    the metrics server (if enabled) is running. This is the body of
    `run_scheduler` from before M4 monitoring, unchanged: see that docstring
    for the reconnect and graceful-shutdown rules.
    """
    components = components_factory(config)
    logger.info(
        "Scheduler started: consuming %r, remote workers from the registry (%s), shutdown grace %g s.",
        config.job_queue, components.selector.settings, grace_seconds,
    )
    consumer: asyncio.Task | None = None
    try:
        while not stop.is_set():
            consumer = asyncio.create_task(
                consume_fn(config, components.processor, stop=stop), name="scheduler-consume"
            )
            stopper = asyncio.create_task(stop.wait(), name="scheduler-stop-wait")
            try:
                await asyncio.wait({consumer, stopper}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                await stop_task(stopper)
            if stop.is_set():
                break
            error = consumer.exception()
            if isinstance(error, JobTopologyMismatchError):
                logger.error("%s Retrying in %.0f s.", error, reconnect_delay_seconds)
            elif error is not None:
                logger.warning(
                    "RabbitMQ connection failed or was lost; retrying in %.0f s.",
                    reconnect_delay_seconds,
                    exc_info=error,
                )
            else:
                logger.warning("RabbitMQ consumer stopped; reconnecting in %.0f s.", reconnect_delay_seconds)
            consumer = None
            await wait_for_stop(stop, reconnect_delay_seconds)
    finally:
        try:
            if consumer is not None:
                try:
                    if stop.is_set():
                        await drain_consumer(consumer, grace_seconds)
                finally:
                    await stop_task(consumer)  # no-op once drained; re-raises if this coroutine was cancelled ...
        finally:
            await close_components(components)  # ... so closing must not depend on it
            logger.info("Scheduler stopped.")


async def serve(
    config: Settings = settings,
    *,
    components_factory: Callable[[Settings], SchedulerComponents] = create_scheduler,
    consume_fn: ConsumeFunction = consume,
) -> None:
    """Run the scheduler with SIGINT/SIGTERM handlers that stop it; restore the old handlers afterwards.

    Called by `main` (tests pass a fake factory and consume function). Uses
    the project's `install_stop_handlers`, shared with the maintenance
    process, the WorkerManager and the inference server, which falls back to
    `signal.signal` on Windows.
    """
    stop = asyncio.Event()
    restore = install_stop_handlers(stop)
    try:
        await run_scheduler(config, stop=stop, components_factory=components_factory, consume_fn=consume_fn)
    finally:
        restore()


def main() -> None:
    """Command-line entry point: `python -m app.workers.scheduler`.

    Configures logging and runs until SIGINT/SIGTERM (Ctrl+C). Invalid
    settings, and a metrics port that cannot be served
    (`MetricsServerError`), are logged as one clear line and exit with
    status 1.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        asyncio.run(serve())
    except (ValueError, MetricsServerError) as exc:
        logger.error("Scheduler failed to start: %s", exc)
        sys.exit(1)
    except KeyboardInterrupt:
        logger.info("Scheduler interrupted.")


if __name__ == "__main__":
    main()
