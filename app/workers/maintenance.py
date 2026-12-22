"""Maintenance process: runs the job recovery sweep periodically (M3.4).

Run from the project root (with the containers up and `.env` present):

    python -m app.workers.maintenance

It is a small, separate process: it loads no ML model, no torch and no
FastAPI, only the Redis and RabbitMQ clients. On startup it runs one
`JobRecoverySweep` at once, then one every `JOB_RECOVERY_INTERVAL_SECONDS`
(measured from the end of a sweep, so sweeps never overlap). Each sweep
republishes jobs whose Redis record says QUEUED/PROCESSING but whose
RabbitMQ message is probably gone; workers then process them normally.

Redis or RabbitMQ being down never stops the process: that sweep ends early
(see `SweepReport`) and the next one tries again. SIGINT (Ctrl+C) or SIGTERM
stops it: a running sweep is cancelled (safe, because each recovery mark is
an atomic Redis step and an interrupted publish is retried by a later sweep),
then the Redis and RabbitMQ connections are closed. Several maintenance
processes may run at once without a lock: the atomic mark lets only one of
them republish a given job.
"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import logging
import signal

from app.core.config import Settings, settings
from app.services.job_queue import JobPublisher, create_job_publisher
from app.services.job_recovery import JobRecoverySweep, RecoverySettings, SweepReport
from app.services.job_store import JobStore, create_redis_client

logger = logging.getLogger(__name__)


@dataclass
class MaintenanceComponents:
    """What the maintenance loop runs and owns: the sweep plus the clients to close."""

    sweep: JobRecoverySweep
    store: JobStore
    publisher: JobPublisher


def recovery_settings_from(config: Settings) -> RecoverySettings:
    """Build the sweep's validated settings from the application settings.

    Called by `create_maintenance` with the loaded settings; returns
    `RecoverySettings` (which raises `ValueError` if a combination is
    invalid). Each `JOB_RECOVERY_*` variable is already checked to be a
    positive integer when the settings are loaded.
    """
    return RecoverySettings(
        queued_stale_seconds=config.job_recovery_queued_stale_seconds,
        processing_grace_seconds=config.job_recovery_processing_grace_seconds,
        remark_interval_seconds=config.job_recovery_remark_interval_seconds,
        max_marks_per_sweep=config.job_recovery_max_marks_per_sweep,
        scan_count=config.job_recovery_scan_count,
    )


def create_maintenance(config: Settings) -> MaintenanceComponents:
    """Construct the Redis store, the job publisher and the sweep from settings.

    Called by `run_maintenance` once at startup. Reuses the same factories
    as the API (`create_redis_client` + `JobStore`, `create_job_publisher`),
    so connection options, timeouts, topology and publisher confirms are
    identical. Nothing connects yet: Redis connects on first use and the
    publisher on first publish, so the process starts even while a backing
    service is down. Raises `ValueError` for invalid recovery settings.
    """
    recovery_settings = recovery_settings_from(config)
    store = JobStore(create_redis_client(config), config.job_ttl_seconds)
    publisher = create_job_publisher(config)
    sweep = JobRecoverySweep(store=store, publisher=publisher, settings=recovery_settings)
    return MaintenanceComponents(sweep=sweep, store=store, publisher=publisher)


async def wait_for_stop(stop: asyncio.Event, timeout: float) -> None:
    """Wait until `stop` is set or `timeout` seconds pass, whichever comes first.

    Called by `run_maintenance` between sweeps (tests inject a fake that
    records the timeout instead of waiting).
    """
    try:
        await asyncio.wait_for(stop.wait(), timeout)
    except TimeoutError:
        pass


async def run_one_sweep(sweep: JobRecoverySweep, stop: asyncio.Event) -> SweepReport | None:
    """Run one sweep, cancelling it if shutdown is requested meanwhile.

    Called by `run_maintenance`. Returns the sweep's report, or None when the
    sweep was cancelled by shutdown or failed unexpectedly (logged; the
    sweep itself never raises for Redis or RabbitMQ problems).
    """
    sweep_task = asyncio.create_task(sweep.sweep())
    stop_task = asyncio.create_task(stop.wait())
    try:
        await asyncio.wait({sweep_task, stop_task}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        stop_task.cancel()
    if not sweep_task.done():
        sweep_task.cancel()
        try:
            await sweep_task
        except asyncio.CancelledError:
            pass
        logger.info("Recovery sweep interrupted by shutdown.")
        return None
    try:
        return sweep_task.result()
    except Exception:
        logger.exception("Recovery sweep failed unexpectedly; the next sweep will run as usual.")
        return None


async def run_maintenance(
    config: Settings = settings,
    *,
    stop: asyncio.Event | None = None,
    components_factory: Callable[[Settings], MaintenanceComponents] = create_maintenance,
    wait: Callable[[asyncio.Event, float], Awaitable[None]] = wait_for_stop,
) -> int:
    """Run sweeps until `stop` is set, then close the owned connections.

    Called by `main` (and by tests with their own stop event, factory and
    wait function). Sweeps once immediately, then waits
    `JOB_RECOVERY_INTERVAL_SECONDS` after each sweep. A sweep's failure never
    ends the loop. Always closes the publisher and the Redis store, even if
    the loop is cancelled. Returns the number of sweeps that completed.
    """
    stop = stop or asyncio.Event()
    components = components_factory(config)
    interval = config.job_recovery_interval_seconds
    logger.info(
        "Maintenance started: recovery sweep every %d s (%s).", interval, components.sweep.settings
    )
    completed = 0
    try:
        while not stop.is_set():
            report = await run_one_sweep(components.sweep, stop)
            if report is not None:
                completed += 1
            if stop.is_set():
                break
            await wait(stop, interval)
    finally:
        await close_components(components)
        logger.info("Maintenance stopped after %d sweep(s).", completed)
    return completed


async def close_components(components: MaintenanceComponents) -> None:
    """Close the publisher's RabbitMQ connection and the Redis client; never raises.

    Called by `run_maintenance` on exit. Each is closed even if the other
    fails; errors are only logged.
    """
    for name, component in (("RabbitMQ publisher", components.publisher), ("Redis store", components.store)):
        try:
            await component.close()
        except Exception:
            logger.warning("Ignoring error while closing the %s.", name, exc_info=True)


def install_stop_handlers(stop: asyncio.Event) -> Callable[[], None]:
    """Make SIGINT and SIGTERM set `stop`; return a function that restores the old handlers.

    Called by `serve` inside the running event loop. Uses the loop's signal
    support where available (Linux/macOS); on Windows, where it is missing,
    falls back to `signal.signal` with a thread-safe hand-off to the loop.
    """
    loop = asyncio.get_running_loop()
    restorers: list[Callable[[], None]] = []
    for signum in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(signum, stop.set)
            restorers.append(lambda signum=signum: loop.remove_signal_handler(signum))
        except (NotImplementedError, RuntimeError):
            previous = signal.signal(signum, lambda *_: loop.call_soon_threadsafe(stop.set))
            restorers.append(lambda signum=signum, previous=previous: signal.signal(signum, previous))

    def restore() -> None:
        """Put back the signal handlers that were active before."""
        for restorer in restorers:
            restorer()

    return restore


async def serve(config: Settings = settings) -> int:
    """Run the maintenance loop with signal-driven graceful shutdown.

    Called by `main`; returns the number of completed sweeps.
    """
    stop = asyncio.Event()
    restore = install_stop_handlers(stop)
    try:
        return await run_maintenance(config, stop=stop)
    finally:
        restore()


def main() -> None:
    """Command-line entry point: configure logging and run until SIGINT/SIGTERM.

    Called by `python -m app.workers.maintenance` with no arguments.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    asyncio.run(serve())


if __name__ == "__main__":
    main()
