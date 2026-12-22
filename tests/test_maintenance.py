"""Unit tests for the M3.4c maintenance process (`app.workers.maintenance`).

The loop is driven with an injected wait function and stop event, so timing
is deterministic and nothing sleeps. Sweeps are either recording fakes or
the real `JobRecoverySweep` on `FakeRecoveryStore`/`FakePublisher`. Tests
that need the real Redis and RabbitMQ (isolated keys and test queues) live in
`test_job_infrastructure_integration.py`.
"""

import asyncio
from dataclasses import replace
import os
import signal
import subprocess
import sys
from uuid import uuid4

import pytest

from app.core.config import PROJECT_ROOT, settings
from app.services.job_queue import JobPublishFailedError, JobPublisher, JobTopology
from app.services.job_recovery import (
    STOP_PUBLISH_FAILED,
    STOP_REDIS_UNAVAILABLE,
    JobRecoverySweep,
    RecoverySettings,
    SweepReport,
)
from app.services.job_store import JobStore, JobStoreError
from app.workers import maintenance
from app.workers.maintenance import (
    MaintenanceComponents,
    create_maintenance,
    install_stop_handlers,
    recovery_settings_from,
    run_maintenance,
)
from job_fakes import FakePublisher, FakeRecoveryStore

CONFIG = replace(
    settings,
    job_recovery_interval_seconds=42,
    job_recovery_queued_stale_seconds=301,
    job_recovery_processing_grace_seconds=61,
    job_recovery_remark_interval_seconds=302,
    job_recovery_max_marks_per_sweep=7,
    job_recovery_scan_count=11,
)


class FakeClosable:
    """Stand-in for the store or publisher: records `close()`, optionally failing."""

    def __init__(self, error: Exception | None = None) -> None:
        """Start open; `error` is raised by `close()` if given.

        Called by tests.
        """
        self.closed = False
        self.error = error

    async def close(self) -> None:
        """Mark closed, then raise the configured error if any.

        Called by `close_components`.
        """
        self.closed = True
        if self.error:
            raise self.error


class ScriptedSweep:
    """Sweep stand-in that logs each call and returns or raises scripted results."""

    def __init__(self, events: list[str], results: list | None = None) -> None:
        """Share the test's event log; `results` are consumed one per sweep.

        Called by tests. A result may be a `SweepReport`, an exception to
        raise, or an `asyncio.Event` to block on (a sweep still running).
        """
        self.events = events
        self.results = list(results or [])
        self.settings = RecoverySettings()

    async def sweep(self) -> SweepReport:
        """Record "sweep", then return, raise or block as scripted.

        Called by `run_one_sweep`.
        """
        self.events.append("sweep")
        result = self.results.pop(0) if self.results else SweepReport()
        if isinstance(result, Exception):
            raise result
        if isinstance(result, asyncio.Event):
            await result.wait()
            return SweepReport()
        return result


class RecordingSweep:
    """Wrap a real `JobRecoverySweep`, logging calls and keeping each report."""

    def __init__(self, inner: JobRecoverySweep, events: list[str]) -> None:
        """Keep the real sweep and the test's event log.

        Called by tests.
        """
        self.inner = inner
        self.events = events
        self.settings = inner.settings
        self.reports: list[SweepReport] = []

    async def sweep(self) -> SweepReport:
        """Run the real sweep, record "sweep" and keep its report.

        Called by `run_one_sweep`.
        """
        self.events.append("sweep")
        report = await self.inner.sweep()
        self.reports.append(report)
        return report


def components(sweep, store=None, publisher=None) -> MaintenanceComponents:
    """Bundle a sweep with closable fakes as the loop's owned components.

    Called by tests; returns `MaintenanceComponents`.
    """
    return MaintenanceComponents(sweep=sweep, store=store or FakeClosable(), publisher=publisher or FakeClosable())


def stopping_wait(events: list[str], stop: asyncio.Event, after: int, on_wait=None):
    """Return a fake wait that logs its timeout and sets `stop` on the `after`-th call.

    Called by tests in place of `wait_for_stop`; `on_wait` (optional) runs
    on each call, for example to advance a fake clock.
    """
    calls = {"count": 0}

    async def wait(stop_event: asyncio.Event, timeout: float) -> None:
        """Record the wait, run the hook, and stop the loop when it is time."""
        calls["count"] += 1
        events.append(f"wait {timeout}")
        if on_wait:
            on_wait()
        if calls["count"] >= after:
            stop.set()

    return wait


def run_loop(owned: MaintenanceComponents, *, stop_after_waits: int, config=CONFIG, on_wait=None, events=None):
    """Run `run_maintenance` with fakes until the given number of waits; return (sweeps, events).

    Called by loop tests.
    """
    events = events if events is not None else []

    async def scenario() -> int:
        """Create the stop event inside the loop and run maintenance."""
        stop = asyncio.Event()
        return await run_maintenance(
            config, stop=stop, components_factory=lambda _config: owned,
            wait=stopping_wait(events, stop, stop_after_waits, on_wait),
        )

    return asyncio.run(scenario()), events


# --- Configuration and construction ---------------------------------------------


def test_recovery_settings_come_from_the_configuration() -> None:
    """Verify every JOB_RECOVERY_* value reaches the sweep settings (nothing hardcoded).

    Called by pytest with distinct, non-default values.
    """
    assert recovery_settings_from(CONFIG) == RecoverySettings(
        queued_stale_seconds=301, processing_grace_seconds=61, remark_interval_seconds=302,
        max_marks_per_sweep=7, scan_count=11,
    )


def test_default_recovery_configuration_matches_the_design() -> None:
    """Verify the shipped defaults: 60 s interval, 300/60/300 s thresholds, 100 marks, COUNT 100.

    Called by pytest; skipped if the environment overrides any of them.
    """
    names = [name for name in os.environ if name.startswith("JOB_RECOVERY_")]
    if names:
        pytest.skip(f"environment overrides {names}")
    assert (settings.job_recovery_interval_seconds, settings.job_recovery_queued_stale_seconds,
            settings.job_recovery_processing_grace_seconds, settings.job_recovery_remark_interval_seconds,
            settings.job_recovery_max_marks_per_sweep, settings.job_recovery_scan_count) == (60, 300, 60, 300, 100, 100)


def test_create_maintenance_wires_existing_redis_and_publisher_factories_without_connecting() -> None:
    """Verify the store, publisher and sweep are built from settings and nothing connects yet.

    Called by pytest; asserts the Redis client options, the publisher's
    topology and confirm timeout, and that the sweep uses exactly these two.
    """
    built = create_maintenance(CONFIG)

    assert isinstance(built.store, JobStore) and built.store.ttl_seconds == CONFIG.job_ttl_seconds
    options = built.store.redis.connection_pool.connection_kwargs
    assert (options["host"], options["port"], options["db"]) == (CONFIG.redis_host, CONFIG.redis_port, CONFIG.redis_db)
    assert options["socket_timeout"] == CONFIG.redis_timeout_seconds
    assert isinstance(built.publisher, JobPublisher)
    assert built.publisher.topology == JobTopology.from_settings(CONFIG)
    assert built.publisher.confirm_timeout_seconds == CONFIG.publish_confirm_timeout_seconds
    assert built.publisher._connection is None
    assert built.sweep.store is built.store and built.sweep.publisher is built.publisher
    assert built.sweep.settings == recovery_settings_from(CONFIG)
    asyncio.run(maintenance.close_components(built))


def test_invalid_combination_is_rejected_before_anything_is_built() -> None:
    """Verify settings that pass `env_int` but are unsafe for the sweep raise at startup.

    Called by pytest with a zero SCAN count passed directly, bypassing the
    environment check, so `RecoverySettings` validation is what refuses it.
    """
    with pytest.raises(ValueError):
        create_maintenance(replace(CONFIG, job_recovery_scan_count=0))


@pytest.mark.parametrize(
    ("name", "value"),
    [("JOB_RECOVERY_INTERVAL_SECONDS", "0"), ("JOB_RECOVERY_QUEUED_STALE_SECONDS", "-5"),
     ("JOB_RECOVERY_MAX_MARKS_PER_SWEEP", "many")],
)
def test_process_refuses_invalid_environment_at_startup(name: str, value: str) -> None:
    """Verify `python -m app.workers.maintenance` exits with the variable named for a bad value.

    Called by pytest per invalid variable. The error happens while the
    settings load, before any Redis or RabbitMQ connection is attempted.
    """
    env = {**os.environ, name: value, "PYTHONDONTWRITEBYTECODE": "1"}
    completed = subprocess.run(
        [sys.executable, "-m", "app.workers.maintenance"], cwd=PROJECT_ROOT, env=env,
        capture_output=True, text=True, timeout=60,
    )

    assert completed.returncode != 0
    assert name in completed.stderr and "ValueError" in completed.stderr


def test_maintenance_never_imports_the_ml_stack() -> None:
    """Verify building the maintenance components loads no torch, model or API code.

    Called by pytest; runs in a fresh interpreter, because this test session
    has already imported torch for other tests.
    """
    code = (
        "import sys\n"
        "from app.core.config import settings\n"
        "from app.workers.maintenance import create_maintenance\n"
        "create_maintenance(settings)\n"
        "heavy = [m for m in sys.modules if m.split('.')[0] in ('torch', 'torchvision', 'fastapi', 'starlette')\n"
        "         or m in ('app.models.image_classification_model', 'app.services.inference_service',\n"
        "                  'app.services.image_preprocessing', 'app.workers.inference_worker')]\n"
        "print('HEAVY=' + ','.join(heavy))\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=60,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )

    assert completed.returncode == 0, completed.stderr
    assert "HEAVY=\n" in completed.stdout


# --- Loop timing --------------------------------------------------------------------------


def test_first_sweep_runs_immediately_then_after_each_configured_interval() -> None:
    """Verify the order sweep, wait 42, sweep, wait 42, sweep, and the returned count.

    Called by pytest; the interval comes from the configuration.
    """
    owned = components(ScriptedSweep(events := []))

    sweeps, events = run_loop(owned, stop_after_waits=2, events=events)

    assert events == ["sweep", "wait 42", "sweep", "wait 42"] and sweeps == 2


def test_stop_requested_during_a_sweep_skips_the_wait_and_exits() -> None:
    """Verify a stop set while a sweep runs ends the loop without another wait.

    Called by pytest; the scripted sweep sets the stop event itself and
    then finishes, so it is counted and no interval wait follows.
    """
    events: list[str] = []

    async def scenario() -> int:
        """Run with a sweep that requests shutdown when it is called."""
        stop = asyncio.Event()

        class StoppingSweep(ScriptedSweep):
            """Sweep that asks for shutdown while it runs."""

            async def sweep(self) -> SweepReport:
                """Set stop, then finish normally."""
                stop.set()
                return await super().sweep()

        return await run_maintenance(CONFIG, stop=stop, components_factory=lambda _c: components(StoppingSweep(events)),
                                     wait=stopping_wait(events, stop, 99))

    sweeps = asyncio.run(scenario())

    assert events == ["sweep"] and sweeps == 1


# --- Failures do not stop the loop ------------------------------------------------------


def test_unexpected_sweep_error_and_redis_outage_do_not_end_the_loop() -> None:
    """Verify an exception from a sweep and an abandoned (Redis down) sweep are survived.

    Called by pytest: the first sweep raises, the second reports Redis
    unavailable, the third succeeds; only completed sweeps are counted.
    """
    results = [RuntimeError("bug"), SweepReport(stopped_early=STOP_REDIS_UNAVAILABLE), SweepReport()]
    owned = components(ScriptedSweep(events := [], results))

    sweeps, events = run_loop(owned, stop_after_waits=3, events=events)

    assert events.count("sweep") == 3 and sweeps == 2
    assert owned.store.closed and owned.publisher.closed


def test_real_sweep_with_redis_failing_keeps_running_and_recovers_later() -> None:
    """Verify the real sweep abandons a pass on a Redis error and the next pass recovers the job.

    Called by pytest with `FakeRecoveryStore` failing its first SCAN.
    """
    store, publisher = FakeRecoveryStore(), FakePublisher()
    job_id = uuid4()
    store.add_queued(job_id, age_seconds=999)
    store.failures["scan"] = JobStoreError("redis down")
    sweep = RecordingSweep(JobRecoverySweep(store=store, publisher=publisher, settings=RecoverySettings()), [])

    run_loop(components(sweep), stop_after_waits=2)

    assert [report.stopped_early for report in sweep.reports] == [STOP_REDIS_UNAVAILABLE, None]
    assert [message.job_id for message in publisher.attempts] == [job_id]


def test_real_redis_client_pointing_at_a_dead_port_never_crashes_the_process() -> None:
    """Verify a real `JobStore` that cannot connect gives abandoned sweeps, not an exception.

    Called by pytest; port 1 on localhost refuses connections immediately,
    so this needs no running Redis.
    """
    config = replace(CONFIG, redis_port=1, redis_timeout_seconds=1)
    built = create_maintenance(config)
    sweep = RecordingSweep(built.sweep, [])

    sweeps, _ = run_loop(components(sweep, built.store, built.publisher), stop_after_waits=2, config=config)

    assert sweeps == 2 and [report.stopped_early for report in sweep.reports] == [STOP_REDIS_UNAVAILABLE] * 2


def test_publish_failure_is_reported_and_the_job_is_republished_by_a_later_sweep() -> None:
    """Verify a RabbitMQ failure stops only that sweep; after the re-mark interval it succeeds.

    Called by pytest with the real sweep; each fake wait advances the fake
    Redis clock by 300 s (the re-mark interval).
    """
    store, publisher = FakeRecoveryStore(), FakePublisher([JobPublishFailedError("broker down")])
    job_id = uuid4()
    store.add_queued(job_id, age_seconds=999)
    sweep = RecordingSweep(JobRecoverySweep(store=store, publisher=publisher, settings=RecoverySettings()), [])

    def advance() -> None:
        """Move the fake Redis clock forward by one re-mark interval."""
        store.now += 300

    run_loop(components(sweep), stop_after_waits=2, on_wait=advance)

    assert [(r.publish_failures, r.published, r.stopped_early) for r in sweep.reports] == [
        (1, 0, STOP_PUBLISH_FAILED), (0, 1, None)]
    assert store.records[job_id]["status"] == "QUEUED" and store.records[job_id]["recovery_count"] == "2"


# --- Shutdown ---------------------------------------------------------------------------------


def test_shutdown_cancels_a_running_sweep_and_closes_both_connections() -> None:
    """Verify a stop during a long sweep cancels it, closes store and publisher, and exits.

    Called by pytest with a sweep that never finishes on its own.
    """
    never = asyncio.Event()
    owned = components(ScriptedSweep(events := [], [never]))

    async def scenario() -> int:
        """Start maintenance, request shutdown while the sweep blocks, wait for exit."""
        stop = asyncio.Event()
        task = asyncio.create_task(run_maintenance(CONFIG, stop=stop, components_factory=lambda _c: owned,
                                                   wait=stopping_wait(events, stop, 99)))
        while not events:
            await asyncio.sleep(0)
        stop.set()
        return await asyncio.wait_for(task, timeout=5)

    sweeps = asyncio.run(scenario())

    assert sweeps == 0 and events == ["sweep"]
    assert owned.store.closed and owned.publisher.closed


def test_one_close_failing_still_closes_the_other() -> None:
    """Verify a publisher close error is logged and the Redis store is still closed.

    Called by pytest.
    """
    owned = components(ScriptedSweep([]), publisher=FakeClosable(RuntimeError("close failed")))

    run_loop(owned, stop_after_waits=1)

    assert owned.publisher.closed and owned.store.closed


def test_cancelling_the_whole_loop_still_closes_resources() -> None:
    """Verify an external cancellation (e.g. asyncio.run shutdown) still closes both clients.

    Called by pytest.
    """
    never = asyncio.Event()
    owned = components(ScriptedSweep(events := [], [never]))

    async def scenario() -> None:
        """Cancel the maintenance task while its sweep blocks."""
        task = asyncio.create_task(run_maintenance(CONFIG, components_factory=lambda _c: owned))
        while not events:
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())

    assert owned.store.closed and owned.publisher.closed


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM], ids=["SIGINT", "SIGTERM"])
def test_sigint_and_sigterm_request_a_graceful_stop_and_handlers_are_restored(signum: int) -> None:
    """Verify each signal sets the stop event, and the previous handler is put back afterwards.

    Called by pytest per signal; the signal is raised in-process, so the
    test's own handlers are restored before pytest continues.
    """
    before = signal.getsignal(signum)

    async def scenario() -> bool:
        """Install the handlers, raise the signal, wait for the stop event."""
        stop = asyncio.Event()
        restore = install_stop_handlers(stop)
        try:
            signal.raise_signal(signum)
            await asyncio.wait_for(stop.wait(), timeout=5)
            return stop.is_set()
        finally:
            restore()

    assert asyncio.run(scenario()) is True
    assert signal.getsignal(signum) == before
