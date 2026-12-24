"""Tests for the torch-free scheduler process (M4.5e part e2).

`create_scheduler` is checked against real objects (no connection is ever
opened: Redis clients and gRPC channels are lazy). `run_scheduler` and
`serve` are checked with fake components and a scripted fake `consume`, so
reconnects, shutdown and cleanup order are deterministic. The real consume
loop itself is covered by `tests/test_inference_worker.py` and the live
remote-pipeline tests. A subprocess test proves that importing and building
the scheduler loads no ML or API stack.
"""

import asyncio
from dataclasses import replace
import logging
import os
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest

from app.core.config import PROJECT_ROOT, settings
from app.services.classifier import PreClaimClassifier
from app.services.inference_client import DEFAULT_TIMEOUT_SECONDS
from app.services.job_queue import JobTopologyMismatchError
from app.services.remote_classifier import DEFAULT_MAX_WORKER_TRIES, InferenceClientPool, RemoteClassifier
from app.services.worker_registry import RegistrySettings, WorkerRegistry
from app.services.worker_selector import SelectorSettings, WorkerSelector
from app.workers import job_consumer, scheduler
from app.workers.job_consumer import consume_until_stopped, handle_delivery
from app.workers.job_processor import Action, Decision, JobProcessor
from app.workers.scheduler import SchedulerComponents, close_components, create_scheduler, run_scheduler, serve

TEST_TIMEOUT_SECONDS = 10


# --- create_scheduler -----------------------------------------------------------


def test_create_scheduler_wires_the_remote_processing_stack(tmp_path) -> None:
    """Verify the factory connects JobProcessor, RemoteClassifier, WorkerSelector, the pool and the registry.

    Called by pytest. Uses the real settings (only the image folder points at
    a temporary directory); nothing connects, and the lazy clients are closed
    at the end.
    """
    config = replace(settings, image_storage_dir=tmp_path)
    components = create_scheduler(config)
    try:
        processor, classifier = components.processor, components.classifier
        assert isinstance(processor, JobProcessor)
        assert isinstance(classifier, RemoteClassifier) and isinstance(classifier, PreClaimClassifier)
        assert processor.classifier is classifier and processor.inference_service is None
        assert classifier.selector is components.selector and classifier.pool is components.pool
        assert classifier.max_worker_tries == DEFAULT_MAX_WORKER_TRIES == 2
        assert isinstance(components.selector, WorkerSelector)
        assert components.selector.source is components.registry
        assert components.selector.settings == SelectorSettings()  # code defaults (D5: no new settings)
        assert isinstance(components.registry, WorkerRegistry)
        assert components.registry.key_prefix == ""  # the WorkerManager's keys
        assert components.registry.settings == RegistrySettings.from_settings(config)
        assert isinstance(components.pool, InferenceClientPool) and components.pool.addresses == []
        assert components.pool.get("127.0.0.1:1").timeout_seconds == DEFAULT_TIMEOUT_SECONDS == 30.0
        assert processor.store is components.store
        assert processor.storage.root == tmp_path
        assert processor.max_attempts == config.job_max_attempts
        assert processor.lease_seconds == config.job_lease_seconds
        assert processor.heartbeat_timing.interval_seconds == config.job_lease_renew_interval_seconds
        assert processor.heartbeat_timing.max_processing_seconds == config.job_max_processing_seconds
        assert processor.retry_delays_ms == config.job_retry_delays_ms
        assert processor.busy_delay_ms == config.job_busy_delay_ms
        for client in (components.store.redis, components.registry.redis):
            kwargs = client.connection_pool.connection_kwargs
            assert kwargs["db"] == config.redis_db
            assert kwargs["socket_timeout"] == config.redis_timeout_seconds
    finally:
        asyncio.run(close_components(components))
    assert components.pool.closed


def test_create_scheduler_uses_the_given_registry_factory(tmp_path) -> None:
    """Verify `registry_factory` receives the settings and the manager-consistent registry timing.

    Called by pytest; tests use this hook to give the registry a key prefix.
    """
    config = replace(settings, image_storage_dir=tmp_path)
    calls = []

    def factory(factory_config, registry_settings):
        """Record the arguments and build a prefixed registry."""
        calls.append((factory_config, registry_settings))
        return WorkerRegistry(scheduler.create_redis_client(factory_config), registry_settings, key_prefix="test:")

    components = create_scheduler(config, registry_factory=factory)
    try:
        assert calls == [(config, RegistrySettings.from_settings(config))]
        assert components.registry.key_prefix == "test:"
    finally:
        asyncio.run(close_components(components))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"job_lease_seconds": 10, "job_lease_renew_interval_seconds": 10}, "Two heartbeat intervals"),
        ({"worker_heartbeat_interval_seconds": 5, "worker_heartbeat_timeout_seconds": 10}, "healthy timeout"),
    ],
    ids=["lease-timing", "registry-timing"],
)
def test_invalid_timing_fails_before_any_client_is_created(monkeypatch, overrides, message) -> None:
    """Verify bad lease or registry timing raises `ValueError` before a Redis client or registry exists.

    Called by pytest once per invalid combination; the client and registry
    factories record any call.
    """
    created = []
    monkeypatch.setattr(scheduler, "create_redis_client", lambda config: created.append("redis"))

    def registry_factory(config, registry_settings):
        """Record that a registry would have been built."""
        created.append("registry")

    with pytest.raises(ValueError, match=message):
        create_scheduler(replace(settings, **overrides), registry_factory=registry_factory)
    assert created == []


# --- run_scheduler with fakes ----------------------------------------------------------


class Closable:
    """Fake store / registry / pool: records `close` in a shared event list, optionally failing."""

    def __init__(self, name: str, events: list[str], *, fail: bool = False) -> None:
        """Remember the name, the shared event list and whether `close` must raise."""
        self.name = name
        self.events = events
        self.fail = fail

    async def close(self) -> None:
        """Record `close <name>`; raise afterwards when configured to fail."""
        self.events.append(f"close {self.name}")
        if self.fail:
            raise RuntimeError(f"{self.name} close failed")


def fake_components(events: list[str], *, failing: str | None = None) -> SchedulerComponents:
    """Build components whose closable parts record into `events`; `failing` names one whose close raises.

    Called by the `run_scheduler` tests; the processor is a plain marker
    object passed through to the fake consume function.
    """
    return SchedulerComponents(
        store=Closable("store", events, fail=failing == "store"),
        registry=Closable("registry", events, fail=failing == "registry"),
        selector=SimpleNamespace(settings=SelectorSettings()),
        pool=Closable("pool", events, fail=failing == "pool"),
        classifier=None,
        processor=object(),
    )


class ScriptedConsume:
    """Fake `consume(config, processor, *, stop)`: each call follows the next script step.

    Steps: an exception instance is raised; `"return"` returns normally (a
    lost connection); `"idle"` (the default once the script is used up)
    waits for `stop` and returns, like an idle real consumer; a float means
    "a job is in progress": after `stop` it keeps working that many seconds,
    then records the stored result and the ACK and returns; `"hung"` is a job
    that never finishes (only cancellation ends it); `"stuck close"` is a
    hung job whose cleanup after the first cancellation also hangs, like a
    RabbitMQ `basic.cancel` waiting on a broker that does not answer (only a
    second cancellation ends it); `"slow close"` is a hung job whose cleanup
    takes 0.05 s and then finishes on its own. Every call, its processor, its
    stop event and any cancellation are recorded in `events`.
    """

    def __init__(self, events: list[str], *steps) -> None:
        """Store the shared event list and the script."""
        self.events = events
        self.steps = list(steps)
        self.processors = []
        self.stops = []
        self.blocking = asyncio.Event()

    async def __call__(self, config, processor, *, stop) -> None:
        """Run one scripted step for one `consume` call."""
        self.processors.append(processor)
        self.stops.append(stop)
        self.events.append(f"consume {len(self.processors)}")
        step = self.steps.pop(0) if self.steps else "idle"
        if isinstance(step, BaseException):
            raise step
        if step == "return":
            return
        self.blocking.set()
        try:
            if step in ("hung", "stuck close", "slow close"):
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    if step == "hung":
                        raise
                    self.events.append("consumer closing after cancel")
                    if step == "slow close":
                        await asyncio.shield(asyncio.sleep(0.05))
                        raise
                    try:
                        await asyncio.Event().wait()  # the close call ignores the first cancellation
                    except asyncio.CancelledError:
                        self.events.append("close aborted by second cancel")
                    raise
            await stop.wait()
            if isinstance(step, float):
                await asyncio.sleep(step)
                self.events += ["job result stored", "job acked"]
            else:
                self.events.append("consumer stopped")
        except asyncio.CancelledError:
            self.events.append("consumer cancelled")
            raise


async def stop_when_blocking(consume: ScriptedConsume, stop: asyncio.Event, marks: list[float] | None = None) -> None:
    """Set `stop` once the fake consumer is running (i.e. after all scripted failures).

    Called by tests as a background task next to `run_scheduler`; appends the
    loop time at which `stop` was set to `marks`, if given.
    """
    await consume.blocking.wait()
    if marks is not None:
        marks.append(asyncio.get_running_loop().time())
    stop.set()


def run_with_stop(events: list[str], consume: ScriptedConsume, *, grace: float = 5.0, **kwargs) -> float:
    """Run `run_scheduler` with fakes and zero reconnect delay until the consumer runs, then stop it.

    Called by the reconnect and shutdown tests; `grace` is the shutdown
    grace period. Returns the seconds from `stop` to the end of
    `run_scheduler`. Bounded by `TEST_TIMEOUT_SECONDS`.
    """
    async def scenario() -> float:
        """Run the scheduler and the stopper together; time the shutdown."""
        stop, marks = asyncio.Event(), []
        stopper = asyncio.create_task(stop_when_blocking(consume, stop, marks))
        try:
            await run_scheduler(
                settings, stop=stop, components_factory=lambda config: fake_components(events, **kwargs),
                consume_fn=consume, reconnect_delay_seconds=0, shutdown_grace_seconds=grace,
            )
            return asyncio.get_running_loop().time() - marks[0]
        finally:
            stopper.cancel()

    return asyncio.run(asyncio.wait_for(scenario(), TEST_TIMEOUT_SECONDS))


def test_idle_stop_ends_the_consumer_and_then_closes_pool_registry_and_store() -> None:
    """Verify an idle consumer stops at once (no grace wait), then pool, registry and store close in order.

    Called by pytest with the default 35 s grace that must not be waited.
    Closing the pool only after the consumer has stopped means no in-flight
    inference call can lose its channel.
    """
    events: list[str] = []
    consume = ScriptedConsume(events)
    elapsed = run_with_stop(events, consume, grace=35.0)
    assert events == ["consume 1", "consumer stopped", "close pool", "close registry", "close store"]
    assert elapsed < 1.0
    assert consume.stops[0].is_set()  # consume received the scheduler's stop event


def test_consumer_failures_are_logged_and_reconnected(caplog) -> None:
    """Verify a lost connection, a topology mismatch and a normal return each lead to a reconnect.

    Called by pytest. Mirrors the local worker: connection errors are
    warnings, an incompatible queue is an error naming the problem (nothing
    deleted), and the same processor is reused on every reconnect.
    """
    events: list[str] = []
    mismatch = JobTopologyMismatchError("queue", "ml.jobs.example", "PRECONDITION_FAILED - inequivalent arg")
    consume = ScriptedConsume(events, ConnectionError("broker down"), mismatch, "return")
    with caplog.at_level(logging.INFO, logger=scheduler.__name__):
        run_with_stop(events, consume)

    assert events == [
        "consume 1", "consume 2", "consume 3", "consume 4",
        "consumer stopped", "close pool", "close registry", "close store",
    ]
    assert len({id(processor) for processor in consume.processors}) == 1
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert any("connection failed or was lost" in r.getMessage() and "broker down" in str(r.exc_info[1]) for r in warnings)
    assert errors == [f"{mismatch} Retrying in 0 s."]
    assert any("consumer stopped; reconnecting" in r.getMessage() for r in warnings)
    assert "Scheduler stopped." in caplog.text


def test_stop_during_the_reconnect_wait_exits_without_reconnecting() -> None:
    """Verify `stop` set while waiting to reconnect ends the loop at once, then closes everything.

    Called by pytest with a long reconnect delay that must not be waited out.
    """
    events: list[str] = []
    consume = ScriptedConsume(events, ConnectionError("broker down"))

    async def scenario() -> None:
        """Fail the first connection, then stop during the reconnect wait."""
        stop = asyncio.Event()
        run = asyncio.create_task(run_scheduler(
            settings, stop=stop, components_factory=lambda config: fake_components(events),
            consume_fn=consume, reconnect_delay_seconds=60,
        ))
        while "consume 1" not in events:
            await asyncio.sleep(0)
        await asyncio.sleep(0.05)
        stop.set()
        await run

    asyncio.run(asyncio.wait_for(scenario(), TEST_TIMEOUT_SECONDS))
    assert events == ["consume 1", "close pool", "close registry", "close store"]


@pytest.mark.parametrize("failing", ["pool", "registry", "store"])
def test_a_failing_close_does_not_stop_the_others(caplog, failing: str) -> None:
    """Verify every resource is closed even when one `close` raises, and shutdown still succeeds.

    Called by pytest once per failing resource; the error is only logged.
    """
    events: list[str] = []
    consume = ScriptedConsume(events)
    with caplog.at_level(logging.WARNING, logger=scheduler.__name__):
        run_with_stop(events, consume, failing=failing)
    assert events[-3:] == ["close pool", "close registry", "close store"]
    assert "Ignoring error while closing the" in caplog.text


def test_cancelling_the_scheduler_still_stops_the_consumer_and_closes_everything() -> None:
    """Verify an external cancellation of `run_scheduler` (no `stop`) cancels the consumer at once, closes all, and propagates.

    Called by pytest; the scheduler task itself is cancelled while the
    consumer is running, so there is no grace wait.
    """
    events: list[str] = []
    consume = ScriptedConsume(events)

    async def scenario() -> None:
        """Start the scheduler, cancel it once consuming, and expect CancelledError."""
        run = asyncio.create_task(run_scheduler(
            settings, components_factory=lambda config: fake_components(events), consume_fn=consume,
        ))
        await consume.blocking.wait()
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run

    asyncio.run(asyncio.wait_for(scenario(), TEST_TIMEOUT_SECONDS))
    assert events == ["consume 1", "consumer cancelled", "close pool", "close registry", "close store"]


def test_component_factory_failure_propagates_without_consuming() -> None:
    """Verify an invalid configuration (factory `ValueError`) is raised before any consume call.

    Called by pytest; `main` turns this into a one-line error and exit 1.
    """
    events: list[str] = []
    consume = ScriptedConsume(events)

    def broken_factory(config):
        """Fail like `create_scheduler` does for invalid timing."""
        raise ValueError("bad timing")

    with pytest.raises(ValueError, match="bad timing"):
        asyncio.run(run_scheduler(settings, components_factory=broken_factory, consume_fn=consume))
    assert events == []


def test_default_consume_is_the_shared_job_consumer() -> None:
    """Verify the scheduler uses the moved, unchanged `job_consumer.consume` and its reconnect delay.

    Called by pytest; guards against a second consumer implementation.
    """
    assert scheduler.consume is job_consumer.consume
    assert scheduler.RECONNECT_DELAY_SECONDS == job_consumer.RECONNECT_DELAY_SECONDS == 5.0


# --- e3: graceful shutdown --------------------------------------------------------------


def test_stop_during_a_job_lets_it_store_its_result_and_ack_before_closing() -> None:
    """Verify a job in progress when `stop` arrives finishes (result stored, ACK) within the grace period.

    Called by pytest; the fake job needs 0.2 s after the stop and the grace
    is 5 s, so nothing is cancelled and cleanup follows the ACK.
    """
    events: list[str] = []
    consume = ScriptedConsume(events, 0.2)
    elapsed = run_with_stop(events, consume, grace=5.0)
    assert events == [
        "consume 1", "job result stored", "job acked", "close pool", "close registry", "close store",
    ]
    assert 0.15 < elapsed < 2.0


def test_grace_expiry_cancels_the_unfinished_job_without_ack(caplog) -> None:
    """Verify a job still running when the grace period ends is cancelled, never ACKed, and cleanup still runs.

    Called by pytest with a 0.2 s grace and a job that never finishes.
    """
    events: list[str] = []
    consume = ScriptedConsume(events, "hung")
    with caplog.at_level(logging.INFO, logger=scheduler.__name__):
        elapsed = run_with_stop(events, consume, grace=0.2)
    assert events == ["consume 1", "consumer cancelled", "close pool", "close registry", "close store"]
    assert "job acked" not in events
    assert 0.15 < elapsed < 2.0
    assert "Shutdown requested: finishing the current delivery (up to 0.2 s)." in caplog.text
    assert "Shutdown grace period of 0.2 s expired; cancelling the unfinished job. It is not ACKed" in caplog.text


def test_a_job_finishing_slower_than_the_grace_is_cancelled_even_if_almost_done() -> None:
    """Verify the grace limit is strict: a job that would need 1 s more is cancelled after a 0.2 s grace.

    Called by pytest; the cancelled job records neither its result nor an ACK.
    """
    events: list[str] = []
    consume = ScriptedConsume(events, 1.0)
    run_with_stop(events, consume, grace=0.2)
    assert events == ["consume 1", "consumer cancelled", "close pool", "close registry", "close store"]


def test_default_cancel_cleanup_window_is_5_seconds() -> None:
    """Verify the fixed window between the first and the second cancellation is 5 s.

    Called by pytest; the other tests shorten it with `monkeypatch`.
    """
    assert scheduler.CANCEL_CLEANUP_SECONDS == 5.0


def test_consumer_ignoring_the_first_cancel_is_cancelled_again_then_cleanup_runs(monkeypatch, caplog) -> None:
    """Verify a consumer whose close hangs after the grace cancellation is cancelled a second time.

    Called by pytest with a 0.2 s grace and a 0.3 s cleanup window. The fake
    consumer survives the first cancellation (its close waits forever, like
    `basic.cancel` against a silent broker); after the window the second
    cancellation ends it. Pool, registry and store close only after that,
    nothing is ACKed, and shutdown takes about grace + window, not minutes.
    """
    monkeypatch.setattr(scheduler, "CANCEL_CLEANUP_SECONDS", 0.3)
    events: list[str] = []
    consume = ScriptedConsume(events, "stuck close")
    with caplog.at_level(logging.INFO, logger=scheduler.__name__):
        elapsed = run_with_stop(events, consume, grace=0.2)
    assert events == [
        "consume 1", "consumer closing after cancel", "close aborted by second cancel", "consumer cancelled",
        "close pool", "close registry", "close store",
    ]
    assert "job acked" not in events and "job result stored" not in events
    assert 0.45 < elapsed < 2.0
    assert "Shutdown grace period of 0.2 s expired; cancelling the unfinished job. It is not ACKed" in caplog.text
    assert "Consumer still closing 0.3 s after cancellation (RabbitMQ not answering); cancelling it again." in caplog.text


def test_consumer_finishing_its_close_within_the_window_is_not_cancelled_again(monkeypatch, caplog) -> None:
    """Verify a consumer that closes within the cleanup window gets exactly one cancellation.

    Called by pytest with a 0.2 s grace, a 2 s window and a close that takes
    0.05 s: shutdown ends right after the close, without waiting the window.
    """
    monkeypatch.setattr(scheduler, "CANCEL_CLEANUP_SECONDS", 2.0)
    events: list[str] = []
    consume = ScriptedConsume(events, "slow close")
    with caplog.at_level(logging.INFO, logger=scheduler.__name__):
        elapsed = run_with_stop(events, consume, grace=0.2)
    assert events == [
        "consume 1", "consumer closing after cancel", "consumer cancelled", "close pool", "close registry", "close store",
    ]
    assert 0.2 < elapsed < 1.0
    assert "cancelling it again" not in caplog.text


@pytest.mark.parametrize("failing", ["pool", "registry", "store"])
def test_cleanup_continues_after_a_failing_close_following_grace_expiry(failing: str) -> None:
    """Verify every resource is still closed when one `close` raises after a grace-period cancellation.

    Called by pytest once per failing resource.
    """
    events: list[str] = []
    run_with_stop(events, ScriptedConsume(events, "hung"), grace=0.1, failing=failing)
    assert events == ["consume 1", "consumer cancelled", "close pool", "close registry", "close store"]


def test_cancelling_the_scheduler_during_the_drain_cancels_the_consumer_and_closes_everything() -> None:
    """Verify an external cancellation while waiting out the grace period still stops the consumer and cleans up.

    Called by pytest: `stop` is set while a job runs (drain starts with a
    long grace), then the scheduler task itself is cancelled.
    """
    events: list[str] = []
    consume = ScriptedConsume(events, "hung")

    async def scenario() -> None:
        """Start the drain, then cancel the scheduler."""
        stop = asyncio.Event()
        run = asyncio.create_task(run_scheduler(
            settings, stop=stop, components_factory=lambda config: fake_components(events),
            consume_fn=consume, shutdown_grace_seconds=30,
        ))
        await consume.blocking.wait()
        stop.set()
        await asyncio.sleep(0.05)
        assert not run.done()  # waiting for the job within the grace period
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run

    asyncio.run(asyncio.wait_for(scenario(), TEST_TIMEOUT_SECONDS))
    assert events == ["consume 1", "consumer cancelled", "close pool", "close registry", "close store"]


def test_consumer_error_during_the_drain_is_logged_and_cleanup_runs(caplog) -> None:
    """Verify a consumer that fails while draining (e.g. connection lost) ends shutdown without a reconnect.

    Called by pytest; the error is logged as a warning, not raised.
    """
    events: list[str] = []

    class FailingAfterStop(ScriptedConsume):
        """Consume that waits for stop, then fails like a lost connection."""

        async def __call__(self, config, processor, *, stop) -> None:
            """Wait for stop, then raise."""
            self.events.append("consume 1")
            self.blocking.set()
            await stop.wait()
            raise ConnectionError("lost during drain")

    consume = FailingAfterStop(events)
    with caplog.at_level(logging.WARNING, logger=scheduler.__name__):
        run_with_stop(events, consume, grace=5.0)
    assert events == ["consume 1", "close pool", "close registry", "close store"]
    assert "Consumer ended with an error during shutdown." in caplog.text


@pytest.mark.parametrize("value", [0, -1, 0.0, float("nan"), float("inf"), True, "35", None])
def test_invalid_shutdown_grace_is_rejected_before_anything_is_built(value) -> None:
    """Verify non-positive, non-finite and non-numeric grace values raise `ValueError` before the factory runs.

    Called by pytest once per invalid value (given through a `Settings`
    built in code; `.env` values are also checked by `env_int`).
    """
    built = []

    def factory(config):
        """Record that components would have been built."""
        built.append(config)

    with pytest.raises(ValueError, match="SCHEDULER_SHUTDOWN_GRACE_SECONDS must be greater than zero"):
        asyncio.run(run_scheduler(replace(settings, scheduler_shutdown_grace_seconds=value), components_factory=factory))
    assert built == []


def test_default_grace_is_35_seconds_and_is_used_when_not_overridden(caplog) -> None:
    """Verify the default `SCHEDULER_SHUTDOWN_GRACE_SECONDS` is 35 and `run_scheduler` uses the configured value.

    Called by pytest; reads the startup log line of an immediately stopped scheduler.
    """
    assert settings.scheduler_shutdown_grace_seconds == 35
    events: list[str] = []
    consume = ScriptedConsume(events)

    async def scenario() -> None:
        """Start with an already-set stop event and the configured grace."""
        stop = asyncio.Event()
        stop.set()
        await run_scheduler(
            replace(settings, scheduler_shutdown_grace_seconds=12), stop=stop,
            components_factory=lambda config: fake_components(events), consume_fn=consume,
        )

    with caplog.at_level(logging.INFO, logger=scheduler.__name__):
        asyncio.run(asyncio.wait_for(scenario(), TEST_TIMEOUT_SECONDS))
    assert "shutdown grace 12 s" in caplog.text
    assert events == ["close pool", "close registry", "close store"]  # stop already set: never consumed


def test_env_value_zero_fails_at_startup_with_the_variable_name() -> None:
    """Verify `SCHEDULER_SHUTDOWN_GRACE_SECONDS=0` in the environment fails the entry point clearly.

    Called by pytest; runs `python -m app.workers.scheduler` in a fresh
    interpreter. `env_int` rejects the value while the settings load, as for
    every other integer setting.
    """
    completed = subprocess.run(
        [sys.executable, "-m", "app.workers.scheduler"], cwd=PROJECT_ROOT, capture_output=True, text=True,
        timeout=60, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "SCHEDULER_SHUTDOWN_GRACE_SECONDS": "0"},
    )
    assert completed.returncode != 0
    assert "SCHEDULER_SHUTDOWN_GRACE_SECONDS must be greater than zero, got 0." in completed.stderr


class _Delivery:
    """Delivery fake for the end-to-end drain tests; records ACK/NACK/REJECT, `ack_gate` delays `ack`."""

    def __init__(self, name: str, events: list[str], ack_gate: asyncio.Event | None = None) -> None:
        """Store the name, the shared event list and an optional ACK gate."""
        self.body = name.encode()
        self.message_id = name
        self.events = events
        self.ack_gate = ack_gate

    async def ack(self) -> None:
        """Record a completed ACK (after the optional gate)."""
        if self.ack_gate is not None:
            await self.ack_gate.wait()
        self.events.append(f"ack {self.message_id}")

    async def nack(self, requeue: bool = True) -> None:
        """Record a NACK."""
        self.events.append(f"nack {self.message_id}")

    async def reject(self, requeue: bool = False) -> None:
        """Record a REJECT."""
        self.events.append(f"reject {self.message_id}")


class _Processor:
    """Processor fake for the drain tests: optional delay, then "stored <name>", then an ACK decision."""

    def __init__(self, events: list[str], delay: float | None) -> None:
        """Keep the event list; `delay` None means the job never finishes."""
        self.events = events
        self.delay = delay
        self.started = asyncio.Event()

    async def process(self, body: bytes) -> Decision:
        """Record start, wait, record the stored result, and ask for an ACK."""
        self.events.append(f"process {body.decode()}")
        self.started.set()
        try:
            if self.delay is None:
                await asyncio.Event().wait()
            await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            self.events.append(f"process {body.decode()} cancelled")
            raise
        self.events.append(f"stored {body.decode()}")
        return Decision(Action.ACK, "done")


def run_real_drain(events: list[str], processor: _Processor, deliveries: list[_Delivery], grace: float) -> None:
    """Run `run_scheduler` over the real `consume_until_stopped` + `handle_delivery`, stopping once processing starts.

    Called by the end-to-end drain tests. Only RabbitMQ is faked (an
    iterator of deliveries); the drain path through the consumer is real.
    """
    async def scenario() -> None:
        """Feed the deliveries, stop when the first is being processed, and wait for shutdown."""
        items: asyncio.Queue = asyncio.Queue()
        for delivery in deliveries:
            items.put_nowait(delivery)

        class Iterator:
            """Minimal async iterator over the queued deliveries."""

            def __aiter__(self):
                """Return itself."""
                return self

            async def __anext__(self):
                """Return the next delivery, waiting if none is queued."""
                return await items.get()

        async def consume_fn(config, processor_, *, stop):
            """Real drain loop and delivery handling over the fake iterator."""
            await consume_until_stopped(Iterator(), lambda d: handle_delivery(d, processor_), stop)

        components = fake_components(events)
        components.processor = processor
        stop = asyncio.Event()

        async def stop_when_processing():
            """Set stop as soon as the first delivery is being processed."""
            await processor.started.wait()
            events.append("stop")
            stop.set()

        stopper = asyncio.create_task(stop_when_processing())
        try:
            await run_scheduler(settings, stop=stop, components_factory=lambda config: components,
                                consume_fn=consume_fn, shutdown_grace_seconds=grace)
        finally:
            stopper.cancel()
        events.append(f"left in queue {items.qsize()}")

    asyncio.run(asyncio.wait_for(scenario(), TEST_TIMEOUT_SECONDS))


def test_real_drain_path_stores_then_acks_and_takes_no_new_delivery() -> None:
    """Verify through the real consumer loop: the in-progress job stores its result, is ACKed, and m2 is not taken.

    Called by pytest; result-before-ACK ordering is `JobProcessor`'s, preserved
    by `handle_delivery`, and cleanup happens after the ACK.
    """
    events: list[str] = []
    run_real_drain(events, _Processor(events, 0.1), [_Delivery("m1", events), _Delivery("m2", events)], grace=5.0)
    assert events == [
        "process m1", "stop", "stored m1", "ack m1",
        "close pool", "close registry", "close store", "left in queue 1",
    ]


def test_real_drain_path_grace_expiry_leaves_the_job_unacked() -> None:
    """Verify through the real consumer loop: a job outliving the grace is cancelled with no stored result or ACK.

    Called by pytest with a 0.2 s grace.
    """
    events: list[str] = []
    run_real_drain(events, _Processor(events, None), [_Delivery("m1", events)], grace=0.2)
    assert events == [
        "process m1", "stop", "process m1 cancelled",
        "close pool", "close registry", "close store", "left in queue 0",
    ]


def test_real_drain_path_grace_expiring_during_the_ack_leaves_no_completed_ack() -> None:
    """Verify the ACK/grace race through the real loop: result stored, ACK still open at expiry, so no completed ACK.

    Called by pytest. RabbitMQ then redelivers the message; the job is
    already COMPLETED in Redis, so `JobProcessor` returns FINISHED and the
    duplicate is simply ACKed (no second result, no lost result).
    """
    events: list[str] = []
    run_real_drain(events, _Processor(events, 0.0), [_Delivery("m1", events, ack_gate=asyncio.Event())], grace=0.2)
    assert events == [
        "process m1", "stop", "stored m1",
        "close pool", "close registry", "close store", "left in queue 0",
    ]


# --- serve and main ----------------------------------------------------------------------


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM], ids=["SIGINT", "SIGTERM"])
def test_signal_stops_the_scheduler_and_restores_handlers(signum) -> None:
    """Verify SIGINT/SIGTERM (raised in-process, Windows-compatible) stop `serve`; old handlers come back.

    Called by pytest once per signal; the signal is raised once the fake
    consumer is running, and everything must be closed afterwards.
    """
    before = signal.getsignal(signum)
    events: list[str] = []

    class SignallingConsume(ScriptedConsume):
        """Scripted consume that raises the signal as soon as it is running."""

        async def __call__(self, config, processor, *, stop) -> None:
            """Raise the signal, then run as an idle consumer until stopped."""
            asyncio.get_running_loop().call_soon(signal.raise_signal, signum)
            await super().__call__(config, processor, stop=stop)

    consume = SignallingConsume(events)
    asyncio.run(asyncio.wait_for(
        serve(settings, components_factory=lambda config: fake_components(events), consume_fn=consume),
        TEST_TIMEOUT_SECONDS,
    ))
    assert signal.getsignal(signum) == before
    assert events == ["consume 1", "consumer stopped", "close pool", "close registry", "close store"]


def test_main_reports_invalid_settings_and_exits_with_status_1() -> None:
    """Verify `python -m app.workers.scheduler` with invalid lease timing logs one clear error and exits 1.

    Called by pytest; runs the real entry point in a fresh interpreter, which
    fails during startup before connecting anywhere.
    """
    completed = subprocess.run(
        [sys.executable, "-m", "app.workers.scheduler"], cwd=PROJECT_ROOT, capture_output=True, text=True,
        timeout=60,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "JOB_LEASE_SECONDS": "10",
             "JOB_LEASE_RENEW_INTERVAL_SECONDS": "10"},
    )
    assert completed.returncode == 1, completed.stderr
    assert "Scheduler failed to start:" in completed.stderr and "Two heartbeat intervals" in completed.stderr


def test_scheduler_never_imports_the_ml_or_api_stack() -> None:
    """Verify importing and building the scheduler loads no torch, torchvision, PIL, FastAPI, Starlette or numpy.

    Called by pytest; runs in a fresh interpreter (this test session has
    already imported torch). Builds the real components with
    `create_scheduler(settings)` (nothing connects) and also checks that no
    project model, inference-service, preprocessing or local-worker module
    is imported.
    """
    code = (
        "import asyncio, sys\n"
        "from app.core.config import settings\n"
        "from app.workers.scheduler import close_components, create_scheduler\n"
        "components = create_scheduler(settings)\n"
        "asyncio.run(close_components(components))\n"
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
