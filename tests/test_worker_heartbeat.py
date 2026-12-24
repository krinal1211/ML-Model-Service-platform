"""Tests for the M4.4d worker heartbeat sender and its inference-server wiring.

Unit tests cover worker IDs, advertised addresses, settings and the sender's
behaviour (payload, interval, no overlap, failures with throttled warnings,
recovery, draining, cancellation and channel cleanup) against a fake
in-process WorkerManager or a fake stub. End-to-end tests run the real
WorkerManager and several `run_inference_server` workers in-process on
ephemeral ports with fake predictors (no model): with an in-memory registry,
and with the real `WorkerRegistry` on Redis (unique prefix, cleaned up).
Every server, worker and channel is stopped in `finally` blocks.
"""

import asyncio
import logging
import re
import socket
import threading
import time
from contextlib import asynccontextmanager
from uuid import uuid4

import grpc
import pytest

from app.core.config import Settings, settings
from app.generated import inference_pb2, inference_pb2_grpc
from app.models.image_classification_model import BatchItemResult, ClassPrediction
from app.services.job_store import create_redis_client
from app.services.worker_registry import (
    HeartbeatOutcome,
    HeartbeatResult,
    RegistrySettings,
    WorkerHealth,
    WorkerRegistry,
    WorkerRegistryValidationError,
)
from app.workers.inference_server import run_inference_server
from app.workers.worker_heartbeat import (
    HeartbeatSenderSettings,
    WorkerHeartbeatSender,
    advertise_address,
    create_heartbeat_sender,
    describe_rpc_failure,
    generate_worker_id,
)
from app.workers.worker_manager import run_worker_manager

WORKER_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]+-\d+-[0-9a-f]{8}$")
LOGGER = "app.workers.worker_heartbeat"


def fast_settings(manager_address: str, **overrides) -> HeartbeatSenderSettings:
    """Return sender settings with a 0.1 s interval for quick tests."""
    values = {"manager_address": manager_address, "interval_seconds": 0.1, "rpc_timeout_seconds": 0.08,
              "warning_interval_seconds": 10.0}
    values.update(overrides)
    return HeartbeatSenderSettings(**values)


def free_port() -> int:
    """Return a local TCP port that nothing is listening on right now."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


async def wait_until(condition, timeout: float = 5.0, step: float = 0.02):
    """Poll `condition()` (sync or async) until it returns a truthy value; fail after `timeout`."""
    deadline = time.monotonic() + timeout
    while True:
        value = condition()
        if asyncio.iscoroutine(value):
            value = await value
        if value:
            return value
        if time.monotonic() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(step)


# --- Fakes -----------------------------------------------------------------------


class FakeManager(inference_pb2_grpc.WorkerManagerServicer):
    """In-process WorkerManager stand-in: records requests; can refuse, fail or delay."""

    def __init__(self) -> None:
        """Start accepting immediately with no delay."""
        self.requests: list[tuple[float, inference_pb2.HeartbeatRequest]] = []
        self.unavailable = False
        self.accept = True
        self.delay = 0.0

    async def Heartbeat(self, request, context):
        """Record the request, then answer according to the configured mode."""
        self.requests.append((time.monotonic(), request))
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.unavailable:
            await context.abort(grpc.StatusCode.UNAVAILABLE, "down")
        return inference_pb2.HeartbeatResponse(accepted=self.accept)


@asynccontextmanager
async def fake_manager():
    """Serve a `FakeManager` on an ephemeral port; yield (manager, address); always stop it."""
    manager = FakeManager()
    server = grpc.aio.server()
    inference_pb2_grpc.add_WorkerManagerServicer_to_server(manager, server)
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    try:
        yield manager, f"127.0.0.1:{port}"
    finally:
        await server.stop(None)


@asynccontextmanager
async def started_sender(address: str, **kwargs):
    """Start a sender against `address`; yield it; always close it."""
    values = {"worker_id": "host-1-0a0b0c0d", "address": "127.0.0.1:50051", "capacity": 16,
              "active_jobs": lambda: 0, "settings": fast_settings(address)}
    values.update(kwargs)
    sender = WorkerHeartbeatSender(**values)
    sender.start()
    try:
        yield sender
    finally:
        await sender.close()


class FakeChannel:
    """Channel stand-in that records `close`."""

    def __init__(self) -> None:
        """Start open."""
        self.closed = False

    async def close(self) -> None:
        """Record the close."""
        self.closed = True


class SlowStub:
    """Stub stand-in whose Heartbeat takes `delay` seconds (ignoring the deadline); tracks overlap."""

    def __init__(self, delay: float) -> None:
        """Keep the delay; start with no calls."""
        self.delay = delay
        self.active = 0
        self.max_active = 0
        self.calls = 0

    async def Heartbeat(self, request, timeout):
        """Count concurrent calls, sleep, then accept."""
        self.calls += 1
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.sleep(self.delay)
        finally:
            self.active -= 1
        return inference_pb2.HeartbeatResponse(accepted=True)


# --- Worker ID, address and settings -------------------------------------------------


def test_worker_ids_are_valid_unique_and_include_host_and_pid():
    """IDs look like `{host}-{pid}-{8 hex}`, differ on every call and pass registry validation."""
    first, second = generate_worker_id(), generate_worker_id()
    assert first != second
    assert WORKER_ID_PATTERN.fullmatch(first)
    assert generate_worker_id(hostname="laptop", pid=4242, suffix="0a1b2c3d") == "laptop-4242-0a1b2c3d"


@pytest.mark.parametrize(
    ("hostname", "expected_prefix"),
    [("My Laptop!.local", "My-Laptop-.local"), ("", "worker"), ("---", "worker"), ("h" * 200, "h" * 64)],
)
def test_worker_id_hostname_is_sanitised_and_shortened(hostname, expected_prefix):
    """Unsafe characters become '-', an empty host becomes 'worker', long hosts are cut to 64 characters."""
    worker_id = generate_worker_id(hostname=hostname, pid=7, suffix="deadbeef")
    assert worker_id == f"{expected_prefix}-7-deadbeef"


def test_advertise_address_formats_hosts_and_refuses_wildcards():
    """IPv4 and names pass through, IPv6 is bracketed, and wildcard hosts are refused."""
    assert advertise_address("127.0.0.1", 50051) == "127.0.0.1:50051"
    assert advertise_address("worker-a.local", 6000) == "worker-a.local:6000"
    assert advertise_address("::1", 50051) == "[::1]:50051"
    with pytest.raises(WorkerRegistryValidationError):
        advertise_address("0.0.0.0", 50051)


def test_settings_from_application_settings():
    """Defaults: manager 127.0.0.1:50052, 3 s interval, 2 s deadline; advertise host falls back to the bind host."""
    sender_settings = HeartbeatSenderSettings.from_settings(
        Settings(worker_manager_host="127.0.0.1", worker_manager_port=50052, worker_grpc_host="127.0.0.1",
                 worker_advertise_host="", worker_heartbeat_interval_seconds=3, worker_heartbeat_enabled=True)
    )
    assert sender_settings.manager_address == "127.0.0.1:50052"
    assert sender_settings.advertise_host == "127.0.0.1"
    assert (sender_settings.interval_seconds, sender_settings.rpc_timeout_seconds) == (3.0, 2.0)
    short = HeartbeatSenderSettings.from_settings(
        Settings(worker_heartbeat_interval_seconds=1, worker_heartbeat_timeout_seconds=3)
    )
    assert short.rpc_timeout_seconds == pytest.approx(0.8)


def test_wildcard_bind_needs_an_advertise_host_unless_heartbeats_are_disabled():
    """Binding 0.0.0.0 without WORKER_ADVERTISE_HOST is a startup error; with it (or disabled) it is fine."""
    with pytest.raises(ValueError, match="WORKER_ADVERTISE_HOST"):
        HeartbeatSenderSettings.from_settings(Settings(worker_grpc_host="0.0.0.0", worker_advertise_host=""))
    ok = HeartbeatSenderSettings.from_settings(Settings(worker_grpc_host="0.0.0.0", worker_advertise_host="10.0.0.5"))
    assert ok.advertise_host == "10.0.0.5"
    off = HeartbeatSenderSettings.from_settings(
        Settings(worker_grpc_host="0.0.0.0", worker_advertise_host="", worker_heartbeat_enabled=False)
    )
    assert off.enabled is False


@pytest.mark.parametrize(
    "overrides",
    [{"interval_seconds": 0}, {"rpc_timeout_seconds": 0}, {"rpc_timeout_seconds": 3.0},
     {"warning_interval_seconds": 0}, {"manager_address": " "}],
    ids=["interval", "timeout-zero", "timeout-not-shorter", "warning", "manager"],
)
def test_invalid_sender_settings_are_rejected(overrides):
    """Each invalid value raises `ValueError` (the deadline must be shorter than the interval)."""
    with pytest.raises(ValueError):
        HeartbeatSenderSettings(**overrides)


def test_env_bool_parses_on_off_values(monkeypatch):
    """`WORKER_HEARTBEAT_ENABLED` accepts true/false style values and rejects typos clearly."""
    from app.core.config import env_bool

    for raw, expected in [("true", True), ("ON", True), ("1", True), ("no", False), ("False", False), ("", True)]:
        monkeypatch.setenv("WORKER_HEARTBEAT_ENABLED", raw)
        assert env_bool("WORKER_HEARTBEAT_ENABLED", True) is expected
    monkeypatch.setenv("WORKER_HEARTBEAT_ENABLED", "ture")
    with pytest.raises(ValueError, match="WORKER_HEARTBEAT_ENABLED"):
        env_bool("WORKER_HEARTBEAT_ENABLED", True)


def test_disabled_heartbeats_create_no_sender():
    """With heartbeats disabled the factory returns None."""
    disabled = HeartbeatSenderSettings(enabled=False)
    assert create_heartbeat_sender(disabled, port=50051, capacity=4, active_jobs=lambda: 0) is None


# --- Sender behaviour ------------------------------------------------------------


def test_first_heartbeat_is_immediate_with_the_right_payload_then_periodic():
    """The first call goes out at start with ID, address, load and capacity; later calls follow the interval."""
    load = [2]

    async def scenario():
        """Start a sender against the fake manager and watch its calls."""
        async with fake_manager() as (manager, address):
            started = time.monotonic()
            async with started_sender(address, active_jobs=lambda: load[0]):
                await wait_until(lambda: manager.requests)
                first_delay = manager.requests[0][0] - started
                load[0] = 5
                await wait_until(lambda: len(manager.requests) >= 5)
            return first_delay, list(manager.requests)

    first_delay, requests = asyncio.run(scenario())
    assert first_delay < 0.09
    first = requests[0][1]
    assert (first.worker_id, first.address, first.active_jobs, first.capacity) == ("host-1-0a0b0c0d", "127.0.0.1:50051", 2, 16)
    assert requests[-1][1].active_jobs == 5
    gaps = [later[0] - earlier[0] for earlier, later in zip(requests, requests[1:])]
    assert min(gaps) >= 0.06 and max(gaps) < 0.5  # 0.1 s interval; Windows timers are ~16 ms coarse


def test_heartbeats_never_overlap_even_when_calls_are_slow():
    """A call slower than the interval delays the next one instead of running beside it, including the final one."""
    stub = SlowStub(delay=0.25)

    async def scenario():
        """Run the sender for about 0.7 s with a slow fake stub, then drain while a call is in flight."""
        sender = WorkerHeartbeatSender(
            worker_id="host-1-0a0b0c0d", address="127.0.0.1:50051", capacity=4, active_jobs=lambda: 0,
            settings=fast_settings("127.0.0.1:1"), channel_factory=lambda _address: FakeChannel(),
            stub_factory=lambda _channel: stub,
        )
        sender.start()
        try:
            await asyncio.sleep(0.7)
            await sender.drain()
        finally:
            await sender.close()

    asyncio.run(scenario())
    assert stub.max_active == 1
    assert 3 <= stub.calls <= 5


def test_unreachable_manager_never_raises_and_warnings_are_throttled(caplog):
    """With nothing on the manager port, the sender keeps trying and warns once per warning interval."""

    async def scenario():
        """Run against a closed port for about 0.6 s."""
        async with started_sender(f"127.0.0.1:{free_port()}") as sender:
            await wait_until(lambda: sender.failures >= 4, timeout=5)
            return sender.failures, sender.sent

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        failures, sent = asyncio.run(scenario())
    warnings = [record for record in caplog.records if record.name == LOGGER and record.levelno == logging.WARNING]
    assert failures >= 4 and sent == 0
    assert len(warnings) == 1 and "inference continues" in warnings[0].getMessage()


def test_throttled_warning_repeats_after_the_interval_with_a_suppressed_count(caplog):
    """After the warning interval another warning appears, saying how many were suppressed."""

    async def scenario():
        """Fail for a while with a short warning interval."""
        async with fake_manager() as (manager, address):
            manager.unavailable = True
            async with started_sender(address, settings=fast_settings(address, warning_interval_seconds=0.35)) as sender:
                await wait_until(lambda: sender.failures >= 6)

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        asyncio.run(scenario())
    messages = [r.getMessage() for r in caplog.records if r.name == LOGGER and r.levelno == logging.WARNING]
    assert len(messages) >= 2
    assert "UNAVAILABLE" in messages[0] and "suppressed" in messages[1]


def test_recovery_after_the_manager_comes_back_is_logged(caplog):
    """Failures stop once the manager answers again; recovery is logged once with the failure count."""

    async def scenario():
        """Fail, then recover."""
        async with fake_manager() as (manager, address):
            manager.unavailable = True
            async with started_sender(address) as sender:
                await wait_until(lambda: sender.failures >= 2)
                manager.unavailable = False
                await wait_until(lambda: sender.sent >= 2)
                return sender.failures

    with caplog.at_level(logging.INFO, logger=LOGGER):
        failures = asyncio.run(scenario())
    assert failures >= 2
    assert any("reachable again" in r.getMessage() for r in caplog.records if r.name == LOGGER)


def test_refused_duplicate_heartbeat_is_a_throttled_warning(caplog):
    """`accepted=False` is counted as a failure with its own explanation, without stopping the sender."""

    async def scenario():
        """Let the fake manager refuse every heartbeat."""
        async with fake_manager() as (manager, address):
            manager.accept = False
            async with started_sender(address) as sender:
                await wait_until(lambda: sender.failures >= 3)

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        asyncio.run(scenario())
    messages = [r.getMessage() for r in caplog.records if r.name == LOGGER and r.levelno == logging.WARNING]
    assert len(messages) == 1 and "already live" in messages[0]


def test_slow_manager_is_cut_off_by_the_deadline():
    """A manager slower than the deadline produces DEADLINE_EXCEEDED failures, not stuck calls."""

    async def scenario():
        """Make every heartbeat take longer than the 0.08 s deadline."""
        async with fake_manager() as (manager, address):
            manager.delay = 0.5
            async with started_sender(address) as sender:
                started = time.monotonic()
                await wait_until(lambda: sender.failures >= 3)
                return time.monotonic() - started

    assert asyncio.run(scenario()) < 1.0


def test_rpc_failure_reasons_are_worded_accurately():
    """UNAVAILABLE and DEADLINE_EXCEEDED get explanations; other codes are named plainly; none says 'answered'."""
    unavailable = describe_rpc_failure(grpc.StatusCode.UNAVAILABLE, 2.0)
    deadline = describe_rpc_failure(grpc.StatusCode.DEADLINE_EXCEEDED, 2.0)
    internal = describe_rpc_failure(grpc.StatusCode.INTERNAL, 2.0)
    assert unavailable == "gRPC UNAVAILABLE (manager unreachable or not serving)"
    assert deadline == "gRPC DEADLINE_EXCEEDED (no reply within the 2.0 s RPC deadline)"
    assert internal == "gRPC INTERNAL"
    assert all("answered" not in text for text in (unavailable, deadline, internal))


def test_unreachable_manager_warning_says_unavailable_not_answered(caplog):
    """A closed manager port produces the UNAVAILABLE wording, never 'manager answered'.

    Windows takes about 2 s to refuse a connection to a closed local port,
    so this test uses a 4 s deadline; with the fast 0.08 s deadline the call
    would expire first and report DEADLINE_EXCEEDED instead.
    """

    async def scenario():
        """Fail once against a closed port with a deadline longer than the refusal."""
        address = f"127.0.0.1:{free_port()}"
        settings = fast_settings(address, interval_seconds=5.0, rpc_timeout_seconds=4.0)
        async with started_sender(address, settings=settings) as sender:
            await wait_until(lambda: sender.failures >= 1, timeout=6)

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        asyncio.run(scenario())
    messages = [r.getMessage() for r in caplog.records if r.name == LOGGER and r.levelno == logging.WARNING]
    assert messages and "gRPC UNAVAILABLE (manager unreachable or not serving)" in messages[0]
    assert all("manager answered" not in message for message in messages)


def test_slow_manager_warning_says_the_rpc_deadline_expired(caplog):
    """A manager slower than the deadline produces the DEADLINE_EXCEEDED wording with the deadline."""

    async def scenario():
        """Make the first heartbeat outlast the 0.08 s deadline."""
        async with fake_manager() as (manager, address):
            manager.delay = 0.5
            async with started_sender(address) as sender:
                await wait_until(lambda: sender.failures >= 1)

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        asyncio.run(scenario())
    messages = [r.getMessage() for r in caplog.records if r.name == LOGGER and r.levelno == logging.WARNING]
    assert messages and "gRPC DEADLINE_EXCEEDED (no reply within the 0.1 s RPC deadline)" in messages[0]


def test_failing_active_jobs_callback_skips_heartbeats_without_ending_the_loop(caplog):
    """A raising load callback is a throttled failure; the loop keeps running and recovers once it works."""
    state = {"broken": True}

    def active_jobs() -> int:
        """Raise while broken, then report 2 active jobs."""
        if state["broken"]:
            raise RuntimeError("load source broken")
        return 2

    async def scenario():
        """Break the callback for a few intervals, then fix it and wait for accepted heartbeats."""
        async with fake_manager() as (manager, address):
            async with started_sender(address, active_jobs=active_jobs) as sender:
                await wait_until(lambda: sender.failures >= 3)
                sent_while_broken = len(manager.requests)
                loop_alive = not sender._task.done()
                state["broken"] = False
                await wait_until(lambda: sender.sent >= 2)
                return sent_while_broken, loop_alive, manager.requests[-1][1]

    with caplog.at_level(logging.INFO, logger=LOGGER):
        sent_while_broken, loop_alive, last = asyncio.run(scenario())
    warnings = [r.getMessage() for r in caplog.records if r.name == LOGGER and r.levelno == logging.WARNING]
    assert sent_while_broken == 0 and loop_alive
    assert len(warnings) == 1 and "active-jobs callback raised RuntimeError; heartbeat skipped" in warnings[0]
    assert last.active_jobs == 2
    assert any("reachable again" in r.getMessage() for r in caplog.records if r.name == LOGGER)


def test_drain_stops_the_loop_and_reports_capacity_zero_with_active_jobs():
    """`drain` sends one final heartbeat with capacity 0 and the current load; nothing follows it."""

    async def scenario():
        """Start, drain with 3 active jobs, then make sure no further heartbeats arrive."""
        async with fake_manager() as (manager, address):
            async with started_sender(address, active_jobs=lambda: 3) as sender:
                await wait_until(lambda: manager.requests)
                accepted = await sender.drain()
                count = len(manager.requests)
                await asyncio.sleep(0.3)
                return accepted, list(manager.requests), count

    accepted, requests, count = asyncio.run(scenario())
    assert accepted
    assert len(requests) == count
    final = requests[-1][1]
    assert (final.capacity, final.active_jobs) == (0, 3)
    assert all(request.capacity == 16 for _, request in requests[:-1])


def test_drain_with_the_manager_down_is_bounded_and_does_not_raise():
    """The final heartbeat is best effort: with no manager it fails within the deadline."""

    async def scenario():
        """Drain against a closed port and time it."""
        async with started_sender(f"127.0.0.1:{free_port()}") as sender:
            started = time.monotonic()
            accepted = await sender.drain()
            return accepted, time.monotonic() - started

    accepted, elapsed = asyncio.run(scenario())
    assert accepted is False and elapsed < 0.5


def test_close_cancels_an_in_flight_call_closes_the_channel_and_is_idempotent():
    """Closing during a call that would take seconds returns at once, closes the channel, and can repeat."""
    channel = FakeChannel()

    async def scenario():
        """Close while the slow stub is mid-call."""
        sender = WorkerHeartbeatSender(
            worker_id="host-1-0a0b0c0d", address="127.0.0.1:50051", capacity=4, active_jobs=lambda: 0,
            settings=fast_settings("127.0.0.1:1"), channel_factory=lambda _address: channel,
            stub_factory=lambda _channel: SlowStub(delay=10),
        )
        sender.start()
        await asyncio.sleep(0.05)
        started = time.monotonic()
        await sender.close()
        await sender.close()
        return time.monotonic() - started, sender

    elapsed, sender = asyncio.run(scenario())
    assert elapsed < 0.5 and channel.closed
    assert sender._task.done()


def test_sender_that_never_started_closes_and_drains_safely():
    """`drain` and `close` on an unstarted sender do nothing and do not raise."""

    async def scenario():
        """Drain and close without starting."""
        sender = WorkerHeartbeatSender(
            worker_id="host-1-0a0b0c0d", address="127.0.0.1:50051", capacity=4, active_jobs=lambda: 0,
            settings=fast_settings("127.0.0.1:1"),
        )
        assert await sender.drain() is False
        await sender.close()

    asyncio.run(scenario())


# --- End to end: WorkerManager + several in-process inference workers ------------------


class FakePredictor:
    """Thread-safe `predict_batch` stand-in that can block on a gate."""

    def __init__(self, gate: threading.Event | None = None) -> None:
        """Store the optional gate."""
        self.gate = gate

    def predict_batch(self, images):
        """Wait for the gate if any, then label each image after itself."""
        if self.gate is not None:
            self.gate.wait(timeout=10)
        return [BatchItemResult(predictions=[ClassPrediction(0, image.decode(), 0.9)]) for image in images]


class InMemoryRegistry:
    """Registry stand-in for the manager: keeps the latest heartbeat per worker ID."""

    def __init__(self) -> None:
        """Start empty."""
        self.latest: dict[str, tuple[str, int, int]] = {}

    async def record_heartbeat(self, worker_id, address, active_jobs, capacity):
        """Store the heartbeat and report REGISTERED or UPDATED."""
        outcome = HeartbeatOutcome.UPDATED if worker_id in self.latest else HeartbeatOutcome.REGISTERED
        self.latest[worker_id] = (address, active_jobs, capacity)
        return HeartbeatResult(outcome=outcome, heartbeat_ms=0)

    async def close(self) -> None:
        """Nothing to close."""


def worker_settings(manager_port: int, **overrides) -> Settings:
    """Settings for one isolated in-process worker reporting to the manager on `manager_port`."""
    values = {
        "worker_grpc_host": "127.0.0.1", "worker_grpc_port": 0, "worker_shutdown_grace_seconds": 2,
        "worker_max_concurrent_rpcs": 4, "dynamic_batch_max_size": 1, "dynamic_batch_max_wait_ms": 1,
        "worker_manager_host": "127.0.0.1", "worker_manager_port": manager_port,
        "worker_heartbeat_enabled": True, "worker_advertise_host": "",
        "worker_heartbeat_interval_seconds": 1, "worker_heartbeat_timeout_seconds": 3,
    }
    values.update(overrides)
    return Settings(**values)


@asynccontextmanager
async def running_manager(registry):
    """Run the real WorkerManager on an ephemeral port around `registry`; yield its port; always stop it."""
    stop = asyncio.Event()
    ready: asyncio.Future = asyncio.get_running_loop().create_future()
    task = asyncio.create_task(run_worker_manager(
        Settings(worker_manager_host="127.0.0.1", worker_manager_port=0, worker_manager_shutdown_grace_seconds=2,
                 worker_heartbeat_interval_seconds=1, worker_heartbeat_timeout_seconds=3),
        stop=stop, registry_factory=lambda _c, _s: registry, on_ready=ready.set_result,
    ))
    try:
        done, _ = await asyncio.wait({task, ready}, return_when=asyncio.FIRST_COMPLETED)
        if task in done:
            task.result()
        yield ready.result().port
    finally:
        stop.set()
        await asyncio.wait_for(task, 15)


@asynccontextmanager
async def running_worker(config: Settings, predictor: FakePredictor | None = None):
    """Run one in-process inference worker; yield (running handle, stop event, task); always stop it."""
    stop = asyncio.Event()
    ready: asyncio.Future = asyncio.get_running_loop().create_future()
    task = asyncio.create_task(run_inference_server(
        config, stop=stop, predictor_factory=lambda _c: predictor or FakePredictor(), on_ready=ready.set_result,
    ))
    try:
        done, _ = await asyncio.wait({task, ready}, return_when=asyncio.FIRST_COMPLETED)
        if task in done:
            task.result()
        yield ready.result(), stop, task
    finally:
        stop.set()
        await asyncio.wait_for(task, 20)


def test_end_to_end_workers_register_report_load_and_drain_through_the_manager():
    """Two workers on port 0 advertise their real ports; load and draining reach the manager's registry."""
    registry = InMemoryRegistry()
    gate = threading.Event()

    async def scenario():
        """Start the manager and two workers, load worker A, then stop it while its call is running."""
        try:
            async with running_manager(registry) as manager_port:
                config = worker_settings(manager_port)
                async with running_worker(config, FakePredictor(gate)) as (worker_a, stop_a, task_a), \
                        running_worker(config) as (worker_b, _stop_b, _task_b):
                    id_a, id_b = worker_a.heartbeat.worker_id, worker_b.heartbeat.worker_id
                    await wait_until(lambda: id_a in registry.latest and id_b in registry.latest)
                    registered = dict(registry.latest)

                    async with grpc.aio.insecure_channel(f"127.0.0.1:{worker_a.port}") as channel:
                        call = asyncio.ensure_future(inference_pb2_grpc.InferenceStub(channel).Predict(
                            inference_pb2.PredictRequest(job_id=str(uuid4()), image=b"cat"), timeout=15))
                        await wait_until(lambda: registry.latest[id_a][1] == 1, timeout=5)
                        stop_a.set()
                        await wait_until(lambda: registry.latest[id_a][2] == 0, timeout=5)
                        draining = registry.latest[id_a]
                        gate.set()
                        response = await call
                    await asyncio.wait_for(task_a, 10)
                    return id_a, id_b, worker_a.port, worker_b.port, registered, draining, response, registry.latest[id_b]
        finally:
            gate.set()

    id_a, id_b, port_a, port_b, registered, draining, response, latest_b = asyncio.run(scenario())
    assert id_a != id_b and WORKER_ID_PATTERN.fullmatch(id_a) and WORKER_ID_PATTERN.fullmatch(id_b)
    assert port_a > 0 and port_b > 0 and port_a != port_b
    assert registered[id_a] == (f"127.0.0.1:{port_a}", 0, 4)
    assert registered[id_b] == (f"127.0.0.1:{port_b}", 0, 4)
    assert draining == (f"127.0.0.1:{port_a}", 1, 0)
    assert response.predictions[0].label == "cat"
    assert latest_b[2] == 4


def test_worker_starts_and_serves_when_the_manager_is_unreachable(caplog):
    """No manager on the configured port: the worker still serves Predict and shuts down promptly."""

    async def scenario():
        """Start a worker pointing at a closed port, call Predict, stop it and time the shutdown."""
        async with running_worker(worker_settings(free_port())) as (running, stop, task):
            async with grpc.aio.insecure_channel(f"127.0.0.1:{running.port}") as channel:
                response = await inference_pb2_grpc.InferenceStub(channel).Predict(
                    inference_pb2.PredictRequest(job_id=str(uuid4()), image=b"dog"), timeout=5)
            await wait_until(lambda: running.heartbeat.failures >= 1, timeout=5)
            started = time.monotonic()
            stop.set()
            await asyncio.wait_for(task, 10)
            return response, time.monotonic() - started

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        response, shutdown_seconds = asyncio.run(scenario())
    assert response.predictions[0].label == "dog"
    assert shutdown_seconds < 3.0
    assert any("inference continues" in r.getMessage() for r in caplog.records if r.name == LOGGER)


def test_disabled_heartbeats_start_no_sender():
    """With WORKER_HEARTBEAT_ENABLED=false the worker serves without a sender."""

    async def scenario():
        """Start and stop a worker with heartbeats disabled."""
        async with running_worker(worker_settings(free_port(), worker_heartbeat_enabled=False)) as (running, _s, _t):
            return running.heartbeat

    assert asyncio.run(scenario()) is None


def test_wildcard_bind_without_advertise_host_fails_before_the_model_loads():
    """A worker bound to 0.0.0.0 with heartbeats on and no advertise host is a configuration error."""
    calls = []
    with pytest.raises(ValueError, match="WORKER_ADVERTISE_HOST"):
        asyncio.run(run_inference_server(
            worker_settings(free_port(), worker_grpc_host="0.0.0.0"),
            predictor_factory=lambda c: calls.append(c) or FakePredictor(),
        ))
    assert calls == []


async def redis_is_reachable() -> bool:
    """Return True when the configured Redis answers PING."""
    client = create_redis_client(settings)
    try:
        return bool(await client.ping())
    except Exception:
        return False
    finally:
        await client.aclose()


@pytest.fixture
def require_redis() -> None:
    """Skip the test when Redis is not running."""
    if not asyncio.run(redis_is_reachable()):
        pytest.skip("Redis is not reachable (start it with `docker compose up -d`).")


def test_live_end_to_end_workers_appear_healthy_then_draining_in_redis(require_redis):
    """Real manager + real registry (unique prefix): two workers become HEALTHY; a stopped one becomes DRAINING."""
    prefix = f"test:workers:{uuid4().hex}:"
    registry_settings = RegistrySettings(heartbeat_interval_seconds=1, healthy_timeout_seconds=3, record_ttl_seconds=9)

    async def scenario():
        """Run everything, read the registry, and always delete the test keys."""
        reader = WorkerRegistry(create_redis_client(settings), registry_settings, key_prefix=prefix)
        try:
            manager_registry = WorkerRegistry(create_redis_client(settings), registry_settings, key_prefix=prefix)
            async with running_manager(manager_registry) as manager_port:
                config = worker_settings(manager_port)
                async with running_worker(config) as (worker_a, stop_a, task_a), \
                        running_worker(config) as (worker_b, _stop_b, _task_b):
                    ids = {worker_a.heartbeat.worker_id, worker_b.heartbeat.worker_id}

                    async def healthy_ids():
                        """Return the IDs the registry currently reports as HEALTHY."""
                        return {s.record.worker_id for s in await reader.list_healthy()}

                    await wait_until(lambda: healthy_ids_matches(healthy_ids, ids), timeout=6)
                    snapshot_b = await reader.get(worker_b.heartbeat.worker_id)
                    stop_a.set()
                    await asyncio.wait_for(task_a, 10)
                    snapshot_a = await reader.get(worker_a.heartbeat.worker_id)
                    return worker_a.port, snapshot_a, worker_b.port, snapshot_b
        finally:
            keys = [key async for key in reader.redis.scan_iter(match=f"{prefix}*", count=100)]
            if keys:
                await reader.redis.delete(*keys)
            await reader.close()

    port_a, snapshot_a, port_b, snapshot_b = asyncio.run(scenario())
    assert snapshot_b.health is WorkerHealth.HEALTHY and snapshot_b.record.address == f"127.0.0.1:{port_b}"
    assert snapshot_b.record.capacity == 4
    assert snapshot_a.health is WorkerHealth.DRAINING and snapshot_a.record.capacity == 0
    assert snapshot_a.record.address == f"127.0.0.1:{port_a}"


async def healthy_ids_matches(healthy_ids, expected: set[str]) -> bool:
    """Return True when the registry's HEALTHY set equals `expected` (helper for `wait_until`)."""
    return await healthy_ids() == expected
