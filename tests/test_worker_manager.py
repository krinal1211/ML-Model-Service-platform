"""Tests for the M4.4c WorkerManager gRPC process (no torch, no model).

Unit tests cover heartbeat validation, response mapping and settings.
In-process tests run `run_worker_manager` / `serve` on 127.0.0.1 with an
ephemeral port and talk to it through the generated `WorkerManagerStub`:
with a fake registry for status mapping and lifecycle (drain, grace expiry,
startup failures, signals), and with the real `WorkerRegistry` on the real
Redis (unique key prefix, deleted afterwards) for end-to-end storage. One
test needs no Redis and checks that an unreachable Redis is answered with
UNAVAILABLE quickly. Subprocess tests check the entry point and that the
process never imports torch or torchvision.
"""

import asyncio
import logging
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

import grpc
import pytest

import app.workers.worker_manager as manager_module
from app.core.config import Settings, settings
from app.generated import inference_pb2, inference_pb2_grpc
from app.services.job_store import create_redis_client
from app.services.worker_registry import (
    HeartbeatOutcome,
    HeartbeatResult,
    RegistrySettings,
    WorkerHealth,
    WorkerRegistry,
    WorkerRegistryError,
    WorkerRegistryUnavailableError,
    WorkerRegistryValidationError,
)
from app.workers.worker_manager import (
    DETAIL_INTERNAL,
    DETAIL_REGISTRY_UNAVAILABLE,
    DETAIL_SHUTTING_DOWN,
    ManagerBindError,
    ManagerServerSettings,
    run_worker_manager,
    serve,
    to_heartbeat_response,
    validate_heartbeat_request,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKER = "laptop-1234-0a1b2c3d"
ADDRESS = "127.0.0.1:50051"


def heartbeat(worker_id: str = WORKER, address: str = ADDRESS, active_jobs: int = 1, capacity: int = 4):
    """Build a `HeartbeatRequest` (valid unless the caller overrides a field)."""
    return inference_pb2.HeartbeatRequest(
        worker_id=worker_id, address=address, active_jobs=active_jobs, capacity=capacity
    )


def manager_config(**overrides) -> Settings:
    """Return settings for an isolated manager: ephemeral port and a short grace."""
    values = {"worker_manager_host": "127.0.0.1", "worker_manager_port": 0, "worker_manager_shutdown_grace_seconds": 2}
    values.update(overrides)
    return Settings(**values)


class FakeRegistry:
    """Registry stand-in: records heartbeats and returns preset results or raises.

    `replies` is consumed in order (a `HeartbeatResult` or an exception);
    when empty, heartbeats are UPDATED. If `gate` is set, each call waits for
    it first (used to keep a heartbeat in flight during shutdown).
    """

    def __init__(self, *replies, gate: asyncio.Event | None = None, close_error: Exception | None = None) -> None:
        """Keep the scripted replies, optional gate and optional close error."""
        self.replies = list(replies)
        self.gate = gate
        self.close_error = close_error
        self.calls: list[tuple[str, str, int, int]] = []
        self.closed = False

    async def record_heartbeat(self, worker_id: str, address: str, active_jobs: int, capacity: int) -> HeartbeatResult:
        """Record the call, optionally wait for the gate, then reply or raise."""
        self.calls.append((worker_id, address, active_jobs, capacity))
        if self.gate is not None:
            await self.gate.wait()
        reply = self.replies.pop(0) if self.replies else result(HeartbeatOutcome.UPDATED)
        if isinstance(reply, BaseException):
            raise reply
        return reply

    async def close(self) -> None:
        """Mark the registry closed (or raise the configured error after marking)."""
        self.closed = True
        if self.close_error is not None:
            raise self.close_error


def result(outcome: HeartbeatOutcome, **extra) -> HeartbeatResult:
    """Build a `HeartbeatResult` with a fixed Redis time."""
    return HeartbeatResult(outcome=outcome, heartbeat_ms=1_000, **extra)


@asynccontextmanager
async def running_manager(registry, config: Settings | None = None):
    """Run the manager in the background around `registry`; yield (stub, running).

    Stops the manager on exit and re-raises any error it ended with.
    """
    stop = asyncio.Event()
    ready: asyncio.Future = asyncio.get_running_loop().create_future()
    task = asyncio.create_task(
        run_worker_manager(
            config or manager_config(), stop=stop,
            registry_factory=lambda _config, _settings: registry,
            on_ready=lambda running: ready.set_result(running),
        )
    )
    try:
        running = await asyncio.wait_for(asyncio.shield(ready), 10)
        async with grpc.aio.insecure_channel(f"127.0.0.1:{running.port}") as channel:
            yield inference_pb2_grpc.WorkerManagerStub(channel), running
    finally:
        stop.set()
        await asyncio.wait_for(task, 15)


async def rpc_error(coro) -> grpc.aio.AioRpcError:
    """Await an RPC that must fail and return the error."""
    with pytest.raises(grpc.aio.AioRpcError) as info:
        await coro
    return info.value


def port_is_listening(port: int) -> bool:
    """Return True if something accepts TCP connections on 127.0.0.1:`port`."""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            return True
    except OSError:
        return False


def free_port() -> int:
    """Return a local TCP port that nothing is listening on right now."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


# --- Unit tests --------------------------------------------------------------


def test_valid_heartbeats_pass_validation_including_draining_with_active_jobs():
    """A normal heartbeat and a draining one (capacity 0, jobs still running) are valid."""
    assert validate_heartbeat_request(heartbeat()) is None
    assert validate_heartbeat_request(heartbeat(active_jobs=3, capacity=0)) is None
    assert validate_heartbeat_request(heartbeat(address="[::1]:50051")) is None


@pytest.mark.parametrize(
    ("request_", "fragment"),
    [
        (heartbeat(worker_id=""), "worker_id must not be empty"),
        (heartbeat(worker_id="bad id"), "worker_id may only contain"),
        (heartbeat(worker_id="x" * 129), "at most 128"),
        (heartbeat(address=""), "address must not be empty"),
        (heartbeat(address="localhost"), "host:port"),
        (heartbeat(address="127.0.0.1:0"), "between 1 and 65535"),
        (heartbeat(address="0.0.0.0:50051"), "wildcard"),
        (heartbeat(address="::1:50051"), "IPv6"),
        (heartbeat(active_jobs=5, capacity=4), "active_jobs must not exceed capacity"),
    ],
    ids=["empty-id", "bad-id", "long-id", "empty-address", "no-port", "port-0", "wildcard", "ipv6", "overloaded"],
)
def test_invalid_heartbeats_return_the_registry_message(request_, fragment):
    """Each invalid field yields the registry validator's fixed message."""
    reason = validate_heartbeat_request(request_)
    assert reason is not None and fragment in reason


@pytest.mark.parametrize(
    ("outcome", "accepted"),
    [(HeartbeatOutcome.REGISTERED, True), (HeartbeatOutcome.UPDATED, True), (HeartbeatOutcome.DUPLICATE_ID, False)],
)
def test_response_mapping(outcome, accepted):
    """REGISTERED/UPDATED are accepted; a refused duplicate ID is not."""
    assert to_heartbeat_response(result(outcome)) == inference_pb2.HeartbeatResponse(accepted=accepted)


def test_settings_defaults_and_mapping():
    """Defaults are 127.0.0.1:50052 with a 5 s grace; values map from `Settings`."""
    defaults = ManagerServerSettings.from_settings(
        Settings(worker_manager_host="127.0.0.1", worker_manager_port=50052, worker_manager_shutdown_grace_seconds=5)
    )
    assert (defaults.host, defaults.port, defaults.shutdown_grace_seconds) == ("127.0.0.1", 50052, 5.0)
    assert defaults.address == "127.0.0.1:50052"
    assert ManagerServerSettings() == defaults


@pytest.mark.parametrize(
    "kwargs",
    [{"host": " "}, {"port": -1}, {"port": 70000}, {"shutdown_grace_seconds": 0},
     {"max_concurrent_rpcs": 0}, {"max_message_bytes": 0}],
    ids=["host", "port-low", "port-high", "grace", "rpcs", "message"],
)
def test_invalid_server_settings_are_rejected(kwargs):
    """Each invalid server setting raises `ValueError`."""
    with pytest.raises(ValueError):
        ManagerServerSettings(**kwargs)


# --- In-process gRPC with a fake registry -------------------------------------


def test_registration_and_update_are_accepted_and_passed_to_the_registry():
    """Two heartbeats (REGISTERED, then UPDATED) are both accepted with the request's values."""
    registry = FakeRegistry(result(HeartbeatOutcome.REGISTERED), result(HeartbeatOutcome.UPDATED))

    async def scenario():
        """Send two heartbeats through the real stub."""
        async with running_manager(registry) as (stub, _running):
            first = await stub.Heartbeat(heartbeat(active_jobs=0), timeout=5)
            second = await stub.Heartbeat(heartbeat(active_jobs=2), timeout=5)
        return first, second

    first, second = asyncio.run(scenario())
    assert first.accepted and second.accepted
    assert registry.calls == [(WORKER, ADDRESS, 0, 4), (WORKER, ADDRESS, 2, 4)]
    assert registry.closed


def test_duplicate_id_is_answered_with_accepted_false(caplog):
    """A refused duplicate ID is a normal response (accepted=False) and logged as a warning."""
    registry = FakeRegistry(result(HeartbeatOutcome.DUPLICATE_ID, conflicting_address="127.0.0.1:50061"))

    async def scenario():
        """Send one heartbeat that the registry refuses."""
        async with running_manager(registry) as (stub, _running):
            return await stub.Heartbeat(heartbeat(), timeout=5)

    with caplog.at_level(logging.WARNING, logger=manager_module.__name__):
        response = asyncio.run(scenario())
    assert response.accepted is False
    assert "127.0.0.1:50061" in caplog.text


@pytest.mark.parametrize(
    "request_",
    [heartbeat(worker_id="bad id"), heartbeat(address="0.0.0.0:50051"), heartbeat(active_jobs=9, capacity=2)],
    ids=["id", "address", "load"],
)
def test_invalid_requests_get_invalid_argument_without_reaching_the_registry(request_):
    """Invalid ID, address or load → INVALID_ARGUMENT with the validator's message; no registry call."""
    registry = FakeRegistry()

    async def scenario():
        """Send the invalid heartbeat."""
        async with running_manager(registry) as (stub, _running):
            return await rpc_error(stub.Heartbeat(request_, timeout=5))

    error = asyncio.run(scenario())
    assert error.code() is grpc.StatusCode.INVALID_ARGUMENT
    assert error.details() == validate_heartbeat_request(request_)
    assert registry.calls == []


def test_registry_validation_error_also_maps_to_invalid_argument():
    """If the registry itself rejects input, the abort is INVALID_ARGUMENT, not swallowed into INTERNAL."""
    registry = FakeRegistry(WorkerRegistryValidationError("capacity must be an integer."))

    async def scenario():
        """Send a heartbeat the fake registry rejects."""
        async with running_manager(registry) as (stub, _running):
            return await rpc_error(stub.Heartbeat(heartbeat(), timeout=5))

    error = asyncio.run(scenario())
    assert error.code() is grpc.StatusCode.INVALID_ARGUMENT
    assert error.details() == "capacity must be an integer."


def test_redis_unavailable_maps_to_unavailable_with_a_generic_detail():
    """A registry outage → UNAVAILABLE with the fixed detail, never the Redis error text."""
    registry = FakeRegistry(WorkerRegistryUnavailableError("Error 10061 connecting to 10.1.2.3:6379"))

    async def scenario():
        """Send a heartbeat while the fake registry is 'down'."""
        async with running_manager(registry) as (stub, _running):
            return await rpc_error(stub.Heartbeat(heartbeat(), timeout=5))

    error = asyncio.run(scenario())
    assert error.code() is grpc.StatusCode.UNAVAILABLE
    assert error.details() == DETAIL_REGISTRY_UNAVAILABLE


@pytest.mark.parametrize(
    "exc", [RuntimeError("secret internal state"), WorkerRegistryError("Unexpected heartbeat script reply: secret")]
)
def test_unexpected_failure_maps_to_generic_internal_and_is_logged(exc, caplog):
    """Unexpected errors → INTERNAL with a generic detail; the full error only goes to the log."""
    registry = FakeRegistry(exc)

    async def scenario():
        """Send a heartbeat that makes the fake registry fail unexpectedly."""
        async with running_manager(registry) as (stub, _running):
            return await rpc_error(stub.Heartbeat(heartbeat(), timeout=5))

    with caplog.at_level(logging.ERROR, logger=manager_module.__name__):
        error = asyncio.run(scenario())
    assert error.code() is grpc.StatusCode.INTERNAL
    assert error.details() == DETAIL_INTERNAL and "secret" not in error.details()
    assert "secret" in caplog.text


def test_only_the_heartbeat_rpc_is_served_and_large_messages_are_refused():
    """The Inference service is not registered (UNIMPLEMENTED) and a 100 KB heartbeat is refused."""
    registry = FakeRegistry()

    async def scenario():
        """Call Inference.Health and send an oversized heartbeat."""
        async with running_manager(registry) as (stub, running):
            async with grpc.aio.insecure_channel(f"127.0.0.1:{running.port}") as channel:
                health = await rpc_error(
                    inference_pb2_grpc.InferenceStub(channel).Health(inference_pb2.HealthRequest(), timeout=5)
                )
            large = await rpc_error(stub.Heartbeat(heartbeat(worker_id="w" * 100_000), timeout=5))
        return health, large

    health, large = asyncio.run(scenario())
    assert health.code() is grpc.StatusCode.UNIMPLEMENTED
    assert large.code() is grpc.StatusCode.RESOURCE_EXHAUSTED
    assert registry.calls == []


# --- Lifecycle -----------------------------------------------------------------


def test_manager_starts_on_an_ephemeral_port_and_releases_it_after_stopping():
    """The manager listens on an OS-chosen port, serves, then frees the port and closes the registry."""
    registry = FakeRegistry()

    async def scenario():
        """Start, send one heartbeat, stop."""
        async with running_manager(registry) as (stub, running):
            assert running.port > 0 and port_is_listening(running.port)
            assert (await stub.Heartbeat(heartbeat(), timeout=5)).accepted
        return running.port

    port = asyncio.run(scenario())
    assert not port_is_listening(port)
    assert registry.closed


def test_graceful_shutdown_finishes_in_flight_heartbeat_and_refuses_new_ones():
    """During shutdown an in-flight heartbeat completes; a new one gets UNAVAILABLE at once."""

    async def scenario():
        """Hold one heartbeat in the registry, stop the manager, then try another."""
        gate = asyncio.Event()
        registry = FakeRegistry(gate=gate)
        stop = asyncio.Event()
        ready: asyncio.Future = asyncio.get_running_loop().create_future()
        task = asyncio.create_task(
            run_worker_manager(
                manager_config(), stop=stop, registry_factory=lambda _c, _s: registry,
                on_ready=lambda running: ready.set_result(running),
            )
        )
        running = await asyncio.wait_for(ready, 10)
        try:
            return await drain_scenario(running, stop, gate, registry, task)
        finally:
            stop.set()
            gate.set()

    async def drain_scenario(running, stop, gate, registry, task):
        """Hold a heartbeat in flight, stop the manager, try a new heartbeat, release the first."""
        async with grpc.aio.insecure_channel(f"127.0.0.1:{running.port}") as channel:
            stub = inference_pb2_grpc.WorkerManagerStub(channel)
            in_flight = asyncio.ensure_future(stub.Heartbeat(heartbeat(), timeout=10))
            while not registry.calls:
                await asyncio.sleep(0.01)
            stop.set()
            while not running.servicer.closing:
                await asyncio.sleep(0.01)
            refused = await rpc_error(stub.Heartbeat(heartbeat(worker_id="other-1"), timeout=5))
            gate.set()
            finished = await in_flight
        await asyncio.wait_for(task, 10)
        return refused, finished, registry

    refused, finished, registry = asyncio.run(scenario())
    assert refused.code() is grpc.StatusCode.UNAVAILABLE and refused.details() == DETAIL_SHUTTING_DOWN
    assert finished.accepted
    assert len(registry.calls) == 1 and registry.closed


def test_shutdown_after_grace_cancels_a_stuck_heartbeat_and_still_exits():
    """A heartbeat that never finishes is cancelled after the grace period; the manager exits and closes Redis."""

    async def scenario():
        """Hold a heartbeat forever, stop the manager, and time the shutdown."""
        registry = FakeRegistry(gate=asyncio.Event())
        stop = asyncio.Event()
        ready: asyncio.Future = asyncio.get_running_loop().create_future()
        task = asyncio.create_task(
            run_worker_manager(
                manager_config(worker_manager_shutdown_grace_seconds=1), stop=stop,
                registry_factory=lambda _c, _s: registry, on_ready=lambda running: ready.set_result(running),
            )
        )
        running = await asyncio.wait_for(ready, 10)
        async with grpc.aio.insecure_channel(f"127.0.0.1:{running.port}") as channel:
            stuck = asyncio.ensure_future(inference_pb2_grpc.WorkerManagerStub(channel).Heartbeat(heartbeat(), timeout=10))
            while not registry.calls:
                await asyncio.sleep(0.01)
            started = time.perf_counter()
            stop.set()
            await asyncio.wait_for(task, 10)
            elapsed = time.perf_counter() - started
            error = await rpc_error(stuck)
        return elapsed, error, registry

    elapsed, error, registry = asyncio.run(scenario())
    assert elapsed < 4.0
    assert error.code() in (grpc.StatusCode.CANCELLED, grpc.StatusCode.UNAVAILABLE)
    assert registry.closed


@pytest.mark.parametrize(
    "overrides",
    [{"worker_manager_port": 70000}, {"worker_manager_shutdown_grace_seconds": 0}, {"worker_manager_host": ""},
     {"worker_heartbeat_interval_seconds": 5, "worker_heartbeat_timeout_seconds": 10}],
    ids=["port", "grace", "host", "registry-timing"],
)
def test_invalid_settings_fail_before_the_registry_is_created(overrides):
    """Bad manager or registry settings raise `ValueError` before any Redis client exists."""
    created = []
    with pytest.raises(ValueError):
        asyncio.run(run_worker_manager(manager_config(**overrides), registry_factory=lambda c, s: created.append(1)))
    assert created == []


def test_bind_failure_reports_the_address_and_closes_the_registry():
    """An address that cannot be bound raises `ManagerBindError`; the Redis client is closed."""
    registry = FakeRegistry()
    with pytest.raises(ManagerBindError, match="192.0.2.1"):
        asyncio.run(run_worker_manager(manager_config(worker_manager_host="192.0.2.1"), registry_factory=lambda c, s: registry))
    assert registry.closed


class FailingStartServer:
    """Fake gRPC server whose `start` fails; records whether `stop` was called."""

    def __init__(self) -> None:
        """Start with no stop calls."""
        self.stopped = False

    async def start(self) -> None:
        """Simulate a server that cannot start."""
        raise RuntimeError("server start failed")

    async def stop(self, grace) -> None:
        """Record the stop call."""
        self.stopped = True


def test_server_start_failure_stops_the_server_and_closes_the_registry(monkeypatch):
    """If gRPC fails to start after binding, the server is stopped and Redis closed before the error propagates."""
    server = FailingStartServer()

    async def fake_build(servicer, server_settings):
        """Return the failing server instead of a real one."""
        return server, 12345

    monkeypatch.setattr(manager_module, "build_manager_server", fake_build)
    registry = FakeRegistry()
    with pytest.raises(RuntimeError, match="server start failed"):
        asyncio.run(run_worker_manager(manager_config(), registry_factory=lambda c, s: registry))
    assert server.stopped and registry.closed


def test_registry_close_error_is_logged_not_raised(caplog):
    """An error while closing Redis on exit is only logged; shutdown still completes."""
    registry = FakeRegistry(close_error=OSError("socket already gone"))

    async def scenario():
        """Start and stop the manager once."""
        async with running_manager(registry):
            pass

    with caplog.at_level(logging.WARNING, logger=manager_module.__name__):
        asyncio.run(scenario())
    assert registry.closed and "closing the worker registry" in caplog.text


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM], ids=["SIGINT", "SIGTERM"])
def test_signal_triggers_graceful_shutdown_and_restores_handlers(signum):
    """SIGINT/SIGTERM (raised in-process, Windows-compatible) stop `serve`; old handlers come back."""
    before = signal.getsignal(signum)
    ports = []
    registry = FakeRegistry()

    def raise_signal(running):
        """Record the port and send the signal once the manager is serving."""
        ports.append(running.port)
        signal.raise_signal(signum)

    asyncio.run(asyncio.wait_for(serve(manager_config(), registry_factory=lambda c, s: registry, on_ready=raise_signal), 15))
    assert signal.getsignal(signum) == before
    assert ports and not port_is_listening(ports[0])
    assert registry.closed


# --- Subprocess: entry point and no ML imports ---------------------------------


def test_entry_point_exits_with_a_clear_error_on_bad_settings():
    """`python -m app.workers.worker_manager` with a bad port exits 1 with one clear line, no traceback."""
    result_ = subprocess.run(
        [sys.executable, "-m", "app.workers.worker_manager"],
        cwd=PROJECT_ROOT,
        env={**os.environ, "WORKER_MANAGER_PORT": "70000", "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True, text=True, timeout=60,
    )
    assert result_.returncode == 1
    assert "Worker manager failed to start" in result_.stderr
    assert "port must be between 0 and 65535" in result_.stderr
    assert "Traceback" not in result_.stderr


def test_running_the_manager_never_imports_torch_or_torchvision():
    """Start and stop the real manager (default registry factory, lazy Redis) in a fresh process; no ML imports."""
    code = (
        "import asyncio, sys\n"
        "from app.core.config import Settings\n"
        "from app.workers.worker_manager import run_worker_manager\n"
        "async def main():\n"
        "    stop = asyncio.Event()\n"
        "    await run_worker_manager(Settings(worker_manager_host='127.0.0.1', worker_manager_port=0),\n"
        "                             stop=stop, on_ready=lambda running: stop.set())\n"
        "asyncio.run(main())\n"
        "print('ML', sorted(m for m in ('torch', 'torchvision', 'PIL', 'fastapi') if m in sys.modules))\n"
    )
    result_ = subprocess.run(
        [sys.executable, "-c", code], cwd=PROJECT_ROOT,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, capture_output=True, text=True, timeout=60,
    )
    assert result_.returncode == 0, result_.stderr
    assert "ML []" in result_.stdout


# --- Real registry: unreachable Redis and live Redis ---------------------------


def test_unreachable_redis_is_answered_with_unavailable_within_the_timeout():
    """With the real registry on the shared client pointing at a closed port, a heartbeat fails fast.

    Needs no Redis. Uses `create_redis_client` (one attempt per call) with a
    1 s timeout, so UNAVAILABLE arrives in well under the 3 s heartbeat interval.
    """
    config = Settings(redis_host="127.0.0.1", redis_port=free_port(), redis_timeout_seconds=1)

    async def scenario():
        """Send one heartbeat and time the answer."""
        registry = WorkerRegistry(create_redis_client(config), RegistrySettings())
        async with running_manager(registry) as (stub, _running):
            started = time.perf_counter()
            error = await rpc_error(stub.Heartbeat(heartbeat(), timeout=10))
            return error, time.perf_counter() - started

    error, elapsed = asyncio.run(scenario())
    assert error.code() is grpc.StatusCode.UNAVAILABLE and error.details() == DETAIL_REGISTRY_UNAVAILABLE
    assert elapsed < 3.0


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


def test_live_heartbeats_are_stored_in_redis_through_grpc(require_redis):
    """Register, update, refuse a duplicate ID and accept draining, all through gRPC into the real registry."""
    prefix = f"test:workers:{uuid4().hex}:"

    async def scenario():
        """Run the manager on a prefixed real registry, then inspect and clean up with a separate client."""
        registry = WorkerRegistry(create_redis_client(settings), RegistrySettings(), key_prefix=prefix)
        async with running_manager(registry) as (stub, _running):
            registered = await stub.Heartbeat(heartbeat(active_jobs=0), timeout=5)
            updated = await stub.Heartbeat(heartbeat(active_jobs=3), timeout=5)
            duplicate = await stub.Heartbeat(heartbeat(address="127.0.0.1:50061"), timeout=5)
            draining = await stub.Heartbeat(heartbeat(worker_id="drain-1", address="127.0.0.1:50071",
                                                      active_jobs=2, capacity=0), timeout=5)
        reader = WorkerRegistry(create_redis_client(settings), RegistrySettings(), key_prefix=prefix)
        try:
            main_worker = await reader.get(WORKER)
            drain_worker = await reader.get("drain-1")
            healthy = [snapshot.record.worker_id for snapshot in await reader.list_healthy()]
        finally:
            keys = [key async for key in reader.redis.scan_iter(match=f"{prefix}*", count=100)]
            if keys:
                await reader.redis.delete(*keys)
            await reader.close()
        return registered, updated, duplicate, draining, main_worker, drain_worker, healthy

    registered, updated, duplicate, draining, main_worker, drain_worker, healthy = asyncio.run(scenario())
    assert registered.accepted and updated.accepted and draining.accepted
    assert duplicate.accepted is False
    assert main_worker.record.address == ADDRESS and main_worker.record.active_jobs == 3
    assert main_worker.health is WorkerHealth.HEALTHY
    assert drain_worker.health is WorkerHealth.DRAINING and drain_worker.record.active_jobs == 2
    assert healthy == [WORKER]
