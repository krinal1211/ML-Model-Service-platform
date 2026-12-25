"""Lifecycle tests for the M4.3b gRPC inference worker (no MobileNet weights are loaded).

They run `run_inference_server` / `serve` in-process on 127.0.0.1 with an
ephemeral port and a fake predictor factory, and talk to the worker through
the generated `InferenceStub`. Covered: startup order and readiness, the
concurrent-RPC limit, graceful shutdown (drain, NOT_SERVING, UNAVAILABLE,
port release, no hanging callers), startup failures with cleanup, signal
handling, and the command-line entry point failing fast on bad settings.
"""

import asyncio
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import grpc
import pytest

import app.workers.inference_server as server_module
from app.core import metrics
from app.core.config import Settings
from app.generated import inference_pb2, inference_pb2_grpc
from app.models.image_classification_model import BatchItemResult, ClassPrediction, ModelLoadError
from app.services.inference_service import InferenceService
from app.workers.batcher import DynamicBatcher
from app.workers.inference_server import (
    DETAIL_SHUTTING_DOWN,
    ServerBindError,
    grpc_message_options,
    run_inference_server,
    serve,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def job_id() -> str:
    """Return a fresh job UUID string."""
    return str(uuid.uuid4())


def request(image: bytes = b"img") -> inference_pb2.PredictRequest:
    """Build a valid `PredictRequest` for `image`."""
    return inference_pb2.PredictRequest(job_id=job_id(), image=image)


def worker_config(**overrides) -> Settings:
    """Return settings for an isolated worker: ephemeral port, short grace, fast batches.

    Heartbeats are off (M4.4d) so these tests never contact a WorkerManager
    that may be running on the default port; heartbeat wiring is tested in
    `test_worker_heartbeat.py`.
    """
    values = {
        "worker_grpc_host": "127.0.0.1",
        "worker_grpc_port": 0,
        "worker_heartbeat_enabled": False,
        "worker_shutdown_grace_seconds": 2,
        "dynamic_batch_max_size": 1,
        "dynamic_batch_max_wait_ms": 1,
    }
    values.update(overrides)
    return Settings(**values)


class FakePredictor:
    """Thread-safe `predict_batch` stand-in that can block on a gate and records batches."""

    def __init__(self, gate: threading.Event | None = None) -> None:
        """Store the optional gate; start with no batches and no started signal."""
        self.gate = gate
        self.started = threading.Event()
        self.batches: list[list[bytes]] = []
        self._lock = threading.Lock()

    def predict_batch(self, images):
        """Record the batch, wait for the gate if any, and label each image after itself."""
        with self._lock:
            self.batches.append(list(images))
        self.started.set()
        if self.gate is not None:
            self.gate.wait(timeout=10)
        return [BatchItemResult(predictions=[ClassPrediction(0, image.decode(), 0.9)]) for image in images]


class FactorySpy:
    """Predictor factory that records whether it was called and returns a given predictor."""

    def __init__(self, predictor=None, error: Exception | None = None, on_call=None) -> None:
        """Configure the predictor to return, an error to raise, or a callback to run."""
        self.predictor = predictor or FakePredictor()
        self.error = error
        self.on_call = on_call
        self.calls: list[Settings] = []

    def __call__(self, config: Settings):
        """Record the call; run the callback; raise or return the predictor."""
        self.calls.append(config)
        if self.on_call is not None:
            self.on_call()
        if self.error is not None:
            raise self.error
        return self.predictor


@asynccontextmanager
async def running_worker(config: Settings, factory: FactorySpy):
    """Start `run_inference_server` as a task and yield (stub, running handle, stop event, task).

    Waits for `on_ready` (or a startup failure). On exit sets `stop` and waits
    for the worker to finish shutting down.
    """
    stop = asyncio.Event()
    ready: asyncio.Future = asyncio.get_running_loop().create_future()
    task = asyncio.create_task(
        run_inference_server(config, stop=stop, predictor_factory=factory, on_ready=ready.set_result)
    )
    done, _ = await asyncio.wait({task, ready}, return_when=asyncio.FIRST_COMPLETED)
    if task in done:
        task.result()  # re-raise the startup failure
    running = ready.result()
    channel = grpc.aio.insecure_channel(
        f"127.0.0.1:{running.port}", options=grpc_message_options(config.grpc_max_message_bytes)
    )
    try:
        yield inference_pb2_grpc.InferenceStub(channel), running, stop, task
    finally:
        stop.set()
        await asyncio.wait_for(task, 15)
        await channel.close()


def port_is_listening(port: int) -> bool:
    """Return True if something accepts TCP connections on 127.0.0.1:`port`."""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            return True
    except OSError:
        return False


async def rpc_error(coro) -> grpc.aio.AioRpcError:
    """Await an RPC that must fail and return the error."""
    with pytest.raises(grpc.aio.AioRpcError) as info:
        await coro
    return info.value


def test_worker_starts_on_an_ephemeral_port_serves_and_releases_the_port():
    """After startup Health is SERVING and Predict works; after shutdown the port is closed."""
    factory = FactorySpy()
    config = worker_config()

    async def scenario():
        """Start the worker, call it, stop it, and check the port."""
        async with running_worker(config, factory) as (stub, running, _stop, _task):
            assert running.port > 0
            assert port_is_listening(running.port)
            health = await stub.Health(inference_pb2.HealthRequest())
            response = await stub.Predict(request(b"cat"))
            port = running.port
        return health.status, response, port

    status, response, port = asyncio.run(scenario())
    assert status == inference_pb2.SERVING
    assert response.predictions[0].label == "cat"
    assert factory.calls == [config]
    assert not port_is_listening(port)


def test_concurrent_rpc_limit_rejects_excess_calls():
    """With a limit of 2 concurrent RPCs, a third call gets RESOURCE_EXHAUSTED; the two others succeed."""
    gate = threading.Event()
    factory = FactorySpy(FakePredictor(gate=gate))

    async def scenario():
        """Hold two calls in flight, send a third, then release."""
        async with running_worker(worker_config(worker_max_concurrent_rpcs=2), factory) as (stub, running, _s, _t):
            held = [asyncio.ensure_future(stub.Predict(request(name))) for name in (b"one", b"two")]
            await asyncio.to_thread(factory.predictor.started.wait, 5)
            while running.servicer.in_flight < 2:
                await asyncio.sleep(0.01)
            excess = await rpc_error(stub.Predict(request(b"three")))
            gate.set()
            return excess, await asyncio.gather(*held)

    try:
        excess, held = asyncio.run(scenario())
    finally:
        gate.set()
    assert excess.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
    assert sorted(r.predictions[0].label for r in held) == ["one", "two"]
    assert [b"three"] not in factory.predictor.batches


def test_graceful_shutdown_finishes_in_flight_call_and_refuses_new_ones():
    """During shutdown: Health is NOT_SERVING, new Predict gets UNAVAILABLE, the in-flight call completes."""
    gate = threading.Event()
    factory = FactorySpy(FakePredictor(gate=gate))

    async def scenario():
        """Start a call, request shutdown, probe the worker, then let the call finish."""
        async with running_worker(worker_config(worker_shutdown_grace_seconds=5), factory) as (stub, running, stop, task):
            in_flight = asyncio.ensure_future(stub.Predict(request(b"in-flight")))
            await asyncio.to_thread(factory.predictor.started.wait, 5)
            stop.set()
            while running.servicer.serving:
                await asyncio.sleep(0.01)
            health = await stub.Health(inference_pb2.HealthRequest(), timeout=2)
            refused = await rpc_error(stub.Predict(request(b"late"), timeout=2))
            assert not task.done()  # still draining
            gate.set()
            response = await in_flight
            await asyncio.wait_for(task, 10)
            return health.status, refused, response, running.port

    try:
        status, refused, response, port = asyncio.run(scenario())
    finally:
        gate.set()
    assert status == inference_pb2.NOT_SERVING
    assert refused.code() == grpc.StatusCode.UNAVAILABLE
    assert refused.details() == DETAIL_SHUTTING_DOWN
    assert response.predictions[0].label == "in-flight"
    assert not port_is_listening(port)
    assert factory.predictor.batches == [[b"in-flight"]]


def test_shutdown_after_grace_resolves_every_waiting_caller():
    """If calls are still running after the grace period, shutdown still finishes and no caller hangs."""
    gate = threading.Event()
    factory = FactorySpy(FakePredictor(gate=gate))

    async def scenario():
        """Block inference past a 1 s grace with one running and one queued call."""
        async with running_worker(worker_config(worker_shutdown_grace_seconds=1), factory) as (stub, running, stop, task):
            calls = [asyncio.ensure_future(stub.Predict(request(name), timeout=10)) for name in (b"running", b"queued")]
            await asyncio.to_thread(factory.predictor.started.wait, 5)
            while running.servicer.in_flight < 2:
                await asyncio.sleep(0.01)
            stop.set()
            await asyncio.wait_for(task, 10)
            results = await asyncio.wait_for(asyncio.gather(*calls, return_exceptions=True), 5)
            # The abandoned inference thread cannot be stopped; release it so
            # asyncio.run does not wait for it on exit (documented limitation).
            gate.set()
            return results, running.batcher

    try:
        results, batcher = asyncio.run(scenario())
    finally:
        gate.set()
    assert all(isinstance(r, grpc.aio.AioRpcError) for r in results)
    assert {r.code() for r in results} <= {grpc.StatusCode.CANCELLED, grpc.StatusCode.UNAVAILABLE}
    assert batcher.closed
    assert batcher._pending == []


@pytest.mark.parametrize(
    "overrides",
    [
        {"worker_grpc_port": 70000},
        {"worker_grpc_host": " "},
        {"dynamic_batch_max_size": 100},
        {"dynamic_batch_max_wait_ms": 5000},
        {"metrics_port": 70000},
        {"metrics_port": -1},
        {"metrics_port": 9101, "metrics_host": " "},
    ],
)
def test_invalid_settings_fail_before_the_model_is_loaded(overrides):
    """Bad server, batching or metrics settings raise `ValueError` without calling the model factory."""
    factory = FactorySpy()
    with pytest.raises(ValueError):
        asyncio.run(run_inference_server(worker_config(**overrides), predictor_factory=factory))
    assert factory.calls == []


class RecordingBatcher(DynamicBatcher):
    """`DynamicBatcher` subclass that remembers every instance (to check cleanup)."""

    instances: list["RecordingBatcher"] = []

    def __init__(self, *args, **kwargs) -> None:
        """Create the batcher and record it."""
        super().__init__(*args, **kwargs)
        RecordingBatcher.instances.append(self)


@pytest.fixture
def recording_batchers(monkeypatch: pytest.MonkeyPatch) -> list[RecordingBatcher]:
    """Make the worker create `RecordingBatcher`s; return the list of created instances."""
    RecordingBatcher.instances = []
    monkeypatch.setattr(server_module, "DynamicBatcher", RecordingBatcher)
    return RecordingBatcher.instances


def test_bind_failure_cleans_up_and_reports_the_address(recording_batchers):
    """An address that cannot be bound raises `ServerBindError` and the started batcher is closed."""
    factory = FactorySpy()
    with pytest.raises(ServerBindError, match="192.0.2.1"):
        asyncio.run(run_inference_server(worker_config(worker_grpc_host="192.0.2.1"), predictor_factory=factory))
    assert len(factory.calls) == 1
    assert len(recording_batchers) == 1 and recording_batchers[0].closed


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


def test_server_start_failure_stops_the_server_and_closes_the_batcher(monkeypatch, recording_batchers):
    """If `server.start()` fails, the server is stopped and the batcher closed before the error surfaces."""
    fake_server = FailingStartServer()

    async def fake_build(servicer, server_settings):
        """Return the failing fake server instead of a real one."""
        return fake_server, 12345

    monkeypatch.setattr(server_module, "build_server", fake_build)
    with pytest.raises(RuntimeError, match="server start failed"):
        asyncio.run(run_inference_server(worker_config(), predictor_factory=FactorySpy()))
    assert fake_server.stopped
    assert recording_batchers[0].closed


def test_model_loading_failure_starts_nothing(monkeypatch, recording_batchers):
    """A model loading error is raised before any batcher or server exists."""
    built = []

    async def spy_build(servicer, server_settings):
        """Record unexpected server construction."""
        built.append(server_settings)
        raise AssertionError("server must not be built")

    monkeypatch.setattr(server_module, "build_server", spy_build)
    with pytest.raises(ModelLoadError):
        asyncio.run(run_inference_server(worker_config(), predictor_factory=FactorySpy(error=ModelLoadError("no weights"))))
    assert built == []
    assert recording_batchers == []


def test_stop_requested_during_model_loading_never_starts_the_server(recording_batchers):
    """If a stop arrives while the model loads, the worker exits without serving."""
    async def scenario():
        """Set the stop event from inside the (threaded) model factory."""
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        factory = FactorySpy(on_call=lambda: loop.call_soon_threadsafe(stop.set))
        await run_inference_server(worker_config(), stop=stop, predictor_factory=factory)
        await asyncio.sleep(0)
        return factory

    factory = asyncio.run(scenario())
    assert len(factory.calls) == 1
    assert recording_batchers == []


def test_default_factory_sets_threads_before_loading_the_model(monkeypatch):
    """`create_predictor` applies `TORCH_NUM_THREADS` first, then builds the classifier (faked here)."""
    events = []
    monkeypatch.setattr(server_module, "configure_torch_threads", lambda n: events.append(("threads", n)))
    monkeypatch.setattr(server_module, "MobileNetV2Classifier", lambda: events.append(("model", None)) or object())

    service = server_module.create_predictor(worker_config(torch_num_threads=3))

    assert isinstance(service, InferenceService)
    assert events == [("threads", 3), ("model", None)]


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM], ids=["SIGINT", "SIGTERM"])
def test_signal_triggers_graceful_shutdown_and_restores_handlers(signum):
    """SIGINT/SIGTERM (raised in-process, Windows-compatible) stop `serve`; old handlers come back."""
    before = signal.getsignal(signum)
    ports = []

    def raise_signal(running):
        """Record the port and send the signal once the worker is serving."""
        ports.append(running.port)
        signal.raise_signal(signum)

    asyncio.run(asyncio.wait_for(serve(worker_config(), predictor_factory=FactorySpy(), on_ready=raise_signal), 15))

    assert signal.getsignal(signum) == before
    assert ports and not port_is_listening(ports[0])


def test_entry_point_exits_with_a_clear_error_before_loading_the_model():
    """`python -m app.workers.inference_server` with a bad port exits 1 with one clear error line.

    One subprocess run (importing torch takes several seconds); other invalid
    settings are covered in-process above.
    """
    message = "port must be between 0 and 65535"
    result = subprocess.run(
        [sys.executable, "-m", "app.workers.inference_server"],
        cwd=PROJECT_ROOT,
        env={**os.environ, "WORKER_GRPC_PORT": "70000", "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 1
    assert "Inference worker failed to start" in result.stderr
    assert message in result.stderr
    assert "Loading model" not in result.stderr
    assert "Traceback" not in result.stderr


# --- M4 monitoring (P2): the worker's metrics server ---------------------------


def free_port() -> int:
    """Return a TCP port on 127.0.0.1 that is free right now (0 would mean "metrics disabled")."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def metrics_server_threads() -> list[threading.Thread]:
    """Return the live threads running a prometheus_client server loop (`serve_forever`)."""
    return [thread for thread in threading.enumerate() if "serve_forever" in thread.name]


def scrape_metrics(port: int) -> str:
    """Fetch the worker's `/metrics` page on 127.0.0.1:`port` and return it as text."""
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as response:
        return response.read().decode()


@pytest.fixture
def stop_metrics_afterwards():
    """Make sure no metrics server outlives a test, even when the test fails before the worker stops it."""
    yield
    metrics.stop_metrics_server()


def test_metrics_server_is_not_started_when_the_port_is_zero(stop_metrics_afterwards):
    """With the default METRICS_PORT=0 the worker serves gRPC but starts no metrics server."""
    before = len(metrics_server_threads())

    async def scenario():
        """Run a worker with default metrics settings and count server threads while it serves."""
        async with running_worker(worker_config(), FactorySpy()) as (stub, _running, _stop, _task):
            await stub.Predict(request(b"one"))
            return len(metrics_server_threads())

    assert worker_config().metrics_port == 0
    assert asyncio.run(scenario()) == before
    assert len(metrics_server_threads()) == before


def test_metrics_server_serves_worker_metrics_and_stops_with_the_worker(stop_metrics_afterwards):
    """With a metrics port the worker exposes its metrics while serving and frees the port on shutdown."""
    port = free_port()
    before = len(metrics_server_threads())

    async def scenario():
        """Serve one request, scrape `/metrics`, then shut the worker down and time it."""
        async with running_worker(worker_config(metrics_port=port), FactorySpy()) as (stub, _running, stop, task):
            await stub.Predict(request(b"one"))
            page = await asyncio.to_thread(scrape_metrics, port)
            threads_while_serving = len(metrics_server_threads())
            started = time.perf_counter()
            stop.set()
            await asyncio.wait_for(task, 15)
            return page, threads_while_serving, time.perf_counter() - started

    page, threads_while_serving, shutdown_seconds = asyncio.run(scenario())
    assert threads_while_serving == before + 1
    assert 'ml_inference_requests_total{code="OK"}' in page
    assert "ml_batch_size_count" in page and "ml_inference_in_flight" in page
    assert len(metrics_server_threads()) == before
    assert not port_is_listening(port)
    # Generous bound: the 2 s grace from worker_config plus slack; it must not add a long wait.
    assert shutdown_seconds < 5


def test_busy_metrics_port_fails_before_the_model_is_loaded(stop_metrics_afterwards):
    """A metrics port already in use raises `MetricsServerError` without loading the model or binding gRPC."""
    factory = FactorySpy()
    with socket.socket() as holder:
        holder.bind(("127.0.0.1", 0))
        holder.listen()
        busy = holder.getsockname()[1]
        with pytest.raises(metrics.MetricsServerError, match=str(busy)):
            asyncio.run(run_inference_server(worker_config(metrics_port=busy), predictor_factory=factory))
    assert factory.calls == []


def test_startup_failure_after_the_metrics_server_started_stops_it(stop_metrics_afterwards):
    """If the model fails to load, the already started metrics server is stopped and its port freed."""
    port = free_port()
    before = len(metrics_server_threads())

    with pytest.raises(ModelLoadError):
        asyncio.run(
            run_inference_server(
                worker_config(metrics_port=port), predictor_factory=FactorySpy(error=ModelLoadError("no weights"))
            )
        )
    assert len(metrics_server_threads()) == before
    assert not port_is_listening(port)


def test_entry_point_reports_a_metrics_port_error_as_a_clear_startup_failure(monkeypatch, caplog):
    """`main` logs a `MetricsServerError` as one "failed to start" line and exits with status 1."""
    async def failing_serve():
        """Stand in for `serve` and fail the way a busy metrics port does."""
        raise metrics.MetricsServerError("Cannot serve metrics on 127.0.0.1:9101: the port is already in use.")

    monkeypatch.setattr(server_module, "serve", failing_serve)
    with caplog.at_level("ERROR", logger="app.workers.inference_server"), pytest.raises(SystemExit) as exit_info:
        server_module.main()
    assert exit_info.value.code == 1
    assert any("Inference worker failed to start" in r.getMessage() and "9101" in r.getMessage() for r in caplog.records)
