"""Tests for the M4.5d1 `RemoteClassifier`, `RemoteSlot` and `InferenceClientPool`.

Most tests use a real `WorkerSelector` over a fake registry source and
scripted fake clients (no network). The last group starts real in-process
`grpc.aio` servers (the real `InferenceGrpcServicer` around a fake batcher,
or a scripted servicer) and calls them through real `InferenceClient`s. One
of them also runs a real `JobProcessor` (with the in-memory job store) to
check that a worker address that never answers fails over within attempt 1
after the client's connection timeout (T2).

As in `test_inference_client.py`, every test here runs on ONE shared event
loop (`shared_event_loop`) instead of an `asyncio.run` per test: with
grpcio 1.86.1 on Windows, many short-lived loops that create and release
`grpc.aio` objects eventually kill gRPC's poller thread and later calls hang.
"""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import uuid

import grpc
import pytest

from app.core.config import GRPC_MESSAGE_MARGIN_BYTES, Settings
from app.core.grpc_options import grpc_message_options
from app.generated import inference_pb2_grpc
from app.models.image_classification_model import ClassPrediction
from app.schemas.job import JobMessage
from app.services.image_errors import InvalidImageError
from app.services.image_storage import LocalImageStorage
from app.services.inference_client import (
    DEFAULT_CONNECT_TIMEOUT_MS,
    InferenceClient,
    InferenceTimeoutError,
    RemoteInferenceError,
    RemotePrediction,
    WorkerOverloadedError,
    WorkerUnavailableError,
)
from app.services.remote_classifier import (
    DEFAULT_MAX_WORKER_TRIES,
    InferenceClientPool,
    NoWorkerAvailableError,
    RemoteClassifier,
    RemoteSlot,
)
from app.services.worker_registry import (
    STATE_ACTIVE,
    WorkerHealth,
    WorkerRecord,
    WorkerRegistryUnavailableError,
    WorkerSnapshot,
)
from app.services.worker_selector import SelectorSettings, WorkerSelector
from app.workers.inference_server import InferenceGrpcServicer
from app.workers.job_processor import Action, Decision, JobProcessor
from job_fakes import FakeWorkerJobStore, make_png_bytes

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MIB = 1024 * 1024
IMAGE_LIMIT = 10 * MIB
MESSAGE_LIMIT = IMAGE_LIMIT + GRPC_MESSAGE_MARGIN_BYTES
JOB_ID = uuid.UUID("5d1e9c3a-2b4f-4e6a-8c7d-1a2b3c4d5e6f")
PREDICTIONS = [RemotePrediction("tabby", 0.8), RemotePrediction("lynx", 0.1)]


_RUNNER: asyncio.Runner | None = None


@pytest.fixture(scope="module", autouse=True)
def shared_event_loop():
    """Give every test in this module the same event loop (see the module docstring).

    Used automatically by pytest for this module; closes the loop at the end.
    """
    global _RUNNER
    _RUNNER = asyncio.Runner()
    try:
        yield
    finally:
        _RUNNER.close()
        _RUNNER = None


def run_in_loop(coro):
    """Run `coro` to completion on the module's shared event loop and return its result.

    Called by tests in place of `asyncio.run`; exceptions propagate unchanged.
    """
    assert _RUNNER is not None, "shared_event_loop fixture is not active"
    return _RUNNER.run(coro)


# --- Fakes -----------------------------------------------------------------


def snapshot(worker_id: str, address: str, *, active: int = 0, capacity: int = 16) -> WorkerSnapshot:
    """Build one HEALTHY registry snapshot for a worker at `address`.

    Called by tests; `active` and `capacity` set the reported load.
    """
    record = WorkerRecord(
        worker_id=worker_id,
        address=address,
        active_jobs=active,
        capacity=capacity,
        state=STATE_ACTIVE,
        registered_at_ms=1_000,
        last_heartbeat_ms=2_000,
    )
    return WorkerSnapshot(record=record, health=WorkerHealth.HEALTHY, heartbeat_age_ms=500)


class FakeSource:
    """Stand-in for `WorkerRegistry.list_workers` with a settable error and gate.

    `error` is raised by reads while set; `gate` (an `asyncio.Event`) makes
    reads wait until it is set, with `waiting` set once a read is blocked.
    """

    def __init__(self, snapshots: list[WorkerSnapshot]) -> None:
        """Start with the given workers, no error and no gate.

        Called by `make_classifier` and tests.
        """
        self.snapshots = list(snapshots)
        self.error: Exception | None = None
        self.gate: asyncio.Event | None = None
        self.waiting = asyncio.Event()
        self.reads = 0

    async def list_workers(self) -> list[WorkerSnapshot]:
        """Count the read, wait at the gate if any, then raise or return the workers.

        Called by `WorkerSelector.refresh`.
        """
        self.reads += 1
        if self.gate is not None:
            self.waiting.set()
            await self.gate.wait()
        if self.error is not None:
            raise self.error
        return list(self.snapshots)


class FakeClient:
    """Scripted stand-in for `InferenceClient`: one outcome per `predict` call.

    Each script item is an exception instance (raised), an `asyncio.Event`
    (the call waits for it, then succeeds) or None (immediate success).
    Records calls and closes.
    """

    def __init__(self, address: str, script: list) -> None:
        """Store the address and the outcomes still to play.

        Called by the pool's factory in `make_classifier`.
        """
        self.address = address
        self.script = list(script)
        self.calls: list[tuple[uuid.UUID, bytes]] = []
        self.started = asyncio.Event()
        self.close_calls = 0

    async def predict(self, job_id: uuid.UUID, image_bytes: bytes) -> list[RemotePrediction]:
        """Record the call and play the next scripted outcome.

        Called by `RemoteSlot.classify`.
        """
        self.calls.append((job_id, image_bytes))
        self.started.set()
        outcome = self.script.pop(0) if self.script else None
        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, asyncio.Event):
            await outcome.wait()
        return list(PREDICTIONS)

    async def close(self) -> None:
        """Count the close call.

        Called by `InferenceClientPool.close`.
        """
        self.close_calls += 1


class Setup:
    """A classifier wired to a real selector, a fake source and a pool of fake clients."""

    def __init__(self, workers: list[tuple[str, str, int]], scripts: dict[str, list], **classifier_options) -> None:
        """Build everything for `workers` (id, address, reported active jobs).

        Called by tests; `scripts` maps an address to its fake client's
        outcomes. The registry is read on every reservation (cache 0) so tests
        can change it between tries.
        """
        self.source = FakeSource([snapshot(worker_id, address, active=active) for worker_id, address, active in workers])
        self.selector = WorkerSelector(self.source, SelectorSettings(registry_cache_seconds=0))
        self.clients: dict[str, FakeClient] = {}
        self.created: list[str] = []
        self.scripts = scripts
        self.pool = InferenceClientPool(self._factory)
        self.classifier = RemoteClassifier(self.selector, self.pool, **classifier_options)

    def _factory(self, address: str) -> FakeClient:
        """Create the fake client for `address` and remember it.

        Called by `InferenceClientPool.get` on first use of an address.
        """
        self.created.append(address)
        client = FakeClient(address, self.scripts.get(address, []))
        self.clients[address] = client
        return client

    def calls(self) -> list[str]:
        """Return the addresses called so far, in creation order, once per call."""
        return [address for address, client in self.clients.items() for _ in client.calls]


def error_for(kind: type, address: str) -> Exception:
    """Build an instance of an inference error class for `address`.

    Called by tests to script worker failures.
    """
    if kind is InvalidImageError:
        return InvalidImageError("cannot decode")
    return kind(f"scripted {kind.__name__}", address=address)


W1, W2, W3 = "127.0.0.1:1001", "127.0.0.1:1002", "127.0.0.1:1003"


# --- Success, reservation and reuse ----------------------------------------


def test_acquire_reserves_the_least_loaded_worker_and_classify_calls_it() -> None:
    """The slot holds the least-loaded worker; classify sends it the job and releases the reservation."""
    setup = Setup([("w1", W1, 3), ("w2", W2, 0)], {})

    async def scenario():
        """Acquire, check the reservation, classify, and check the release."""
        slot = await setup.classifier.acquire()
        assert isinstance(slot, RemoteSlot) and slot.worker_id == "w2"
        assert setup.selector.in_flight("w2") == 1
        predictions = await slot.classify(b"image", job_id=JOB_ID)
        assert setup.selector.total_in_flight == 0 and slot.worker_id is None
        slot.release()
        return predictions, slot

    predictions, slot = run_in_loop(scenario())
    assert predictions == PREDICTIONS
    assert setup.clients[W2].calls == [(JOB_ID, b"image")]
    assert W1 not in setup.clients
    assert slot.tried_worker_ids == ["w2"] and slot.released


def test_one_client_per_address_is_created_and_reused() -> None:
    """Sequential and concurrent jobs on one worker share a single client; nothing is closed."""
    setup = Setup([("w1", W1, 0)], {})

    async def scenario():
        """Run two sequential jobs, then three concurrent ones."""
        for _ in range(2):
            await setup.classifier.classify(b"image", job_id=JOB_ID)
        await asyncio.gather(*(setup.classifier.classify(b"image", job_id=JOB_ID) for _ in range(3)))

    run_in_loop(scenario())
    assert setup.created == [W1]
    assert setup.pool.addresses == [W1]
    assert len(setup.clients[W1].calls) == 5
    assert setup.clients[W1].close_calls == 0
    assert setup.selector.total_in_flight == 0


def test_acquire_returns_none_when_no_worker_is_eligible() -> None:
    """With no eligible worker, acquire returns None, reserves nothing and creates no client."""
    setup = Setup([("w1", W1, 16)], {})  # full: reported load equals capacity
    assert run_in_loop(setup.classifier.acquire()) is None
    assert setup.selector.total_in_flight == 0 and setup.created == []


def test_acquire_propagates_a_registry_outage() -> None:
    """A registry read failure in acquire raises `WorkerRegistryUnavailableError`; nothing is reserved."""
    setup = Setup([("w1", W1, 0)], {})
    setup.source.error = WorkerRegistryUnavailableError("redis down")
    with pytest.raises(WorkerRegistryUnavailableError):
        run_in_loop(setup.classifier.acquire())
    assert setup.selector.total_in_flight == 0


# --- Failover --------------------------------------------------------------


@pytest.mark.parametrize("kind", [WorkerUnavailableError, WorkerOverloadedError], ids=["unavailable", "overloaded"])
def test_retry_elsewhere_error_fails_over_to_another_worker(kind) -> None:
    """UNAVAILABLE or RESOURCE_EXHAUSTED on worker 1: worker 1 is excluded and worker 2 answers."""
    setup = Setup([("w1", W1, 0), ("w2", W2, 1)], {W1: [error_for(kind, W1)]})

    async def scenario():
        """Acquire (w1 is least loaded), classify, and return the slot's record."""
        slot = await setup.classifier.acquire()
        assert slot.worker_id == "w1"
        try:
            return await slot.classify(b"image", job_id=JOB_ID), slot
        finally:
            slot.release()

    predictions, slot = run_in_loop(scenario())
    assert predictions == PREDICTIONS
    assert slot.tried_worker_ids == ["w1", "w2"]
    assert setup.calls() == [W1, W2]
    assert setup.selector.total_in_flight == 0


def test_second_failure_is_raised_and_no_third_worker_is_tried() -> None:
    """Both tries fail: the second worker's error is raised after exactly two calls, though w3 is free."""
    second = WorkerUnavailableError("w2 down", address=W2)
    setup = Setup(
        [("w1", W1, 0), ("w2", W2, 1), ("w3", W3, 2)],
        {W1: [WorkerOverloadedError("w1 busy", address=W1)], W2: [second]},
    )
    with pytest.raises(WorkerUnavailableError) as raised:
        run_in_loop(setup.classifier.classify(b"image", job_id=JOB_ID))
    assert raised.value is second
    assert setup.calls() == [W1, W2]
    assert W3 not in setup.clients
    assert setup.selector.total_in_flight == 0
    assert DEFAULT_MAX_WORKER_TRIES == 2


def test_failover_without_another_worker_raises_the_first_error() -> None:
    """When worker 1 fails and no other worker is eligible, worker 1's error is raised."""
    first = WorkerUnavailableError("w1 down", address=W1)
    setup = Setup([("w1", W1, 0), ("w2", W2, 16)], {W1: [first]})  # w2 is full
    with pytest.raises(WorkerUnavailableError) as raised:
        run_in_loop(setup.classifier.classify(b"image", job_id=JOB_ID))
    assert raised.value is first
    assert setup.calls() == [W1]
    assert setup.selector.total_in_flight == 0


def test_registry_failure_during_failover_raises_the_first_error() -> None:
    """If the registry cannot be read for failover, worker 1's error is raised and nothing stays reserved."""
    first = WorkerOverloadedError("w1 busy", address=W1)
    setup = Setup([("w1", W1, 0), ("w2", W2, 1)], {W1: [first]})

    async def scenario():
        """Acquire, break the registry, then classify."""
        slot = await setup.classifier.acquire()
        setup.source.error = WorkerRegistryUnavailableError("redis down")
        try:
            await slot.classify(b"image", job_id=JOB_ID)
        finally:
            slot.release()

    with pytest.raises(WorkerOverloadedError) as raised:
        run_in_loop(scenario())
    assert raised.value is first
    assert setup.calls() == [W1]
    assert setup.selector.total_in_flight == 0


@pytest.mark.parametrize(
    "kind",
    [InferenceTimeoutError, RemoteInferenceError, InvalidImageError],
    ids=["deadline", "internal", "invalid-image"],
)
def test_non_retryable_errors_do_not_fail_over(kind) -> None:
    """DEADLINE_EXCEEDED, INTERNAL/malformed and an invalid image are raised at once, after one call."""
    error = error_for(kind, W1)
    setup = Setup([("w1", W1, 0), ("w2", W2, 1)], {W1: [error]})
    with pytest.raises(kind) as raised:
        run_in_loop(setup.classifier.classify(b"image", job_id=JOB_ID))
    assert raised.value is error
    assert setup.calls() == [W1]
    assert setup.selector.total_in_flight == 0


def test_unexpected_exception_propagates_and_releases() -> None:
    """An exception that is not an inference error (a bug) propagates unchanged; nothing stays reserved."""
    bug = KeyError("bug")
    setup = Setup([("w1", W1, 0), ("w2", W2, 1)], {W1: [bug]})
    with pytest.raises(KeyError) as raised:
        run_in_loop(setup.classifier.classify(b"image", job_id=JOB_ID))
    assert raised.value is bug
    assert setup.calls() == [W1]
    assert setup.selector.total_in_flight == 0


def test_max_worker_tries_one_disables_failover() -> None:
    """With `max_worker_tries=1`, a retry-elsewhere error is raised after one call."""
    first = WorkerUnavailableError("w1 down", address=W1)
    setup = Setup([("w1", W1, 0), ("w2", W2, 1)], {W1: [first]}, max_worker_tries=1)
    with pytest.raises(WorkerUnavailableError) as raised:
        run_in_loop(setup.classifier.classify(b"image", job_id=JOB_ID))
    assert raised.value is first
    assert setup.calls() == [W1]


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "2"], ids=["zero", "negative", "bool", "float", "str"])
def test_invalid_max_worker_tries_is_rejected(value) -> None:
    """`max_worker_tries` must be an integer of at least 1."""
    setup = Setup([], {})
    with pytest.raises(ValueError):
        RemoteClassifier(setup.selector, setup.pool, max_worker_tries=value)


# --- Release and cancellation ----------------------------------------------


def test_cancellation_during_the_call_releases_and_does_not_fail_over() -> None:
    """Cancelling the caller mid-call raises `CancelledError`, frees the worker and tries no other."""
    setup = Setup([("w1", W1, 0), ("w2", W2, 1)], {W1: [asyncio.Event()]})  # the call waits forever

    async def scenario():
        """Start a job, cancel it while its call waits, and check the state."""
        slot = await setup.classifier.acquire()
        task = asyncio.create_task(slot.classify(b"image", job_id=JOB_ID))
        while W1 not in setup.clients:
            await asyncio.sleep(0)
        await setup.clients[W1].started.wait()
        assert setup.selector.in_flight("w1") == 1
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert setup.selector.total_in_flight == 0
        slot.release()

    run_in_loop(scenario())
    assert setup.calls() == [W1]


def test_cancellation_during_the_failover_registry_read_reserves_nothing() -> None:
    """Cancelling while failover waits for the registry leaves no reservation and raises `CancelledError`."""
    setup = Setup([("w1", W1, 0), ("w2", W2, 1)], {W1: [WorkerUnavailableError("down", address=W1)]})

    async def scenario():
        """Acquire, block the registry, classify until failover waits, then cancel."""
        slot = await setup.classifier.acquire()
        setup.source.gate = asyncio.Event()
        task = asyncio.create_task(slot.classify(b"image", job_id=JOB_ID))
        await setup.source.waiting.wait()
        assert setup.selector.total_in_flight == 0  # w1 was released before failover
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert setup.selector.total_in_flight == 0
        slot.release()

    run_in_loop(scenario())
    assert setup.calls() == [W1]


def test_release_during_failover_drops_the_new_reservation() -> None:
    """If the owner releases the slot while failover reserves, the new reservation is released and w1's error raised."""
    first = WorkerUnavailableError("down", address=W1)
    setup = Setup([("w1", W1, 0), ("w2", W2, 1)], {W1: [first]})

    async def scenario():
        """Block failover at the registry, release the slot, then let the read finish."""
        slot = await setup.classifier.acquire()
        setup.source.gate = asyncio.Event()
        task = asyncio.create_task(slot.classify(b"image", job_id=JOB_ID))
        await setup.source.waiting.wait()
        slot.release()
        setup.source.gate.set()
        with pytest.raises(WorkerUnavailableError) as raised:
            await task
        assert raised.value is first
        assert setup.selector.total_in_flight == 0

    run_in_loop(scenario())
    assert setup.calls() == [W1]


def test_release_without_classify_frees_the_worker_and_is_idempotent() -> None:
    """A slot released before use frees its worker once; classify on it then raises `RuntimeError`."""
    setup = Setup([("w1", W1, 0)], {})

    async def scenario():
        """Acquire, release twice, then try to classify."""
        slot = await setup.classifier.acquire()
        assert setup.selector.in_flight("w1") == 1
        slot.release()
        slot.release()
        assert setup.selector.total_in_flight == 0 and slot.released
        with pytest.raises(RuntimeError):
            await slot.classify(b"image", job_id=JOB_ID)

    run_in_loop(scenario())
    assert setup.created == []


def test_a_slot_classifies_only_once() -> None:
    """A second classify on the same slot raises `RuntimeError` and makes no call."""
    setup = Setup([("w1", W1, 0)], {})

    async def scenario():
        """Classify once successfully, then again."""
        slot = await setup.classifier.acquire()
        await slot.classify(b"image", job_id=JOB_ID)
        with pytest.raises(RuntimeError):
            await slot.classify(b"image", job_id=JOB_ID)
        slot.release()

    run_in_loop(scenario())
    assert setup.calls() == [W1]


def test_concurrent_jobs_never_exceed_the_per_worker_limit() -> None:
    """Many concurrent jobs hold at most `per_worker_limit` reservations per worker; all are released."""
    gate = asyncio.Event()
    setup = Setup([("w1", W1, 0), ("w2", W2, 0)], {W1: [gate] * 20, W2: [gate] * 20})
    peak: dict[str, int] = {}

    async def scenario():
        """Start 20 jobs; 16 fit (8 per worker), the rest find no worker."""
        tasks = [asyncio.create_task(setup.classifier.classify(b"image", job_id=JOB_ID)) for _ in range(20)]
        for _ in range(50):
            await asyncio.sleep(0)
        peak.update({"w1": setup.selector.in_flight("w1"), "w2": setup.selector.in_flight("w2")})
        gate.set()
        return await asyncio.gather(*tasks, return_exceptions=True)

    results = run_in_loop(scenario())
    assert peak == {"w1": 8, "w2": 8}
    assert sum(isinstance(r, NoWorkerAvailableError) for r in results) == 4
    assert sum(r == PREDICTIONS for r in results) == 16
    assert setup.selector.total_in_flight == 0


# --- RemoteClassifier.classify (plain Classifier path) --------------------


def test_classify_without_a_worker_raises_no_worker_available() -> None:
    """The plain `classify` raises `NoWorkerAvailableError` (temporary) when nothing is eligible."""
    setup = Setup([], {})
    with pytest.raises(NoWorkerAvailableError):
        run_in_loop(setup.classifier.classify(b"image", job_id=JOB_ID))
    assert setup.selector.total_in_flight == 0


# --- InferenceClientPool ---------------------------------------------------


def test_pool_close_closes_every_client_once_and_is_idempotent() -> None:
    """`close` closes each client exactly once, even if one fails; later `get` raises `WorkerUnavailableError`."""
    clients: dict[str, FakeClient] = {}

    class FailingClose(FakeClient):
        """Fake client whose close raises."""

        async def close(self) -> None:
            """Count the call, then fail."""
            self.close_calls += 1
            raise OSError("close failed")

    def factory(address: str) -> FakeClient:
        """Create a fake client (a failing one for W2) and remember it."""
        client = (FailingClose if address == W2 else FakeClient)(address, [])
        clients[address] = client
        return client

    pool = InferenceClientPool(factory)
    for address in (W1, W2, W3):
        pool.get(address)

    async def scenario():
        """Close the pool twice."""
        await pool.close()
        await pool.close()

    run_in_loop(scenario())
    assert {address: client.close_calls for address, client in clients.items()} == {W1: 1, W2: 1, W3: 1}
    assert pool.closed and pool.addresses == []
    with pytest.raises(WorkerUnavailableError) as raised:
        pool.get(W1)
    assert raised.value.retry_elsewhere and raised.value.address == W1


def test_pool_from_settings_builds_clients_with_the_worker_limits() -> None:
    """`from_settings` creates real `InferenceClient`s with the settings' limits and deadline, lazily."""
    config = Settings(max_upload_bytes=2 * MIB)
    pool = InferenceClientPool.from_settings(config, timeout_seconds=7.5)
    assert pool.addresses == []
    client = pool.get(W1)
    assert isinstance(client, InferenceClient) and pool.get(W1) is client
    assert client.max_image_bytes == 2 * MIB
    assert client.max_message_bytes == config.grpc_max_message_bytes
    assert client.timeout_seconds == 7.5
    assert client.connect_timeout_ms == DEFAULT_CONNECT_TIMEOUT_MS == 5000
    run_in_loop(pool.close())
    assert client.closed


# --- Real gRPC -------------------------------------------------------------


class EchoBatcher:
    """Batcher stand-in for the real servicer: answers every image with two predictions."""

    closed = False  # read by `InferenceGrpcServicer.serving`

    def __init__(self, label: str) -> None:
        """Remember the label that identifies this worker in its answers.

        Called by the gRPC tests.
        """
        self.label = label

    async def submit(self, image: bytes):
        """Return this worker's label first.

        Called by `InferenceGrpcServicer.Predict` with the request's image.
        """
        return [ClassPrediction(class_id=1, label=self.label, score=0.9), ClassPrediction(class_id=2, label="other", score=0.1)]


@asynccontextmanager
async def serving(servicer):
    """Run an in-process gRPC server for `servicer` and yield its address.

    Binds 127.0.0.1 on an ephemeral port with the worker's message limits;
    stops the server afterwards.
    """
    server = grpc.aio.server(options=grpc_message_options(MESSAGE_LIMIT))
    inference_pb2_grpc.add_InferenceServicer_to_server(servicer, server)
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    try:
        yield f"127.0.0.1:{port}"
    finally:
        await server.stop(None)


def real_pool() -> InferenceClientPool:
    """Return a pool of real clients with the worker's limits and a 10 s deadline."""
    return InferenceClientPool(
        lambda address: InferenceClient(
            address, max_message_bytes=MESSAGE_LIMIT, max_image_bytes=IMAGE_LIMIT, timeout_seconds=10.0
        )
    )


def free_port() -> int:
    """Return a local port with nothing listening on it (bound, then released)."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_real_grpc_success_and_failover_from_a_shutting_down_worker() -> None:
    """Over real gRPC: a job runs on worker A; once A starts shutting down (UNAVAILABLE) the next job fails over to B."""
    servicer_a = InferenceGrpcServicer(EchoBatcher("from-a"), max_image_bytes=IMAGE_LIMIT)
    servicer_b = InferenceGrpcServicer(EchoBatcher("from-b"), max_image_bytes=IMAGE_LIMIT)

    async def scenario():
        """Serve A and B, classify once, shut A down, classify again."""
        pool = real_pool()
        try:
            async with serving(servicer_a) as address_a, serving(servicer_b) as address_b:
                source = FakeSource([snapshot("a", address_a, active=0), snapshot("b", address_b, active=1)])
                selector = WorkerSelector(source, SelectorSettings(registry_cache_seconds=0))
                classifier = RemoteClassifier(selector, pool)
                first = await classifier.classify(b"image", job_id=JOB_ID)
                servicer_a.begin_shutdown()
                slot = await classifier.acquire()
                try:
                    second = await slot.classify(b"image", job_id=JOB_ID)
                finally:
                    slot.release()
                return first, second, slot.tried_worker_ids, selector.total_in_flight, sorted(pool.addresses) == sorted([address_a, address_b])
        finally:
            await pool.close()

    first, second, tried, in_flight, both_clients = run_in_loop(scenario())
    assert first[0] == RemotePrediction("from-a", 0.9)
    assert second[0] == RemotePrediction("from-b", 0.9)
    assert tried == ["a", "b"] and in_flight == 0 and both_clients


def test_real_grpc_failover_from_a_dead_worker_address() -> None:
    """A worker that is still registered but has nothing listening fails with UNAVAILABLE and the job fails over."""
    servicer = InferenceGrpcServicer(EchoBatcher("alive"), max_image_bytes=IMAGE_LIMIT)
    dead = f"127.0.0.1:{free_port()}"

    async def scenario():
        """Register the dead address as least loaded, then classify."""
        pool = real_pool()
        try:
            async with serving(servicer) as alive:
                source = FakeSource([snapshot("dead", dead, active=0), snapshot("alive", alive, active=1)])
                selector = WorkerSelector(source, SelectorSettings(registry_cache_seconds=0))
                slot = await RemoteClassifier(selector, pool).acquire()
                try:
                    return await slot.classify(b"image", job_id=JOB_ID), slot.tried_worker_ids, selector
                finally:
                    slot.release()
        finally:
            await pool.close()

    predictions, tried, selector = run_in_loop(scenario())
    assert predictions[0] == RemotePrediction("alive", 0.9)
    assert tried == ["dead", "alive"]
    assert selector.total_in_flight == 0


@asynccontextmanager
async def silent_server():
    """Run a local TCP server that accepts connections but never sends a byte; yield its address.

    Called by the T2 failover test. It stands in for a worker address that no
    longer answers, like a killed container: gRPC's connection setup never
    receives the server's HTTP/2 SETTINGS frame, so only the client's
    connection timeout ends the call. Closes every accepted connection and
    the server afterwards.
    """
    writers: list[asyncio.StreamWriter] = []

    async def hold(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """Keep an accepted connection open without reading or writing.

        Called by asyncio once per accepted connection.
        """
        writers.append(writer)

    server = await asyncio.start_server(hold, "127.0.0.1", 0)
    try:
        yield f"127.0.0.1:{server.sockets[0].getsockname()[1]}"
    finally:
        for writer in writers:
            writer.close()
        server.close()
        await server.wait_closed()


def test_job_on_an_unanswered_worker_address_fails_over_and_completes_on_attempt_one(tmp_path: Path) -> None:
    """A registered worker whose address never answers costs about 5 s, then the job completes on attempt 1 elsewhere.

    Real `JobProcessor`, `RemoteClassifier`, `WorkerSelector` and the
    production client pool (`InferenceClientPool.from_settings`: 30 s
    deadline, default 5 s connection timeout); the job store is the
    in-memory `FakeWorkerJobStore`. The silent worker is the least loaded,
    so it is chosen first.
    """
    servicer = InferenceGrpcServicer(EchoBatcher("alive"), max_image_bytes=IMAGE_LIMIT)
    store = FakeWorkerJobStore()
    store.add(JOB_ID)
    storage = LocalImageStorage(tmp_path)
    storage.save(JOB_ID, "image/png", make_png_bytes())
    submitted_at = datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc)
    body = JobMessage(job_id=JOB_ID, image_ref=f"{JOB_ID}.png", content_type="image/png", submitted_at=submitted_at)

    async def scenario():
        """Register the silent and the live worker, process one job message and time it."""
        pool = InferenceClientPool.from_settings(Settings())
        try:
            async with silent_server() as silent, serving(servicer) as alive:
                source = FakeSource([snapshot("silent", silent, active=0), snapshot("alive", alive, active=1)])
                selector = WorkerSelector(source, SelectorSettings(registry_cache_seconds=0))
                processor = JobProcessor(
                    store=store, storage=storage, classifier=RemoteClassifier(selector, pool),
                    max_attempts=3, lease_seconds=30, clock=lambda: submitted_at,
                )
                started = time.perf_counter()
                decision = await processor.process(body.model_dump_json().encode())
                return decision, time.perf_counter() - started, selector.total_in_flight
        finally:
            await pool.close()

    decision, elapsed, in_flight = run_in_loop(scenario())
    assert decision == Decision(Action.ACK, "completed")
    assert 4.5 <= elapsed < 8.0
    record = store.records[JOB_ID]
    assert record["status"] == "COMPLETED" and record["attempts"] == 1
    assert record["result"][0] == {"label": "alive", "score": 0.9}
    assert store.operations == ["claim", "complete"]
    assert in_flight == 0


def test_real_grpc_invalid_image_is_not_retried_elsewhere() -> None:
    """An image the client rejects as oversize raises `InvalidImageError` without trying a second worker."""
    servicer_a = InferenceGrpcServicer(EchoBatcher("a"), max_image_bytes=IMAGE_LIMIT)
    servicer_b = InferenceGrpcServicer(EchoBatcher("b"), max_image_bytes=IMAGE_LIMIT)

    async def scenario():
        """Serve two workers and classify an oversize image."""
        pool = real_pool()
        try:
            async with serving(servicer_a) as address_a, serving(servicer_b) as address_b:
                source = FakeSource([snapshot("a", address_a), snapshot("b", address_b, active=1)])
                selector = WorkerSelector(source, SelectorSettings(registry_cache_seconds=0))
                slot = await RemoteClassifier(selector, pool).acquire()
                try:
                    with pytest.raises(InvalidImageError):
                        await slot.classify(b"x" * (IMAGE_LIMIT + 1), job_id=JOB_ID)
                finally:
                    slot.release()
                return slot.tried_worker_ids, selector.total_in_flight
        finally:
            await pool.close()

    assert run_in_loop(scenario()) == (["a"], 0)


# --- Import weight ---------------------------------------------------------


def test_importing_the_remote_classifier_loads_no_ml_or_web_stack() -> None:
    """In a fresh process, `import app.services.remote_classifier` loads no torch, torchvision, PIL or fastapi."""
    code = (
        "import json, sys\n"
        "import app.services.remote_classifier\n"
        "heavy = ['torch', 'torchvision', 'PIL', 'fastapi']\n"
        "print(json.dumps([m for m in heavy if m in sys.modules]))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) == []
