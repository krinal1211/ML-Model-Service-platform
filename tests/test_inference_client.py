"""Tests for the M4.5b `InferenceClient` (no model weights are loaded).

Most tests start a real in-process `grpc.aio` server on 127.0.0.1 with an
ephemeral port and call it through `InferenceClient` over a real channel.
The server is either a small scripted `InferenceServicer` (to force each
status code or response shape) or the real `InferenceGrpcServicer` around a
fake batcher (to check the client against the actual worker contract).

Unlike the rest of the suite, all tests here share ONE event loop
(`shared_event_loop`, an `asyncio.Runner` per module) instead of an
`asyncio.run` per test. With grpcio 1.86.1 on Windows, creating and fully
releasing `grpc.aio` objects in many short-lived loops eventually kills
gRPC's poller thread ("Event loop is closed" during its engine shutdown);
after that every later server or call in the process waits forever. A
standalone script reproduced this within ~35-150 loops, while thousands of
calls in one loop never hung. A long-lived scheduler uses a single loop.
"""

import asyncio
from contextlib import asynccontextmanager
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
from app.generated import inference_pb2, inference_pb2_grpc
from app.models.image_classification_model import ClassPrediction
from app.services.image_errors import InvalidImageError
from app.services.inference_client import (
    DEFAULT_CONNECT_TIMEOUT_MS,
    DEFAULT_TIMEOUT_SECONDS,
    InferenceClient,
    InferenceClientError,
    InferenceTimeoutError,
    RemoteInferenceError,
    RemotePrediction,
    WorkerOverloadedError,
    WorkerUnavailableError,
)
from app.workers.inference_server import InferenceGrpcServicer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MIB = 1024 * 1024
IMAGE_LIMIT = 10 * MIB
MESSAGE_LIMIT = IMAGE_LIMIT + GRPC_MESSAGE_MARGIN_BYTES
JOB_ID = uuid.UUID("0b8e2f4a-7c13-4d59-9a6e-3f1d2c5b8a70")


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


class ScriptedServicer(inference_pb2_grpc.InferenceServicer):
    """Fake worker: records requests and answers as scripted.

    `abort` (a status code) makes every call fail with that code; `delay`
    sleeps before answering; `response` replaces the normal answer;
    `gate` (an `asyncio.Event`) blocks each call until it is set.
    """

    def __init__(self, *, abort=None, delay=0.0, response=None, gate=None) -> None:
        """Store the script and start with no recorded requests.

        Called by tests with the behaviour to simulate.
        """
        self.abort = abort
        self.delay = delay
        self.response = response
        self.gate = gate
        self.requests: list[inference_pb2.PredictRequest] = []
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()

    async def Predict(self, request, context):
        """Record the request, then wait, abort or answer as scripted.

        Called by gRPC for each `Predict` RPC; sets `cancelled` if the
        client cancels or its deadline passes while this call waits.
        """
        self.requests.append(request)
        self.started.set()
        try:
            if self.gate is not None:
                await self.gate.wait()
            if self.delay:
                await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            self.cancelled.set()
            raise
        if self.abort is not None:
            await context.abort(self.abort, "scripted failure")
        if self.response is not None:
            return self.response
        return inference_pb2.PredictResponse(
            job_id=request.job_id,
            predictions=[
                inference_pb2.Prediction(label="tabby", score=0.7),
                inference_pb2.Prediction(label="tiger cat", score=0.2),
                inference_pb2.Prediction(label="lynx", score=0.012345678901234567),
            ],
        )


class EchoBatcher:
    """Batcher stand-in for the real servicer: answers per image, or fails for b"bad" images."""

    closed = False  # read by `InferenceGrpcServicer.serving`

    async def submit(self, image: bytes):
        """Return two predictions, or raise `InvalidImageError` for images starting with b"bad".

        Called by `InferenceGrpcServicer.Predict` with the request's image.
        """
        if image.startswith(b"bad"):
            raise InvalidImageError("cannot decode")
        return [ClassPrediction(class_id=1, label="real-top", score=0.9), ClassPrediction(class_id=2, label="real-second", score=0.1)]


@asynccontextmanager
async def serving(servicer, *, max_concurrent_rpcs=None):
    """Run an in-process gRPC server for `servicer` and yield its address.

    Binds 127.0.0.1 on an ephemeral port with the worker's message limits;
    stops the server afterwards.
    """
    server = grpc.aio.server(options=grpc_message_options(MESSAGE_LIMIT), maximum_concurrent_rpcs=max_concurrent_rpcs)
    inference_pb2_grpc.add_InferenceServicer_to_server(servicer, server)
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    try:
        yield f"127.0.0.1:{port}"
    finally:
        await server.stop(None)


def make_client(address: str, **options) -> InferenceClient:
    """Create a client with the worker's default limits for `address`.

    Called by tests; `options` override constructor arguments.
    """
    return InferenceClient(address, **{"max_message_bytes": MESSAGE_LIMIT, "max_image_bytes": IMAGE_LIMIT, **options})


def free_port() -> int:
    """Return a local port with nothing listening on it (bound, then released)."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@asynccontextmanager
async def silent_server():
    """Run a local TCP server that accepts connections but never sends a byte; yield its address.

    Called by the connection-timeout tests (T2). It stands in for a worker
    address that no longer answers, like a killed container: gRPC's
    connection setup never receives the server's HTTP/2 SETTINGS frame, so
    only the client's connection timeout ends the call. Closes every accepted
    connection and the server afterwards.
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


# --- Success ---------------------------------------------------------------


def test_predict_returns_predictions_in_order_and_sends_the_job() -> None:
    """A successful call returns `RemotePrediction` items in order; the request carried the job ID and bytes."""
    servicer = ScriptedServicer()

    async def scenario():
        """Call the fake worker once and return the predictions."""
        async with serving(servicer) as address, make_client(address) as client:
            return await client.predict(JOB_ID, b"image-bytes")

    predictions = run_in_loop(scenario())
    assert predictions == [
        RemotePrediction("tabby", 0.7),
        RemotePrediction("tiger cat", 0.2),
        RemotePrediction("lynx", 0.012345678901234567),
    ]
    assert [(r.job_id, r.image) for r in servicer.requests] == [(str(JOB_ID), b"image-bytes")]
    assert all(isinstance(p.label, str) and isinstance(p.score, float) for p in predictions)


def test_client_works_against_the_real_worker_servicer() -> None:
    """Against the real `InferenceGrpcServicer`: success, undecodable image, and shutdown."""
    servicer = InferenceGrpcServicer(EchoBatcher(), max_image_bytes=IMAGE_LIMIT)

    async def scenario():
        """Call the real servicer for a good image, a bad image, then after shutdown begins."""
        async with serving(servicer) as address, make_client(address) as client:
            good = await client.predict(JOB_ID, b"good image")
            with pytest.raises(InvalidImageError):
                await client.predict(JOB_ID, b"bad image")
            servicer.begin_shutdown()
            with pytest.raises(WorkerUnavailableError) as unavailable:
                await client.predict(JOB_ID, b"good image")
            return good, unavailable.value

    good, unavailable = run_in_loop(scenario())
    assert good == [RemotePrediction("real-top", 0.9), RemotePrediction("real-second", 0.1)]
    assert unavailable.code is grpc.StatusCode.UNAVAILABLE and unavailable.retry_elsewhere


def test_image_at_the_upload_limit_reaches_the_worker() -> None:
    """An image of exactly `max_upload_bytes` is sent and answered (client and server limits agree)."""
    servicer = ScriptedServicer()
    image = b"x" * IMAGE_LIMIT

    async def scenario():
        """Send the largest allowed image to the fake worker."""
        async with serving(servicer) as address, make_client(address) as client:
            return await client.predict(JOB_ID, image)

    assert run_in_loop(scenario())[0].label == "tabby"
    assert len(servicer.requests[0].image) == IMAGE_LIMIT


def test_from_settings_uses_the_worker_limits() -> None:
    """`from_settings` takes the message and image limits from `Settings`."""
    config = Settings(max_upload_bytes=2 * MIB)
    client = InferenceClient.from_settings("127.0.0.1:50051", config, timeout_seconds=12)
    assert client.max_image_bytes == 2 * MIB
    assert client.max_message_bytes == config.grpc_max_message_bytes
    assert client.timeout_seconds == 12.0
    assert InferenceClient.from_settings("127.0.0.1:50051", config).timeout_seconds == DEFAULT_TIMEOUT_SECONDS == 30.0
    assert client.connect_timeout_ms == DEFAULT_CONNECT_TIMEOUT_MS == 5000


# --- Error mapping ----------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "error_class", "retry_elsewhere"),
    [
        (grpc.StatusCode.UNAVAILABLE, WorkerUnavailableError, True),
        (grpc.StatusCode.RESOURCE_EXHAUSTED, WorkerOverloadedError, True),
        (grpc.StatusCode.INTERNAL, RemoteInferenceError, False),
        (grpc.StatusCode.UNKNOWN, RemoteInferenceError, False),
        (grpc.StatusCode.FAILED_PRECONDITION, RemoteInferenceError, False),
    ],
)
def test_status_codes_map_to_client_errors(code, error_class, retry_elsewhere) -> None:
    """Each server status becomes the agreed error type, with its code, address and retry flag."""

    async def scenario():
        """Call a fake worker that aborts with `code`."""
        async with serving(ScriptedServicer(abort=code)) as address, make_client(address) as client:
            with pytest.raises(InferenceClientError) as caught:
                await client.predict(JOB_ID, b"image")
            return address, caught.value

    address, error = run_in_loop(scenario())
    assert type(error) is error_class
    assert error.code is code and error.address == address
    assert error.retry_elsewhere is retry_elsewhere
    assert address in str(error) and code.name in str(error)


def test_invalid_argument_becomes_the_permanent_invalid_image_error() -> None:
    """INVALID_ARGUMENT raises `InvalidImageError` (not an `InferenceClientError`), so the job fails permanently."""

    async def scenario():
        """Call a fake worker that aborts with INVALID_ARGUMENT."""
        async with serving(ScriptedServicer(abort=grpc.StatusCode.INVALID_ARGUMENT)) as address, make_client(address) as client:
            with pytest.raises(InvalidImageError) as caught:
                await client.predict(JOB_ID, b"image")
            return caught.value

    error = run_in_loop(scenario())
    assert not isinstance(error, InferenceClientError)
    assert "scripted failure" in str(error)


def test_closed_port_raises_worker_unavailable() -> None:
    """Nothing listening at the address gives `WorkerUnavailableError` (retry elsewhere)."""
    address = f"127.0.0.1:{free_port()}"

    async def scenario():
        """Call an address with no server (4 s deadline: Windows needs ~2 s to refuse)."""
        async with make_client(address, timeout_seconds=4.0) as client:
            with pytest.raises(WorkerUnavailableError) as caught:
                await client.predict(JOB_ID, b"image")
            return caught.value

    error = run_in_loop(scenario())
    assert error.code is grpc.StatusCode.UNAVAILABLE and error.retry_elsewhere
    assert error.address == address and address in str(error)


def test_server_at_capacity_raises_worker_overloaded() -> None:
    """With one call holding the only RPC slot, the next call gets `WorkerOverloadedError`."""
    gate = asyncio.Event()

    async def scenario():
        """Block one call on the gate, make a second call, then release the first."""
        servicer = ScriptedServicer(gate=gate)
        async with serving(servicer, max_concurrent_rpcs=1) as address, make_client(address) as client:
            first = asyncio.create_task(client.predict(JOB_ID, b"first"))
            await asyncio.wait_for(servicer.started.wait(), 5)
            with pytest.raises(WorkerOverloadedError) as caught:
                await client.predict(JOB_ID, b"second")
            gate.set()
            return caught.value, await first

    error, first_result = run_in_loop(scenario())
    assert error.code is grpc.StatusCode.RESOURCE_EXHAUSTED and error.retry_elsewhere
    assert first_result[0].label == "tabby"


# --- Deadlines --------------------------------------------------------------


def test_deadline_raises_inference_timeout_in_about_the_deadline() -> None:
    """A slow worker gives `InferenceTimeoutError` after about the per-call deadline; the server sees the cancellation."""
    servicer = ScriptedServicer(delay=5.0)

    async def scenario():
        """Call with a 0.3 s deadline (overriding the 30 s default) and time it."""
        async with serving(servicer) as address, make_client(address) as client:
            started = time.perf_counter()
            with pytest.raises(InferenceTimeoutError) as caught:
                await client.predict(JOB_ID, b"image", timeout_seconds=0.3)
            elapsed = time.perf_counter() - started
            await asyncio.wait_for(servicer.cancelled.wait(), 5)
            return caught.value, elapsed

    error, elapsed = run_in_loop(scenario())
    assert error.code is grpc.StatusCode.DEADLINE_EXCEEDED and not error.retry_elsewhere
    assert "0.3 s deadline" in str(error)
    assert 0.25 <= elapsed < 2.0


def test_constructor_default_deadline_is_used() -> None:
    """Without a per-call timeout, the constructor's `timeout_seconds` is the deadline."""

    async def scenario():
        """Call a slow worker with a 0.3 s client default."""
        async with serving(ScriptedServicer(delay=5.0)) as address, make_client(address, timeout_seconds=0.3) as client:
            with pytest.raises(InferenceTimeoutError):
                await client.predict(JOB_ID, b"image")

    started = time.perf_counter()
    run_in_loop(scenario())
    assert time.perf_counter() - started < 3.0


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf"), True, "5"])
def test_invalid_timeouts_are_rejected(bad) -> None:
    """Non-positive, non-finite or non-numeric timeouts raise `ValueError`, in the constructor and per call."""
    with pytest.raises(ValueError, match="timeout_seconds"):
        make_client("127.0.0.1:1", timeout_seconds=bad)

    async def scenario():
        """Call `predict` with the bad per-call timeout (no server needed)."""
        async with make_client("127.0.0.1:1") as client:
            await client.predict(JOB_ID, b"image", timeout_seconds=bad)

    with pytest.raises(ValueError, match="timeout_seconds"):
        run_in_loop(scenario())


def test_invalid_constructor_arguments_are_rejected() -> None:
    """An empty address, or limits where the message cannot hold the image, raise `ValueError`."""
    with pytest.raises(ValueError, match="address"):
        make_client(" ")
    with pytest.raises(ValueError, match="max_message_bytes"):
        make_client("127.0.0.1:1", max_message_bytes=IMAGE_LIMIT)
    with pytest.raises(ValueError, match="max_message_bytes"):
        make_client("127.0.0.1:1", max_image_bytes=0)


# --- Checks before sending and on the response -------------------------------


# Explicit ids: a 10 MB value as the test ID would overflow Windows' 32767-char env-var limit.
@pytest.mark.parametrize("image", [b"", b"x" * (IMAGE_LIMIT + 1)], ids=["empty", "oversize"])
def test_empty_or_oversize_image_fails_permanently_without_an_rpc(image: bytes) -> None:
    """Empty or too-large images raise `InvalidImageError` and never reach the worker."""
    servicer = ScriptedServicer()

    async def scenario():
        """Call the fake worker with the bad image."""
        async with serving(servicer) as address, make_client(address) as client:
            with pytest.raises(InvalidImageError):
                await client.predict(JOB_ID, image)

    run_in_loop(scenario())
    assert servicer.requests == []


@pytest.mark.parametrize(
    "response",
    [
        inference_pb2.PredictResponse(job_id=str(uuid.uuid4()), predictions=[inference_pb2.Prediction(label="a", score=0.5)]),
        inference_pb2.PredictResponse(job_id=str(JOB_ID)),
        inference_pb2.PredictResponse(job_id=str(JOB_ID), predictions=[inference_pb2.Prediction(label="a", score=1.5)]),
        inference_pb2.PredictResponse(job_id=str(JOB_ID), predictions=[inference_pb2.Prediction(label="a", score=float("nan"))]),
        inference_pb2.PredictResponse(job_id=str(JOB_ID), predictions=[inference_pb2.Prediction(label="", score=0.5)]),
    ],
    ids=["wrong-job-id", "no-predictions", "score-above-1", "score-nan", "empty-label"],
)
def test_malformed_responses_raise_remote_inference_error(response) -> None:
    """A response that breaks the contract raises `RemoteInferenceError` (temporary, same worker not preferred)."""

    async def scenario():
        """Call a fake worker that answers with the malformed response."""
        async with serving(ScriptedServicer(response=response)) as address, make_client(address) as client:
            with pytest.raises(RemoteInferenceError) as caught:
                await client.predict(JOB_ID, b"image")
            return caught.value

    error = run_in_loop(scenario())
    assert error.code is None and not error.retry_elsewhere
    assert "malformed response" in str(error)


# --- Cancellation and cleanup -----------------------------------------------


def test_cancelling_the_caller_raises_cancelled_error_unwrapped() -> None:
    """Cancelling the task awaiting `predict` raises `CancelledError`, and the worker sees the cancellation."""
    servicer = ScriptedServicer(delay=5.0)

    async def scenario():
        """Start a slow call, cancel the caller, and wait for the server to notice."""
        async with serving(servicer) as address, make_client(address) as client:
            task = asyncio.create_task(client.predict(JOB_ID, b"image"))
            await asyncio.wait_for(servicer.started.wait(), 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await asyncio.wait_for(servicer.cancelled.wait(), 5)

    run_in_loop(scenario())


class RecordingChannelFactory:
    """`channel_factory` stand-in that records created channels and their closing."""

    def __init__(self) -> None:
        """Start with no channels created."""
        self.calls: list[tuple[str, list]] = []
        self.channels: list[grpc.aio.Channel] = []
        self.closed = 0

    def __call__(self, address: str, *, options):
        """Create a real insecure channel, recording its address and options; wrap `close` to count calls."""
        self.calls.append((address, options))
        channel = grpc.aio.insecure_channel(address, options=options)
        real_close = channel.close

        async def close(grace=None):
            """Count the close, then close the real channel."""
            self.closed += 1
            await real_close(grace)

        channel.close = close
        self.channels.append(channel)
        return channel


def test_channel_is_created_lazily_reused_and_closed_once() -> None:
    """No channel before the first call; one channel for many calls; `close` closes it and is idempotent."""
    factory = RecordingChannelFactory()

    async def scenario(address: str):
        """Make two calls, then close twice."""
        client = make_client(address, channel_factory=factory)
        assert factory.calls == []
        await client.predict(JOB_ID, b"one")
        await client.predict(JOB_ID, b"two")
        await client.close()
        await client.close()
        return client

    async def run():
        """Run the scenario against a fake worker."""
        async with serving(ScriptedServicer()) as address:
            return address, await scenario(address)

    address, client = run_in_loop(run())
    assert factory.calls == [(address, grpc_message_options(MESSAGE_LIMIT) + [("grpc.min_reconnect_backoff_ms", 5000)])]
    assert factory.closed == 1 and client.closed


# --- Connection timeout (T2) -------------------------------------------------


@pytest.mark.parametrize(("override", "expected_ms"), [(None, 5000), (1500, 1500), (1, 1), (2**31 - 1, 2**31 - 1)])
def test_channel_gets_the_message_limits_and_the_connect_timeout(override, expected_ms) -> None:
    """The channel's options are both message limits plus `grpc.min_reconnect_backoff_ms` (default 5000 ms)."""
    factory = RecordingChannelFactory()
    extra = {} if override is None else {"connect_timeout_ms": override}

    async def run():
        """Make one call against a fake worker, then close the client."""
        async with serving(ScriptedServicer()) as address, make_client(address, channel_factory=factory, **extra) as client:
            await client.predict(JOB_ID, b"image")
            return client

    client = run_in_loop(run())
    assert client.connect_timeout_ms == expected_ms
    [(_, options)] = factory.calls
    assert options == [
        ("grpc.max_receive_message_length", MESSAGE_LIMIT),
        ("grpc.max_send_message_length", MESSAGE_LIMIT),
        ("grpc.min_reconnect_backoff_ms", expected_ms),
    ]


@pytest.mark.parametrize("bad", [0, -1, -5000, True, False, float("inf"), float("nan"), 5000.0, "5000", None, 2**31])
def test_invalid_connect_timeouts_are_rejected(bad) -> None:
    """Zero, negative, too large, boolean, float (incl. infinity) or non-numeric values raise `ValueError`."""
    with pytest.raises(ValueError, match="connect_timeout_ms"):
        make_client("127.0.0.1:1", connect_timeout_ms=bad)


def test_unanswered_connection_fails_over_after_the_default_connect_timeout() -> None:
    """A worker address that accepts TCP but never speaks HTTP/2 fails as `WorkerUnavailableError` after about 5 s.

    Without the option gRPC waits 20 s (measured separately at 20.02 s with
    a scratch probe, not by this test). The 30 s call deadline is not what
    ends the call: the error is UNAVAILABLE (retry elsewhere), not
    DEADLINE_EXCEEDED. A second call on the failed channel fails at once.
    """

    async def scenario():
        """Call the silent server twice with the default client settings and time both calls."""
        async with silent_server() as address, make_client(address) as client:
            assert client.timeout_seconds == 30.0 and client.connect_timeout_ms == 5000
            started = time.perf_counter()
            with pytest.raises(WorkerUnavailableError) as first:
                await client.predict(JOB_ID, b"image")
            first_elapsed = time.perf_counter() - started
            started = time.perf_counter()
            with pytest.raises(WorkerUnavailableError) as second:
                await client.predict(JOB_ID, b"image")
            return first.value, first_elapsed, second.value, time.perf_counter() - started

    first, first_elapsed, second, second_elapsed = run_in_loop(scenario())
    assert 4.5 <= first_elapsed < 8.0
    assert first.code is grpc.StatusCode.UNAVAILABLE and first.retry_elsewhere
    assert second.code is grpc.StatusCode.UNAVAILABLE and second.retry_elsewhere
    assert second_elapsed < 1.0


def test_custom_connect_timeout_is_applied_by_grpc() -> None:
    """With `connect_timeout_ms=2000` the same unanswered connection fails after about 2 s."""

    async def scenario():
        """Call the silent server once with a 2 s connection timeout and time it."""
        async with silent_server() as address, make_client(address, connect_timeout_ms=2000) as client:
            started = time.perf_counter()
            with pytest.raises(WorkerUnavailableError) as caught:
                await client.predict(JOB_ID, b"image")
            return caught.value, time.perf_counter() - started

    error, elapsed = run_in_loop(scenario())
    assert 1.5 <= elapsed < 4.0
    assert error.code is grpc.StatusCode.UNAVAILABLE and error.retry_elsewhere


def test_close_without_any_call_opens_no_channel() -> None:
    """Closing a client that never made a call creates and closes nothing."""
    factory = RecordingChannelFactory()

    async def scenario():
        """Create and close a client without calling it."""
        async with make_client("127.0.0.1:1", channel_factory=factory):
            pass

    run_in_loop(scenario())
    assert factory.calls == [] and factory.closed == 0


def test_predict_after_close_raises_worker_unavailable() -> None:
    """After `close` (here via `async with`), `predict` raises `WorkerUnavailableError` without an RPC."""
    servicer = ScriptedServicer()

    async def scenario():
        """Use the client in `async with`, then call it after the block."""
        async with serving(servicer) as address:
            async with make_client(address) as client:
                await client.predict(JOB_ID, b"inside")
            with pytest.raises(WorkerUnavailableError) as caught:
                await client.predict(JOB_ID, b"after")
            return caught.value

    error = run_in_loop(scenario())
    assert error.code is None and error.retry_elsewhere
    assert [r.image for r in servicer.requests] == [b"inside"]


def test_close_during_a_call_ends_it_as_worker_unavailable() -> None:
    """Closing the client while a call is in progress ends that call with `WorkerUnavailableError`."""
    servicer = ScriptedServicer(delay=5.0)

    async def scenario():
        """Start a slow call, close the client, and collect the call's error."""
        async with serving(servicer) as address:
            client = make_client(address)
            task = asyncio.create_task(client.predict(JOB_ID, b"image"))
            await asyncio.wait_for(servicer.started.wait(), 5)
            await client.close()
            with pytest.raises(WorkerUnavailableError) as caught:
                await task
            return caught.value

    error = run_in_loop(scenario())
    assert error.retry_elsewhere


# --- Import weight ----------------------------------------------------------


def test_importing_the_client_loads_no_ml_or_web_stack() -> None:
    """In a fresh process, `import app.services.inference_client` loads no torch, torchvision, PIL or fastapi."""
    code = (
        "import json, sys\n"
        "import app.services.inference_client\n"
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
