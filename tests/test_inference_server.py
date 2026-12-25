"""Tests for the M4.3a gRPC `Inference` servicer (no MobileNet weights are loaded).

Most tests start a real in-process `grpc.aio` server on 127.0.0.1 with an
ephemeral port, backed by the real `DynamicBatcher` around a fake predictor,
and call it through the generated `InferenceStub` over a real channel. A few
tests call the servicer directly with a fake context to check exception
handling precisely. Each test runs in its own `asyncio.run`, like the rest of
the suite.
"""

import asyncio
import logging
import threading
import uuid
from contextlib import asynccontextmanager

import grpc
import pytest
from prometheus_client import REGISTRY, generate_latest

from app.core.config import GRPC_MESSAGE_MARGIN_BYTES, Settings
from app.generated import inference_pb2, inference_pb2_grpc
from app.models.image_classification_model import BatchItemResult, ClassPrediction
from app.services.image_preprocessing import InvalidImageError
from app.services.inference_service import InferenceServiceError
from app.workers.batcher import BatcherClosedError, BatcherSettings, DynamicBatcher
from app.workers.inference_server import (
    DETAIL_EMPTY_IMAGE,
    DETAIL_IMAGE_TOO_LARGE,
    DETAIL_INFERENCE_FAILED,
    DETAIL_INTERNAL,
    DETAIL_INVALID_JOB_ID,
    DETAIL_SHUTTING_DOWN,
    DETAIL_UNDECODABLE_IMAGE,
    GrpcServerSettings,
    InferenceGrpcServicer,
    grpc_message_options,
)

MIB = 1024 * 1024
IMAGE_LIMIT = 10 * MIB
MESSAGE_LIMIT = IMAGE_LIMIT + GRPC_MESSAGE_MARGIN_BYTES


def job_id() -> str:
    """Return a fresh canonical job UUID string."""
    return str(uuid.uuid4())


class FakePredictor:
    """Thread-safe stand-in for `InferenceService.predict_batch`.

    For each image it returns three predictions labelled after the image
    (scores 0.75, 0.2 and a long-precision value), or a per-image
    `InvalidImageError` for images starting with b"bad". It records batch
    sizes and image lengths (never contents), and can block on `gate` or
    raise `fail` for the whole batch.
    """

    def __init__(self, *, fail: Exception | None = None, gate: threading.Event | None = None) -> None:
        """Configure failure/blocking behaviour; start with no recorded batches."""
        self.fail = fail
        self.gate = gate
        self.batches: list[list[bytes]] = []
        self.started = threading.Event()
        self._lock = threading.Lock()

    def predict_batch(self, images):
        """Record the batch and return one result per image (or raise `fail`)."""
        with self._lock:
            self.batches.append(list(images))
        self.started.set()
        if self.gate is not None:
            self.gate.wait(timeout=5)
        if self.fail is not None:
            raise self.fail
        return [self._result(image) for image in images]

    @staticmethod
    def _result(image: bytes) -> BatchItemResult:
        """Build the fake result for one image."""
        if image.startswith(b"bad"):
            return BatchItemResult(error=InvalidImageError("cannot decode"))
        name = image[:16].decode(errors="replace")
        return BatchItemResult(
            predictions=[
                ClassPrediction(class_id=7, label=f"{name}-top", score=0.75),
                ClassPrediction(class_id=3, label=f"{name}-second", score=0.2),
                ClassPrediction(class_id=1, label=f"{name}-third", score=0.012345678901234567),
            ]
        )


class RaisingBatcher:
    """Batcher stand-in whose `submit` raises a given exception (for mapping tests)."""

    def __init__(self, error: BaseException) -> None:
        """Store the exception to raise and count submissions."""
        self.error = error
        self.submitted = 0
        self.closed = False

    async def submit(self, image: bytes):
        """Count the call and raise the configured exception."""
        self.submitted += 1
        raise self.error


@asynccontextmanager
async def serving(batcher, *, max_image_bytes: int = IMAGE_LIMIT, client_options=None):
    """Run an in-process gRPC server for `batcher` and yield (stub, servicer).

    Binds 127.0.0.1 on an ephemeral port with the same message limits the
    worker will use; the client channel gets `client_options` (default: the
    same limits). Stops the server and closes the channel afterwards.
    """
    servicer = InferenceGrpcServicer(batcher, max_image_bytes=max_image_bytes)
    server = grpc.aio.server(options=grpc_message_options(MESSAGE_LIMIT))
    inference_pb2_grpc.add_InferenceServicer_to_server(servicer, server)
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    options = grpc_message_options(MESSAGE_LIMIT) if client_options is None else client_options
    channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}", options=options)
    try:
        yield inference_pb2_grpc.InferenceStub(channel), servicer
    finally:
        await channel.close()
        await server.stop(0)


@asynccontextmanager
async def serving_fake(predictor: FakePredictor, settings: BatcherSettings | None = None, **kwargs):
    """Run a real `DynamicBatcher` around `predictor` behind an in-process server."""
    async with DynamicBatcher(predictor, settings or BatcherSettings(max_batch_size=4, max_wait_ms=5)) as batcher:
        async with serving(batcher, **kwargs) as (stub, servicer):
            yield stub, servicer, batcher


async def call_status(coro) -> tuple[grpc.StatusCode, str]:
    """Await an RPC that must fail and return its (status code, details)."""
    with pytest.raises(grpc.aio.AioRpcError) as info:
        await coro
    return info.value.code(), info.value.details()


def test_predict_returns_predictions_in_order_and_echoes_job_id():
    """A valid request returns the job id and predictions best first, with full double precision."""
    predictor = FakePredictor()
    request_id = job_id()

    async def scenario():
        """Send one Predict call."""
        async with serving_fake(predictor) as (stub, _servicer, _batcher):
            return await stub.Predict(inference_pb2.PredictRequest(job_id=request_id, image=b"cat"))

    response = asyncio.run(scenario())
    assert response.job_id == request_id
    assert [(p.label, p.score) for p in response.predictions] == [
        ("cat-top", 0.75),
        ("cat-second", 0.2),
        ("cat-third", 0.012345678901234567),
    ]
    assert not hasattr(response.predictions[0], "class_id")
    assert predictor.batches == [[b"cat"]]


def test_concurrent_predict_calls_are_grouped_into_one_batch():
    """Four concurrent RPCs with max batch size 4 reach `predict_batch` as one batch."""
    predictor = FakePredictor()
    names = [b"img0", b"img1", b"img2", b"img3"]

    async def scenario():
        """Send four Predict calls at once under a long batching window."""
        async with serving_fake(predictor, BatcherSettings(max_batch_size=4, max_wait_ms=1000)) as (stub, _s, _b):
            calls = [stub.Predict(inference_pb2.PredictRequest(job_id=job_id(), image=n)) for n in names]
            return await asyncio.gather(*calls)

    responses = asyncio.run(scenario())
    assert [r.predictions[0].label for r in responses] == ["img0-top", "img1-top", "img2-top", "img3-top"]
    assert len(predictor.batches) == 1
    assert sorted(predictor.batches[0]) == names


def test_undecodable_image_fails_only_its_own_call():
    """An undecodable image gets INVALID_ARGUMENT; the other calls in its batch succeed."""
    predictor = FakePredictor()

    async def scenario():
        """Send good, bad, good in one batch."""
        async with serving_fake(predictor, BatcherSettings(max_batch_size=3, max_wait_ms=1000)) as (stub, _s, _b):
            calls = [
                stub.Predict(inference_pb2.PredictRequest(job_id=job_id(), image=image))
                for image in (b"good1", b"bad-image", b"good2")
            ]
            return await asyncio.gather(*calls, return_exceptions=True)

    first, second, third = asyncio.run(scenario())
    assert first.predictions[0].label == "good1-top"
    assert third.predictions[0].label == "good2-top"
    assert second.code() == grpc.StatusCode.INVALID_ARGUMENT
    assert second.details() == DETAIL_UNDECODABLE_IMAGE
    assert len(predictor.batches) == 1


@pytest.mark.parametrize(
    ("request_kwargs", "detail"),
    [
        ({"job_id": "not-a-uuid", "image": b"img"}, DETAIL_INVALID_JOB_ID),
        ({"job_id": "", "image": b"img"}, DETAIL_INVALID_JOB_ID),
        ({"job_id": "JOB", "image": b""}, DETAIL_INVALID_JOB_ID),
        ({"image": b""}, DETAIL_INVALID_JOB_ID),
        ({"job_id": "VALID", "image": b""}, DETAIL_EMPTY_IMAGE),
        ({"job_id": "VALID", "image": b"x" * 101}, DETAIL_IMAGE_TOO_LARGE),
    ],
    ids=["bad-uuid", "empty-uuid", "bad-uuid-and-empty-image", "missing-uuid", "empty-image", "too-large"],
)
def test_invalid_requests_are_rejected_before_the_batcher(request_kwargs, detail):
    """Bad job ids, empty images and over-limit images get INVALID_ARGUMENT without inference."""
    predictor = FakePredictor()
    if request_kwargs.get("job_id") == "VALID":
        request_kwargs = {**request_kwargs, "job_id": job_id()}

    async def scenario():
        """Send one invalid request to a server whose image limit is 100 bytes."""
        async with serving_fake(predictor, max_image_bytes=100) as (stub, _s, _b):
            return await call_status(stub.Predict(inference_pb2.PredictRequest(**request_kwargs)))

    code, details = asyncio.run(scenario())
    assert code == grpc.StatusCode.INVALID_ARGUMENT
    assert details == detail
    assert predictor.batches == []


def test_image_exactly_at_the_limit_is_accepted():
    """The size check is inclusive: an image of exactly `max_image_bytes` is classified."""
    predictor = FakePredictor()

    async def scenario():
        """Send a 100-byte image to a server with a 100-byte limit."""
        async with serving_fake(predictor, max_image_bytes=100) as (stub, _s, _b):
            return await stub.Predict(inference_pb2.PredictRequest(job_id=job_id(), image=b"y" * 100))

    assert len(asyncio.run(scenario()).predictions) == 3


def test_whole_batch_failure_returns_internal_with_generic_details():
    """A whole-batch inference failure maps to INTERNAL without leaking the exception text."""
    predictor = FakePredictor(fail=RuntimeError("secret model path C:/weights.pth"))

    async def scenario():
        """Send two calls into one failing batch."""
        async with serving_fake(predictor, BatcherSettings(max_batch_size=2, max_wait_ms=1000)) as (stub, _s, _b):
            calls = [stub.Predict(inference_pb2.PredictRequest(job_id=job_id(), image=b"a")) for _ in range(2)]
            return await asyncio.gather(*calls, return_exceptions=True)

    results = asyncio.run(scenario())
    for error in results:
        assert error.code() == grpc.StatusCode.INTERNAL
        assert error.details() == DETAIL_INFERENCE_FAILED
        assert "secret" not in error.details()


def test_unexpected_error_returns_generic_internal_and_is_logged(caplog: pytest.LogCaptureFixture):
    """An unexpected exception becomes INTERNAL with a generic message; the worker log keeps the details."""
    batcher = RaisingBatcher(KeyError("secret-internal-key"))

    async def scenario():
        """Send one call to a batcher that raises an unexpected error."""
        async with serving(batcher) as (stub, _servicer):
            return await call_status(stub.Predict(inference_pb2.PredictRequest(job_id=job_id(), image=b"a")))

    with caplog.at_level(logging.ERROR, logger="app.workers.inference_server"):
        code, details = asyncio.run(scenario())
    assert code == grpc.StatusCode.INTERNAL
    assert details == DETAIL_INTERNAL
    assert "secret" not in details
    logged = [r for r in caplog.records if r.exc_info and isinstance(r.exc_info[1], KeyError)]
    assert logged and "secret-internal-key" in str(logged[0].exc_info[1])


def test_batcher_closed_during_submit_returns_unavailable():
    """If the batcher closes before running the request, the caller gets UNAVAILABLE."""
    batcher = RaisingBatcher(BatcherClosedError("closed"))

    async def scenario():
        """Send one call to a batcher that reports it closed."""
        async with serving(batcher) as (stub, _servicer):
            return await call_status(stub.Predict(inference_pb2.PredictRequest(job_id=job_id(), image=b"a")))

    assert asyncio.run(scenario()) == (grpc.StatusCode.UNAVAILABLE, DETAIL_SHUTTING_DOWN)


class AbortCalled(Exception):
    """Raised by `FakeContext.abort`, like `grpc.aio.AbortError` (an ordinary Exception)."""


class FakeContext:
    """Minimal servicer context whose `abort` records the status and raises `AbortCalled`."""

    def __init__(self) -> None:
        """Start with no recorded aborts."""
        self.aborts: list[tuple[grpc.StatusCode, str]] = []

    async def abort(self, code, details):
        """Record the abort and raise, as gRPC does."""
        self.aborts.append((code, details))
        raise AbortCalled(details)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (InvalidImageError("x"), (grpc.StatusCode.INVALID_ARGUMENT, DETAIL_UNDECODABLE_IMAGE)),
        (InferenceServiceError("x"), (grpc.StatusCode.INTERNAL, DETAIL_INFERENCE_FAILED)),
        (BatcherClosedError("x"), (grpc.StatusCode.UNAVAILABLE, DETAIL_SHUTTING_DOWN)),
        (ValueError("x"), (grpc.StatusCode.INTERNAL, DETAIL_INTERNAL)),
    ],
)
def test_abort_exception_propagates_and_is_never_swallowed(error, expected):
    """`context.abort` is called exactly once with the mapped status and its exception escapes `Predict`."""
    context = FakeContext()
    servicer = InferenceGrpcServicer(RaisingBatcher(error), max_image_bytes=IMAGE_LIMIT)

    async def scenario():
        """Call `Predict` directly with the fake context."""
        await servicer.Predict(inference_pb2.PredictRequest(job_id=job_id(), image=b"a"), context)

    with pytest.raises(AbortCalled):
        asyncio.run(scenario())
    assert context.aborts == [expected]


def test_validation_abort_is_not_converted_to_another_status():
    """A validation abort escapes directly; the batcher is never reached and no second abort happens."""
    context = FakeContext()
    batcher = RaisingBatcher(RuntimeError("must not be called"))
    servicer = InferenceGrpcServicer(batcher, max_image_bytes=IMAGE_LIMIT)

    with pytest.raises(AbortCalled):
        asyncio.run(servicer.Predict(inference_pb2.PredictRequest(job_id="bad", image=b"a"), context))
    assert context.aborts == [(grpc.StatusCode.INVALID_ARGUMENT, DETAIL_INVALID_JOB_ID)]
    assert batcher.submitted == 0


def test_health_reports_serving_then_not_serving_after_shutdown_begins():
    """Health is SERVING while ready and NOT_SERVING once shutdown begins; Predict then gets UNAVAILABLE."""
    predictor = FakePredictor()

    async def scenario():
        """Check health, begin shutdown, check health and Predict again."""
        async with serving_fake(predictor) as (stub, servicer, _batcher):
            before = await stub.Health(inference_pb2.HealthRequest())
            servicer.begin_shutdown()
            after = await stub.Health(inference_pb2.HealthRequest())
            predict = await call_status(stub.Predict(inference_pb2.PredictRequest(job_id=job_id(), image=b"a")))
            return before.status, after.status, predict

    before, after, predict = asyncio.run(scenario())
    assert before == inference_pb2.SERVING
    assert after == inference_pb2.NOT_SERVING
    assert predict == (grpc.StatusCode.UNAVAILABLE, DETAIL_SHUTTING_DOWN)
    assert predictor.batches == []


def test_closed_batcher_makes_the_worker_not_serving():
    """When the batcher is closed, Health is NOT_SERVING and Predict is refused with UNAVAILABLE."""
    predictor = FakePredictor()

    async def scenario():
        """Close the batcher behind a running server."""
        async with serving_fake(predictor) as (stub, _servicer, batcher):
            await batcher.close()
            health = await stub.Health(inference_pb2.HealthRequest())
            predict = await call_status(stub.Predict(inference_pb2.PredictRequest(job_id=job_id(), image=b"a")))
            return health.status, predict

    health, predict = asyncio.run(scenario())
    assert health == inference_pb2.NOT_SERVING
    assert predict == (grpc.StatusCode.UNAVAILABLE, DETAIL_SHUTTING_DOWN)
    assert predictor.batches == []


def test_client_deadline_drops_a_request_that_has_not_started():
    """A request whose deadline passes while queued gets DEADLINE_EXCEEDED and never reaches inference."""
    gate = threading.Event()
    predictor = FakePredictor(gate=gate)

    async def scenario():
        """Block the first batch, let a second call time out in the queue, then release."""
        async with serving_fake(predictor, BatcherSettings(max_batch_size=1, max_wait_ms=1)) as (stub, _s, _b):
            first = asyncio.ensure_future(stub.Predict(inference_pb2.PredictRequest(job_id=job_id(), image=b"first")))
            await asyncio.to_thread(predictor.started.wait, 5)
            late = await call_status(
                stub.Predict(inference_pb2.PredictRequest(job_id=job_id(), image=b"late"), timeout=0.2)
            )
            await asyncio.sleep(0.1)  # let the server-side cancellation reach the batcher
            gate.set()
            first_response = await first
            await asyncio.sleep(0.05)
            return late, first_response

    late, first_response = asyncio.run(scenario())
    assert late[0] == grpc.StatusCode.DEADLINE_EXCEEDED
    assert first_response.predictions[0].label == "first-top"
    assert predictor.batches == [[b"first"]]


def test_client_cancellation_drops_a_queued_request():
    """A call cancelled by the client while queued is dropped before inference."""
    gate = threading.Event()
    predictor = FakePredictor(gate=gate)

    async def scenario():
        """Block the first batch, cancel a queued call, then release."""
        async with serving_fake(predictor, BatcherSettings(max_batch_size=1, max_wait_ms=1)) as (stub, _s, _b):
            first = asyncio.ensure_future(stub.Predict(inference_pb2.PredictRequest(job_id=job_id(), image=b"first")))
            await asyncio.to_thread(predictor.started.wait, 5)
            queued = stub.Predict(inference_pb2.PredictRequest(job_id=job_id(), image=b"cancelled"))
            await asyncio.sleep(0.1)
            queued.cancel()
            await asyncio.sleep(0.1)
            gate.set()
            await first
            await asyncio.sleep(0.05)
            return queued.cancelled()

    assert asyncio.run(scenario()) is True
    assert predictor.batches == [[b"first"]]


def test_message_options_raise_both_limits():
    """The helper sets matching send and receive limits."""
    assert grpc_message_options(123) == [
        ("grpc.max_receive_message_length", 123),
        ("grpc.max_send_message_length", 123),
    ]


def test_nine_mib_image_passes_through_grpc():
    """A 9 MiB image (above gRPC's 4 MB default) is accepted with the configured limits."""
    predictor = FakePredictor()

    async def scenario():
        """Send one 9 MiB image."""
        async with serving_fake(predictor) as (stub, _s, _b):
            return await stub.Predict(inference_pb2.PredictRequest(job_id=job_id(), image=b"big" + b"\0" * (9 * MIB)))

    assert len(asyncio.run(scenario()).predictions) == 3
    assert len(predictor.batches[0][0]) == 9 * MIB + 3


def test_message_above_the_server_limit_is_rejected_by_grpc():
    """A message larger than the derived limit is refused by the server with RESOURCE_EXHAUSTED."""
    predictor = FakePredictor()

    async def scenario():
        """Send a 12 MiB image from a client without a send limit."""
        async with serving_fake(predictor, client_options=[]) as (stub, _s, _b):
            request = inference_pb2.PredictRequest(job_id=job_id(), image=b"\0" * (12 * MIB))
            return await call_status(stub.Predict(request))

    code, _details = asyncio.run(scenario())
    assert code == grpc.StatusCode.RESOURCE_EXHAUSTED
    assert predictor.batches == []


def test_server_settings_from_application_config():
    """Server settings take the WORKER_* values, the upload limit, and the derived message limit."""
    config = Settings(
        worker_grpc_host="127.0.0.1", worker_grpc_port=50999, worker_max_concurrent_rpcs=8,
        worker_shutdown_grace_seconds=3, max_upload_bytes=5 * MIB,
    )
    server_settings = GrpcServerSettings.from_settings(config)

    assert server_settings.address == "127.0.0.1:50999"
    assert server_settings.max_concurrent_rpcs == 8
    assert server_settings.shutdown_grace_seconds == 3.0
    assert server_settings.max_image_bytes == 5 * MIB
    assert server_settings.max_message_bytes == 6 * MIB == config.grpc_max_message_bytes


def test_application_defaults_for_the_worker_server():
    """Defaults: 127.0.0.1:50051, 16 RPCs, 10 s grace, message limit = upload limit + 1 MiB."""
    import os

    names = ["WORKER_GRPC_HOST", "WORKER_GRPC_PORT", "WORKER_MAX_CONCURRENT_RPCS", "WORKER_SHUTDOWN_GRACE_SECONDS", "MAX_UPLOAD_BYTES"]
    if any(os.getenv(name) for name in names):
        pytest.skip("worker server settings are set in this environment.")
    server_settings = GrpcServerSettings.from_settings(Settings())
    assert server_settings.address == "127.0.0.1:50051"
    assert server_settings.max_concurrent_rpcs == 16
    assert server_settings.shutdown_grace_seconds == 10.0
    assert server_settings.max_message_bytes == server_settings.max_image_bytes + MIB == 11 * MIB


@pytest.mark.parametrize(
    "kwargs",
    [
        {"host": " "},
        {"port": -1},
        {"port": 65536},
        {"max_concurrent_rpcs": 0},
        {"shutdown_grace_seconds": 0},
        {"max_image_bytes": 0},
        {"max_image_bytes": 10, "max_message_bytes": 10},
    ],
)
def test_invalid_server_settings_are_rejected(kwargs):
    """Out-of-range server settings fail at construction."""
    with pytest.raises(ValueError):
        GrpcServerSettings(**kwargs)


# --- M4 monitoring (P2): request metrics --------------------------------------


def sample(name: str, **labels: str) -> float:
    """Return the current value of one sample in the default Prometheus registry (0 if absent).

    Called by the metric tests below before and after a scenario, so they
    assert deltas and stay independent of earlier tests in the session.
    """
    return REGISTRY.get_sample_value(name, labels) or 0.0


def request_samples(code: str) -> tuple[float, float]:
    """Return (requests counter, request-duration observation count) for one status code."""
    return sample("ml_inference_requests_total", code=code), sample("ml_inference_request_seconds_count", code=code)


def test_successful_request_is_counted_and_timed_as_ok():
    """One successful Predict over gRPC adds one OK count and one OK duration; in-flight returns to its start."""
    predictor = FakePredictor()
    before = request_samples("OK")
    sum_before = sample("ml_inference_request_seconds_sum", code="OK")
    in_flight_before = sample("ml_inference_in_flight")

    async def scenario():
        """Send one valid Predict call."""
        async with serving_fake(predictor) as (stub, _servicer, _batcher):
            return await stub.Predict(inference_pb2.PredictRequest(job_id=job_id(), image=b"cat"))

    response = asyncio.run(scenario())
    assert response.predictions[0].label == "cat-top"
    after = request_samples("OK")
    assert (after[0] - before[0], after[1] - before[1]) == (1, 1)
    assert sample("ml_inference_request_seconds_sum", code="OK") - sum_before > 0
    assert sample("ml_inference_in_flight") == in_flight_before


@pytest.mark.parametrize(
    ("make_servicer", "request_kwargs", "code"),
    [
        (lambda: InferenceGrpcServicer(RaisingBatcher(RuntimeError("unused")), max_image_bytes=IMAGE_LIMIT),
         {"job_id": "not-a-uuid", "image": b"a"}, "INVALID_ARGUMENT"),
        (lambda: InferenceGrpcServicer(RaisingBatcher(InvalidImageError("x")), max_image_bytes=IMAGE_LIMIT),
         None, "INVALID_ARGUMENT"),
        (lambda: InferenceGrpcServicer(RaisingBatcher(InferenceServiceError("x")), max_image_bytes=IMAGE_LIMIT),
         None, "INTERNAL"),
        (lambda: InferenceGrpcServicer(RaisingBatcher(ValueError("x")), max_image_bytes=IMAGE_LIMIT),
         None, "INTERNAL"),
        (lambda: InferenceGrpcServicer(RaisingBatcher(BatcherClosedError("x")), max_image_bytes=IMAGE_LIMIT),
         None, "UNAVAILABLE"),
    ],
    ids=["validation", "undecodable-image", "batch-failure", "unexpected-error", "batcher-closed"],
)
def test_failed_request_is_counted_and_timed_under_its_status_code(make_servicer, request_kwargs, code):
    """Every failure path records exactly one count and one duration under the status it aborts with."""
    context = FakeContext()
    servicer = make_servicer()
    before = request_samples(code)
    ok_before = request_samples("OK")
    in_flight_before = sample("ml_inference_in_flight")
    kwargs = request_kwargs or {"job_id": job_id(), "image": b"a"}

    with pytest.raises(AbortCalled):
        asyncio.run(servicer.Predict(inference_pb2.PredictRequest(**kwargs), context))

    assert [aborted_code.name for aborted_code, _ in context.aborts] == [code]
    after = request_samples(code)
    assert (after[0] - before[0], after[1] - before[1]) == (1, 1)
    assert request_samples("OK") == ok_before
    assert sample("ml_inference_in_flight") == in_flight_before


def test_request_refused_during_shutdown_is_counted_as_unavailable():
    """A Predict call after shutdown began is counted once as UNAVAILABLE and never enters in-flight."""
    predictor = FakePredictor()
    before = request_samples("UNAVAILABLE")
    in_flight_before = sample("ml_inference_in_flight")

    async def scenario():
        """Begin shutdown, then send one Predict call over gRPC."""
        async with serving_fake(predictor) as (stub, servicer, _batcher):
            servicer.begin_shutdown()
            return await call_status(stub.Predict(inference_pb2.PredictRequest(job_id=job_id(), image=b"a")))

    assert asyncio.run(scenario()) == (grpc.StatusCode.UNAVAILABLE, DETAIL_SHUTTING_DOWN)
    after = request_samples("UNAVAILABLE")
    assert (after[0] - before[0], after[1] - before[1]) == (1, 1)
    assert sample("ml_inference_in_flight") == in_flight_before


def test_in_flight_gauge_follows_accepted_calls():
    """While two calls wait on a blocked batch the gauge is 2 higher; afterwards it is back where it was."""
    gate = threading.Event()
    predictor = FakePredictor(gate=gate)
    before = sample("ml_inference_in_flight")

    async def scenario():
        """Start two calls into one blocked batch, read the gauge, then release the batch."""
        async with serving_fake(predictor, BatcherSettings(max_batch_size=2, max_wait_ms=1000)) as (stub, servicer, _b):
            calls = [
                asyncio.ensure_future(stub.Predict(inference_pb2.PredictRequest(job_id=job_id(), image=n)))
                for n in (b"a", b"b")
            ]
            await asyncio.to_thread(predictor.started.wait, 5)
            during = sample("ml_inference_in_flight") - before, servicer.in_flight
            gate.set()
            await asyncio.gather(*calls)
            return during

    during = asyncio.run(scenario())
    assert during == (2, 2)
    assert sample("ml_inference_in_flight") == before


def test_cancelled_request_is_counted_as_cancelled():
    """A call cancelled by its client while queued is counted once as CANCELLED; in-flight returns to its start."""
    gate = threading.Event()
    predictor = FakePredictor(gate=gate)
    before = request_samples("CANCELLED")
    in_flight_before = sample("ml_inference_in_flight")

    async def scenario():
        """Block the first batch, cancel a queued call, then release (as in the cancellation test above)."""
        async with serving_fake(predictor, BatcherSettings(max_batch_size=1, max_wait_ms=1)) as (stub, _s, _b):
            first = asyncio.ensure_future(stub.Predict(inference_pb2.PredictRequest(job_id=job_id(), image=b"first")))
            await asyncio.to_thread(predictor.started.wait, 5)
            queued = stub.Predict(inference_pb2.PredictRequest(job_id=job_id(), image=b"cancelled"))
            await asyncio.sleep(0.1)
            queued.cancel()
            await asyncio.sleep(0.1)
            gate.set()
            await first
            await asyncio.sleep(0.05)

    asyncio.run(scenario())
    after = request_samples("CANCELLED")
    assert (after[0] - before[0], after[1] - before[1]) == (1, 1)
    assert sample("ml_inference_in_flight") == in_flight_before
    assert predictor.batches == [[b"first"]]


def test_request_metrics_carry_only_the_status_code_label():
    """The exposed request series have exactly one label, `code`, and never contain a job id or image."""
    predictor = FakePredictor()
    request_id = job_id()

    async def scenario():
        """Send one good and one undecodable image."""
        async with serving_fake(predictor) as (stub, _servicer, _batcher):
            await stub.Predict(inference_pb2.PredictRequest(job_id=request_id, image=b"cat"))
            await call_status(stub.Predict(inference_pb2.PredictRequest(job_id=request_id, image=b"bad-image")))

    asyncio.run(scenario())
    exposition = generate_latest(REGISTRY).decode()
    assert request_id not in exposition and "bad-image" not in exposition
    request_lines = [
        line for line in exposition.splitlines()
        if line.startswith(("ml_inference_requests_total{", "ml_inference_request_seconds_count{"))
    ]
    assert request_lines
    for line in request_lines:
        labels = line[line.index("{") + 1:line.index("}")]
        assert labels.startswith('code="') and labels.count("=") == 1, line
