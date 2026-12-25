"""gRPC inference worker: `Inference` service handlers and the worker process (M4.3).

Run from the project root (no Redis or RabbitMQ needed):

    python -m app.workers.inference_server

`InferenceGrpcServicer` implements the `Predict` and `Health` RPCs of
`proto/inference.proto` on top of the worker's `DynamicBatcher`: each
`Predict` call validates its request, submits the image to the batcher (which
groups concurrent calls into one `predict_batch`), and maps the outcome to a
`PredictResponse` or a gRPC status. The worker never touches Redis or
RabbitMQ; the job's `job_id` is only echoed back and logged.

Status codes (agreed in the M4.3 design):

| Outcome                                   | Status            |
|-------------------------------------------|-------------------|
| bad job_id / empty / too-large image      | INVALID_ARGUMENT  |
| image cannot be decoded (InvalidImageError) | INVALID_ARGUMENT |
| whole batch failed (InferenceServiceError) | INTERNAL         |
| worker shutting down / batcher closed     | UNAVAILABLE       |
| any unexpected error                      | INTERNAL (generic)|

Client-facing details are fixed, generic strings; exception text and stack
traces only go to the worker log.

Metrics (M4 monitoring, `app.core.metrics`): every `Predict` call that
reaches the handler is counted once with its final gRPC status code
(`ml_inference_requests_total`) and timed from entry to answer
(`ml_inference_request_seconds`); a call cancelled by its client or deadline
counts as CANCELLED. Calls refused by gRPC itself (RESOURCE_EXHAUSTED at the
concurrency limit) never reach the handler and are not counted.
`ml_inference_in_flight` follows the accepted calls (`in_flight`). The only
label is the status code name, never a job ID or error text. When
`METRICS_PORT` is not 0, the worker serves these on `/metrics` from startup
(before the model loads) until shutdown.

Lifecycle (`run_inference_server`): validate settings → start the metrics
server if enabled → set torch threads and
load the model → start the `DynamicBatcher` → build, bind and start the gRPC
server → start heartbeats to the WorkerManager with the actual port (M4.4d;
the worker serves even if no manager is reachable) → serve until
SIGINT/SIGTERM → mark NOT_SERVING (new calls answered with UNAVAILABLE) → stop
periodic heartbeats and report capacity 0 (draining) → wait up to the grace
period for in-flight calls, with the batcher still running → stop gRPC → close
the batcher and the heartbeat channel → stop the metrics server. Python cannot stop an inference thread that is already running; on
exit the process waits for it to finish.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

import grpc

from app.core.config import Settings, settings
from app.core.grpc_options import grpc_message_options  # re-exported for existing callers
from app.core.metrics import (
    INFERENCE_IN_FLIGHT,
    INFERENCE_REQUEST_SECONDS,
    INFERENCE_REQUESTS,
    MetricsServerError,
    start_metrics_server,
    stop_metrics_server,
    validate_metrics_address,
)
from app.generated import inference_pb2, inference_pb2_grpc
from app.models.image_classification_model import (
    ClassPrediction,
    ModelLoadError,
    MobileNetV2Classifier,
    configure_torch_threads,
)
from app.services.image_preprocessing import InvalidImageError
from app.services.inference_service import InferenceService, InferenceServiceError
from app.workers.batcher import BatcherClosedError, BatcherSettings, BatchPredictor, DynamicBatcher
from app.workers.maintenance import install_stop_handlers
from app.workers.worker_heartbeat import HeartbeatSenderSettings, WorkerHeartbeatSender, create_heartbeat_sender

logger = logging.getLogger(__name__)

# Fixed client-facing messages: never include exception text or internals.
DETAIL_INVALID_JOB_ID = "job_id must be a UUID."
DETAIL_EMPTY_IMAGE = "image must not be empty."
DETAIL_IMAGE_TOO_LARGE = "image exceeds the upload size limit."
DETAIL_UNDECODABLE_IMAGE = "Image could not be decoded."
DETAIL_INFERENCE_FAILED = "Inference failed on this worker."
DETAIL_SHUTTING_DOWN = "Worker is shutting down."
DETAIL_INTERNAL = "Internal worker error."


class PredictionBatcher(Protocol):
    """What the servicer needs from the batcher (satisfied by `DynamicBatcher`)."""

    @property
    def closed(self) -> bool:
        """True once the batcher no longer accepts requests."""
        ...

    async def submit(self, image: bytes) -> list[ClassPrediction]:
        """Classify one image as part of a batch and return its predictions."""
        ...


@dataclass(frozen=True)
class GrpcServerSettings:
    """Validated settings for the worker's gRPC server.

    `host`/`port`: listen address (port 0 asks the OS for a free port, used by
    tests). `max_concurrent_rpcs`: calls handled at once; gRPC rejects more
    with RESOURCE_EXHAUSTED. `shutdown_grace_seconds`: how long shutdown waits
    for in-flight calls and the batcher. `max_image_bytes`: the upload limit
    enforced per request. `max_message_bytes`: gRPC send/receive limit; must
    exceed `max_image_bytes` so a maximum-size image still fits. Raises
    `ValueError` for invalid values.
    """

    host: str = "127.0.0.1"
    port: int = 50051
    max_concurrent_rpcs: int = 16
    shutdown_grace_seconds: float = 10.0
    max_image_bytes: int = 10 * 1024 * 1024
    max_message_bytes: int = 11 * 1024 * 1024

    def __post_init__(self) -> None:
        """Reject invalid server settings with a message naming the field."""
        if not self.host.strip():
            raise ValueError("host must not be empty.")
        if not 0 <= self.port <= 65535:
            raise ValueError(f"port must be between 0 and 65535, got {self.port}.")
        if self.max_concurrent_rpcs < 1:
            raise ValueError(f"max_concurrent_rpcs must be at least 1, got {self.max_concurrent_rpcs}.")
        if self.shutdown_grace_seconds <= 0:
            raise ValueError(f"shutdown_grace_seconds must be positive, got {self.shutdown_grace_seconds}.")
        if self.max_image_bytes < 1:
            raise ValueError(f"max_image_bytes must be positive, got {self.max_image_bytes}.")
        if self.max_message_bytes <= self.max_image_bytes:
            raise ValueError("max_message_bytes must be larger than max_image_bytes.")

    @property
    def address(self) -> str:
        """Return the `host:port` listen address for `add_insecure_port`."""
        return f"{self.host}:{self.port}"

    @classmethod
    def from_settings(cls, config: Settings) -> GrpcServerSettings:
        """Build validated server settings from application `Settings`.

        Called at worker startup. The image limit is the existing
        `MAX_UPLOAD_BYTES`; the message limit is derived from it
        (`Settings.grpc_max_message_bytes`), so neither is configured twice.
        """
        return cls(
            host=config.worker_grpc_host,
            port=config.worker_grpc_port,
            max_concurrent_rpcs=config.worker_max_concurrent_rpcs,
            shutdown_grace_seconds=float(config.worker_shutdown_grace_seconds),
            max_image_bytes=config.max_upload_bytes,
            max_message_bytes=config.grpc_max_message_bytes,
        )


def validate_predict_request(request: inference_pb2.PredictRequest, max_image_bytes: int) -> str | None:
    """Check a `PredictRequest` before it reaches the batcher.

    Called by `InferenceGrpcServicer.Predict`; returns a client-facing error
    detail (for INVALID_ARGUMENT) or None when the request is acceptable:
    `job_id` must parse as a UUID, and `image` must be non-empty and at most
    `max_image_bytes` long.
    """
    try:
        UUID(request.job_id)
    except ValueError:
        return DETAIL_INVALID_JOB_ID
    if not request.image:
        return DETAIL_EMPTY_IMAGE
    if len(request.image) > max_image_bytes:
        return DETAIL_IMAGE_TOO_LARGE
    return None


def to_predict_response(job_id: str, predictions: list[ClassPrediction]) -> inference_pb2.PredictResponse:
    """Map classifier predictions to a `PredictResponse`, best first.

    Called by `Predict` with the request's job id and the batcher's result.
    Only `label` and `score` are sent; `class_id` stays internal.
    """
    return inference_pb2.PredictResponse(
        job_id=job_id,
        predictions=[inference_pb2.Prediction(label=p.label, score=float(p.score)) for p in predictions],
    )


def record_request(code: grpc.StatusCode, started: float) -> None:
    """Count one finished `Predict` call and record its duration under its status code.

    Called by `InferenceGrpcServicer.Predict` exactly once per call, just
    before it returns or aborts, with the final status (OK, INVALID_ARGUMENT,
    INTERNAL, UNAVAILABLE or CANCELLED) and the `time.perf_counter()` value
    taken when the call entered the handler. The label is the status name, a
    small fixed set. Returns nothing.
    """
    INFERENCE_REQUESTS.labels(code=code.name).inc()
    INFERENCE_REQUEST_SECONDS.labels(code=code.name).observe(time.perf_counter() - started)


class InferenceGrpcServicer(inference_pb2_grpc.InferenceServicer):
    """Async gRPC handlers for `Predict` and `Health`, backed by a `DynamicBatcher`."""

    def __init__(self, batcher: PredictionBatcher, *, max_image_bytes: int) -> None:
        """Store the batcher and the per-request image limit.

        Called by the worker server (M4.3b) or tests with a started batcher
        and the upload limit (`MAX_UPLOAD_BYTES`).
        """
        self._batcher = batcher
        self._max_image_bytes = max_image_bytes
        self._shutting_down = False
        self._in_flight = 0
        self._idle = asyncio.Event()
        self._idle.set()

    @property
    def in_flight(self) -> int:
        """Number of accepted `Predict` calls that have not returned yet."""
        return self._in_flight

    @property
    def serving(self) -> bool:
        """True while new `Predict` calls are accepted (not shutting down, batcher open)."""
        return not self._shutting_down and not self._batcher.closed

    def begin_shutdown(self) -> None:
        """Stop accepting new `Predict` calls and report NOT_SERVING from now on.

        Called by the server's shutdown sequence before it stops gRPC and
        closes the batcher. Calls already submitted keep running.
        """
        self._shutting_down = True

    async def wait_until_idle(self, timeout: float) -> bool:
        """Wait up to `timeout` seconds until no accepted `Predict` call is running.

        Called by `stop_worker_server` after `begin_shutdown`, while the gRPC
        server still runs (so new calls get a prompt UNAVAILABLE instead of
        hanging). Returns True if all calls finished in time.
        """
        try:
            await asyncio.wait_for(self._idle.wait(), timeout)
        except TimeoutError:
            return False
        return True

    async def Health(self, request: inference_pb2.HealthRequest, context: grpc.aio.ServicerContext) -> inference_pb2.HealthResponse:
        """Report SERVING while ready, NOT_SERVING once shutdown began or the batcher is closed."""
        status = inference_pb2.SERVING if self.serving else inference_pb2.NOT_SERVING
        return inference_pb2.HealthResponse(status=status)

    async def Predict(self, request: inference_pb2.PredictRequest, context: grpc.aio.ServicerContext) -> inference_pb2.PredictResponse:
        """Validate, classify through the batcher, and return predictions or a gRPC error.

        Called by gRPC for each `Predict` RPC. Invalid requests are rejected
        before the batcher; outcomes are mapped as in the module docstring.
        The status is decided inside the `except` blocks but `context.abort`
        is called only after the `try`, because `grpc.aio`'s `AbortError` is
        an ordinary `Exception` that a broad handler would otherwise swallow.
        If the client cancels or its deadline passes, gRPC cancels this
        handler and the batcher drops the request if its batch has not started.

        Metrics: each call is recorded once by `record_request` with its final
        status, before the abort or return (an abort raises, so nothing after
        it would run); a cancellation is recorded as CANCELLED and re-raised
        unchanged. The in-flight gauge moves together with `in_flight`.
        """
        started = time.perf_counter()
        problem = validate_predict_request(request, self._max_image_bytes)
        if problem is not None:
            record_request(grpc.StatusCode.INVALID_ARGUMENT, started)
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, problem)
        if not self.serving:
            record_request(grpc.StatusCode.UNAVAILABLE, started)
            await context.abort(grpc.StatusCode.UNAVAILABLE, DETAIL_SHUTTING_DOWN)

        code: grpc.StatusCode | None = None
        detail = DETAIL_INTERNAL
        self._in_flight += 1
        INFERENCE_IN_FLIGHT.inc()
        self._idle.clear()
        try:
            predictions = await self._batcher.submit(request.image)
            response = to_predict_response(request.job_id, predictions)
        except asyncio.CancelledError:
            record_request(grpc.StatusCode.CANCELLED, started)
            raise
        except InvalidImageError:
            logger.info("Job %s: image could not be decoded.", request.job_id)
            code, detail = grpc.StatusCode.INVALID_ARGUMENT, DETAIL_UNDECODABLE_IMAGE
        except InferenceServiceError:
            logger.warning("Job %s: batch inference failed.", request.job_id, exc_info=True)
            code, detail = grpc.StatusCode.INTERNAL, DETAIL_INFERENCE_FAILED
        except BatcherClosedError:
            logger.info("Job %s: batcher closed before the request ran.", request.job_id)
            code, detail = grpc.StatusCode.UNAVAILABLE, DETAIL_SHUTTING_DOWN
        except Exception:
            logger.exception("Job %s: unexpected error in Predict.", request.job_id)
            code, detail = grpc.StatusCode.INTERNAL, DETAIL_INTERNAL
        finally:
            self._in_flight -= 1
            INFERENCE_IN_FLIGHT.dec()
            if self._in_flight == 0:
                self._idle.set()

        record_request(code if code is not None else grpc.StatusCode.OK, started)
        if code is not None:
            await context.abort(code, detail)
        return response


# --- M4.3b: server construction and worker lifecycle -------------------------


# After draining, how long gRPC may take to send the last responses before
# remaining calls are cancelled.
SERVER_STOP_GRACE_SECONDS = 1.0


class ServerBindError(RuntimeError):
    """Raised when the gRPC server cannot listen on the configured address."""


@dataclass
class RunningWorkerServer:
    """Handles of a started worker: gRPC server, servicer, batcher and bound port.

    Returned by `start_worker_server` and passed to `stop_worker_server`;
    `port` is the real port (useful when the configured port is 0).
    `heartbeat` is the WorkerManager heartbeat sender (M4.4d), or None when
    heartbeats are disabled or not started.
    """

    server: grpc.aio.Server
    servicer: InferenceGrpcServicer
    batcher: DynamicBatcher
    host: str
    port: int
    heartbeat: WorkerHeartbeatSender | None = None


async def build_server(servicer: InferenceGrpcServicer, server_settings: GrpcServerSettings) -> tuple[grpc.aio.Server, int]:
    """Create the `grpc.aio` server, register the servicer and bind the address.

    Called by `start_worker_server`. Applies matching send/receive message
    limits and `max_concurrent_rpcs` (excess calls get RESOURCE_EXHAUSTED from
    gRPC). Returns the unstarted server and the bound port (the OS-chosen one
    for port 0). If binding fails, the server is stopped and
    `ServerBindError` is raised with the address.
    """
    server = grpc.aio.server(
        options=grpc_message_options(server_settings.max_message_bytes),
        maximum_concurrent_rpcs=server_settings.max_concurrent_rpcs,
    )
    inference_pb2_grpc.add_InferenceServicer_to_server(servicer, server)
    try:
        port = server.add_insecure_port(server_settings.address)
    except RuntimeError as exc:
        await server.stop(None)
        raise ServerBindError(f"Cannot listen on {server_settings.address}: {exc}") from exc
    if port == 0:
        await server.stop(None)
        raise ServerBindError(f"Cannot listen on {server_settings.address}.")
    return server, port


async def start_worker_server(
    predictor: BatchPredictor, batcher_settings: BatcherSettings, server_settings: GrpcServerSettings
) -> RunningWorkerServer:
    """Start the batcher, then build, bind and start the gRPC server around it.

    Called by `run_inference_server` once the model is loaded. The servicer
    is registered only after the batcher runs and the server starts only
    after binding, so Health never reports SERVING early. On any failure the
    parts already created (server, batcher) are stopped before the error is
    re-raised, so nothing is left running.
    """
    batcher = DynamicBatcher(predictor, batcher_settings)
    batcher.start()
    try:
        servicer = InferenceGrpcServicer(batcher, max_image_bytes=server_settings.max_image_bytes)
        server, port = await build_server(servicer, server_settings)
        try:
            await server.start()
        except BaseException:
            await server.stop(None)
            raise
    except BaseException:
        await batcher.close()
        raise
    return RunningWorkerServer(server=server, servicer=servicer, batcher=batcher, host=server_settings.host, port=port)


async def stop_worker_server(running: RunningWorkerServer, grace_seconds: float) -> None:
    """Shut the worker down gracefully.

    Called by `run_inference_server` when asked to stop. Order matters:
    1. the servicer reports NOT_SERVING and answers new Predict calls with
       UNAVAILABLE, while the gRPC server keeps running (a stopping gRPC
       server would leave new calls hanging instead of answering them);
       periodic heartbeats stop and one best-effort heartbeat reports
       capacity 0 with the current active jobs (bounded by its deadline);
    2. in-flight Predict calls get up to `grace_seconds` to finish, with the
       batcher still running them;
    3. gRPC is stopped, with `SERVER_STOP_GRACE_SECONDS` to flush responses
       (calls still running after the drain are cancelled);
    4. the batcher is closed (waiting requests are flushed; after
       `grace_seconds` any still waiting get BatcherClosedError), and the
       heartbeat channel is closed.
    An inference thread that is still running cannot be stopped; it ends in
    the background and the process waits for it on exit.
    """
    logger.info("Shutting down: NOT_SERVING, finishing in-flight calls (grace %.0f s).", grace_seconds)
    running.servicer.begin_shutdown()
    try:
        if running.heartbeat is not None:
            await running.heartbeat.drain()
        if not await running.servicer.wait_until_idle(grace_seconds):
            logger.warning(
                "%d call(s) still running after %.0f s; cancelling them.", running.servicer.in_flight, grace_seconds
            )
        await running.server.stop(SERVER_STOP_GRACE_SECONDS)
    finally:
        try:
            await running.batcher.close(timeout=grace_seconds)
        finally:
            if running.heartbeat is not None:
                await running.heartbeat.close()
    logger.info("Inference worker stopped.")


def create_predictor(config: Settings) -> InferenceService:
    """Set PyTorch's threads and load MobileNetV2 once; return the inference service.

    Default `predictor_factory` of `run_inference_server`, run in a worker
    thread so the event loop (and signal handling) stays responsive during
    the few seconds of loading. Raises `ModelLoadError` if the weights cannot
    be loaded.
    """
    configure_torch_threads(config.torch_num_threads)
    return InferenceService(MobileNetV2Classifier())


async def run_inference_server(
    config: Settings = settings,
    *,
    stop: asyncio.Event | None = None,
    predictor_factory: Callable[[Settings], BatchPredictor] = create_predictor,
    on_ready: Callable[[RunningWorkerServer], Awaitable[None] | None] | None = None,
) -> None:
    """Run the worker: validate, load the model, serve until `stop` is set, shut down.

    Called by `serve` (tests call it directly with a fake `predictor_factory`
    and their own `stop` event). Settings are validated before the model is
    loaded, so configuration mistakes fail fast with `ValueError`. If `stop`
    is set while the model loads, the server is never started. Once serving,
    heartbeats to the WorkerManager start with the actual port (unless
    disabled); a missing manager only causes warnings. `on_ready` is called
    after that (tests use it to learn the port).
    Startup failures (`ModelLoadError`, `ServerBindError`) are raised after
    any partly started parts were stopped.

    Metrics (M4 monitoring): with `METRICS_PORT` not 0, the metrics server
    starts after the settings are validated and before the model loads, so
    a busy metrics port (`MetricsServerError`) fails fast without loading
    the model. It is stopped last, on every exit path, after the gRPC server,
    batcher and heartbeats (stopping it takes at most about half a second).
    With port 0 nothing is started or stopped.
    """
    batcher_settings = BatcherSettings.from_settings(config)
    server_settings = GrpcServerSettings.from_settings(config)
    heartbeat_settings = HeartbeatSenderSettings.from_settings(config)
    validate_metrics_address(config.metrics_host, config.metrics_port)
    stop = stop or asyncio.Event()

    metrics_port = start_metrics_server(config.metrics_host, config.metrics_port)
    try:
        logger.info("Loading model (torch threads=%d) ...", config.torch_num_threads)
        started = time.perf_counter()
        predictor = await asyncio.to_thread(predictor_factory, config)
        logger.info("Model loaded in %.1f s.", time.perf_counter() - started)
        if stop.is_set():
            logger.info("Stop requested during model loading; not starting the server.")
            return

        running = await start_worker_server(predictor, batcher_settings, server_settings)
        try:
            running.heartbeat = create_heartbeat_sender(
                heartbeat_settings, port=running.port,
                capacity=server_settings.max_concurrent_rpcs, active_jobs=lambda: running.servicer.in_flight,
            )
            if running.heartbeat is not None:
                running.heartbeat.start()
            logger.info(
                "Inference worker serving on %s:%d (max %d concurrent RPCs; batches of up to %d images or %d ms).",
                running.host, running.port, server_settings.max_concurrent_rpcs,
                batcher_settings.max_batch_size, batcher_settings.max_wait_ms,
            )
            if on_ready is not None:
                result = on_ready(running)
                if asyncio.iscoroutine(result):
                    await result
            await stop.wait()
        finally:
            await stop_worker_server(running, server_settings.shutdown_grace_seconds)
    finally:
        if metrics_port is not None:
            stop_metrics_server()


async def serve(
    config: Settings = settings,
    *,
    predictor_factory: Callable[[Settings], BatchPredictor] = create_predictor,
    on_ready: Callable[[RunningWorkerServer], Awaitable[None] | None] | None = None,
) -> None:
    """Run the worker with SIGINT/SIGTERM handlers that trigger graceful shutdown.

    Called by `main`. Uses the project's `install_stop_handlers` (shared with
    the maintenance process), which falls back to `signal.signal` on Windows,
    and restores the previous handlers afterwards.
    """
    stop = asyncio.Event()
    restore = install_stop_handlers(stop)
    try:
        await run_inference_server(config, stop=stop, predictor_factory=predictor_factory, on_ready=on_ready)
    finally:
        restore()


def main() -> None:
    """Command-line entry point: `python -m app.workers.inference_server`.

    Configures logging and runs until SIGINT/SIGTERM (Ctrl+C). Configuration,
    model-loading, bind and metrics-port errors are logged as one clear line
    and exit with status 1.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        asyncio.run(serve())
    except (ValueError, ModelLoadError, ServerBindError, MetricsServerError) as exc:
        logger.error("Inference worker failed to start: %s", exc)
        sys.exit(1)
    except KeyboardInterrupt:
        logger.info("Inference worker interrupted.")


if __name__ == "__main__":
    main()
