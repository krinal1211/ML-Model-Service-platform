"""Prometheus metrics shared by the platform's processes (M4 monitoring).

This module defines every application metric once, in prometheus_client's
default registry, and `start_metrics_server`, which serves that registry over
HTTP for a process without a web server of its own (the gRPC inference worker
and the scheduler; later possibly the WorkerManager and maintenance).

- Import-light: only the standard library and prometheus_client, never torch,
  torchvision, PIL or FastAPI, so the torch-free processes can import it.
- Registered once: the metrics are created when this module is first
  imported, and Python caches the module, so importing it again from several
  modules never registers a metric twice.
- Bounded labels: only small fixed sets (a gRPC status code, `ok`/`error`, a
  delivery action). Never job IDs, image references, worker IDs or error
  text, which would create a new time series for every job or restart; the
  process is identified by the `instance` label Prometheus adds when it scrapes.
- Off by default: `METRICS_PORT=0` means no server, so local runs are
  unchanged unless a port is chosen for that process.
"""

from __future__ import annotations

import logging
import socket
import threading
from typing import Any

from prometheus_client import Counter, Gauge, Histogram, start_http_server

logger = logging.getLogger(__name__)

MAX_PORT = 65535
# How long `stop_metrics_server` waits for the server thread to end.
STOP_TIMEOUT_SECONDS = 5.0

# Buckets. Batch sizes reach the batcher's hard upper limit (64). Inference
# latencies span one image on the CPU (tens of ms) up to the scheduler's 30 s
# remote-call deadline. Job latencies span a fast job (under a second) to one
# delayed by retries (5 s + 15 s) or by recovery (about 300 s).
BATCH_SIZE_BUCKETS = (1, 2, 3, 4, 6, 8, 16, 32, 64)
# Batch waits: the default window is 10 ms and the largest allowed is 1 s; a
# request can also wait behind a batch that is still running, so the upper
# buckets go to the 30 s remote-call deadline. Fine low buckets need a
# high-resolution clock (see `ml_batch_wait_seconds`).
BATCH_WAIT_SECONDS_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)
INFERENCE_SECONDS_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)
JOB_SECONDS_BUCKETS = (0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0, 300.0, 600.0)

# --- Inference worker (recorded by the dynamic batcher and the gRPC servicer) ---

BATCH_SIZE = Histogram(
    "ml_batch_size",
    "Images in each batch the dynamic batcher sends to batch inference.",
    buckets=BATCH_SIZE_BUCKETS,
)
BATCH_WAIT_SECONDS = Histogram(
    "ml_batch_wait_seconds",
    "Time a request waited in the dynamic batcher's queue before its batch was selected "
    "(measured with time.perf_counter, so it is precise on Windows and Linux).",
    buckets=BATCH_WAIT_SECONDS_BUCKETS,
)
BATCH_INFERENCE_SECONDS = Histogram(
    "ml_batch_inference_seconds",
    "Duration of one batch inference call (preprocessing and forward pass), by outcome (ok or error).",
    ["outcome"],
    buckets=INFERENCE_SECONDS_BUCKETS,
)
INFERENCE_REQUEST_SECONDS = Histogram(
    "ml_inference_request_seconds",
    "Duration of one Predict request inside the worker, including the batching wait, by gRPC status code.",
    ["code"],
    buckets=INFERENCE_SECONDS_BUCKETS,
)
INFERENCE_REQUESTS = Counter(
    "ml_inference_requests",
    "Predict requests answered by the worker, by gRPC status code.",
    ["code"],
)
INFERENCE_IN_FLIGHT = Gauge(
    "ml_inference_in_flight",
    "Predict requests the worker is handling right now.",
)

# --- Job processing (recorded by the job processor and the consumer loop) ---

JOB_END_TO_END_SECONDS = Histogram(
    "ml_job_end_to_end_seconds",
    "Time from API submission to the stored COMPLETED result, including queue waits and retries.",
    buckets=JOB_SECONDS_BUCKETS,
)
JOB_DELIVERIES = Counter(
    "ml_job_deliveries",
    "Job messages handled by the consumer, by the action taken (ACK, DELAY, REQUEUE or REJECT).",
    ["action"],
)
JOB_PROCESSING_SECONDS = Histogram(
    "ml_job_processing_seconds",
    "Time to process one job message (claim, inference and storing the outcome), by the action taken.",
    ["action"],
    buckets=INFERENCE_SECONDS_BUCKETS,
)


class MetricsServerError(RuntimeError):
    """Raised when the metrics HTTP server cannot listen on the requested address."""


# State of this process's single metrics server, guarded by `_lock`.
_lock = threading.Lock()
_server: Any = None  # the WSGI server returned by `start_http_server`
_thread: threading.Thread | None = None
_address: tuple[str, int] | None = None


def validate_metrics_address(host: str, port: int) -> None:
    """Reject a metrics port or host that cannot be used.

    Called by `start_metrics_server` (and usable by a process's startup
    validation) with the configured host and port. The port must be an
    integer from 0 to 65535, where 0 means "disabled". When the port is not 0,
    the host must be a non-empty string. Raises `ValueError` naming the
    problem; returns nothing.
    """
    if isinstance(port, bool) or not isinstance(port, int) or not 0 <= port <= MAX_PORT:
        raise ValueError(f"Metrics port must be an integer from 0 to {MAX_PORT} (0 disables it), got {port!r}.")
    if port and (not isinstance(host, str) or not host.strip()):
        raise ValueError(f"Metrics host must be a non-empty host name or address, got {host!r}.")


def start_metrics_server(host: str, port: int) -> int | None:
    """Serve the default registry on `http://host:port/metrics` from a background thread.

    Called once at startup by a process without its own HTTP server, usually
    as `start_metrics_server(settings.metrics_host, settings.metrics_port)`.
    Returns None without starting anything when `port` is 0 (disabled), and
    otherwise returns the port being served.

    Idempotent: a second call with the same host and port returns at once
    without starting another server. A call with a different address while a
    server is running raises `MetricsServerError`, as does a port that is
    already in use (including by another process's metrics server; see
    `_ensure_port_is_free`). Invalid values raise `ValueError`. The thread is
    a daemon thread that never blocks the event loop; stop it with
    `stop_metrics_server`.
    """
    global _server, _thread, _address
    validate_metrics_address(host, port)
    if port == 0:
        return None
    host = host.strip()
    with _lock:
        if _server is not None:
            if _address == (host, port):
                return port
            raise MetricsServerError(
                f"A metrics server is already running on {_address[0]}:{_address[1]}; "
                f"not starting another on {host}:{port}."
            )
        _ensure_port_is_free(host, port)
        try:
            server, thread = start_http_server(port, addr=host)
        except OSError as exc:
            raise MetricsServerError(f"Cannot serve metrics on {host}:{port}: {exc}") from exc
        _server, _thread, _address = server, thread, (host, port)
    logger.info("Serving Prometheus metrics on http://%s:%d/metrics.", host, port)
    return port


def stop_metrics_server(timeout: float = STOP_TIMEOUT_SECONDS) -> None:
    """Stop this process's metrics server and wait for its thread to end; safe to call again.

    Called at shutdown by the process that started the server (and by tests).
    Stops the serving loop, closes the listening socket so the port is free
    again, and waits up to `timeout` seconds for the server thread. Does
    nothing when no server is running. Returns nothing.
    """
    global _server, _thread, _address
    with _lock:
        server, thread = _server, _thread
        _server, _thread, _address = None, None, None
        if server is None:
            return
        server.shutdown()
        server.server_close()
        if thread is not None:
            thread.join(timeout)
    logger.info("Metrics server stopped.")


def _ensure_port_is_free(host: str, port: int) -> None:
    """On Windows, refuse a port that another socket (for example another metrics server) already uses.

    Called by `start_metrics_server` just before starting the server. The
    server sets SO_REUSEADDR, and on Windows that lets a second process bind
    a port that is already being served, so both would silently share it.
    A short bind with SO_EXCLUSIVEADDRUSE detects that case. On Linux and
    macOS, SO_REUSEADDR already refuses a second listener and this check is
    skipped (a probe there could also fail on a lingering TIME_WAIT
    connection). Raises `MetricsServerError` when the port is in use or the
    host cannot be resolved; returns nothing otherwise.
    """
    exclusive = getattr(socket, "SO_EXCLUSIVEADDRUSE", None)
    if exclusive is None:
        return
    try:
        family, socktype, proto, _, sockaddr = socket.getaddrinfo(
            host, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE
        )[0]
    except OSError as exc:
        raise MetricsServerError(f"Cannot serve metrics on {host}:{port}: {exc}") from exc
    with socket.socket(family, socktype, proto) as probe:
        probe.setsockopt(socket.SOL_SOCKET, exclusive, 1)
        try:
            probe.bind(sockaddr)
        except OSError as exc:
            raise MetricsServerError(f"Cannot serve metrics on {host}:{port}: the port is already in use ({exc}).") from exc
