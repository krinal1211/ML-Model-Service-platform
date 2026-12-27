"""Unit tests for the shared Prometheus metrics module and its settings (M4 monitoring, P1).

Covers the metric definitions in the default registry, the `METRICS_PORT`
setting, and `start_metrics_server` / `stop_metrics_server`: disabled on port
0, serving on a free local port, idempotent repeated starts, refused
conflicting or occupied ports, and invalid values. Every test that may start a
server stops it afterwards (autouse fixture), so no server thread outlives its
test. A subprocess test proves the module imports without torch.
"""

from __future__ import annotations

from collections.abc import Iterator
import errno
import os
import socket
import subprocess
import sys
import threading
import urllib.request

import pytest
from prometheus_client import REGISTRY, generate_latest, start_http_server

from app.core import metrics
from app.core.config import PROJECT_ROOT, Settings, env_port

EXPECTED_METRICS = {
    # exposed name (counters get "_total"): (metric object, Prometheus type)
    "ml_batch_size": (metrics.BATCH_SIZE, "histogram"),
    "ml_batch_wait_seconds": (metrics.BATCH_WAIT_SECONDS, "histogram"),
    "ml_batch_inference_seconds": (metrics.BATCH_INFERENCE_SECONDS, "histogram"),
    "ml_inference_request_seconds": (metrics.INFERENCE_REQUEST_SECONDS, "histogram"),
    "ml_inference_requests_total": (metrics.INFERENCE_REQUESTS, "counter"),
    "ml_inference_in_flight": (metrics.INFERENCE_IN_FLIGHT, "gauge"),
    "ml_job_end_to_end_seconds": (metrics.JOB_END_TO_END_SECONDS, "histogram"),
    "ml_job_deliveries_total": (metrics.JOB_DELIVERIES, "counter"),
    "ml_job_processing_seconds": (metrics.JOB_PROCESSING_SECONDS, "histogram"),
}


@pytest.fixture(autouse=True)
def no_metrics_server_left_running() -> Iterator[None]:
    """Stop any metrics server a test started, even when the test failed.

    Used automatically by every test in this module; yields to the test, then
    calls `stop_metrics_server` (a no-op when nothing runs) so the port and
    the background thread are released before the next test.
    """
    yield
    metrics.stop_metrics_server()


def free_port() -> int:
    """Return a TCP port on 127.0.0.1 that is free right now.

    Called by tests that need a real port (port 0 means "disabled" for the
    metrics server, so the OS cannot pick one). Binds a throwaway socket to
    port 0, reads the chosen port and closes the socket.
    """
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def port_is_free(port: int) -> bool:
    """Report whether a new listener could serve 127.0.0.1:`port` now (no socket is still listening there).

    Called by the lifecycle tests after a metrics server stops. A served
    scrape leaves the server's side of that connection in TCP TIME_WAIT on
    the port, and on Linux a plain bind is refused while it lingers, even
    though nothing listens any more. So on Linux and macOS the probe sets
    SO_REUSEADDR, as the metrics server itself does: that ignores TIME_WAIT
    but still refuses a port with an active listener. On Windows a plain bind
    already ignores TIME_WAIT and refuses an active listener, while
    SO_REUSEADDR there would let the probe share a live listener, so it is
    not set. Returns True when bind and listen succeed, False otherwise.
    """
    with socket.socket() as probe:
        if sys.platform != "win32":
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
            probe.listen()
        except OSError:
            return False
        return True


def leave_a_served_connection_behind() -> int:
    """Serve and close one connection on a fresh listener, as the metrics server does, then close the listener.

    Called by the port-probe regression tests. The listener sets
    SO_REUSEADDR like the metrics server; its side closes the accepted
    connection first (as the WSGI server does after each response), which
    leaves that side lingering in FIN_WAIT/TIME_WAIT on the port. Returns
    the port, on which nothing is listening any more.
    """
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        with socket.create_connection(("127.0.0.1", port), timeout=5) as client:
            served, _ = listener.accept()
            served.close()  # the server closes first
            assert client.recv(1) == b""  # the client sees the close, then closes too
    return port


def metrics_server_threads() -> list[threading.Thread]:
    """Return the live threads running a metrics server loop.

    Called by tests to count servers. prometheus_client runs each server's
    `serve_forever` in its own thread, whose default name ends in
    "(serve_forever)".
    """
    return [thread for thread in threading.enumerate() if "serve_forever" in thread.name]


def scrape(port: int) -> str:
    """Fetch `http://127.0.0.1:<port>/metrics` and return the body as text.

    Called by tests that check what a running metrics server exposes.
    """
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as response:
        assert response.status == 200
        return response.read().decode()


# --- metric definitions ------------------------------------------------------


def test_each_metric_is_registered_exactly_once_with_its_type() -> None:
    """Verify every application metric appears once, with the right type, in the default registry.

    Called by pytest. Reads the text exposition of the default registry
    (what the metrics server serves) and counts each metric's TYPE line, so
    a duplicate or missing registration would show up.
    """
    exposition = generate_latest(REGISTRY).decode()

    for name, (_, kind) in EXPECTED_METRICS.items():
        assert exposition.count(f"# TYPE {name} ") == 1, name
        assert f"# TYPE {name} {kind}\n" in exposition


def test_importing_the_module_again_registers_nothing_twice() -> None:
    """Verify a second import returns the cached module instead of re-registering its metrics.

    Called by pytest. Re-running the definitions would raise ValueError
    (duplicated timeseries) in prometheus_client.
    """
    import app.core.metrics as again

    assert again is metrics
    assert again.BATCH_SIZE is metrics.BATCH_SIZE


def test_metrics_use_only_their_bounded_labels() -> None:
    """Verify each labelled metric accepts its one bounded label and refuses per-job labels.

    Called by pytest. Creates one child per metric (no value is recorded) and
    removes it again, so the shared default registry is left as it was; a
    label such as `job_id` must be rejected, because it would create one
    series per job.
    """
    expected_labels = {
        metrics.BATCH_INFERENCE_SECONDS: "outcome",
        metrics.INFERENCE_REQUEST_SECONDS: "code",
        metrics.INFERENCE_REQUESTS: "code",
        metrics.JOB_DELIVERIES: "action",
        metrics.JOB_PROCESSING_SECONDS: "action",
    }
    for metric, label in expected_labels.items():
        metric.labels(**{label: "test"})
        metric.remove("test")
        with pytest.raises(ValueError):
            metric.labels(job_id="00000000-0000-0000-0000-000000000000")

    for unlabelled in (
        metrics.BATCH_SIZE, metrics.BATCH_WAIT_SECONDS, metrics.INFERENCE_IN_FLIGHT, metrics.JOB_END_TO_END_SECONDS,
    ):
        with pytest.raises(ValueError):
            unlabelled.labels(code="OK")


def test_buckets_cover_the_platforms_limits() -> None:
    """Verify histogram buckets reach the batcher's limits and the remote-call deadline.

    Called by pytest. Batch sizes must reach `MAX_ALLOWED_BATCH_SIZE`, batch
    waits must resolve the 10 ms default window and reach the largest
    allowed window, and inference latencies the scheduler's 30 s gRPC
    deadline, so no normal observation lands only in +Inf. The exposition
    must show the buckets.
    """
    from app.services.inference_client import DEFAULT_TIMEOUT_SECONDS
    from app.workers.batcher import MAX_ALLOWED_BATCH_SIZE, MAX_ALLOWED_WAIT_MS

    for buckets in (
        metrics.BATCH_SIZE_BUCKETS, metrics.BATCH_WAIT_SECONDS_BUCKETS,
        metrics.INFERENCE_SECONDS_BUCKETS, metrics.JOB_SECONDS_BUCKETS,
    ):
        assert list(buckets) == sorted(set(buckets))
    assert metrics.BATCH_SIZE_BUCKETS[0] == 1
    assert metrics.BATCH_SIZE_BUCKETS[-1] == MAX_ALLOWED_BATCH_SIZE
    # Batch waits: buckets finer than the default 10 ms window, up to the 1 s maximum window and beyond.
    assert metrics.BATCH_WAIT_SECONDS_BUCKETS[0] <= 0.001
    assert 0.01 in metrics.BATCH_WAIT_SECONDS_BUCKETS
    assert metrics.BATCH_WAIT_SECONDS_BUCKETS[-1] >= MAX_ALLOWED_WAIT_MS / 1000
    assert metrics.INFERENCE_SECONDS_BUCKETS[-1] >= DEFAULT_TIMEOUT_SECONDS
    assert metrics.JOB_SECONDS_BUCKETS[-1] >= 300

    exposition = generate_latest(REGISTRY).decode()
    assert 'ml_batch_size_bucket{le="64.0"}' in exposition
    assert 'ml_job_end_to_end_seconds_bucket{le="600.0"}' in exposition


# --- settings ----------------------------------------------------------------


def test_metrics_are_disabled_by_default_in_settings() -> None:
    """Verify `Settings` defaults to no metrics server on localhost.

    Called by pytest. Runs in a fresh interpreter with METRICS_HOST and
    METRICS_PORT removed from the environment, because `Settings` reads its
    defaults when `app.core.config` is first imported.
    """
    env = {key: value for key, value in os.environ.items() if key not in ("METRICS_HOST", "METRICS_PORT")}
    code = "from app.core.config import settings\nprint(settings.metrics_host, settings.metrics_port)\n"
    completed = subprocess.run(
        [sys.executable, "-c", code], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=60,
        env={**env, "PYTHONDONTWRITEBYTECODE": "1"},
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.split() == ["127.0.0.1", "0"]
    assert Settings(metrics_port=9101).metrics_port == 9101


def test_env_port_uses_default_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify a missing or blank port variable falls back to the default.

    Called by pytest with monkeypatch.
    """
    monkeypatch.delenv("TEST_METRICS_PORT", raising=False)
    assert env_port("TEST_METRICS_PORT", 0) == 0
    monkeypatch.setenv("TEST_METRICS_PORT", "  ")
    assert env_port("TEST_METRICS_PORT", 0) == 0


@pytest.mark.parametrize(("raw_value", "expected"), [("0", 0), ("9101", 9101), ("65535", 65535)])
def test_env_port_accepts_zero_and_valid_ports(monkeypatch: pytest.MonkeyPatch, raw_value: str, expected: int) -> None:
    """Verify 0 (disabled) and ports up to 65535 are accepted.

    Called by pytest with each raw value and the integer it must parse to.
    """
    monkeypatch.setenv("TEST_METRICS_PORT", raw_value)
    assert env_port("TEST_METRICS_PORT", 0) == expected


@pytest.mark.parametrize("raw_value", ["-1", "65536", "abc", "9101.0", "true"])
def test_env_port_rejects_invalid_values(monkeypatch: pytest.MonkeyPatch, raw_value: str) -> None:
    """Verify out-of-range and non-integer ports fail with the variable's name.

    Called by pytest with each invalid raw value.
    """
    monkeypatch.setenv("TEST_METRICS_PORT", raw_value)
    with pytest.raises(ValueError, match="TEST_METRICS_PORT"):
        env_port("TEST_METRICS_PORT", 0)


# --- metrics server ----------------------------------------------------------


def test_port_zero_starts_no_server() -> None:
    """Verify port 0 means "disabled": nothing is started, whatever the host.

    Called by pytest. A blank host is accepted only because nothing will
    listen on it.
    """
    before = len(metrics_server_threads())

    assert metrics.start_metrics_server("127.0.0.1", 0) is None
    assert metrics.start_metrics_server("", 0) is None

    assert len(metrics_server_threads()) == before


def test_server_serves_the_default_registry_and_stops_cleanly() -> None:
    """Verify a started server exposes the application metrics and is gone after stopping.

    Called by pytest with a free local port. Checks the HTTP response, the
    background thread, that the probe sees the running server as busy, and
    that no listener holds the port after the stop (the scrape's lingering
    TIME_WAIT connection does not count; see `port_is_free`).
    """
    port = free_port()
    before = len(metrics_server_threads())

    assert metrics.start_metrics_server("127.0.0.1", port) == port
    body = scrape(port)
    assert "# TYPE ml_batch_size histogram" in body
    assert "# TYPE ml_job_deliveries_total counter" in body
    assert len(metrics_server_threads()) == before + 1
    assert not port_is_free(port)  # the probe detects the live listener

    metrics.stop_metrics_server()

    assert len(metrics_server_threads()) == before
    assert port_is_free(port)


def test_port_probe_ignores_a_served_connection_but_not_a_listener() -> None:
    """Verify `port_is_free` is True after a served connection closed, and False while a listener is active.

    Called by pytest. Guards the lifecycle tests' probe in both directions:
    it must not mistake the TIME_WAIT left by a scrape for a running server,
    and it must still detect a server that is listening.
    """
    port = leave_a_served_connection_behind()
    assert port_is_free(port)

    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", port))
        listener.listen()
        assert not port_is_free(port)
    assert port_is_free(port)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux bind semantics")
def test_plain_bind_is_refused_on_linux_after_a_served_connection() -> None:
    """Document the cause of the old Linux failure: a plain bind is refused while a served connection lingers.

    Called by pytest on Linux only. Nothing listens on the port any more, yet
    a bind without SO_REUSEADDR fails with EADDRINUSE, which is why the
    lifecycle tests use `port_is_free` instead.
    """
    port = leave_a_served_connection_behind()
    with socket.socket() as probe, pytest.raises(OSError) as raised:
        probe.bind(("127.0.0.1", port))
    assert raised.value.errno == errno.EADDRINUSE
    assert port_is_free(port)


def test_repeated_start_on_the_same_address_starts_no_second_server() -> None:
    """Verify starting twice with the same host and port keeps exactly one server.

    Called by pytest. Leading and trailing spaces around the host do not
    count as a different address.
    """
    port = free_port()
    before = len(metrics_server_threads())

    assert metrics.start_metrics_server("127.0.0.1", port) == port
    assert metrics.start_metrics_server(" 127.0.0.1 ", port) == port

    assert len(metrics_server_threads()) == before + 1
    assert "ml_batch_size" in scrape(port)


def test_start_on_another_address_while_running_is_refused() -> None:
    """Verify a process cannot start a second metrics server on a different port.

    Called by pytest. The first server keeps running and keeps serving.
    """
    port, other = free_port(), free_port()
    metrics.start_metrics_server("127.0.0.1", port)

    with pytest.raises(metrics.MetricsServerError, match="already running"):
        metrics.start_metrics_server("127.0.0.1", other)

    assert "ml_batch_size" in scrape(port)


def test_port_held_by_another_listener_is_refused_and_leaves_no_server() -> None:
    """Verify an occupied port raises MetricsServerError and a later start still works.

    Called by pytest. A plain listening socket holds the port; after the
    refusal no server state is left behind, so starting on a free port works.
    """
    with socket.socket() as holder:
        holder.bind(("127.0.0.1", 0))
        holder.listen()
        busy = holder.getsockname()[1]
        before = len(metrics_server_threads())

        with pytest.raises(metrics.MetricsServerError, match=str(busy)):
            metrics.start_metrics_server("127.0.0.1", busy)
        assert len(metrics_server_threads()) == before

    port = free_port()
    assert metrics.start_metrics_server("127.0.0.1", port) == port


def test_port_served_by_another_metrics_server_is_refused() -> None:
    """Verify two metrics servers never share one port (another process's server is simulated).

    Called by pytest. On Windows prometheus_client's server can bind a port
    another server already uses (SO_REUSEADDR), so both would silently
    share it; `start_metrics_server` must refuse instead. On Linux the bind
    itself fails. Either way the result is `MetricsServerError`.
    """
    port = free_port()
    other_server, other_thread = start_http_server(port, addr="127.0.0.1")
    try:
        with pytest.raises(metrics.MetricsServerError, match=str(port)):
            metrics.start_metrics_server("127.0.0.1", port)
    finally:
        other_server.shutdown()
        other_server.server_close()
        other_thread.join(5)


@pytest.mark.parametrize("port", [-1, 65536, True, "9101", 9101.0, None])
def test_invalid_ports_are_rejected(port: object) -> None:
    """Verify ports outside 0..65535, booleans and non-integers raise ValueError.

    Called by pytest with each invalid port; nothing is started.
    """
    with pytest.raises(ValueError, match="Metrics port"):
        metrics.start_metrics_server("127.0.0.1", port)  # type: ignore[arg-type]


@pytest.mark.parametrize("host", ["", "   ", None])
def test_blank_host_with_a_real_port_is_rejected(host: object) -> None:
    """Verify an enabled server needs a host name or address.

    Called by pytest with each blank or missing host.
    """
    with pytest.raises(ValueError, match="Metrics host"):
        metrics.start_metrics_server(host, free_port())  # type: ignore[arg-type]


def test_stop_is_safe_when_nothing_runs_and_when_called_twice() -> None:
    """Verify `stop_metrics_server` is a no-op without a server and can be repeated.

    Called by pytest.
    """
    metrics.stop_metrics_server()
    port = free_port()
    metrics.start_metrics_server("127.0.0.1", port)

    metrics.stop_metrics_server()
    metrics.stop_metrics_server()

    assert metrics.start_metrics_server("127.0.0.1", port) == port


# --- import weight -----------------------------------------------------------


def test_metrics_module_never_imports_the_ml_or_api_stack() -> None:
    """Verify importing `app.core.metrics` loads no torch, torchvision, PIL, FastAPI, Starlette or numpy.

    Called by pytest; runs in a fresh interpreter, because this test session
    has already imported torch for other tests. Also checks that importing
    it starts no metrics server.
    """
    code = (
        "import sys, threading\n"
        "import app.core.metrics\n"
        "heavy = [m for m in sys.modules if m.split('.')[0] in ('torch', 'torchvision', 'PIL', 'fastapi', 'starlette', 'numpy')]\n"
        "print('HEAVY=' + ','.join(sorted(heavy)))\n"
        "print('SERVERS=' + str(sum('serve_forever' in t.name for t in threading.enumerate())))\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=60,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )

    assert completed.returncode == 0, completed.stderr
    assert "HEAVY=\n" in completed.stdout
    assert "SERVERS=0\n" in completed.stdout
