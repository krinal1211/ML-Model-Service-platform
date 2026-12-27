"""Tests for `scripts/benchmark_dynamic_batching.py`, the M6b dynamic-batching benchmark.

No model is loaded and nothing outside the test process is started. The
end-to-end tests run the real `InferenceGrpcServicer` and `DynamicBatcher`
around a fake predictor, on a background thread with its own event loop, so
`main` runs exactly as from the command line against real gRPC. The worker
metrics come from the test process's real Prometheus registry (which the
batcher records into) through an `httpx.MockTransport`, so the histogram
deltas are those of real batches. Unit tests cover the histogram arithmetic
(deltas, resets, missing metrics, the bounds of the largest batch), the
nearest-rank statistics, throughput, argument validation, interruption and
cleanup of channels and tasks.
"""

import asyncio
import csv
import hashlib
import importlib.util
import json
import math
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import grpc
import httpx
import pytest
from prometheus_client import REGISTRY, generate_latest

from app.core.config import GRPC_MESSAGE_MARGIN_BYTES
from app.core.grpc_options import grpc_message_options
from app.core.metrics import BATCH_SIZE, INFERENCE_REQUESTS
from app.generated import inference_pb2_grpc
from app.models.image_classification_model import BatchItemResult, ClassPrediction
from app.services.image_preprocessing import InvalidImageError
from app.workers.batcher import BatcherSettings, DynamicBatcher
from app.workers.inference_server import InferenceGrpcServicer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "benchmark_dynamic_batching.py"
IMAGE_LIMIT = 10 * 1024 * 1024
MESSAGE_LIMIT = IMAGE_LIMIT + GRPC_MESSAGE_MARGIN_BYTES
METRICS_URL = "http://127.0.0.1:9100/metrics"
BUCKETS = (1, 2, 3, 4, 6, 8, 16, 32, 64)


def load_script():
    """Import the benchmark script as a module (it lives outside the `app` package).

    Called once at import time of this test file; returns the module.
    """
    spec = importlib.util.spec_from_file_location("benchmark_dynamic_batching", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bench = load_script()


# --- in-process worker, metrics and channel doubles --------------------------------


class FakePredictor:
    """Thread-safe fake `predict_batch` for the real `DynamicBatcher`: five valid predictions per image.

    Labels come from each image's SHA-256, so they are deterministic. Images
    whose bytes are in `reject` get a per-image `InvalidImageError` (the
    worker answers INVALID_ARGUMENT). Each batch sleeps `delay` seconds,
    like a forward pass, so concurrent requests queue up and batches fill.
    The batch sizes it ran are kept in `batch_sizes`.
    """

    def __init__(self, *, delay: float = 0.005, reject: frozenset[bytes] = frozenset()) -> None:
        """Store the per-batch delay and the images to reject."""
        self.delay = delay
        self.reject = reject
        self.batch_sizes: list[int] = []
        self._lock = threading.Lock()

    def predict_batch(self, images):
        """Record the batch size, wait `delay`, and return one result per image."""
        with self._lock:
            self.batch_sizes.append(len(images))
        time.sleep(self.delay)
        return [self._result(image) for image in images]

    def _result(self, image: bytes) -> BatchItemResult:
        """Build the result for one image: an error for rejected images, else five predictions."""
        if image in self.reject:
            return BatchItemResult(error=InvalidImageError("cannot decode"))
        digest = hashlib.sha256(image).hexdigest()[:8]
        scores = [0.5, 0.2, 0.1, 0.05, 0.01]
        return BatchItemResult(predictions=[
            ClassPrediction(class_id=rank, label=f"{digest}-{rank}", score=score) for rank, score in enumerate(scores)])


class ThreadedWorker:
    """The real servicer and batcher on 127.0.0.1, served from a background thread with its own event loop.

    Use as `with ThreadedWorker(predictor, max_batch_size=4) as worker:` and
    pass `f"127.0.0.1:{worker.port}"` to the benchmark. Running in another
    thread lets the code under test call `asyncio.run` itself, exactly as
    the command line does. Leaving the block stops the server and the
    batcher and joins the thread.
    """

    def __init__(self, predictor: FakePredictor, *, max_batch_size: int, max_wait_ms: int = 20) -> None:
        """Store the predictor and the batcher settings; nothing starts until `__enter__`."""
        self.predictor = predictor
        self.settings = BatcherSettings(max_batch_size=max_batch_size, max_wait_ms=max_wait_ms)
        self.port = 0
        self._ready = threading.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop: asyncio.Event | None = None
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self) -> "ThreadedWorker":
        """Start the thread and wait until the server is listening; return self."""
        self._thread.start()
        if not self._ready.wait(10):
            raise RuntimeError("in-process worker did not start")
        if self._error:
            raise self._error
        return self

    def __exit__(self, *exc_info) -> None:
        """Stop the server and the batcher and wait for the thread to end."""
        if self._loop is not None and self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
        self._thread.join(10)
        if self._thread.is_alive():
            raise RuntimeError("in-process worker did not stop within 10 s")

    def _run(self) -> None:
        """Thread body: run `_serve` in a fresh event loop, recording a start-up error."""
        try:
            asyncio.run(self._serve())
        except BaseException as exc:  # reported to __enter__
            self._error = exc
            self._ready.set()

    async def _serve(self) -> None:
        """Serve until stopped: real batcher, real servicer, gRPC server on an ephemeral port."""
        self._loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        async with DynamicBatcher(self.predictor, self.settings) as batcher:
            server = grpc.aio.server(options=grpc_message_options(MESSAGE_LIMIT), maximum_concurrent_rpcs=16)
            inference_pb2_grpc.add_InferenceServicer_to_server(
                InferenceGrpcServicer(batcher, max_image_bytes=IMAGE_LIMIT), server)
            self.port = server.add_insecure_port("127.0.0.1:0")
            await server.start()
            self._ready.set()
            try:
                await self._stop.wait()
            finally:
                await server.stop(0)

    @property
    def target(self) -> str:
        """The worker's gRPC address for `--target`."""
        return f"127.0.0.1:{self.port}"


class MetricsSource:
    """`/metrics` double serving the test process's real Prometheus registry, with scripted faults.

    `fail_on` lists the call numbers (1 = the readiness check, then before
    and after each run) answered with HTTP 404. `foreign_on` lists calls
    just before which one extra batch of 3 images and 3 OK calls are
    recorded, like another client using the worker. `calls` counts requests.
    """

    def __init__(self, *, fail_on: tuple[int, ...] = (), foreign_on: tuple[int, ...] = ()) -> None:
        """Store the scripted faults."""
        self.fail_on = fail_on
        self.foreign_on = foreign_on
        self.calls = 0

    def transport(self) -> httpx.MockTransport:
        """Return a mock transport routed to `handle`."""
        return httpx.MockTransport(self.handle)

    def handle(self, request: httpx.Request) -> httpx.Response:
        """Answer one metrics GET from the real registry, or with the scripted fault."""
        self.calls += 1
        if self.calls in self.fail_on:
            return httpx.Response(404, text="not found")
        if self.calls in self.foreign_on:
            BATCH_SIZE.observe(3)
            INFERENCE_REQUESTS.labels(code="OK").inc(3)
        return httpx.Response(200, content=generate_latest(REGISTRY),
                              headers={"content-type": "text/plain; version=0.0.4"})


class ChannelRecorder:
    """Channel factory that creates real `grpc.aio` channels and counts how many are opened and closed.

    Passed as `channel_factory` to `bench.main` or `bench.run_benchmark`;
    both the Health channel (`async with`) and the `InferenceClient` channel
    (`close()`) are counted.
    """

    def __init__(self) -> None:
        """Start with no channels."""
        self.opened = 0
        self.closed = 0

    def __call__(self, target, options=None):
        """Open a real channel and return a wrapper that counts its closing."""
        channel = grpc.aio.insecure_channel(target, options=options)
        self.opened += 1
        recorder = self

        class Recording:
            """Delegates to the real channel; `close` and `async with` count the close."""

            def __getattr__(self, name):
                """Forward everything else (for example `unary_unary`) to the real channel."""
                return getattr(channel, name)

            async def close(self, grace=None):
                """Count and close the real channel."""
                recorder.closed += 1
                await channel.close(grace)

            async def __aenter__(self):
                """Return this wrapper for `async with`."""
                return self

            async def __aexit__(self, *exc_info):
                """Close the channel when the `async with` block ends."""
                await self.close()

        return Recording()


def argv(tmp_path: Path, target: str, *extra: str, batch_size: int = 4) -> list[str]:
    """Command line for the end-to-end tests: small images, outputs in `tmp_path`."""
    return ["--target", target, "--metrics-url", METRICS_URL, "--batch-size", str(batch_size),
            "--images", "4", "--image-size", "64x48", "--csv", str(tmp_path / "rows.csv"),
            "--json", str(tmp_path / "result.json"), *extra]


def read_outputs(tmp_path: Path):
    """Return the JSON report and the CSV rows written into `tmp_path` (None for a missing file)."""
    json_path, csv_path = tmp_path / "result.json", tmp_path / "rows.csv"
    report = json.loads(json_path.read_text(encoding="utf-8")) if json_path.exists() else None
    rows = None
    if csv_path.exists():
        with csv_path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    return report, rows


def run_main(tmp_path, worker, *extra, metrics=None, recorder=None, batch_size=4):
    """Run `bench.main` against `worker`; return the exit code, report, CSV rows, metrics source and recorder."""
    metrics = metrics or MetricsSource()
    recorder = recorder or ChannelRecorder()
    code = bench.main(argv(tmp_path, worker.target, *extra, batch_size=batch_size),
                      channel_factory=recorder, metrics_transport=metrics.transport())
    report, rows = read_outputs(tmp_path)
    return code, report, rows, metrics, recorder


# --- end to end ---------------------------------------------------------------------


def test_three_independent_runs_of_concurrent_requests_with_proven_batch_sizes(tmp_path):
    """Three runs of 48 requests at concurrency 16: all succeed, stats are per run, batches proven to reach 4."""
    predictor = FakePredictor()
    with ThreadedWorker(predictor, max_batch_size=4) as worker:
        code, report, rows, metrics, recorder = run_main(
            tmp_path, worker, "--requests", "48", "--warmup-requests", "8", "--repeats", "3")
    assert code == 0 and report["passed"] is True and report["interrupted"] is False
    assert metrics.calls == 1 + 2 * 3  # readiness, then before and after each run
    assert recorder.opened == recorder.closed == 2  # Health channel and client channel, both closed
    assert max(predictor.batch_sizes) <= 4

    runs = report["runs"]
    assert [r["run"] for r in runs] == [1, 2, 3]
    assert len(rows) == 3 * 48 and {row["phase"] for row in rows} == {"measured"}
    assert len({row["job_id"] for row in rows}) == len(rows) and all(uuid.UUID(row["job_id"]) for row in rows)
    for run in runs:
        own = [row for row in rows if row["run"] == str(run["run"])]
        latencies = [float(row["latency_ms"]) for row in own]
        assert run["requests"] == run["succeeded"] == 48 and run["failed"] == 0
        assert run["configured_batch_size"] == 4 and run["concurrency"] == 16
        assert run["warmup"] == {"requests": 8, "succeeded": 8}
        assert sorted(int(row["index"]) for row in own) == list(range(48))
        assert len({row["client"] for row in own}) == 16
        # Statistics of this run alone (never pooled), nearest rank.
        assert run["latency_ms"]["count"] == 48
        assert run["latency_ms"]["p50_ms"] == pytest.approx(sorted(latencies)[math.ceil(0.50 * 48) - 1])
        assert run["latency_ms"]["p95_ms"] == pytest.approx(sorted(latencies)[math.ceil(0.95 * 48) - 1])
        assert run["latency_ms"]["p99_ms"] == pytest.approx(sorted(latencies)[math.ceil(0.99 * 48) - 1])
        assert run["latency_ms"]["max_ms"] == pytest.approx(max(latencies))
        assert run["throughput_rps"] == pytest.approx(48 / run["duration_s"])
        # Warm-up batches are outside the deltas: exactly this run's 48 images were batched and answered OK.
        batch = run["batch_metrics"]
        assert batch["status"] == "ok"
        assert batch["observed_images_in_batches"] == 48 and batch["worker_ok_requests"] == 48
        assert 1 <= batch["observed_mean_batch_size"] <= 4
        assert batch["observed_max_batch_bucket"] == {"greater_than": 3, "at_most": 4}
        assert batch["reached_configured_max"] is True and "reached (proven" in batch["verdict"]
        assert batch["before"]["batch_buckets"] and batch["delta"]["batch_count"] == batch["observed_batches"]
    agg = report["aggregate"]
    assert agg["runs"] == agg["runs_passed"] == 3
    assert agg["p95_ms"]["runs"] == 3 and agg["p95_ms"]["median"] == pytest.approx(
        sorted(r["latency_ms"]["p95_ms"] for r in runs)[1])
    assert agg["runs_reaching_configured_max"] == {"proven": 3, "proven_not": 0, "unknown": 0}


def test_failed_requests_are_recorded_and_the_error_threshold_decides(tmp_path):
    """Half the images are rejected: those calls fail as INVALID_ARGUMENT, the rest are kept, exit 1 unless allowed."""
    images = bench.m6a.make_synthetic_images(2, (64, 48), bench.DEFAULT_SEED)
    predictor = FakePredictor(reject=frozenset({images[1]}))
    with ThreadedWorker(predictor, max_batch_size=4) as worker:
        code, report, rows, _, _ = run_main(tmp_path, worker, "--requests", "20", "--warmup-requests", "0",
                                            "--repeats", "1", "--images", "2")
        assert code == 1 and report["passed"] is False
        run = report["runs"][0]
        assert run["succeeded"] == 10 and run["failed"] == 10 and run["error_rate"] == pytest.approx(0.5)
        assert run["failures_by_type"] == {"InvalidImageError": 10}
        assert run["latency_ms"]["count"] == 10  # latency of the successful requests only
        assert run["batch_metrics"]["status"] == "ok"  # rejected images were still batched
        assert {row["outcome"] for row in rows if row["image_index"] == "1"} == {"InvalidImageError"}
        # InvalidImageError carries no status code; its message tells a worker rejection apart.
        assert all("rejected the image" in row["error"] for row in rows if row["image_index"] == "1")
        assert {row["outcome"] for row in rows if row["image_index"] == "0"} == {"ok"}
        assert "error rate 0.5000 > 0" in report["verdict"]

        code, report, _, _, _ = run_main(tmp_path, worker, "--requests", "20", "--warmup-requests", "0",
                                         "--repeats", "1", "--images", "2", "--max-error-rate", "0.5")
        assert code == 0 and report["passed"] is True


def test_a_batch_larger_than_the_declared_setting_fails_the_run(tmp_path):
    """A worker really batching up to 8 but declared as 4 is caught by its metrics: no false claim, exit 1."""
    predictor = FakePredictor(delay=0.02)
    with ThreadedWorker(predictor, max_batch_size=8) as worker:
        code, report, _, _, _ = run_main(tmp_path, worker, "--requests", "48", "--warmup-requests", "0",
                                         "--repeats", "1", batch_size=4)
    assert max(predictor.batch_sizes) > 6  # the in-process worker really ran batches above 6
    batch = report["runs"][0]["batch_metrics"]
    assert code == 1 and batch["status"] == "exceeds_declared"
    assert batch["reached_configured_max"] is None and "not running with this setting" in batch["verdict"]


def test_a_configured_maximum_that_was_never_reached_is_reported_honestly(tmp_path):
    """Declared 16 on a worker batching at most 4: the run is valid, and the report says 16 was never reached."""
    with ThreadedWorker(FakePredictor(), max_batch_size=4) as worker:
        code, report, _, _, _ = run_main(tmp_path, worker, "--requests", "32", "--warmup-requests", "0",
                                         "--repeats", "1", batch_size=16)
    batch = report["runs"][0]["batch_metrics"]
    assert code == 0 and batch["status"] == "ok"
    assert batch["reached_configured_max"] is False
    assert "configured maximum 16 never reached: every batch was at most 4" in batch["verdict"]


def test_missing_metrics_or_foreign_traffic_fail_the_run_but_keep_its_latencies(tmp_path):
    """A failed `after` snapshot gives status missing; extra batches between snapshots give inconsistent."""
    with ThreadedWorker(FakePredictor(), max_batch_size=4) as worker:
        code, report, rows, _, _ = run_main(tmp_path, worker, "--requests", "16", "--warmup-requests", "0",
                                            "--repeats", "2", metrics=MetricsSource(fail_on=(3,)))
        assert code == 1
        first, second = report["runs"]
        assert first["batch_metrics"]["status"] == "missing" and "HTTP 404" in first["batch_metrics"]["reason"]
        assert first["batch_metrics"]["observed_mean_batch_size"] is None
        assert first["batch_metrics"]["reached_configured_max"] is None
        assert first["succeeded"] == 16 and first["latency_ms"]["count"] == 16 and len(rows) == 32
        assert second["batch_metrics"]["status"] == "ok" and second["passed"] is True

        code, report, _, _, _ = run_main(tmp_path, worker, "--requests", "16", "--warmup-requests", "0",
                                         "--repeats", "1", metrics=MetricsSource(foreign_on=(3,)))
        batch = report["runs"][0]["batch_metrics"]
        assert code == 1 and batch["status"] == "inconsistent"
        assert batch["observed_images_in_batches"] == 19 and batch["worker_ok_requests"] == 19
        assert "other traffic" in batch["reason"]


def test_a_worker_that_is_not_ready_gets_no_load(tmp_path, capsys):
    """No `/metrics` (404) or an unreachable worker ends the benchmark with exit 2 before any Predict call."""
    predictor = FakePredictor()
    with ThreadedWorker(predictor, max_batch_size=4) as worker:
        recorder = ChannelRecorder()
        code, report, rows, _, _ = run_main(tmp_path, worker, metrics=MetricsSource(fail_on=(1,)), recorder=recorder)
    assert code == 2 and report is None and rows is None and predictor.batch_sizes == []
    assert recorder.opened == recorder.closed == 1  # only the Health channel, closed
    assert "Worker not ready, no load sent" in capsys.readouterr().err

    with ThreadedWorker(FakePredictor(), max_batch_size=4) as worker:
        port = worker.port
    code = bench.main(argv(tmp_path, f"127.0.0.1:{port}", "--metrics-timeout", "2"),
                      metrics_transport=MetricsSource().transport())
    assert code == 2
    assert "Health on" in capsys.readouterr().err


def test_a_failed_csv_write_still_writes_the_json(tmp_path, monkeypatch):
    """If the CSV cannot be written, the JSON is written with the error and the exit code is 3."""

    def broken_csv(results, path):
        """Stand-in for `write_csv` that fails like a full disk."""
        raise OSError("disk full")

    monkeypatch.setattr(bench, "write_csv", broken_csv)
    with ThreadedWorker(FakePredictor(), max_batch_size=4) as worker:
        code, report, rows, _, _ = run_main(tmp_path, worker, "--requests", "8", "--warmup-requests", "0",
                                            "--repeats", "1")
    assert code == 3 and rows is None and report["passed"] is True
    assert "disk full" in report["output_errors"][0]


# --- interruption and cleanup ---------------------------------------------------------


def failing_send_one(fail_index: int, *, run: int = 1, interrupt: bool = False):
    """Wrap `bench.send_one` so the measured request `fail_index` of `run` fails.

    The wrapper raises an unexpected `RuntimeError` there, or with
    `interrupt` sends this process a SIGINT (as Ctrl+C does) and then
    continues; every other call goes to the real `send_one`.
    """
    original = bench.send_one

    async def wrapper(client, images, **kwargs):
        """Fail or interrupt at the chosen request, else send it normally."""
        if kwargs["phase"] == bench.MEASURED and kwargs["run"] == run and kwargs["index"] == fail_index:
            if interrupt:
                signal.raise_signal(signal.SIGINT)
            else:
                raise RuntimeError("boom")
        return await original(client, images, **kwargs)

    return wrapper


def test_an_unexpected_exception_cancels_the_other_requests_and_closes_every_channel(tmp_path, monkeypatch):
    """A bug in one request ends the run: no task is left, both channels are closed, the evidence is kept."""
    monkeypatch.setattr(bench, "send_one", failing_send_one(12))
    recorder = ChannelRecorder()
    args = bench.parse_args(argv(tmp_path, "127.0.0.1:1", "--requests", "40", "--warmup-requests", "0",
                                 "--concurrency", "4"))
    images = bench.m6a.make_synthetic_images(args.images, args.image_size, args.seed)

    with ThreadedWorker(FakePredictor(delay=0.01), max_batch_size=4) as worker:
        args.target = worker.target

        async def go():
            """Run the benchmark until it raises, then return the tasks left at that moment."""
            with pytest.raises(bench.BenchmarkInterrupted) as stopped:
                await bench.run_benchmark(args, images, channel_factory=recorder,
                                          metrics_transport=MetricsSource().transport())
            leftover = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
            return stopped.value, leftover

        stopped, leftover = asyncio.run(go())
    assert leftover == []
    assert recorder.opened == recorder.closed == 2
    assert isinstance(stopped.__cause__, RuntimeError)
    info = stopped.report["interruption"]
    assert info["kind"] == "exception" and info["stage"] == "run 1 measured" and info["runs_finished"] == 0
    assert stopped.report["passed"] is False and stopped.report["interrupted"] is True
    assert 1 <= info["measured_requests_saved"] == len(stopped.results) < 40
    assert {r.outcome for r in stopped.results} == {bench.OK}


def test_an_unexpected_exception_is_re_raised_by_main_after_writing_the_evidence(tmp_path, monkeypatch):
    """From the command line, the evidence is written first and the original exception then propagates."""
    monkeypatch.setattr(bench, "send_one", failing_send_one(3, run=2))
    with ThreadedWorker(FakePredictor(), max_batch_size=4) as worker:
        with pytest.raises(RuntimeError, match="boom"):
            run_main(tmp_path, worker, "--requests", "16", "--warmup-requests", "0", "--concurrency", "2")
    report, rows = read_outputs(tmp_path)
    assert report["interrupted"] is True and report["passed"] is False
    assert report["interruption"]["stage"] == "run 2 measured" and report["interruption"]["runs_finished"] == 1
    assert len(report["runs"]) == 1 and report["runs"][0]["passed"] is True  # the finished run is kept
    assert len(rows) == report["interruption"]["measured_requests_saved"] >= 16


def test_ctrl_c_writes_the_evidence_and_exits_130(tmp_path, monkeypatch):
    """A real SIGINT during a measured run saves the finished requests and returns 130, never 0."""
    if signal.getsignal(signal.SIGINT) is not signal.default_int_handler:
        pytest.skip("SIGINT has a custom handler here, so asyncio.run would not install its own")
    monkeypatch.setattr(bench, "send_one", failing_send_one(10, interrupt=True))
    with ThreadedWorker(FakePredictor(), max_batch_size=4) as worker:
        code, report, rows, _, recorder = run_main(tmp_path, worker, "--requests", "40", "--warmup-requests", "0",
                                                   "--concurrency", "2")
    assert code == 130
    assert recorder.opened == recorder.closed == 2
    assert report["interrupted"] is True and report["interruption"]["kind"] == "cancelled"
    assert report["interruption"]["stage"] == "run 1 measured"
    assert 1 <= len(rows) == report["interruption"]["measured_requests_saved"] < 40


# --- statistics and histogram arithmetic ------------------------------------------------


def result(index: int, latency_ms: float, outcome: str = "ok") -> "bench.RequestResult":
    """Build a measured `RequestResult` with the given latency and outcome for the summary tests."""
    return bench.RequestResult(run=1, phase=bench.MEASURED, index=index, client=0, image_index=0,
                               job_id=str(uuid.UUID(int=index + 1)), start_offset_s=0.0,
                               end_offset_s=latency_ms / 1000, latency_ms=latency_ms, outcome=outcome)


def test_run_summary_uses_nearest_rank_over_the_successful_requests():
    """Latencies 1..100 ms: p50 50, p95 95, p99 99, min 1, max 100, mean 50.5; failures are not in the stats."""
    args = bench.parse_args(["--target", "127.0.0.1:1", "--metrics-url", METRICS_URL, "--batch-size", "8"])
    results = [result(i, float(i + 1)) for i in range(100)] + [result(100, 5000.0, "InferenceTimeoutError")]
    summary = bench.summarize_run(results, 2.0, args=args)
    lat = summary["latency_ms"]
    assert (lat["p50_ms"], lat["p95_ms"], lat["p99_ms"], lat["min_ms"], lat["max_ms"]) == (50.0, 95.0, 99.0, 1.0, 100.0)
    assert lat["mean_ms"] == pytest.approx(50.5) and lat["count"] == 100
    assert summary["throughput_rps"] == pytest.approx(100 / 2.0)  # successful requests per second
    assert summary["requests"] == 101 and summary["failed"] == 1 and summary["error_rate"] == pytest.approx(1 / 101)
    assert summary["failures_by_type"] == {"InferenceTimeoutError": 1}
    assert summary["configured_batch_size"] == 8 and summary["concurrency"] == 16


def exposition(batches: list[int], *, created: float = 1000.0, ok: float | None = None,
               histogram: bool = True) -> str:
    """Build Prometheus text like the worker's for a histogram that has seen `batches`.

    Called by the histogram unit tests. `ok` is the OK-call counter (the
    number of images by default); `histogram=False` leaves the batch-size
    histogram out, like a worker that does not expose it.
    """
    lines = []
    if histogram:
        lines += ["# HELP ml_batch_size Images in each batch.", "# TYPE ml_batch_size histogram"]
        for bound in BUCKETS:
            lines.append(f'ml_batch_size_bucket{{le="{float(bound)}"}} {float(sum(1 for b in batches if b <= bound))}')
        lines += [f'ml_batch_size_bucket{{le="+Inf"}} {float(len(batches))}',
                  f"ml_batch_size_count {float(len(batches))}", f"ml_batch_size_sum {float(sum(batches))}",
                  "# HELP ml_batch_size_created Creation time.", "# TYPE ml_batch_size_created gauge",
                  f"ml_batch_size_created {created}"]
    lines += ["# HELP ml_inference_requests_total Predict requests.", "# TYPE ml_inference_requests_total counter",
              f'ml_inference_requests_total{{code="OK"}} {float(sum(batches) if ok is None else ok)}']
    return "\n".join(lines) + "\n"


def delta_report(before: list[int], after: list[int], *, declared: int, succeeded: int | None = None,
                 attempted: int | None = None, **after_options):
    """Run `batch_metrics_report` on two synthetic snapshots; the run's requests default to the new images."""
    new_images = sum(after) - sum(before)
    return bench.batch_metrics_report(
        bench.parse_metrics(exposition(before)), bench.parse_metrics(exposition(after, **after_options)),
        before_error="", after_error="", declared=declared,
        succeeded=new_images if succeeded is None else succeeded,
        attempted=new_images if attempted is None else attempted)


def test_histogram_deltas_give_the_mean_and_bounds_of_the_largest_batch():
    """Earlier batches are subtracted; the largest new batch is bounded by its bucket and by the mean."""
    report = delta_report([1, 2, 16], [1, 2, 16, 4, 4, 3, 4], declared=4)
    assert report["status"] == "ok"
    assert report["observed_batches"] == 4 and report["observed_images_in_batches"] == 15
    assert report["observed_mean_batch_size"] == pytest.approx(3.75)
    assert report["delta"]["batch_buckets"]["3"] == 1 and report["delta"]["batch_buckets"]["4"] == 4
    assert report["observed_max_batch_bucket"] == {"greater_than": 3, "at_most": 4}
    assert report["observed_max_batch_size_at_least"] == 4 and report["reached_configured_max"] is True
    assert bench.max_batch_bounds({1.0: 0, 2.0: 0, 4.0: 1, 8.0: 2, math.inf: 2}, 2, 9) == (4, 8.0, 5)


@pytest.mark.parametrize(
    ("batches", "declared", "reached", "at_least", "verdict"),
    [
        ([7, 6, 7], 8, None, 7, "cannot prove whether it reached 8"),        # (6, 8], mean 6.67: 7 or 8
        ([8, 8, 7], 8, True, 8, "configured maximum 8 reached"),             # mean 7.67 > 7 proves an 8
        ([16, 9, 16], 16, None, 14, "cannot prove whether it reached 16"),   # (8, 16], mean 13.67: only >= 14
        ([3, 6, 4], 16, False, 5, "configured maximum 16 never reached"),    # every batch <= 6
        ([1, 1, 1], 1, True, 1, "configured maximum 1 reached"),
    ],
)
def test_reaching_the_configured_maximum_is_claimed_only_when_proven(batches, declared, reached, at_least, verdict):
    """True only when the bucket or the mean proves a batch of the declared size; False when all were smaller."""
    report = delta_report([], batches, declared=declared)
    assert report["status"] == "ok"
    assert report["reached_configured_max"] is reached
    assert report["observed_max_batch_size_at_least"] == at_least
    assert verdict in report["verdict"]


def test_full_batches_of_sixteen_are_proven_by_the_mean():
    """Only when every batch in (8, 16] is 16 (mean 16 > 15) is reaching 16 proven."""
    report = delta_report([], [16, 16, 16], declared=16)
    assert report["reached_configured_max"] is True and report["observed_max_batch_size_at_least"] == 16


def test_a_batch_above_the_declared_size_is_flagged_not_claimed():
    """A batch in (6, 8] with a declared size of 4 means the worker runs another setting."""
    report = delta_report([], [4, 8, 4], declared=4)
    assert report["status"] == "exceeds_declared" and report["reached_configured_max"] is None
    assert report["observed_max_batch_size_at_least"] == 7


def test_resets_and_missing_metrics_are_reported_explicitly():
    """A changed creation time or a falling counter is a reset; absent snapshots or histograms are missing."""
    restarted = delta_report([4, 4], [4], declared=4, created=2000.0)
    assert restarted["status"] == "reset" and "restarted" in restarted["reason"]
    assert restarted["observed_mean_batch_size"] is None and restarted["reached_configured_max"] is None
    went_down = delta_report([4, 4, 4], [4], declared=4, succeeded=0, attempted=0)
    assert went_down["status"] == "reset" and "went down" in went_down["reason"]

    snapshot = bench.parse_metrics(exposition([4]))
    missing = bench.batch_metrics_report(None, snapshot, before_error="GET x answered HTTP 404", after_error="",
                                         declared=4, succeeded=4, attempted=4)
    assert missing["status"] == "missing" and missing["reason"] == "GET x answered HTTP 404"
    assert missing["before"] is None and missing["after"]["batch_count"] == 1
    no_histogram = bench.batch_metrics_report(bench.parse_metrics(exposition([], histogram=False)), snapshot,
                                              before_error="", after_error="", declared=4, succeeded=4, attempted=4)
    assert no_histogram["status"] == "missing" and "no complete ml_batch_size histogram" in no_histogram["reason"]
    none_ran = delta_report([4], [4], declared=4, succeeded=0, attempted=0)
    assert none_ran["status"] == "no_batches"


def test_metrics_that_do_not_match_the_runs_requests_are_inconsistent():
    """Extra images in batches, or an OK counter that differs from the run's successes, are other traffic."""
    extra = delta_report([], [4, 4, 4], declared=4, succeeded=8, attempted=8)
    assert extra["status"] == "inconsistent" and extra["reached_configured_max"] is None
    wrong_ok = delta_report([], [4, 4], declared=4, ok=5.0)
    assert wrong_ok["status"] == "inconsistent"
    with_failures = delta_report([], [4, 4], declared=4, succeeded=6, attempted=8, ok=6.0)
    assert with_failures["status"] == "ok"  # failed calls were batched too, and 6 were answered OK


def test_fetch_metrics_reports_transport_errors_bad_status_and_bad_text():
    """`fetch_metrics` returns a reason instead of raising for every way the read can fail."""

    def handler(request: httpx.Request) -> httpx.Response:
        """Answer by path: 500, unparsable text, a connection error, or valid metrics."""
        if request.url.path == "/500":
            return httpx.Response(500)
        if request.url.path == "/bad":
            return httpx.Response(200, text="ml_batch_size_count not-a-number\n")
        if request.url.path == "/down":
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(200, text=exposition([2, 4]))

    async def go():
        """Fetch each path with one client."""
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            return [await bench.fetch_metrics(http, f"http://127.0.0.1:9100/{p}") for p in ("500", "bad", "down", "ok")]

    (s500, e500), (sbad, ebad), (sdown, edown), (sok, eok) = asyncio.run(go())
    assert s500 is None and "HTTP 500" in e500
    assert sbad is None and "not Prometheus exposition format" in ebad
    assert sdown is None and "ConnectError" in edown
    assert eok == "" and sok.batch_count == 2 and sok.batch_buckets[math.inf] == 2 and sok.ok_requests == 6


# --- arguments and imports -------------------------------------------------------------


def test_defaults_are_the_m6b_settings():
    """Defaults: concurrency 16, 256 requests, 32 warm-up, 3 runs, 30 s deadline, 640x480 images."""
    args = bench.parse_args(["--target", "127.0.0.1:50051", "--metrics-url", METRICS_URL, "--batch-size", "1"])
    assert (args.concurrency, args.requests, args.warmup_requests, args.repeats) == (16, 256, 32, 3)
    assert args.timeout == 30.0 and args.image_size == (640, 480) and args.max_error_rate == 0.0
    assert bench.BATCH_SETTINGS == (1, 4, 8, 16)


@pytest.mark.parametrize("extra", [
    ["--batch-size", "2"], ["--concurrency", "0"], ["--concurrency", "17"], ["--requests", "0"],
    ["--requests", "2001"], ["--warmup-requests", "-1"], ["--warmup-requests", "501"], ["--repeats", "0"],
    ["--repeats", "11"], ["--timeout", "0"], ["--timeout", "121"], ["--timeout", "nan"],
    ["--metrics-timeout", "0"], ["--metrics-timeout", "31"], ["--max-error-rate", "1.5"],
    ["--max-error-rate", "inf"], ["--images", "0"], ["--images", "65"], ["--image-size", "0x10"],
    ["--declared-max-wait-ms", "0"], ["--target", "localhost"], ["--target", "127.0.0.1:0"],
    ["--target", "10.1.2.3:50051"], ["--metrics-url", "ftp://127.0.0.1/metrics"],
    ["--metrics-url", "http://10.1.2.3:9100/metrics"],
])
def test_invalid_arguments_are_refused(extra):
    """Every out-of-range or unsafe value ends with exit code 2 before any request."""
    base = {"--target": "127.0.0.1:50051", "--metrics-url": METRICS_URL, "--batch-size": "4"}
    base.update(dict(zip(extra[::2], extra[1::2])))
    with pytest.raises(SystemExit) as raised:
        bench.parse_args([item for pair in base.items() for item in pair])
    assert raised.value.code == 2


def test_limits_and_non_local_hosts_with_the_flag_are_accepted():
    """The hard limits themselves are accepted, and a remote worker needs --allow-non-local."""
    args = bench.parse_args(["--target", "[::1]:50051", "--metrics-url", METRICS_URL, "--batch-size", "16",
                             "--concurrency", "16", "--requests", "2000", "--warmup-requests", "500",
                             "--repeats", "10", "--timeout", "120", "--metrics-timeout", "30"])
    assert args.requests == 2000 and args.repeats == 10
    remote = bench.parse_args(["--target", "10.1.2.3:50051", "--metrics-url", "http://10.1.2.3:9100/metrics",
                               "--batch-size", "8", "--allow-non-local"])
    assert remote.target == "10.1.2.3:50051"


def test_importing_the_script_loads_no_model_and_no_queue_clients():
    """The benchmark must not import torch, the model, the worker server, Redis or RabbitMQ."""
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('bench', r'{SCRIPT}')\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "sys.modules['bench'] = module\n"
        "spec.loader.exec_module(module)\n"
        "bad = [m for m in ('torch', 'torchvision', 'app.models.image_classification_model',\n"
        "       'app.workers.inference_server', 'app.workers.batcher', 'redis', 'aio_pika') if m in sys.modules]\n"
        "print(bad)\n"
    )
    completed = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT, capture_output=True, text=True,
                               timeout=60)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "[]"
    source = SCRIPT.read_text(encoding="utf-8")
    assert "redis" not in source.lower().replace("never touches redis", "")
    assert "aio_pika" not in source and "5672" not in source and "6379" not in source
