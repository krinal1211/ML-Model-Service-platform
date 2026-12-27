"""Dynamic-batching benchmark for one running gRPC inference worker (M6b).

It sends a fixed number of `Predict` calls with a fixed concurrency to one
worker that is already running, measures what a client sees, and reads the
worker's Prometheus `/metrics` before and after each run to report the batch
sizes the worker really used. It never starts a server, worker, container or
cluster, never loads the model and never touches Redis or RabbitMQ.

The batch size is a worker setting: `DYNAMIC_BATCH_MAX_SIZE` is read when
the worker starts, and nothing over gRPC can change or report it. So the
batch setting is declared with `--batch-size` (1, 4, 8 or 16), and the sweep
is one invocation per setting, each against a worker restarted with that
setting (the M6d workflow does this). The declared value is never trusted:

- the observed mean and largest batch come only from the `ml_batch_size`
  histogram deltas;
- "configured maximum reached" is reported as true only when the histogram
  proves it, false when it proves every batch was smaller, and null when it
  cannot tell (the buckets are 1, 2, 3, 4, 6, 8, 16, 32, 64, so for example a
  batch in (8, 16] may be 9 to 16);
- a batch larger than the declared setting means the worker is not running
  with that setting, and the run fails.

Each run (three by default) is independent: warm-up requests first (not
measured), then a metrics snapshot, the measured requests, and a second
snapshot. Latency statistics are computed per run and never pooled across
runs; the aggregate only summarises the per-run values.

The metrics deltas are only meaningful if this benchmark is the worker's only
traffic. Each run is therefore checked: the images in batches and the
worker's OK counter must match the run's own requests; otherwise the run's
batch metrics are marked inconsistent and the run fails.

Run from the project root with the virtual environment active, against a
worker started with, for example, `DYNAMIC_BATCH_MAX_SIZE=8 METRICS_PORT=9100
python -m app.workers.inference_server`:

    python scripts/benchmark_dynamic_batching.py --target 127.0.0.1:50051 \\
        --metrics-url http://127.0.0.1:9100/metrics --batch-size 8 \\
        --json batch8.json --csv batch8.csv

Outputs: `--csv` has one row per measured request; `--json` has one result
per run, the metric snapshots and deltas, an aggregate over the runs and the
configuration. Output paths are checked before any request is sent, and
files are written atomically (see `scripts/load_test.py`).

Exit codes: 0 when every run had an error rate at most `--max-error-rate`
(default 0) and consistent batch metrics; 1 when any run did not; 2 when the
arguments or output paths are invalid, or the worker's Health or `/metrics`
was not ready (no load is sent); 3 when the benchmark finished but the CSV or
JSON could not be written (takes priority over 0 and 1); 130 after Ctrl+C,
once the partial evidence is written. An unexpected exception is re-raised
after the partial evidence is written (Python's traceback, exit code 1).
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import itertools
import math
import os
import platform
import statistics
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
for _path in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(_path) not in sys.path:
        # Allow `python scripts/benchmark_dynamic_batching.py` from the project root.
        sys.path.insert(0, str(_path))

import grpc  # noqa: E402
import httpx  # noqa: E402
from prometheus_client.parser import text_string_to_metric_families  # noqa: E402

import load_test as m6a  # noqa: E402  (M6a helpers: images, statistics, safe output files)
from app.core.config import settings  # noqa: E402
from app.core.grpc_options import grpc_message_options  # noqa: E402
from app.generated import inference_pb2, inference_pb2_grpc  # noqa: E402
from app.services.image_errors import InvalidImageError  # noqa: E402
from app.services.inference_client import DEFAULT_TIMEOUT_SECONDS, InferenceClient, InferenceClientError  # noqa: E402

# --- Settings and hard limits (argument validation refuses anything outside them) ---
BATCH_SETTINGS = (1, 4, 8, 16)
DEFAULT_CONCURRENCY = 16
MAX_CONCURRENCY = 16  # the worker's default WORKER_MAX_CONCURRENT_RPCS; more get RESOURCE_EXHAUSTED
DEFAULT_REQUESTS = 256
MAX_REQUESTS = 2000
DEFAULT_WARMUP_REQUESTS = 32
MAX_WARMUP_REQUESTS = 500
DEFAULT_REPEATS = 3
MAX_REPEATS = 10
MAX_TIMEOUT_SECONDS = 120.0
DEFAULT_METRICS_TIMEOUT_SECONDS = 5.0
MAX_METRICS_TIMEOUT_SECONDS = 30.0
DEFAULT_DECLARED_MAX_WAIT_MS = 10
DEFAULT_IMAGES = 16
DEFAULT_IMAGE_SIZE = (640, 480)
DEFAULT_SEED = 1234
FLOAT_TOLERANCE = 1e-9
# After a run stops early, cancelled gRPC calls still get completion events from
# grpc.aio's single process-wide poller thread. If `asyncio.run` has already
# closed the loop, that thread dies ("Event loop is closed") and later gRPC use in
# the process hangs, so the interrupted path waits this long before returning.
GRPC_DRAIN_SECONDS = 0.5

# --- Worker metrics read from /metrics (sample names as exposed by prometheus_client) ---
BATCH_SIZE_METRIC = "ml_batch_size"
BATCH_WAIT_METRIC = "ml_batch_wait_seconds"
REQUESTS_METRIC = "ml_inference_requests_total"

WARMUP = "warmup"
MEASURED = "measured"
OK = "ok"

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_NOT_READY = 2
EXIT_OUTPUT_FAILED = 3
EXIT_INTERRUPTED = 130

Clock = Callable[[], float]
ChannelFactory = Callable[..., grpc.aio.Channel]


@dataclass
class RequestResult:
    """One `Predict` call's outcome and timing; one CSV row for a measured request.

    Created by `send_one`. Offsets are seconds since the start of the run's
    phase; `latency_ms` is the client-side round trip. `outcome` is "ok" or
    the name of the client exception (for example `WorkerUnavailableError`),
    and `grpc_code` its status code when the exception carries one
    (`InvalidImageError` does not: its `error` text says "rejected the image"
    when the worker answered INVALID_ARGUMENT).
    """

    run: int
    phase: str
    index: int
    client: int
    image_index: int
    job_id: str
    start_offset_s: float
    end_offset_s: float
    latency_ms: float
    outcome: str
    grpc_code: str = ""
    error: str = ""


@dataclass
class MetricsSnapshot:
    """The worker metrics this benchmark uses, parsed from one `/metrics` response.

    Built by `parse_metrics`. `batch_buckets` maps each bucket bound (`le`,
    `math.inf` for +Inf) to its cumulative count; it is None when the
    worker exposes no `ml_batch_size` histogram. `created` values change
    when the worker process restarts (a counter reset). `ok_requests` is the
    `ml_inference_requests_total{code="OK"}` counter (0 when no call has
    been answered yet, None when the counter family is absent).
    """

    batch_buckets: dict[float, float] | None
    batch_count: float | None
    batch_sum: float | None
    batch_created: float | None
    wait_count: float | None
    wait_sum: float | None
    ok_requests: float | None
    requests_by_code: dict[str, float]

    def to_json(self) -> dict[str, Any]:
        """Return the snapshot as JSON-ready data (bucket bounds as strings, "+Inf" for infinity).

        Called by `batch_metrics_report` to keep the raw before/after values
        in the evidence.
        """
        buckets = None if self.batch_buckets is None else {
            _bound_text(le): value for le, value in sorted(self.batch_buckets.items())
        }
        return {"batch_buckets": buckets, "batch_count": self.batch_count, "batch_sum": self.batch_sum,
                "batch_created": self.batch_created, "wait_count": self.wait_count, "wait_sum": self.wait_sum,
                "ok_requests": self.ok_requests, "requests_by_code": dict(sorted(self.requests_by_code.items()))}


class BenchmarkInterrupted(Exception):
    """Carries the evidence of a benchmark that stopped early to `main`.

    Raised by `run_benchmark` from its handler for Ctrl+C, cancellation or
    an unexpected exception, with the partial report and results; the
    original exception is its `__cause__`.
    """

    def __init__(self, report: dict[str, Any], results: list[RequestResult]) -> None:
        """Store the partial report and the measured results collected so far."""
        super().__init__(report["interruption"]["reason"])
        self.report = report
        self.results = results


def _bound_text(bound: float) -> str:
    """Format a histogram bound for JSON: "+Inf" for infinity, else the number (e.g. "16")."""
    return "+Inf" if math.isinf(bound) else f"{bound:g}"


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def parse_metrics(text: str) -> MetricsSnapshot:
    """Parse Prometheus text exposition into the values this benchmark needs.

    Called by `fetch_metrics` with the body of the worker's `/metrics`.
    Samples are indexed by sample name, whatever family the parser puts them
    in (`_created` samples come as separate families). Raises `ValueError`
    for text that is not valid exposition format.
    """
    samples: dict[str, list[tuple[dict[str, str], float]]] = {}
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            samples.setdefault(sample.name, []).append((dict(sample.labels), float(sample.value)))

    def single(name: str) -> float | None:
        """Return the value of an unlabelled sample, or None when absent."""
        values = [value for labels, value in samples.get(name, []) if not labels]
        return values[0] if values else None

    bucket_samples = samples.get(f"{BATCH_SIZE_METRIC}_bucket")
    buckets = None
    if bucket_samples:
        buckets = {float(labels["le"]): value for labels, value in bucket_samples if "le" in labels}
    by_code = {labels.get("code", ""): value for labels, value in samples.get(REQUESTS_METRIC, [])}
    ok = by_code.get("OK", 0.0) if REQUESTS_METRIC in samples else None
    return MetricsSnapshot(
        batch_buckets=buckets,
        batch_count=single(f"{BATCH_SIZE_METRIC}_count"),
        batch_sum=single(f"{BATCH_SIZE_METRIC}_sum"),
        batch_created=single(f"{BATCH_SIZE_METRIC}_created"),
        wait_count=single(f"{BATCH_WAIT_METRIC}_count"),
        wait_sum=single(f"{BATCH_WAIT_METRIC}_sum"),
        ok_requests=ok,
        requests_by_code=by_code,
    )


async def fetch_metrics(http: httpx.AsyncClient, url: str) -> tuple[MetricsSnapshot | None, str]:
    """GET the worker's `/metrics` and parse it; return (snapshot, "") or (None, reason).

    Called by `check_ready` and before and after each measured run. Any
    transport error, non-200 answer or unparsable body is returned as a
    reason instead of raised, so a metrics problem is reported per run and
    never ends the benchmark by itself.
    """
    try:
        response = await http.get(url)
    except httpx.HTTPError as exc:
        return None, f"GET {url} failed: {type(exc).__name__}"
    if response.status_code != 200:
        return None, f"GET {url} answered HTTP {response.status_code}"
    try:
        return parse_metrics(response.text), ""
    except (ValueError, KeyError, IndexError) as exc:
        return None, f"GET {url} returned text that is not Prometheus exposition format ({type(exc).__name__})"


def max_batch_bounds(deltas: dict[float, float], count: float, total: float) -> tuple[int, float, int]:
    """Bound the largest batch of a run from cumulative bucket deltas.

    Called by `batch_metrics_report` with the per-bound cumulative deltas,
    the number of batches (`count`) and the number of images in them
    (`total`). The largest batch lies in the first bucket whose cumulative
    delta equals `count`, i.e. in (lower bound, upper bound]. Returns
    `(lower, upper, at_least)`: the bucket's bounds and the proven minimum
    of the largest batch, `max(lower + 1, ceil(mean))`, because a maximum is
    never below the mean.
    """
    bounds = sorted(deltas)
    upper = bounds[-1]
    lower = 0.0
    previous = 0.0
    for bound in bounds:
        if deltas[bound] >= count - FLOAT_TOLERANCE:
            upper, lower = bound, previous
            break
        previous = bound
    mean = total / count
    at_least = max(int(math.floor(lower)) + 1, math.ceil(mean - FLOAT_TOLERANCE))
    return int(lower), upper, at_least


def batch_metrics_report(
    before: MetricsSnapshot | None, after: MetricsSnapshot | None, *, before_error: str, after_error: str,
    declared: int, succeeded: int, attempted: int,
) -> dict[str, Any]:
    """Compute one run's observed batch sizes from two `/metrics` snapshots, with an explicit status.

    Called by `run_benchmark` after each measured run. `declared` is the
    `--batch-size` setting; `succeeded` and `attempted` are the run's
    successful and total measured requests. `status` is:

    - "missing": a snapshot or the `ml_batch_size` histogram is unavailable;
    - "reset": the worker restarted (a `_created` time changed) or a
      counter went down, so the deltas are meaningless;
    - "no_batches": no batch ran during the run;
    - "inconsistent": the images in batches or the worker's OK counter do
      not match this run's own requests (other traffic, or lost requests);
    - "exceeds_declared": a batch was larger than the declared setting, so
      the worker is not running with it;
    - "ok".

    Only with "ok" are the observed mean, the largest-batch bounds and
    `reached_configured_max` (True only when proven, False when every batch
    was provably smaller, None when the buckets cannot tell) filled in. The
    raw snapshots and the deltas are always kept.
    """
    report: dict[str, Any] = {
        "status": "missing", "reason": "", "declared_max_batch_size": declared,
        "before": before.to_json() if before else None, "after": after.to_json() if after else None,
        "delta": None, "observed_batches": None, "observed_images_in_batches": None,
        "observed_mean_batch_size": None, "observed_max_batch_bucket": None,
        "observed_max_batch_size_at_least": None, "reached_configured_max": None,
        "observed_mean_queue_wait_ms": None, "worker_ok_requests": None, "verdict": "",
    }

    def done(status: str, reason: str) -> dict[str, Any]:
        """Set the status, the reason and a matching verdict, and return the report."""
        report["status"], report["reason"] = status, reason
        report["verdict"] = report["verdict"] or f"no batch-size claim: {reason}"
        return report

    if before is None or after is None:
        return done("missing", before_error or after_error or "a metrics snapshot is missing")
    if before.batch_buckets is None or after.batch_buckets is None or before.batch_count is None \
            or after.batch_count is None or before.batch_sum is None or after.batch_sum is None:
        return done("missing", f"the worker exposes no complete {BATCH_SIZE_METRIC} histogram")
    if set(before.batch_buckets) != set(after.batch_buckets):
        return done("reset", f"the {BATCH_SIZE_METRIC} buckets changed between the snapshots")
    if before.batch_created is not None and after.batch_created is not None \
            and abs(after.batch_created - before.batch_created) > FLOAT_TOLERANCE:
        return done("reset", "the worker restarted during the run (the histogram's creation time changed)")
    cumulative = {le: after.batch_buckets[le] - before.batch_buckets[le] for le in after.batch_buckets}
    count = after.batch_count - before.batch_count
    total = after.batch_sum - before.batch_sum
    ok_delta = None
    if before.ok_requests is not None and after.ok_requests is not None:
        ok_delta = after.ok_requests - before.ok_requests
    report["delta"] = {"batch_buckets": {_bound_text(le): value for le, value in sorted(cumulative.items())},
                       "batch_count": count, "batch_sum": total, "worker_ok_requests": ok_delta}
    if min(cumulative.values()) < -FLOAT_TOLERANCE or count < -FLOAT_TOLERANCE or total < -FLOAT_TOLERANCE \
            or (ok_delta is not None and ok_delta < -FLOAT_TOLERANCE):
        return done("reset", "a counter went down between the snapshots (the worker restarted)")
    report.update(observed_batches=count, observed_images_in_batches=total, worker_ok_requests=ok_delta)
    if count <= FLOAT_TOLERANCE:
        return done("no_batches", "no batch ran on the worker during this run")
    failed = attempted - succeeded
    if failed == 0:
        consistent = abs(total - succeeded) <= FLOAT_TOLERANCE and (ok_delta is None or abs(ok_delta - succeeded) <= FLOAT_TOLERANCE)
    else:
        consistent = total <= attempted + FLOAT_TOLERANCE and (
            ok_delta is None or succeeded - FLOAT_TOLERANCE <= ok_delta <= attempted + FLOAT_TOLERANCE)
    if not consistent:
        return done("inconsistent", f"the worker batched {total:g} images and answered {ok_delta} calls OK for "
                                    f"{succeeded} successful of {attempted} measured requests: other traffic or "
                                    "lost requests are mixed into the metrics")
    lower, upper, at_least = max_batch_bounds(cumulative, count, total)
    mean = total / count
    report.update(observed_mean_batch_size=mean, observed_max_batch_size_at_least=at_least,
                  observed_max_batch_bucket={"greater_than": lower, "at_most": None if math.isinf(upper) else int(upper)})
    if after.wait_count is not None and before.wait_count is not None and after.wait_sum is not None \
            and before.wait_sum is not None and after.wait_count - before.wait_count > 0:
        report["observed_mean_queue_wait_ms"] = (
            (after.wait_sum - before.wait_sum) / (after.wait_count - before.wait_count) * 1000)
    if at_least > declared:
        report["verdict"] = (f"a batch of at least {at_least} ran, larger than the declared --batch-size {declared}: "
                             "the worker is not running with this setting")
        return done("exceeds_declared", report["verdict"])
    bucket = f"({lower}, {_bound_text(upper)}]"
    if upper < declared:
        report["reached_configured_max"] = False
        report["verdict"] = (f"configured maximum {declared} never reached: every batch was at most "
                             f"{_bound_text(upper)} (mean {mean:.2f})")
    elif at_least >= declared:
        report["reached_configured_max"] = True
        report["verdict"] = (f"configured maximum {declared} reached (proven: largest batch in {bucket}, "
                             f"at least {at_least}; mean {mean:.2f})")
    else:
        report["verdict"] = (f"largest batch in {bucket}, at least {at_least}; the histogram cannot prove whether "
                             f"it reached {declared} (mean {mean:.2f})")
    report["status"], report["reason"] = "ok", "consistent with this run's requests"
    return report


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------


async def send_one(
    client: InferenceClient, images: list[bytes], *, run: int, phase: str, index: int, slot: int,
    clock: Clock, phase_start: float,
) -> RequestResult:
    """Send one `Predict` call through `InferenceClient` and record its outcome and latency.

    Called by each closed-loop client in `run_phase`. The image is
    `images[index % len(images)]`, so every run sends the same sequence. The
    client validates the response (echoed job_id, labels, scores in 0..1)
    and maps failures to typed errors; those are recorded as the outcome and
    never stop the run. Anything else (a bug) propagates, and cancellation
    propagates unchanged.
    """
    job_id = uuid.uuid4()
    image_index = index % len(images)
    start = clock()
    outcome, code, error = OK, "", ""
    try:
        await client.predict(job_id, images[image_index])
    except (InferenceClientError, InvalidImageError) as exc:
        outcome = type(exc).__name__
        status = getattr(exc, "code", None)
        code = status.name if status is not None else ""
        error = str(exc)[:300]
    end = clock()
    return RequestResult(run=run, phase=phase, index=index, client=slot, image_index=image_index, job_id=str(job_id),
                         start_offset_s=start - phase_start, end_offset_s=end - phase_start,
                         latency_ms=(end - start) * 1000, outcome=outcome, grpc_code=code, error=error)


async def run_phase(
    client: InferenceClient, images: list[bytes], *, run: int, phase: str, count: int, concurrency: int,
    clock: Clock, sink: list[RequestResult],
) -> tuple[list[RequestResult], float]:
    """Send exactly `count` requests from `concurrency` closed-loop clients; return the results and the duration.

    Called by `run_benchmark` for each warm-up and measured phase. Each
    client sends its next request as soon as its previous one finished,
    taking the next index from a shared counter, so at most `concurrency`
    calls are in flight and exactly `count` are sent. Each finished result
    is appended to `sink` at once (the partial evidence if the run stops).
    The duration runs from the first request start to the last request end.
    If one client fails unexpectedly, or the phase is cancelled, the other
    clients are cancelled and awaited before the exception propagates, so no
    call is left running.
    """
    counter = itertools.count()
    results: list[RequestResult] = []
    phase_start = clock()

    async def client_loop(slot: int) -> None:
        """One closed-loop client: send requests until the shared counter reaches `count`."""
        while (index := next(counter)) < count:
            result = await send_one(client, images, run=run, phase=phase, index=index, slot=slot,
                                    clock=clock, phase_start=phase_start)
            results.append(result)
            sink.append(result)

    tasks = [asyncio.create_task(client_loop(slot)) for slot in range(min(concurrency, count))]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    duration = clock() - phase_start
    return sorted(results, key=lambda r: r.index), duration


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------


def summarize_run(results: list[RequestResult], duration_s: float, *, args: argparse.Namespace) -> dict[str, Any]:
    """Summarise one run's measured requests: counts, failures, latency and throughput.

    Called by `run_benchmark` for each run (warm-up results never reach it).
    Latency statistics (nearest-rank p50/p95/p99, min, mean, max; from
    `load_test.latency_stats`) cover the successful requests only.
    Throughput is successful requests divided by the measured duration.
    """
    succeeded = [r for r in results if r.outcome == OK]
    failures: dict[str, int] = {}
    for r in results:
        if r.outcome != OK:
            failures[r.outcome] = failures.get(r.outcome, 0) + 1
    error_rate = (len(results) - len(succeeded)) / len(results) if results else None
    return {
        "configured_batch_size": args.batch_size,
        "concurrency": args.concurrency,
        "requests": len(results),
        "succeeded": len(succeeded),
        "failed": len(results) - len(succeeded),
        "failures_by_type": dict(sorted(failures.items())),
        "error_rate": error_rate,
        "duration_s": duration_s,
        "throughput_rps": len(succeeded) / duration_s if duration_s > 0 else None,
        "latency_ms": m6a.latency_stats([r.latency_ms for r in succeeded]),
    }


def run_passed(run: dict[str, Any], max_error_rate: float) -> tuple[bool, list[str]]:
    """Decide whether one run counts as a valid result, and why not.

    Called by `run_benchmark`. A run passes when it measured at least one
    request, its error rate is at most `max_error_rate`, and its batch
    metrics have status "ok".
    """
    reasons = []
    if not run["requests"]:
        reasons.append("no measured request")
    elif run["error_rate"] > max_error_rate:
        reasons.append(f"error rate {run['error_rate']:.4f} > {max_error_rate:g}")
    if run["batch_metrics"]["status"] != "ok":
        reasons.append(f"batch metrics {run['batch_metrics']['status']}: {run['batch_metrics']['reason']}")
    return not reasons, reasons


def aggregate_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarise per-run values across the independent runs (min, median, max of each).

    Called by `run_benchmark`. Latency samples are never pooled: each
    statistic here is taken over the runs' own p50, p95, p99, mean,
    throughput and observed mean batch size, skipping runs where a value is
    unavailable.
    """
    def spread(values: list[float | None]) -> dict[str, float | int | None]:
        """Return the count, min, median and max of the available values."""
        present = [v for v in values if v is not None]
        if not present:
            return {"runs": 0, "min": None, "median": None, "max": None}
        return {"runs": len(present), "min": min(present), "median": statistics.median(present), "max": max(present)}

    return {
        "definition": "statistics over the per-run values; latency samples of different runs are never pooled",
        "runs": len(runs),
        "runs_passed": sum(1 for r in runs if r["passed"]),
        "p50_ms": spread([r["latency_ms"]["p50_ms"] for r in runs]),
        "p95_ms": spread([r["latency_ms"]["p95_ms"] for r in runs]),
        "p99_ms": spread([r["latency_ms"]["p99_ms"] for r in runs]),
        "mean_ms": spread([r["latency_ms"]["mean_ms"] for r in runs]),
        "throughput_rps": spread([r["throughput_rps"] for r in runs]),
        "observed_mean_batch_size": spread([r["batch_metrics"]["observed_mean_batch_size"] for r in runs]),
        "runs_reaching_configured_max": {
            "proven": sum(1 for r in runs if r["batch_metrics"]["reached_configured_max"] is True),
            "proven_not": sum(1 for r in runs if r["batch_metrics"]["reached_configured_max"] is False),
            "unknown": sum(1 for r in runs if r["batch_metrics"]["reached_configured_max"] is None),
        },
    }


def base_report(args: argparse.Namespace, started_at: str) -> dict[str, Any]:
    """Return the report's configuration and environment part, shared by finished and interrupted runs.

    Called by `run_benchmark`. Records the declared worker settings next to
    the benchmark settings so a result is never read without them.
    """
    return {
        "benchmark": "dynamic_batching",
        "started_at_utc": started_at,
        "config": {
            "target": args.target, "metrics_url": args.metrics_url,
            "declared_batch_size": args.batch_size, "declared_max_wait_ms": args.declared_max_wait_ms,
            "concurrency": args.concurrency, "requests_per_run": args.requests,
            "warmup_requests_per_run": args.warmup_requests, "repeats": args.repeats,
            "timeout_s": args.timeout, "max_error_rate": args.max_error_rate, "images": args.images,
            "image_size": f"{args.image_size[0]}x{args.image_size[1]}", "seed": args.seed,
        },
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "grpcio": grpc.__version__, "cpu_count": os.cpu_count()},
    }


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------


async def check_ready(args: argparse.Namespace, http: httpx.AsyncClient, channel_factory: ChannelFactory) -> str | None:
    """Return None when the worker answers `Health` with SERVING and `/metrics` has the batch histogram.

    Called by `run_benchmark` before any `Predict` call, so a worker that is
    down, not serving or without metrics ends the benchmark with exit code 2
    and no load. The Health channel uses the project's message limits and is
    closed by `async with`.
    """
    try:
        async with channel_factory(args.target, options=grpc_message_options(settings.grpc_max_message_bytes)) as channel:
            stub = inference_pb2_grpc.InferenceStub(channel)
            response = await stub.Health(inference_pb2.HealthRequest(), timeout=args.metrics_timeout)
    except grpc.aio.AioRpcError as exc:
        return f"Health on {args.target} failed with {exc.code().name}"
    if response.status != inference_pb2.SERVING:
        return f"Health on {args.target} is {inference_pb2.ServingStatus.Name(response.status)}"
    snapshot, error = await fetch_metrics(http, args.metrics_url)
    if snapshot is None:
        return error
    if snapshot.batch_buckets is None:
        return f"{args.metrics_url} has no {BATCH_SIZE_METRIC} histogram (is METRICS_PORT set on the worker?)"
    return None


async def drain_cancelled_calls() -> None:
    """Give grpc.aio time to deliver the completion events of calls cancelled by an interruption.

    Called by `run_benchmark` after the client is closed, on the interrupted
    path only (see `GRPC_DRAIN_SECONDS`). A second Ctrl+C or cancellation
    ends the wait early; the evidence is still saved by `main`.
    """
    try:
        await asyncio.sleep(GRPC_DRAIN_SECONDS)
    except asyncio.CancelledError:
        pass


async def run_benchmark(
    args: argparse.Namespace, images: list[bytes], *, channel_factory: ChannelFactory = grpc.aio.insecure_channel,
    metrics_transport: httpx.AsyncBaseTransport | None = None, clock: Clock = time.perf_counter,
) -> tuple[dict[str, Any] | None, list[RequestResult], str | None]:
    """Run every repetition and return (report, measured results, not-ready reason).

    Called by `main`; tests pass a recording `channel_factory` and an
    `httpx.MockTransport` for the metrics. Returns `(None, [], reason)` when
    `check_ready` fails. Each run: warm-up phase, metrics snapshot, measured
    phase, metrics snapshot, then `summarize_run` and `batch_metrics_report`.
    The gRPC client and the metrics HTTP client are closed by `async with`
    whatever happens. On Ctrl+C, cancellation or an unexpected exception the
    finished runs and the current run's finished measured requests are put
    into a partial report, raised as `BenchmarkInterrupted` from the original
    exception.
    """
    started_at = datetime.now(timezone.utc).isoformat()
    report = base_report(args, started_at)
    runs: list[dict[str, Any]] = []
    measured: list[RequestResult] = []
    current: list[RequestResult] = []
    stage = "readiness check"
    async with httpx.AsyncClient(transport=metrics_transport, timeout=args.metrics_timeout) as http:
        problem = await check_ready(args, http, channel_factory)
        if problem:
            return None, [], problem
        client = InferenceClient(args.target, max_message_bytes=settings.grpc_max_message_bytes,
                                 max_image_bytes=settings.max_upload_bytes, timeout_seconds=args.timeout,
                                 channel_factory=channel_factory)
        try:
            async with client:
                for run in range(1, args.repeats + 1):
                    stage = f"run {run} warm-up"
                    warm, _ = await run_phase(client, images, run=run, phase=WARMUP, count=args.warmup_requests,
                                              concurrency=args.concurrency, clock=clock, sink=[])
                    before, before_error = await fetch_metrics(http, args.metrics_url)
                    stage = f"run {run} measured"
                    current = []
                    results, duration = await run_phase(client, images, run=run, phase=MEASURED, count=args.requests,
                                                        concurrency=args.concurrency, clock=clock, sink=current)
                    after, after_error = await fetch_metrics(http, args.metrics_url)
                    summary = {"run": run, **summarize_run(results, duration, args=args)}
                    summary["warmup"] = {"requests": len(warm), "succeeded": sum(1 for r in warm if r.outcome == OK)}
                    summary["batch_metrics"] = batch_metrics_report(
                        before, after, before_error=before_error, after_error=after_error, declared=args.batch_size,
                        succeeded=summary["succeeded"], attempted=summary["requests"])
                    summary["passed"], summary["fail_reasons"] = run_passed(summary, args.max_error_rate)
                    runs.append(summary)
                    measured.extend(results)
                    current = []
        except (Exception, asyncio.CancelledError, KeyboardInterrupt) as exc:
            cancelled = isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt))
            reason = "interrupted (Ctrl+C or cancellation)" if cancelled else f"unexpected {type(exc).__name__}: {exc}"
            partial = measured + sorted(current, key=lambda r: r.index)
            report.update(runs=runs, aggregate=aggregate_runs(runs), passed=False, interrupted=True,
                          verdict=f"benchmark did not finish: {reason}",
                          interruption={"kind": "cancelled" if cancelled else "exception", "reason": reason,
                                        "exception_type": type(exc).__name__, "stage": stage,
                                        "runs_finished": len(runs), "measured_requests_saved": len(partial),
                                        "note": "partial benchmark: the finished runs are valid on their own; "
                                                "the interrupted run's requests are evidence only"})
            await drain_cancelled_calls()
            raise BenchmarkInterrupted(report, partial) from exc
    passed = all(r["passed"] for r in runs)
    failing = [f"run {r['run']}: {'; '.join(r['fail_reasons'])}" for r in runs if not r["passed"]]
    report.update(runs=runs, aggregate=aggregate_runs(runs), passed=passed, interrupted=False,
                  verdict="all runs passed" if passed else "; ".join(failing),
                  finished_at_utc=datetime.now(timezone.utc).isoformat())
    return report, measured, None


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def write_csv(results: list[RequestResult], path: Path) -> None:
    """Write one CSV row per measured request, with the `RequestResult` fields as columns.

    Called by `write_outputs`; written atomically with `load_test.write_text_atomic`.
    """
    names = [f.name for f in fields(RequestResult)]
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=names)
    writer.writeheader()
    for result in results:
        writer.writerow(asdict(result))
    m6a.write_text_atomic(path, buffer.getvalue(), newline="")


def write_outputs(args: argparse.Namespace, results: list[RequestResult], report: dict[str, Any]) -> list[str]:
    """Write the CSV and then the JSON, each independently; return the write errors.

    Called by `main` for finished and interrupted benchmarks. A CSV failure
    is recorded in the JSON's `output_errors` and never stops the JSON from
    being written. Each written file and each error is printed.
    """
    errors: list[str] = []
    if args.csv:
        try:
            write_csv(results, args.csv)
        except Exception as exc:
            errors.append(f"CSV {args.csv}: {type(exc).__name__}: {exc}")
        else:
            print(f"Per-request rows written to {args.csv}")
    report["output_errors"] = list(errors)
    if args.json:
        try:
            m6a.write_json(report, args.json)
        except Exception as exc:
            errors.append(f"JSON {args.json}: {type(exc).__name__}: {exc}")
        else:
            print(f"Results written to {args.json}")
    for error in errors:
        print(f"Output not written: {error}", file=sys.stderr)
    return errors


def _fmt(value: float | None, pattern: str = "{:.1f}") -> str:
    """Format a number for the console summary ("-" when missing)."""
    return "-" if value is None else pattern.format(value)


def format_summary(report: dict[str, Any]) -> str:
    """Render the report as a few readable lines: one per run and a result line.

    Called by `main`; the JSON holds the full detail.
    """
    cfg = report["config"]
    lines = [f"Dynamic batching benchmark: {cfg['target']}, declared batch size {cfg['declared_batch_size']}, "
             f"concurrency {cfg['concurrency']}, {cfg['requests_per_run']} requests x {cfg['repeats']} runs "
             f"(+{cfg['warmup_requests_per_run']} warm-up each)"]
    for run in report["runs"]:
        lat, batch = run["latency_ms"], run["batch_metrics"]
        lines.append(
            f"Run {run['run']}: {run['succeeded']} ok, {run['failed']} failed, p50 {_fmt(lat['p50_ms'])} ms, "
            f"p95 {_fmt(lat['p95_ms'])} ms, p99 {_fmt(lat['p99_ms'])} ms, {_fmt(run['throughput_rps'])} req/s; "
            f"batches: {batch['verdict']} [{'PASS' if run['passed'] else 'FAIL'}]")
    lines.append(f"Result: {'PASS' if report['passed'] else 'FAIL'} ({report['verdict']})")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def split_target(target: str) -> tuple[str, int]:
    """Split "host:port" (or "[v6]:port") into the host and the port; raise `ValueError` if malformed.

    Called by `parse_args` to validate `--target`.
    """
    host, sep, port = target.rpartition(":")
    if not sep or not host or not port.isdigit():
        raise ValueError("expected HOST:PORT")
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    number = int(port)
    if not 1 <= number <= 65535:
        raise ValueError("port must be between 1 and 65535")
    return host, number


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and validate the command line, enforcing the hard limits.

    Called by `main`. Invalid values end the program through `parser.error`
    (exit code 2) before any request is sent. The worker and its metrics
    must be on a loopback address unless `--allow-non-local` is given.
    """
    parser = argparse.ArgumentParser(description="Dynamic-batching benchmark for one running gRPC inference worker.")
    parser.add_argument("--target", required=True, help="worker gRPC address, HOST:PORT")
    parser.add_argument("--metrics-url", required=True, help="the worker's Prometheus URL, e.g. http://127.0.0.1:9100/metrics")
    parser.add_argument("--batch-size", type=int, required=True, choices=BATCH_SETTINGS,
                        help="DYNAMIC_BATCH_MAX_SIZE the worker was started with (checked against its metrics)")
    parser.add_argument("--declared-max-wait-ms", type=int, default=DEFAULT_DECLARED_MAX_WAIT_MS,
                        help="DYNAMIC_BATCH_MAX_WAIT_MS of the worker; recorded in the results only")
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY,
                        help=f"closed-loop clients, at most {MAX_CONCURRENCY}")
    parser.add_argument("--requests", type=int, default=DEFAULT_REQUESTS, help="measured requests per run")
    parser.add_argument("--warmup-requests", type=int, default=DEFAULT_WARMUP_REQUESTS, help="unmeasured requests before each run")
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS, help="independent runs")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS, help="per-call deadline in seconds")
    parser.add_argument("--metrics-timeout", type=float, default=DEFAULT_METRICS_TIMEOUT_SECONDS,
                        help="timeout of each /metrics read and of the Health check, in seconds")
    parser.add_argument("--max-error-rate", type=float, default=0.0, help="fraction 0..1 allowed per run")
    parser.add_argument("--images", type=int, default=DEFAULT_IMAGES, help="distinct synthetic images to cycle through")
    parser.add_argument("--image-size", type=m6a.parse_image_size, default=DEFAULT_IMAGE_SIZE, help="WIDTHxHEIGHT")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="seed of the synthetic images")
    parser.add_argument("--allow-non-local", action="store_true", help="allow a worker that is not on loopback")
    parser.add_argument("--csv", type=Path, help="write one row per measured request")
    parser.add_argument("--json", type=Path, help="write the results")
    args = parser.parse_args(argv)
    try:
        host, _ = split_target(args.target)
    except ValueError as exc:
        parser.error(f"--target: {exc}")
    url = urlsplit(args.metrics_url)
    if url.scheme not in ("http", "https") or not url.hostname:
        parser.error("--metrics-url must be an http(s) URL with a host")
    if not args.allow_non_local and not (m6a.is_loopback_host(host) and m6a.is_loopback_host(url.hostname)):
        parser.error("--target and --metrics-url must be loopback addresses; add --allow-non-local otherwise")
    for name, value in (("--timeout", args.timeout), ("--metrics-timeout", args.metrics_timeout),
                        ("--max-error-rate", args.max_error_rate)):
        if not math.isfinite(value):
            parser.error(f"{name} must be finite")
    if not 1 <= args.concurrency <= MAX_CONCURRENCY:
        parser.error(f"--concurrency must be between 1 and {MAX_CONCURRENCY}")
    if not 1 <= args.requests <= MAX_REQUESTS:
        parser.error(f"--requests must be between 1 and {MAX_REQUESTS}")
    if not 0 <= args.warmup_requests <= MAX_WARMUP_REQUESTS:
        parser.error(f"--warmup-requests must be between 0 and {MAX_WARMUP_REQUESTS}")
    if not 1 <= args.repeats <= MAX_REPEATS:
        parser.error(f"--repeats must be between 1 and {MAX_REPEATS}")
    if not 0 < args.timeout <= MAX_TIMEOUT_SECONDS:
        parser.error(f"--timeout must be greater than 0 and at most {MAX_TIMEOUT_SECONDS:g}")
    if not 0 < args.metrics_timeout <= MAX_METRICS_TIMEOUT_SECONDS:
        parser.error(f"--metrics-timeout must be greater than 0 and at most {MAX_METRICS_TIMEOUT_SECONDS:g}")
    if not 0 <= args.max_error_rate <= 1:
        parser.error("--max-error-rate must be between 0 and 1")
    if not 1 <= args.images <= m6a.MAX_IMAGES:
        parser.error(f"--images must be between 1 and {m6a.MAX_IMAGES}")
    if not 1 <= args.declared_max_wait_ms <= 1000:
        parser.error("--declared-max-wait-ms must be between 1 and 1000")
    return args


def main(
    argv: list[str] | None = None, *, channel_factory: ChannelFactory = grpc.aio.insecure_channel,
    metrics_transport: httpx.AsyncBaseTransport | None = None,
) -> int:
    """Run the benchmark from the command line and return its exit code.

    Called from `__main__` (and by tests with an in-process worker and a mock
    metrics transport). Checks the output paths before anything else,
    generates the deterministic images (`load_test.make_synthetic_images`),
    runs `run_benchmark`, prints the summary and writes the outputs; see the
    module docstring for the exit codes.
    """
    args = parse_args(argv)
    problem = m6a.prepare_outputs(args)
    if problem:
        print(f"Output not writable, no load sent: {problem}", file=sys.stderr)
        return EXIT_NOT_READY
    images = m6a.make_synthetic_images(args.images, args.image_size, args.seed)
    try:
        report, results, not_ready = asyncio.run(run_benchmark(
            args, images, channel_factory=channel_factory, metrics_transport=metrics_transport))
    except BenchmarkInterrupted as stopped:
        print(f"Benchmark did not finish ({stopped.report['interruption']['reason']}); saving "
              f"{len(stopped.results)} measured request(s) as evidence", file=sys.stderr)
        write_outputs(args, stopped.results, stopped.report)
        if isinstance(stopped.__cause__, (KeyboardInterrupt, asyncio.CancelledError)):
            return EXIT_INTERRUPTED
        raise stopped.__cause__ from None
    except KeyboardInterrupt:
        print("Interrupted (Ctrl+C) before the benchmark started", file=sys.stderr)
        return EXIT_INTERRUPTED
    if not_ready:
        print(f"Worker not ready, no load sent: {not_ready}", file=sys.stderr)
        return EXIT_NOT_READY
    print(format_summary(report))
    if write_outputs(args, results, report):
        return EXIT_OUTPUT_FAILED
    return EXIT_OK if report["passed"] else EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
