"""Bounded asyncio load generator for the platform's HTTP API (M6a).

It sends image requests to a running API and measures what a client sees.
It talks to the API over HTTP only (`httpx`); it never connects to Redis or
RabbitMQ, never starts a server and never loads the model.

Modes:

- `jobs`: `POST /v1/jobs` with an image, then poll `GET /v1/jobs/{job_id}`
  until the job is COMPLETED or FAILED. Two latencies are recorded per job:
  the **client** latency (from the start of the POST until the poll that saw
  the finished job; it can be up to one poll interval late) and the
  **server** latency (`updated_at - created_at` from the job record, i.e.
  from the API storing the job until the result was written to Redis).
- `predict`: `POST /v1/predict` with an image (synchronous, in-process
  inference in the API).

Load models (choose one):

- `--rate R`: open loop. Requests start at fixed times, `1/R` seconds apart,
  whether or not earlier ones have finished. If `--max-in-flight` requests are
  already running, the arrival is dropped and counted as an error, so an
  overloaded system shows up instead of silently lowering the load.
- `--concurrency N`: closed loop. N clients each send the next request as
  soon as their previous one has finished.

A warm-up period (`--warmup`) runs first; only requests that start after it,
within the measured window (`--duration`), are counted. Requests still
running when the window ends are allowed to finish. Choose a warm-up at
least as long as the expected request latency, so that the backlog has
reached its steady level before the window starts.

Polling (jobs mode): every unfinished job polls once per `--poll-interval`,
and a shared pacer caps all status requests together at 100 per second
(`MAX_POLLS_PER_SECOND`), so polling cannot add much load to an API that is
already overloaded. The client latency is therefore late by up to one poll
interval plus any wait at the pacer (with N jobs polling at once, up to
N / 100 s); the server latency has neither delay. A status request never
waits past the job's poll deadline.

Hard limits (refused by argument validation): warm-up plus duration at most
300 s, rate at most 50 requests/s (also enforced for the closed loop), at
most 64 requests in flight, request and poll timeouts at most 120 s. Only a
loopback API (127.0.0.1, ::1, localhost) is accepted unless
`--allow-non-local` is given. A run lasts at most warm-up + duration +
request timeout + poll timeout, because the last requests may still finish.

Timing uses `time.perf_counter` (sub-microsecond on Windows and Linux;
`time.monotonic` has only 15.6 ms resolution on Windows with Python 3.11).
The event loop's own timers are still coarse on Windows, so high open-loop
rates (above about 30 per second) start in small bursts there; the summary
reports the start lag and flags a saturated generator.

Outputs:

- a printed summary;
- `--csv`: one row per request (offsets in seconds from the start, latencies
  in milliseconds);
- `--json`: the summary: nearest-rank p50/p95/p99 latencies, throughput,
  counts of HTTP 429, 5xx, timeouts, failed jobs and other errors, polling
  totals, the generator's start lag, and whether the backlog (submitted
  minus finished) stayed bounded during the measured window. The exit code
  does not depend on the backlog: a caller (the M6d workflow) must read
  `backlog.bounded` from the JSON itself.

Output paths are checked before any load is sent: missing parent folders
are created and each folder must be writable. Each file is written to a
temporary file first and then renamed, so a failed write never leaves a
half-written file; the CSV is written first, and if it fails the JSON is
still written and records the failure in `output_errors`.

If the run is interrupted (Ctrl+C or cancellation) or fails with an
unexpected exception, the requests that had finished are still written to
the CSV, and the JSON summary gets `"interrupted": true` with the reason,
the stage and the number of unfinished requests that were cancelled. Such a
summary is evidence only, never a result: its rates still divide by the
full planned window.

The images are deterministic synthetic JPEGs (default 640x480, fixed seed),
generated in memory; nothing is downloaded.

Run from the project root with the virtual environment active, against an
API that is already running:

    python scripts/load_test.py --mode jobs --rate 2 --warmup 5 --duration 30 --json jobs.json --csv jobs.csv
    python scripts/load_test.py --mode predict --concurrency 2 --duration 20

Exit codes: 0 when the error rate is at most `--max-error-rate` (default 0,
so any error fails); 1 when it is higher or no request was measured; 2 when
the API's `/health` did not answer 200 before the load started (no load is
sent), the arguments are invalid or an output path cannot be written; 3
when the run finished but the CSV or JSON could not be written (the
evidence is incomplete; 3 takes priority over the 0 or 1 that the error
threshold would give, so read the JSON, if it was written, for that
result); 130 after Ctrl+C (the partial evidence is written
first). An unexpected exception is re-raised after the partial evidence is
written, so Python exits with its traceback and code 1.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import itertools
import json
import math
import os
import random
import statistics
import sys
import tempfile
import time
import uuid
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from io import BytesIO, StringIO
from ipaddress import ip_address
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

# --- Hard limits (argument validation refuses anything outside them) ---
MAX_TOTAL_SECONDS = 300.0  # warm-up + measured duration
MAX_WARMUP_SECONDS = 60.0
MAX_RATE_PER_SECOND = 50.0  # request starts per second, both load models
MAX_IN_FLIGHT = 64
MAX_REQUEST_TIMEOUT_SECONDS = 120.0
MAX_POLL_TIMEOUT_SECONDS = 120.0
MIN_POLL_INTERVAL_SECONDS = 0.1
MAX_POLL_INTERVAL_SECONDS = 5.0
MAX_IMAGES = 64
MAX_IMAGE_SIDE = 2048
MAX_POLLS_PER_SECOND = 100.0  # all status requests together (jobs mode)
MIN_BACKLOG_SAMPLES = 6  # fewer samples give no backlog verdict
BACKLOG_RELATIVE_TOLERANCE = 0.10  # of the first-third mean
GENERATOR_LAG_LIMIT_SECONDS = 0.05  # p99 start lag above this (or half the spacing) = saturated

# --- Defaults ---
DEFAULT_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_WARMUP_SECONDS = 5.0
DEFAULT_DURATION_SECONDS = 30.0
DEFAULT_MAX_IN_FLIGHT = 32
DEFAULT_REQUEST_TIMEOUT_SECONDS = 30.0
DEFAULT_POLL_INTERVAL_SECONDS = 0.25
DEFAULT_POLL_TIMEOUT_SECONDS = 60.0
DEFAULT_IMAGES = 16
DEFAULT_IMAGE_SIZE = (640, 480)
DEFAULT_SEED = 1234
DEFAULT_BACKLOG_GROWTH_TOLERANCE = 2.0
JPEG_QUALITY = 90

MODES = ("jobs", "predict")
WARMUP = "warmup"
MEASURED = "measured"

# --- Request outcomes (one per record) ---
OK = "ok"  # predict answered 200, or the job reached COMPLETED
JOB_FAILED = "job_failed"  # the job reached FAILED
HTTP_429 = "http_429"
HTTP_5XX = "http_5xx"
HTTP_OTHER = "http_other"  # any other unexpected HTTP status
REQUEST_TIMEOUT = "request_timeout"  # the POST timed out (httpx timeout)
POLL_TIMEOUT = "poll_timeout"  # the job did not finish within --poll-timeout
TRANSPORT_ERROR = "transport_error"  # connection refused/reset and similar
BAD_RESPONSE = "bad_response"  # a success status with an unusable body
DROPPED = "dropped_in_flight_cap"  # open loop: arrival skipped at the cap
OUTCOMES = (OK, JOB_FAILED, HTTP_429, HTTP_5XX, HTTP_OTHER, REQUEST_TIMEOUT,
            POLL_TIMEOUT, TRANSPORT_ERROR, BAD_RESPONSE, DROPPED)

TERMINAL_JOB_STATES = frozenset({"COMPLETED", "FAILED"})
KNOWN_JOB_STATES = frozenset({"QUEUED", "PROCESSING", "COMPLETED", "FAILED"})

Clock = Callable[[], float]
Sleep = Callable[[float], Awaitable[None]]


@dataclass
class RequestRecord:
    """Everything measured for one request; one CSV row.

    Offsets are seconds since the start of the run (warm-up included);
    latencies are milliseconds. `scheduled_offset_s` is set only in the open
    loop. `accepted_offset_s` is when a job's 202 arrived (jobs mode).
    """

    index: int
    phase: str
    mode: str
    outcome: str
    start_offset_s: float
    end_offset_s: float
    scheduled_offset_s: float | None = None
    accepted_offset_s: float | None = None
    http_status: int | None = None
    client_latency_ms: float | None = None
    submit_latency_ms: float | None = None
    server_latency_ms: float | None = None
    job_id: str = ""
    job_status: str = ""
    polls: int = 0
    poll_errors: int = 0
    error: str = ""


@dataclass
class PollResult:
    """What `poll_job` observed for one job until it finished or timed out."""

    outcome: str
    job_status: str
    polls: int
    poll_errors: int
    body: dict[str, Any] | None
    error: str


@dataclass
class RunContext:
    """Shared state of one load run, passed to every request coroutine.

    Built by `new_run_context`; `in_flight` is the number of requests
    currently running, kept by `tracked_request`. `poll_pacer` is shared by
    every job's `poll_job`, so the status-request cap holds across all jobs.
    `records` collects each request's record as soon as it finishes (and
    each dropped arrival), so an interrupted run still has the finished
    ones. `failure` is the first unexpected exception of a request, and
    `unfinished_at_stop` the number of requests still running when the run
    was stopped early (`stop_tasks`).
    """

    client: httpx.AsyncClient
    args: argparse.Namespace
    images: list[bytes]
    clock: Clock
    sleep: Sleep
    run_start: float
    poll_pacer: RatePacer | None = None
    in_flight: int = 0
    max_in_flight_seen: int = 0
    records: list[RequestRecord] = field(default_factory=list)
    failure: BaseException | None = None
    unfinished_at_stop: int = 0


# ---------------------------------------------------------------------------
# Test data and statistics
# ---------------------------------------------------------------------------


def make_synthetic_images(count: int, size: tuple[int, int], seed: int) -> list[bytes]:
    """Generate `count` deterministic, distinct RGB JPEGs in memory.

    Called by `main` before the load starts; the requests cycle through the
    returned list (request `i` sends image `i % count`). The same seed always
    gives the same bytes, so runs are repeatable; the method matches the M4.1
    benchmark (`scripts/benchmark_batch_inference.py`): pseudo-random noise
    pixels saved at JPEG quality 90, no download and no user data.
    """
    from PIL import Image

    rng = random.Random(seed)
    width, height = size
    images = []
    for _ in range(count):
        image = Image.frombytes("RGB", (width, height), rng.randbytes(width * height * 3))
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=JPEG_QUALITY)
        images.append(buffer.getvalue())
    return images


def percentile_nearest_rank(values: list[float], percent: float) -> float:
    """Return the nearest-rank percentile of `values` (e.g. 95 for p95).

    Called by `latency_stats`. The nearest-rank value is the
    `ceil(percent/100 * n)`-th smallest sample, so it is always a measured
    value (p99 of 100 samples is the 99th smallest), the same definition as
    the M4.1 benchmark. Raises `ValueError` for an empty list or a percent
    outside (0, 100].
    """
    if not values:
        raise ValueError("percentile of an empty list")
    if not 0 < percent <= 100:
        raise ValueError(f"percent must be in (0, 100], got {percent}")
    ordered = sorted(values)
    rank = math.ceil(percent / 100 * len(ordered))
    return ordered[rank - 1]


def latency_stats(values_ms: list[float]) -> dict[str, float | int | None]:
    """Summarize latencies (milliseconds) as count, min, mean, p50, p95, p99 and max.

    Called by `build_summary` for the client, submit and server latencies of
    the successful measured requests. With no values, the count is 0 and
    every statistic is None, so an empty result is never shown as 0 ms.
    """
    if not values_ms:
        return {"count": 0, "min_ms": None, "mean_ms": None, "p50_ms": None,
                "p95_ms": None, "p99_ms": None, "max_ms": None}
    return {
        "count": len(values_ms),
        "min_ms": min(values_ms),
        "mean_ms": statistics.fmean(values_ms),
        "p50_ms": percentile_nearest_rank(values_ms, 50),
        "p95_ms": percentile_nearest_rank(values_ms, 95),
        "p99_ms": percentile_nearest_rank(values_ms, 99),
        "max_ms": max(values_ms),
    }


def arrival_offsets(rate: float, total_seconds: float) -> list[float]:
    """Return the open-loop start times: `k / rate` for every k with `k / rate < total_seconds`.

    Called by `run_open_loop`. The schedule depends only on the arguments,
    not on how fast the API answers, so the number of arrivals in each phase
    is deterministic (e.g. rate 4 over 1 s gives 0, 0.25, 0.5, 0.75). The
    product is rounded to 9 decimals first so that float noise such as
    `0.4 * 20 = 8.000000000000002` does not add an arrival.
    """
    count = math.ceil(round(total_seconds * rate, 9))
    return [k / rate for k in range(count)]


def phase_for_offset(offset_s: float, warmup_s: float) -> str:
    """Return "warmup" for a start offset before the warm-up ends, else "measured".

    Called by both load models for each request: the open loop passes the
    scheduled start, the closed loop the actual start.
    """
    return WARMUP if offset_s < warmup_s else MEASURED


def classify_http_status(status_code: int) -> str:
    """Map an unexpected HTTP status to an outcome: 429, 5xx or other.

    Called by `run_predict_request` and `run_job_request` when the API did
    not answer with the expected success status (200 for predict, 202 for a
    job submission).
    """
    if status_code == 429:
        return HTTP_429
    if 500 <= status_code <= 599:
        return HTTP_5XX
    return HTTP_OTHER


def classify_exception(exc: Exception) -> str:
    """Map an `httpx` exception from a POST to an outcome: timeout or transport error.

    Called by `run_predict_request` and `run_job_request`; `httpx` raises a
    `TimeoutException` subclass when `--request-timeout` (or the connection
    pool wait) expires, and other `HTTPError`s for refused or broken
    connections.
    """
    if isinstance(exc, httpx.TimeoutException):
        return REQUEST_TIMEOUT
    return TRANSPORT_ERROR


def parse_server_latency_ms(body: dict[str, Any] | None) -> float | None:
    """Return `updated_at - created_at` of a job status body, in milliseconds.

    Called by `run_job_request` with the final `GET /v1/jobs/{id}` body. For
    a COMPLETED job, `updated_at` is written by the scheduler in the same
    Redis step as the result (`app/services/job_store.py`), and `created_at`
    by the API when it stored the job, so this is the server-side time from
    storing the job to its result being in Redis. Both come from the
    servers' clocks, not this client's. Returns None if either field is
    missing or not an ISO 8601 time.
    """
    if not isinstance(body, dict):
        return None
    try:
        created = datetime.fromisoformat(str(body["created_at"]))
        updated = datetime.fromisoformat(str(body["updated_at"]))
        return (updated - created).total_seconds() * 1000
    except (KeyError, TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------


def image_upload(ctx: RunContext, index: int) -> dict[str, tuple[str, bytes, str]]:
    """Build the multipart `file` field for request `index`.

    Called by both request functions; cycles through the synthetic images and
    always sends `image/jpeg`, a type both `POST /v1/jobs` and
    `POST /v1/predict` accept.
    """
    number = index % len(ctx.images)
    return {"file": (f"load-{number:02d}.jpg", ctx.images[number], "image/jpeg")}


async def poll_job(
    client: httpx.AsyncClient,
    job_id: str,
    *,
    poll_interval: float,
    poll_timeout: float,
    clock: Clock,
    sleep: Sleep,
    request_timeout: float | None = None,
    pacer: RatePacer | None = None,
) -> PollResult:
    """Poll `GET /v1/jobs/{job_id}` until the job is COMPLETED or FAILED, or the poll timeout passes.

    Called by `run_job_request` right after a 202. The first poll is sent at
    once, then one every `poll_interval` seconds; the status route is not
    rate-limited by the API, so `pacer` (shared by all jobs, at most
    `MAX_POLLS_PER_SECOND`) is awaited before every request. Each GET gets a
    timeout of at most the time left until the deadline (and at most
    `request_timeout`), so a slow status request cannot run past the poll
    deadline; if no time is left, no request is sent. A non-200 answer, an
    unreadable body, an unknown status or a transport error (including such
    a timeout) counts as a poll error and polling continues. When
    `poll_timeout` seconds have passed since polling began without a final
    state, the outcome is `poll_timeout`. Returns the outcome, the last known
    job status, the poll and poll-error counts and the final body.
    """
    deadline = clock() + poll_timeout
    polls = 0
    poll_errors = 0
    last_status = ""
    last_error = ""
    while True:
        if pacer is not None:
            await pacer.wait()
        remaining = deadline - clock()
        if remaining <= 0:
            error = f"not finished within {poll_timeout:g} s"
            if last_error:
                error = f"{error}; last poll error: {last_error}"
            return PollResult(POLL_TIMEOUT, last_status, polls, poll_errors, None, error)
        get_timeout = remaining if request_timeout is None else min(request_timeout, remaining)
        polls += 1
        try:
            response = await client.get(f"/v1/jobs/{job_id}", timeout=httpx.Timeout(get_timeout))
        except httpx.HTTPError as exc:
            poll_errors += 1
            last_error = f"poll {type(exc).__name__}"
        else:
            if response.status_code != 200:
                poll_errors += 1
                last_error = f"poll HTTP {response.status_code}"
            else:
                try:
                    body = response.json()
                except ValueError:
                    body = None
                status = body.get("status") if isinstance(body, dict) else None
                if status in TERMINAL_JOB_STATES:
                    outcome = OK if status == "COMPLETED" else JOB_FAILED
                    error = "" if outcome == OK else str(body.get("error") or "job FAILED")
                    return PollResult(outcome, status, polls, poll_errors, body, error)
                if status in KNOWN_JOB_STATES:
                    last_status = status
                else:
                    poll_errors += 1
                    last_error = "poll returned an unreadable job status"
        wait = min(poll_interval, deadline - clock())
        if wait > 0:
            await sleep(wait)


async def run_predict_request(ctx: RunContext, index: int, phase: str, scheduled: float | None) -> RequestRecord:
    """Send one `POST /v1/predict` and record its outcome and latency.

    Called by `tracked_request`. Success is HTTP 200; any other status is
    classified (429, 5xx, other) and an exception becomes a timeout or
    transport error. The client latency is the POST's round trip.
    """
    start = ctx.clock()
    status_code = None
    error = ""
    try:
        response = await ctx.client.post("/v1/predict", files=image_upload(ctx, index))
    except httpx.HTTPError as exc:
        outcome = classify_exception(exc)
        error = type(exc).__name__
    else:
        status_code = response.status_code
        outcome = OK if status_code == 200 else classify_http_status(status_code)
        if outcome != OK:
            error = f"HTTP {status_code}"
    end = ctx.clock()
    return RequestRecord(
        index=index, phase=phase, mode="predict", outcome=outcome,
        start_offset_s=start - ctx.run_start, end_offset_s=end - ctx.run_start,
        scheduled_offset_s=scheduled, http_status=status_code,
        client_latency_ms=(end - start) * 1000, error=error,
    )


async def run_job_request(ctx: RunContext, index: int, phase: str, scheduled: float | None) -> RequestRecord:
    """Submit one job with `POST /v1/jobs`, poll it to the end and record the result.

    Called by `tracked_request`. A 202 must carry a valid UUID `job_id`
    (otherwise `bad_response`); the job is then polled with `poll_job`. The
    submit latency is the POST's round trip, the client latency runs from
    the start of the POST to the poll that saw the final state, and the
    server latency comes from `parse_server_latency_ms`. A failed POST is
    classified like in predict mode and is never polled.
    """
    args = ctx.args
    start = ctx.clock()

    def record(outcome: str, end: float, **extra: Any) -> RequestRecord:
        """Build this request's record with the shared fields filled in.

        Local helper of `run_job_request`; `extra` carries the fields known
        at the point where the request ended.
        """
        return RequestRecord(
            index=index, phase=phase, mode="jobs", outcome=outcome,
            start_offset_s=start - ctx.run_start, end_offset_s=end - ctx.run_start,
            scheduled_offset_s=scheduled, **extra,
        )

    try:
        response = await ctx.client.post("/v1/jobs", files=image_upload(ctx, index))
    except httpx.HTTPError as exc:
        end = ctx.clock()
        return record(classify_exception(exc), end, client_latency_ms=(end - start) * 1000,
                      error=type(exc).__name__)
    accepted = ctx.clock()
    submit_ms = (accepted - start) * 1000
    if response.status_code != 202:
        return record(classify_http_status(response.status_code), accepted,
                      http_status=response.status_code, client_latency_ms=submit_ms,
                      submit_latency_ms=submit_ms, error=f"HTTP {response.status_code}")
    try:
        job_id = str(uuid.UUID(str(response.json()["job_id"])))
    except (ValueError, KeyError, TypeError):
        return record(BAD_RESPONSE, accepted, http_status=202, client_latency_ms=submit_ms,
                      submit_latency_ms=submit_ms, error="202 without a valid job_id")

    poll = await poll_job(ctx.client, job_id, poll_interval=args.poll_interval,
                          poll_timeout=args.poll_timeout, clock=ctx.clock, sleep=ctx.sleep,
                          request_timeout=args.request_timeout, pacer=ctx.poll_pacer)
    end = ctx.clock()
    return record(
        poll.outcome, end, accepted_offset_s=accepted - ctx.run_start, http_status=202,
        client_latency_ms=(end - start) * 1000, submit_latency_ms=submit_ms,
        server_latency_ms=parse_server_latency_ms(poll.body), job_id=job_id,
        job_status=poll.job_status, polls=poll.polls, poll_errors=poll.poll_errors, error=poll.error,
    )


async def tracked_request(ctx: RunContext, index: int, phase: str, scheduled: float | None) -> RequestRecord:
    """Run one request of the configured mode while keeping the in-flight count.

    Called by both load models. The caller has already counted this request
    in `ctx.in_flight` (so the open loop's cap check never races with task
    start-up); this coroutine releases it when the request ends, whatever the
    outcome. A finished request's record is added to `ctx.records` at once.
    An unexpected exception (anything the request coroutines do not turn
    into an outcome, i.e. a bug) is remembered in `ctx.failure`, so the open
    loop can stop at its next arrival, and is then re-raised. A cancelled
    request adds no record.
    """
    try:
        if ctx.args.mode == "jobs":
            record = await run_job_request(ctx, index, phase, scheduled)
        else:
            record = await run_predict_request(ctx, index, phase, scheduled)
    except Exception as exc:
        if ctx.failure is None:
            ctx.failure = exc
        raise
    finally:
        ctx.in_flight -= 1
    ctx.records.append(record)
    return record


def claim_slot(ctx: RunContext) -> None:
    """Count one more request in flight and remember the highest count seen.

    Called by both load models just before a request starts; paired with the
    decrement in `tracked_request`.
    """
    ctx.in_flight += 1
    ctx.max_in_flight_seen = max(ctx.max_in_flight_seen, ctx.in_flight)


async def stop_tasks(ctx: RunContext, tasks: list[asyncio.Task]) -> None:
    """Cancel every unfinished task of a run that is stopping early and wait until all have ended.

    Called by both load models when they leave because of an interruption
    or an exception. The number of requests still running is kept in
    `ctx.unfinished_at_stop` before anything is cancelled, for the
    interruption evidence. Waiting for the cancelled tasks (and collecting
    the exceptions of the ones that failed) means no request is still using
    the HTTP client when `run_main` closes it, and no "exception was never
    retrieved" warning is left behind.
    """
    ctx.unfinished_at_stop = max(ctx.unfinished_at_stop, ctx.in_flight)
    for task in tasks:
        if not task.done():
            task.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)


# ---------------------------------------------------------------------------
# Load models
# ---------------------------------------------------------------------------


async def run_open_loop(ctx: RunContext) -> list[RequestRecord]:
    """Start requests on the fixed `--rate` schedule and wait for all of them.

    Called by `run_load`. Each arrival waits for its scheduled time (a late
    start still starts, and its lag is visible in the record), takes its
    phase from the scheduled time, and is dropped as `dropped_in_flight_cap`
    if `--max-in-flight` requests are already running. Returns all records,
    dropped ones included, in arrival order. If a request failed with an
    unexpected exception, no further arrival starts and that exception is
    raised; on any early exit (that, cancellation or Ctrl+C) the running
    requests are cancelled and awaited by `stop_tasks` first.
    """
    args = ctx.args
    tasks: list[asyncio.Task] = []
    try:
        for index, offset in enumerate(arrival_offsets(args.rate, args.warmup + args.duration)):
            delay = ctx.run_start + offset - ctx.clock()
            if delay > 0:
                await ctx.sleep(delay)
            if ctx.failure is not None:
                raise ctx.failure
            phase = phase_for_offset(offset, args.warmup)
            if ctx.in_flight >= args.max_in_flight:
                now = ctx.clock() - ctx.run_start
                ctx.records.append(RequestRecord(
                    index=index, phase=phase, mode=args.mode, outcome=DROPPED, start_offset_s=now,
                    end_offset_s=now, scheduled_offset_s=offset,
                    error=f"{args.max_in_flight} requests already in flight",
                ))
                continue
            claim_slot(ctx)
            tasks.append(asyncio.create_task(tracked_request(ctx, index, phase, offset)))
        await asyncio.gather(*tasks)
    except BaseException:
        await stop_tasks(ctx, tasks)
        raise
    return sorted(ctx.records, key=lambda r: r.index)


class RatePacer:
    """Keeps events (request starts or polls) at least `1 / rate` seconds apart across all callers.

    Used twice by `run_load`: for the closed loop's request starts (at most
    `MAX_RATE_PER_SECOND`, so even a closed loop against an API that answers
    instantly, for example with fast errors, cannot exceed it) and for the
    status requests of all jobs together (at most `MAX_POLLS_PER_SECOND`).
    """

    def __init__(self, rate: float, clock: Clock, sleep: Sleep) -> None:
        """Store the minimum spacing and the clock/sleep functions to use.

        Called by `run_load`; `rate` is the maximum events per second.
        """
        self.spacing = 1.0 / rate
        self.clock = clock
        self.sleep = sleep
        self.next_slot = -math.inf

    def reserve(self) -> float:
        """Reserve the next free slot and return how long the caller must wait for it (0 if none).

        Called by `wait`; pure bookkeeping, so tests can check the spacing
        with a fixed clock. Slots are handed out in call order, each at least
        `spacing` after the previous one.
        """
        now = self.clock()
        slot = max(now, self.next_slot)
        self.next_slot = slot + self.spacing
        return slot - now

    async def wait(self) -> None:
        """Wait until this caller's reserved slot.

        Called before every paced event. The slot is reserved before
        sleeping, so concurrent callers queue up behind each other instead of
        going together.
        """
        delay = self.reserve()
        if delay > 0:
            await self.sleep(delay)


async def run_closed_loop(ctx: RunContext) -> list[RequestRecord]:
    """Run `--concurrency` clients that each send requests back to back until the run ends.

    Called by `run_load`. A client stops starting new requests once
    warm-up plus duration has passed; its last request may finish later. The
    phase comes from the actual start time. Returns every client's records,
    ordered by request index. If one client fails with an unexpected
    exception, or the run is cancelled, the other clients are cancelled and
    awaited by `stop_tasks` before the exception is raised.
    """
    args = ctx.args
    total = args.warmup + args.duration
    pacer = RatePacer(MAX_RATE_PER_SECOND, ctx.clock, ctx.sleep)
    counter = itertools.count()

    async def client_loop() -> None:
        """Send requests one after another for one closed-loop client.

        Local helper of `run_closed_loop`; each finished request's record is
        collected in `ctx.records` by `tracked_request`.
        """
        while True:
            await pacer.wait()
            offset = ctx.clock() - ctx.run_start
            if offset >= total:
                return
            claim_slot(ctx)
            await tracked_request(ctx, next(counter), phase_for_offset(offset, args.warmup), None)

    tasks = [asyncio.create_task(client_loop()) for _ in range(args.concurrency)]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        await stop_tasks(ctx, tasks)
        raise
    return sorted(ctx.records, key=lambda r: r.index)


async def run_load(
    client: httpx.AsyncClient,
    args: argparse.Namespace,
    images: list[bytes],
    clock: Clock = time.perf_counter,
    sleep: Sleep = asyncio.sleep,
) -> tuple[list[RequestRecord], int]:
    """Run the configured load against `client` and return the records and the highest in-flight count.

    Tests call it with an `httpx.MockTransport` client or a fake clock;
    `run_main` uses `new_run_context` and `execute_load` directly, so that
    it keeps the context (and the finished records) if the run is
    interrupted. The default clock is `time.perf_counter`, a monotonic
    high-resolution clock on every platform (`time.monotonic` ticks in
    15.6 ms steps on Windows with Python 3.11, which would round every
    latency); every offset and latency in the records comes from this clock.
    """
    ctx = new_run_context(client, args, images, clock, sleep)
    records = await execute_load(ctx)
    return records, ctx.max_in_flight_seen


def new_run_context(
    client: httpx.AsyncClient,
    args: argparse.Namespace,
    images: list[bytes],
    clock: Clock = time.perf_counter,
    sleep: Sleep = asyncio.sleep,
) -> RunContext:
    """Create the shared state of one run, starting its clock now.

    Called by `run_load` and `run_main` just before the load starts. Creates
    the poll pacer shared by all jobs (at most `MAX_POLLS_PER_SECOND`).
    """
    return RunContext(client=client, args=args, images=images, clock=clock, sleep=sleep, run_start=clock(),
                      poll_pacer=RatePacer(MAX_POLLS_PER_SECOND, clock, sleep))


async def execute_load(ctx: RunContext) -> list[RequestRecord]:
    """Run the open loop (`--rate`) or the closed loop (`--concurrency`) and return the records.

    Called by `run_load` and `run_main`. On an early exit the exception
    propagates after the load model has cancelled its unfinished requests;
    the records that had finished stay in `ctx.records`.
    """
    if ctx.args.rate is not None:
        return await run_open_loop(ctx)
    return await run_closed_loop(ctx)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def backlog_events(records: list[RequestRecord], mode: str) -> list[tuple[float, int]]:
    """Return (offset, +1/-1) events for the submitted-minus-finished backlog.

    Called by `backlog_report`. Jobs mode: a job enters the backlog when its
    202 arrives and leaves when a poll sees it COMPLETED or FAILED; a job
    that hit the poll timeout never leaves, and a rejected submission never
    enters. Predict mode: a request is in the backlog while it is in flight.
    Dropped arrivals never enter.
    """
    events: list[tuple[float, int]] = []
    for r in records:
        if r.outcome == DROPPED:
            continue
        if mode == "jobs":
            if r.accepted_offset_s is None:
                continue
            events.append((r.accepted_offset_s, 1))
            if r.outcome in (OK, JOB_FAILED):
                events.append((r.end_offset_s, -1))
        else:
            events.append((r.start_offset_s, 1))
            events.append((r.end_offset_s, -1))
    return events


def backlog_report(
    records: list[RequestRecord], mode: str, window_start: float, window_end: float, tolerance: float,
    *, closed_loop: bool = False,
) -> dict[str, Any]:
    """Sample the backlog through the measured window and decide whether it stayed bounded.

    Called by `build_summary`. The backlog is sampled every second (or a
    third of the window if that is shorter) from the start to the end of the
    window. "Growth" is the mean of the last third of the samples minus the
    mean of the first third; the allowed growth is
    `max(tolerance, 10 % of the first-third mean)`, so it scales with the
    level of the backlog. `bounded` is:

    - None for a closed loop: its backlog can never exceed the concurrency,
      so the verdict would carry no information;
    - False if a measured arrival was dropped at the in-flight cap;
    - None with fewer than `MIN_BACKLOG_SAMPLES` samples (a window under
      about 5 s), which is too short to judge growth;
    - otherwise True when the growth is within the allowed growth.

    The first third only reflects the steady state if the warm-up was at
    least as long as the request latency (see the module docstring).
    Returns the samples, their maximum, the growth, the allowed growth and
    the verdict with its reason.
    """
    events = sorted(backlog_events(records, mode))
    duration = window_end - window_start
    step = min(1.0, duration / 3)
    count = int(round(duration / step, 9)) + 1
    times = [min(window_start + k * step, window_end) for k in range(count)]
    samples = []
    level = 0
    position = 0
    for t in times:  # one pass: events and sample times are both ascending
        while position < len(events) and events[position][0] <= t:
            level += events[position][1]
            position += 1
        samples.append(level)
    third = max(1, len(samples) // 3)
    first_mean = statistics.fmean(samples[:third])
    last_mean = statistics.fmean(samples[-third:])
    growth = last_mean - first_mean
    allowed = max(tolerance, BACKLOG_RELATIVE_TOLERANCE * first_mean)
    dropped = sum(1 for r in records if r.outcome == DROPPED and r.phase == MEASURED)
    bounded: bool | None
    if closed_loop:
        bounded, reason = None, "not applicable: a closed loop's backlog is bounded by its concurrency"
    elif dropped:
        bounded, reason = False, f"{dropped} measured arrival(s) dropped at the in-flight cap"
    elif len(samples) < MIN_BACKLOG_SAMPLES:
        bounded, reason = None, (f"insufficient samples ({len(samples)} < {MIN_BACKLOG_SAMPLES}); "
                                 "use a measured window of at least 5 s")
    elif growth > allowed:
        bounded, reason = False, f"backlog grew by {growth:.2f} (> allowed {allowed:.2f})"
    else:
        bounded, reason = True, f"growth {growth:.2f} <= allowed {allowed:.2f}"
    return {
        "sample_interval_s": step,
        "samples": samples,
        "max": max(samples),
        "first_third_mean": first_mean,
        "last_third_mean": last_mean,
        "growth": growth,
        "tolerance": tolerance,
        "allowed_growth": allowed,
        "dropped_measured_arrivals": dropped,
        "bounded": bounded,
        "reason": reason,
    }


def generator_report(records: list[RequestRecord], rate: float | None) -> dict[str, Any]:
    """Describe how closely the open loop kept to its schedule.

    Called by `build_summary`. The start lag of a request is its actual start
    minus its scheduled start (dropped arrivals excluded). The generator is
    flagged as saturated when the p99 lag exceeds half the arrival spacing or
    `GENERATOR_LAG_LIMIT_SECONDS`, whichever is smaller: then the requests did
    not arrive at the intended rate and the run should be repeated at a lower
    rate or on a less busy machine. For a closed loop (`rate` None) there is
    no schedule, so every value is None.
    """
    lags = [r.start_offset_s - r.scheduled_offset_s for r in records
            if r.scheduled_offset_s is not None and r.outcome != DROPPED]
    if rate is None or not lags:
        return {"max_start_lag_s": None, "p99_start_lag_s": None, "saturation_threshold_s": None,
                "generator_saturated": None}
    threshold = min(0.5 / rate, GENERATOR_LAG_LIMIT_SECONDS)
    p99 = percentile_nearest_rank(lags, 99)
    return {"max_start_lag_s": max(lags), "p99_start_lag_s": p99, "saturation_threshold_s": threshold,
            "generator_saturated": p99 > threshold}


def polling_report(records: list[RequestRecord]) -> dict[str, Any]:
    """Total the status requests of a jobs-mode run.

    Called by `build_summary`. The poll rate is the total number of status
    requests divided by the time from the first request start to the last
    request end, so it can be compared with `MAX_POLLS_PER_SECOND`.
    """
    polls = sum(r.polls for r in records)
    starts = [r.start_offset_s for r in records]
    span = (max(r.end_offset_s for r in records) - min(starts)) if records else 0.0
    return {
        "polls_total": polls,
        "poll_errors_total": sum(r.poll_errors for r in records),
        "poll_rate_per_s": polls / span if span > 0 else None,
        "max_polls_per_s": MAX_POLLS_PER_SECOND,
        "definition": "status requests of all jobs divided by the time from the first request start "
                      "to the last request end",
    }


def build_summary(
    records: list[RequestRecord], args: argparse.Namespace, *, started_at_utc: str, max_in_flight_seen: int,
) -> dict[str, Any]:
    """Turn the request records into the JSON summary.

    Called by `run_main` after the load. Only requests that started in the
    measured window count towards outcomes, error rate and latencies; the
    latencies are those of the successful ones, including those that
    finished after the window. Throughput counts successful requests (any
    phase) that finished inside the window, divided by the window length;
    the offered rate counts every measured arrival, dropped ones included.
    Timeouts are request timeouts plus poll timeouts.
    """
    window_start = args.warmup
    window_end = args.warmup + args.duration
    measured = [r for r in records if r.phase == MEASURED]
    counts = Counter(r.outcome for r in measured)
    succeeded = [r for r in measured if r.outcome == OK]
    errors = len(measured) - len(succeeded)
    error_rate = errors / len(measured) if measured else None
    completed_in_window = sum(
        1 for r in records if r.outcome == OK and window_start <= r.end_offset_s <= window_end
    )
    finished_after = sum(1 for r in measured if r.outcome != DROPPED and r.end_offset_s > window_end)
    if error_rate is None:
        exceeded, verdict = True, "no request started in the measured window"
    elif error_rate > args.max_error_rate:
        exceeded, verdict = True, f"error rate {error_rate:.4f} > {args.max_error_rate:g}"
    else:
        exceeded, verdict = False, f"error rate {error_rate:.4f} <= {args.max_error_rate:g}"
    summary: dict[str, Any] = {
        "started_at_utc": started_at_utc,
        "config": {
            "mode": args.mode,
            "load_model": "open" if args.rate is not None else "closed",
            "rate_per_s": args.rate,
            "concurrency": args.concurrency,
            "warmup_s": args.warmup,
            "duration_s": args.duration,
            "max_in_flight": args.max_in_flight,
            "request_timeout_s": args.request_timeout,
            "poll_interval_s": args.poll_interval if args.mode == "jobs" else None,
            "poll_timeout_s": args.poll_timeout if args.mode == "jobs" else None,
            "images": args.images,
            "image_size": f"{args.image_size[0]}x{args.image_size[1]}",
            "seed": args.seed,
            "base_url": args.base_url,
            "max_error_rate": args.max_error_rate,
        },
        "requests": {
            "total": len(records),
            "warmup": len(records) - len(measured),
            "measured": len(measured),
            "succeeded": len(succeeded),
            "max_in_flight_seen": max_in_flight_seen,
        },
        "outcomes": {name: counts.get(name, 0) for name in OUTCOMES},
        "errors": {
            "total": errors,
            "rate": error_rate,
            "http_429": counts.get(HTTP_429, 0),
            "http_5xx": counts.get(HTTP_5XX, 0),
            "timeouts": counts.get(REQUEST_TIMEOUT, 0) + counts.get(POLL_TIMEOUT, 0),
            "request_timeouts": counts.get(REQUEST_TIMEOUT, 0),
            "poll_timeouts": counts.get(POLL_TIMEOUT, 0),
            "failed_jobs": counts.get(JOB_FAILED, 0),
            "other": sum(counts.get(name, 0) for name in (HTTP_OTHER, TRANSPORT_ERROR, BAD_RESPONSE, DROPPED)),
        },
        "throughput": {
            "offered_per_s": len(measured) / args.duration,
            "completed_in_window": completed_in_window,
            "completed_per_s": completed_in_window / args.duration,
            "measured_finished_after_window": finished_after,
            "definition": "completed_per_s = successful requests of any phase whose end falls inside the "
                          "measured window, divided by the window length; offered_per_s = requests that "
                          "started in the window (dropped arrivals included) divided by the window length; "
                          "measured requests that finished after the window count in the latencies, "
                          "not in completed_per_s",
        },
        "client_latency": latency_stats([r.client_latency_ms for r in succeeded if r.client_latency_ms is not None]),
        "backlog": backlog_report(records, args.mode, window_start, window_end, args.backlog_growth_tolerance,
                                  closed_loop=args.rate is None),
        "generator": generator_report(records, args.rate),
        "threshold_exceeded": exceeded,
        "verdict": verdict,
    }
    if args.mode == "jobs":
        summary["submit_latency"] = latency_stats(
            [r.submit_latency_ms for r in succeeded if r.submit_latency_ms is not None])
        summary["server_latency"] = latency_stats(
            [r.server_latency_ms for r in succeeded if r.server_latency_ms is not None])
        summary["polling"] = polling_report(records)
    return summary


def interrupted_summary(
    records: list[RequestRecord], args: argparse.Namespace, exc: BaseException, *,
    stage: str, started_at_utc: str, ctx: RunContext | None,
) -> dict[str, Any]:
    """Build the evidence summary of a run that was interrupted or failed.

    Called by `run_main` when Ctrl+C, a cancellation or an unexpected
    exception ends the run early. The figures come from `build_summary` over
    the requests that had finished; the summary is marked
    `"interrupted": true`, can never pass (`threshold_exceeded` is true), and
    its `interruption` block says why, at which stage, after how long, and
    how many unfinished requests were cancelled. If the figures themselves
    cannot be computed, the summary still records the interruption and the
    error that prevented the figures.
    """
    cancelled = isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt))
    reason = ("interrupted (Ctrl+C or cancellation)" if cancelled
              else f"unexpected {type(exc).__name__}: {exc}")
    try:
        summary = build_summary(records, args, started_at_utc=started_at_utc,
                                max_in_flight_seen=ctx.max_in_flight_seen if ctx else 0)
    except Exception as summary_exc:
        summary = {"requests": {"total": len(records)},
                   "summary_error": f"{type(summary_exc).__name__}: {summary_exc}"}
    summary.update({
        "interrupted": True,
        "threshold_exceeded": True,
        "verdict": f"run did not finish: {reason}",
        "interruption": {
            "kind": "cancelled" if cancelled else "exception",
            "reason": reason,
            "exception_type": type(exc).__name__,
            "stage": stage,
            "elapsed_s": (ctx.clock() - ctx.run_start) if ctx else 0.0,
            "planned_s": args.warmup + args.duration,
            "records_saved": len(records),
            "unfinished_requests_cancelled": ctx.unfinished_at_stop if ctx else 0,
            "note": "partial run: only requests that finished before the interruption are included, and "
                    "the rates still divide by the full planned window, so these are not benchmark results",
        },
    })
    return summary


def write_text_atomic(path: Path, text: str, *, newline: str | None) -> None:
    """Write `text` to `path` through a temporary file in the same folder, then rename it into place.

    Called by `write_csv` and `write_json`. If writing fails, the temporary
    file is removed and an existing `path` is left unchanged, so a reader
    never sees a half-written file. `newline` is passed to `open` ("" keeps
    the CSV's own line endings; None uses the platform's).
    """
    handle, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline=newline) as stream:
            stream.write(text)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write_csv(records: list[RequestRecord], path: Path) -> None:
    """Write one CSV row per request, with the `RequestRecord` fields as columns.

    Called by `write_outputs` when `--csv` is given. Empty values are left
    blank. The rows are rendered in memory first (at most about 15,000 rows
    within the hard limits) and written with `write_text_atomic`.
    """
    names = [f.name for f in fields(RequestRecord)]
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=names)
    writer.writeheader()
    for record in records:
        writer.writerow({k: ("" if v is None else v) for k, v in asdict(record).items()})
    write_text_atomic(path, buffer.getvalue(), newline="")


def write_json(summary: dict[str, Any], path: Path) -> None:
    """Write the summary as indented JSON with `write_text_atomic`.

    Called by `write_outputs` when `--json` is given.
    """
    write_text_atomic(path, json.dumps(summary, indent=2), newline=None)


def write_outputs(args: argparse.Namespace, records: list[RequestRecord], summary: dict[str, Any]) -> list[str]:
    """Write the CSV and then the JSON, each independently, and return the write errors.

    Called by `run_main` after a finished run and when saving the evidence
    of an interrupted one. The CSV goes first so that a CSV failure can be
    recorded in the JSON (`output_errors`); a failure of one file never
    stops the other from being written. Each written file and each error
    is printed.
    """
    errors: list[str] = []
    if args.csv:
        try:
            write_csv(records, args.csv)
        except Exception as exc:
            errors.append(f"CSV {args.csv}: {type(exc).__name__}: {exc}")
        else:
            print(f"Per-request rows written to {args.csv}")
    summary["output_errors"] = list(errors)
    if args.json:
        try:
            write_json(summary, args.json)
        except Exception as exc:
            errors.append(f"JSON {args.json}: {type(exc).__name__}: {exc}")
        else:
            print(f"Summary written to {args.json}")
    for error in errors:
        print(f"Output not written: {error}", file=sys.stderr)
    return errors


def prepare_outputs(args: argparse.Namespace) -> str | None:
    """Check the `--csv` and `--json` paths before any load is sent; return None or the problem.

    Called by `main` right after argument validation. The two paths must be
    different files and neither may be a directory. Missing parent folders
    are created, and a throw-away probe file proves that each folder can be
    written; the target files themselves are not created or touched.
    """
    outputs = [(flag, path) for flag, path in (("--csv", args.csv), ("--json", args.json)) if path is not None]
    if args.csv is not None and args.json is not None and args.csv.resolve() == args.json.resolve():
        return "--csv and --json must be different files"
    for flag, path in outputs:
        if path.is_dir():
            return f"{flag} {path} is a directory"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryFile(dir=path.parent):
                pass
        except OSError as exc:
            return f"{flag} {path}: the folder cannot be written ({type(exc).__name__}: {exc})"
    return None


def _fmt_ms(stats: dict[str, Any], key: str) -> str:
    """Format one latency statistic for the printed summary ("-" when missing).

    Called by `format_summary`.
    """
    value = stats.get(key)
    return "-" if value is None else f"{value:.1f}"


def format_summary(summary: dict[str, Any]) -> str:
    """Render the summary as a few readable lines for the terminal.

    Called by `run_main`; the JSON file holds the full detail.
    """
    cfg = summary["config"]
    load = (f"open loop {cfg['rate_per_s']:g} req/s" if cfg["load_model"] == "open"
            else f"closed loop, concurrency {cfg['concurrency']}")
    req, err, tp, backlog = summary["requests"], summary["errors"], summary["throughput"], summary["backlog"]
    lines = [
        f"Load test: {cfg['mode']} mode, {load}, warm-up {cfg['warmup_s']:g} s, "
        f"measured {cfg['duration_s']:g} s, {cfg['base_url']}",
        f"Measured requests {req['measured']}: {req['succeeded']} succeeded, {err['total']} errors "
        f"(429: {err['http_429']}, 5xx: {err['http_5xx']}, timeouts: {err['timeouts']}, "
        f"failed jobs: {err['failed_jobs']}, other: {err['other']})",
        f"Throughput: offered {tp['offered_per_s']:.2f}/s, completed {tp['completed_per_s']:.2f}/s in the window",
    ]
    for key, label in (("client_latency", "Client latency"), ("submit_latency", "Submit latency"),
                       ("server_latency", "Server latency")):
        if key in summary:
            stats = summary[key]
            lines.append(f"{label} ms (n={stats['count']}): p50 {_fmt_ms(stats, 'p50_ms')}, "
                         f"p95 {_fmt_ms(stats, 'p95_ms')}, p99 {_fmt_ms(stats, 'p99_ms')}")
    if "polling" in summary:
        polling = summary["polling"]
        rate = polling["poll_rate_per_s"]
        lines.append(f"Polling: {polling['polls_total']} status requests ({polling['poll_errors_total']} errors), "
                     f"{'-' if rate is None else f'{rate:.1f}'}/s (cap {polling['max_polls_per_s']:g}/s)")
    verdict = {True: "bounded", False: "NOT bounded", None: "no verdict"}[backlog["bounded"]]
    lines.append(f"Backlog: max {backlog['max']}, growth {backlog['growth']:.2f} ({verdict}: {backlog['reason']})")
    if summary["generator"]["generator_saturated"]:
        lines.append(f"WARNING: generator saturated (p99 start lag {summary['generator']['p99_start_lag_s']:.3f} s "
                     f"> {summary['generator']['saturation_threshold_s']:.3f} s); the offered rate was not met")
    lines.append(f"Result: {'FAIL' if summary['threshold_exceeded'] else 'PASS'} ({summary['verdict']})")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def parse_image_size(text: str) -> tuple[int, int]:
    """Parse "WIDTHxHEIGHT" into a (width, height) pair within 1..2048.

    Used by argparse for `--image-size`; raises `ArgumentTypeError` otherwise.
    """
    try:
        width, height = (int(part) for part in text.lower().split("x"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected WIDTHxHEIGHT, got {text!r}") from exc
    if not (1 <= width <= MAX_IMAGE_SIDE and 1 <= height <= MAX_IMAGE_SIDE):
        raise argparse.ArgumentTypeError(f"image sides must be between 1 and {MAX_IMAGE_SIDE}")
    return width, height


def is_loopback_host(host: str) -> bool:
    """Report whether `host` is "localhost" or a loopback IP address.

    Called by `parse_args` to refuse non-local targets unless
    `--allow-non-local` is given, so the generator is not pointed at another
    machine by accident.
    """
    if host.lower() == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and validate the command line, enforcing the hard limits.

    Called by `main`. Exactly one of `--rate` and `--concurrency` is
    required. Invalid values end the program through `parser.error` (exit
    code 2) before any request is sent.
    """
    parser = argparse.ArgumentParser(description="Bounded load test for the ML serving API.")
    parser.add_argument("--mode", choices=MODES, required=True)
    load = parser.add_mutually_exclusive_group(required=True)
    load.add_argument("--rate", type=float, help=f"open loop: request starts per second (max {MAX_RATE_PER_SECOND:g})")
    load.add_argument("--concurrency", type=int, help=f"closed loop: number of clients (max {MAX_IN_FLIGHT})")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--allow-non-local", action="store_true", help="allow a base URL that is not loopback")
    parser.add_argument("--warmup", type=float, default=DEFAULT_WARMUP_SECONDS, help="seconds, not measured")
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION_SECONDS, help="measured seconds")
    parser.add_argument("--max-in-flight", type=int, default=DEFAULT_MAX_IN_FLIGHT)
    parser.add_argument("--request-timeout", type=float, default=DEFAULT_REQUEST_TIMEOUT_SECONDS)
    parser.add_argument("--poll-interval", type=float, default=DEFAULT_POLL_INTERVAL_SECONDS)
    parser.add_argument("--poll-timeout", type=float, default=DEFAULT_POLL_TIMEOUT_SECONDS)
    parser.add_argument("--images", type=int, default=DEFAULT_IMAGES, help="distinct synthetic images to cycle through")
    parser.add_argument("--image-size", type=parse_image_size, default=DEFAULT_IMAGE_SIZE, help="WIDTHxHEIGHT")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-error-rate", type=float, default=0.0, help="fraction 0..1; above it the exit code is 1")
    parser.add_argument("--backlog-growth-tolerance", type=float, default=DEFAULT_BACKLOG_GROWTH_TOLERANCE)
    parser.add_argument("--csv", type=Path, help="write one row per request")
    parser.add_argument("--json", type=Path, help="write the summary")
    args = parser.parse_args(argv)
    numbers = (args.warmup, args.duration, args.request_timeout, args.poll_interval, args.poll_timeout,
               args.max_error_rate, args.backlog_growth_tolerance) + ((args.rate,) if args.rate is not None else ())
    if not all(math.isfinite(v) for v in numbers):
        parser.error("numeric arguments must be finite")
    if args.rate is not None and not 0 < args.rate <= MAX_RATE_PER_SECOND:
        parser.error(f"--rate must be greater than 0 and at most {MAX_RATE_PER_SECOND:g}")
    if not 1 <= args.max_in_flight <= MAX_IN_FLIGHT:
        parser.error(f"--max-in-flight must be between 1 and {MAX_IN_FLIGHT}")
    if args.concurrency is not None and not 1 <= args.concurrency <= args.max_in_flight:
        parser.error(f"--concurrency must be between 1 and --max-in-flight ({args.max_in_flight})")
    if not 0 < args.duration:
        parser.error("--duration must be greater than 0")
    if not 0 <= args.warmup <= MAX_WARMUP_SECONDS:
        parser.error(f"--warmup must be between 0 and {MAX_WARMUP_SECONDS:g}")
    if args.warmup + args.duration > MAX_TOTAL_SECONDS:
        parser.error(f"--warmup plus --duration must be at most {MAX_TOTAL_SECONDS:g} seconds")
    if not 0 < args.request_timeout <= MAX_REQUEST_TIMEOUT_SECONDS:
        parser.error(f"--request-timeout must be greater than 0 and at most {MAX_REQUEST_TIMEOUT_SECONDS:g}")
    if not 0 < args.poll_timeout <= MAX_POLL_TIMEOUT_SECONDS:
        parser.error(f"--poll-timeout must be greater than 0 and at most {MAX_POLL_TIMEOUT_SECONDS:g}")
    if not MIN_POLL_INTERVAL_SECONDS <= args.poll_interval <= MAX_POLL_INTERVAL_SECONDS:
        parser.error(f"--poll-interval must be between {MIN_POLL_INTERVAL_SECONDS:g} and {MAX_POLL_INTERVAL_SECONDS:g}")
    if not 1 <= args.images <= MAX_IMAGES:
        parser.error(f"--images must be between 1 and {MAX_IMAGES}")
    if not 0 <= args.max_error_rate <= 1:
        parser.error("--max-error-rate must be between 0 and 1")
    if args.backlog_growth_tolerance < 0:
        parser.error("--backlog-growth-tolerance must be zero or more")
    url = urlsplit(args.base_url)
    if url.scheme not in ("http", "https") or not url.hostname or url.query or url.fragment:
        parser.error("--base-url must be an http(s) URL with a host and no query or fragment")
    if not args.allow_non_local and not is_loopback_host(url.hostname):
        parser.error("--base-url is not a loopback address; add --allow-non-local to load another host")
    return args


async def check_health(client: httpx.AsyncClient) -> str | None:
    """Return None if `GET /health` answers 200, else a short reason.

    Called by `run_main` before any load is sent, so an unreachable or
    unhealthy API ends the run with exit code 2 instead of producing a page
    of connection errors.
    """
    try:
        response = await client.get("/health")
    except httpx.HTTPError as exc:
        return f"GET /health failed: {type(exc).__name__}"
    if response.status_code != 200:
        return f"GET /health answered HTTP {response.status_code}"
    return None


async def run_main(
    args: argparse.Namespace, images: list[bytes], transport: httpx.AsyncBaseTransport | None = None,
) -> int:
    """Check the API, run the load, write the outputs and return the exit code.

    Called by `main`. Tests pass an `httpx.MockTransport` as `transport`; in
    normal use it is None and `httpx` opens real connections. The connection
    pool is limited to `--max-in-flight` connections.

    If the health check or the load is interrupted (Ctrl+C or cancellation)
    or fails with an unexpected exception, the finished requests and an
    `interrupted_summary` are written first and the exception is then
    re-raised, so an interrupted run can never look successful. By then the
    load model has cancelled and awaited its unfinished requests, and
    leaving the `async with` block closes the HTTP connections. Returns 3
    instead of 0 or 1 when a finished run's CSV or JSON could not be
    written.
    """
    limits = httpx.Limits(max_connections=args.max_in_flight, max_keepalive_connections=args.max_in_flight)
    timeout = httpx.Timeout(args.request_timeout)
    ctx: RunContext | None = None
    stage = "health_check"
    started_at = ""
    async with httpx.AsyncClient(base_url=args.base_url, timeout=timeout, limits=limits,
                                 transport=transport, follow_redirects=False) as client:
        try:
            problem = await check_health(client)
            if problem:
                print(f"API not ready, no load sent: {problem}", file=sys.stderr)
                return 2
            started_at = datetime.now(timezone.utc).isoformat()
            stage = "load"
            ctx = new_run_context(client, args, images)
            records = await execute_load(ctx)
        except (Exception, asyncio.CancelledError, KeyboardInterrupt) as exc:
            partial = sorted(ctx.records, key=lambda r: r.index) if ctx else []
            summary = interrupted_summary(partial, args, exc, stage=stage, started_at_utc=started_at, ctx=ctx)
            print(f"Run did not finish ({summary['interruption']['reason']}); "
                  f"saving {len(partial)} finished request(s) as evidence", file=sys.stderr)
            write_outputs(args, partial, summary)
            raise
    summary = build_summary(records, args, started_at_utc=started_at, max_in_flight_seen=ctx.max_in_flight_seen)
    summary["interrupted"] = False
    print(format_summary(summary))
    if write_outputs(args, records, summary):
        return 3
    return 1 if summary["threshold_exceeded"] else 0


def main(argv: list[str] | None = None, transport: httpx.AsyncBaseTransport | None = None) -> int:
    """Run the load test from the command line and return its exit code.

    Called from `__main__` (and by tests with a mock transport). Parses the
    arguments, checks the output paths (exit code 2, before any load, if
    one cannot be written), generates the synthetic images, then runs
    `run_main` in a fresh event loop. On Ctrl+C, `asyncio.run` cancels
    `run_main`, which saves the partial evidence; the resulting
    `KeyboardInterrupt` becomes exit code 130. Other exceptions propagate.
    """
    args = parse_args(argv)
    problem = prepare_outputs(args)
    if problem:
        print(f"Output not writable, no load sent: {problem}", file=sys.stderr)
        return 2
    images = make_synthetic_images(args.images, args.image_size, args.seed)
    try:
        return asyncio.run(run_main(args, images, transport))
    except KeyboardInterrupt:
        print("Interrupted (Ctrl+C); the run did not finish", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
