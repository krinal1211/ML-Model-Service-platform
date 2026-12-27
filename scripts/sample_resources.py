"""Resource sampler for the M6 benchmarks: CPU and memory over time (M6c).

It samples, at a fixed interval (default 2 s), two kinds of targets that are
named explicitly on the command line:

- Docker containers (`--container NAME_OR_ID`): one
  `docker stats --no-stream --no-trunc --format "{{json .}}" NAME...` call
  per sample for all containers together. It reads CPU %, memory usage,
  memory limit and memory %. This is read-only: the sampler never starts,
  stops or changes a container.
- Application processes (`--worker-metrics` / `--scheduler-metrics
  [LABEL=]URL`): the Prometheus `/metrics` endpoint of a gRPC inference
  worker (`METRICS_PORT`, 9100 in Compose) or a scheduler
  (`SCHEDULER_METRICS_PORT`, 9101). It reads `process_resident_memory_bytes`
  and `process_cpu_seconds_total`; the CPU % comes from the counter's change
  between two readings. prometheus_client exports these `process_*` metrics
  on Linux only, so on Windows the endpoint reports "missing_metrics".

Units: `cpu_percent` is a percentage of ONE CPU core (100 = one fully busy
core; a container or process using two cores shows 200). Docker's CPUPerc
uses the same scale. Memory is in bytes (MiB = 1,048,576 bytes in the console
summary). Docker memory is what `docker stats` reports for the container's
cgroup; the process memory is the resident set size of that one process.

Nothing is invented: a container that is missing, not running or reported
with unparsable values, or an endpoint that fails or lacks a metric, gives a
row with a status other than "ok" and empty values. The first reading of an
endpoint has no CPU % (there is no previous reading yet). After a counter
reset (the process restarted) the row has status "reset" and no CPU %.

Stopping: `--duration` (required, at most 3600 s) bounds every run. The
sampler stops earlier when the `--stop-file` appears (it is checked every
0.25 s and must not exist at start) or on SIGTERM (POSIX). Both give a normal
finish. Ctrl+C saves the partial evidence and exits 130. In a non-interactive
shell, background jobs ignore SIGINT, so M6d should stop the sampler with the
stop file (or SIGTERM), not with Ctrl+C.

    python scripts/sample_resources.py --duration 600 --interval 2 \\
        --container ml-serving-inference-worker-1 \\
        --worker-metrics worker-1=http://127.0.0.1:9100/metrics \\
        --stop-file evidence/stop-sampler --csv evidence/resources.csv \\
        --json evidence/resources.json

The metrics URLs must be on loopback unless `--allow-non-local` is given (for
example a container's address on the Compose network).

Exit codes: 0 when every target gave at least one valid sample; 1 when a
target gave none; 2 for invalid arguments, unwritable output paths or a stop
file that already exists (nothing is sampled); 3 when sampling finished but
the CSV or JSON could not be written (takes priority over 0 and 1); 130 after
Ctrl+C, once the partial evidence is written. An unexpected exception is
re-raised after the partial evidence is written.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import platform
import re
import signal
import statistics
import sys
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    # Allow `python scripts/sample_resources.py` from the project root.
    sys.path.insert(0, str(SCRIPTS_DIR))

import httpx  # noqa: E402
from prometheus_client.parser import text_string_to_metric_families  # noqa: E402

import load_test as m6a  # noqa: E402  (M6a helpers: loopback check, safe output files)

# --- Settings and hard limits (argument validation refuses anything outside them) ---
DEFAULT_INTERVAL_S = 2.0
MIN_INTERVAL_S = 1.0  # docker stats --no-stream itself takes about 1-2 s
MAX_INTERVAL_S = 60.0
MAX_DURATION_S = 3600.0
DEFAULT_HTTP_TIMEOUT_S = 2.0
MAX_HTTP_TIMEOUT_S = 10.0
DEFAULT_DOCKER_TIMEOUT_S = 10.0
MAX_DOCKER_TIMEOUT_S = 30.0
MAX_CONTAINERS = 16
MAX_METRICS_TARGETS = 16
STOP_POLL_S = 0.25  # how often the stop file and the stop signal are checked while waiting
MAX_DETAIL_CHARS = 300
CONTAINER_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")  # also keeps "--options" out of argv
LABEL_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")

DOCKER_STATS_ARGS = ("stats", "--no-stream", "--no-trunc", "--format", "{{json .}}")
RSS_METRIC = "process_resident_memory_bytes"
CPU_METRIC = "process_cpu_seconds_total"
START_METRIC = "process_start_time_seconds"

DOCKER = "docker"
METRICS = "metrics"
CONTAINER = "container"
WORKER = "worker"
SCHEDULER = "scheduler"

# Row statuses. "ok" and "reset" are valid samples (memory is a real reading).
OK = "ok"
RESET = "reset"  # the process restarted: memory valid, no CPU % for this row
NOT_RUNNING = "not_running"  # docker stats lists the container but it is not running
MISSING_METRICS = "missing_metrics"  # the endpoint answered without a needed metric
INVALID = "invalid"  # unparsable or impossible values
ERROR = "error"  # the container or endpoint could not be read
VALID_STATUSES = frozenset({OK, RESET})

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_NOT_READY = 2
EXIT_OUTPUT_FAILED = 3
EXIT_INTERRUPTED = 130

_SIZE_UNITS = {
    "b": 1, "kib": 1024, "mib": 1024 ** 2, "gib": 1024 ** 3, "tib": 1024 ** 4,
    "kb": 1000, "mb": 1000 ** 2, "gb": 1000 ** 3, "tb": 1000 ** 4,
}
_SIZE_PATTERN = re.compile(r"^([0-9]+(?:\.[0-9]+)?)\s*([A-Za-z]*)$")

Clock = Callable[[], float]
Sleep = Callable[[float], Awaitable[None]]


@dataclass
class CommandResult:
    """The outcome of one external command run by `run_command`.

    `returncode` is None when the command could not be started or was killed
    after its timeout; `error` then says why. `stdout` and `stderr` are the
    decoded output (possibly partial after a timeout).
    """

    returncode: int | None
    stdout: str
    stderr: str
    error: str = ""


Runner = Callable[[list[str], float], Awaitable[CommandResult]]


@dataclass
class Sample:
    """One target's reading at one sampling tick; one CSV row and one entry of the JSON `samples`.

    Built by `docker_samples` and `metrics_sample`. `elapsed_s` is seconds
    since the sampler started (monotonic clock). Values are None (empty in
    the CSV) whenever `status` is not "ok"/"reset", and `cpu_percent` is
    None for an endpoint's first reading and after a reset. `detail` holds
    the error text or a note.
    """

    tick: int
    timestamp_utc: str
    elapsed_s: float
    source: str
    role: str
    target: str
    status: str
    cpu_percent: float | None = None
    memory_bytes: float | None = None
    memory_limit_bytes: float | None = None
    memory_percent: float | None = None
    cpu_seconds_total: float | None = None
    container_name: str = ""
    container_id: str = ""
    detail: str = ""


@dataclass
class MetricsTarget:
    """One worker or scheduler `/metrics` endpoint and its previous CPU reading.

    Built by `parse_args` from `--worker-metrics` / `--scheduler-metrics`.
    `previous` is (cpu_seconds_total, monotonic time, process start time)
    of the last reading with a CPU counter, used by `metrics_sample` for the
    CPU % of the next one. Each target keeps its own state, so workers and
    schedulers are never mixed.
    """

    role: str
    label: str
    url: str
    previous: tuple[float, float, float | None] | None = field(default=None, repr=False)


class SamplerInterrupted(Exception):
    """Carries the partial evidence of a sampler that stopped early to `main`.

    Raised by `run_sampler` from its handler for Ctrl+C, cancellation or an
    unexpected exception; the original exception is its `__cause__`.
    """

    def __init__(self, report: dict[str, Any], samples: list[Sample]) -> None:
        """Store the partial report and the samples collected so far."""
        super().__init__(report["interruption"]["reason"])
        self.report = report
        self.samples = samples


def _short(text: str) -> str:
    """Return `text` on one line, cut to `MAX_DETAIL_CHARS` characters, for the `detail` column."""
    return " ".join(text.split())[:MAX_DETAIL_CHARS]


def utc_now() -> str:
    """Return the current UTC time in ISO 8601, used for row and report timestamps."""
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Docker
# ---------------------------------------------------------------------------


def parse_percent(text: str) -> float | None:
    """Parse a docker stats percentage such as "12.34%"; return None for "--" (no value).

    Called by `docker_reading`. Raises `ValueError` for anything else that
    is not a finite, non-negative percentage.
    """
    text = text.strip()
    if text in ("--", ""):
        return None
    if not text.endswith("%"):
        raise ValueError(f"not a percentage: {text!r}")
    value = float(text[:-1])
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"impossible percentage: {text!r}")
    return value


def parse_size(text: str) -> float | None:
    """Convert a docker size such as "512.3MiB", "1.5GiB", "800kB" or "0B" to bytes; None for "--".

    Called by `parse_mem_usage`. Binary units (KiB, MiB, GiB, TiB) are
    powers of 1024 and decimal units (kB, MB, GB, TB) powers of 1000, as in
    Docker's own formatting. Raises `ValueError` for an unknown unit.
    """
    text = text.strip()
    if text in ("--", ""):
        return None
    match = _SIZE_PATTERN.match(text)
    if not match or match.group(2).lower() not in _SIZE_UNITS:
        raise ValueError(f"not a size: {text!r}")
    return float(match.group(1)) * _SIZE_UNITS[match.group(2).lower()]


def parse_mem_usage(text: str) -> tuple[float | None, float | None]:
    """Split docker's MemUsage ("used / limit") into bytes; raise `ValueError` if malformed.

    Called by `docker_reading`.
    """
    used, sep, limit = text.partition("/")
    if not sep:
        raise ValueError(f"not a memory usage: {text!r}")
    return parse_size(used), parse_size(limit)


def docker_reading(entry: dict[str, Any]) -> tuple[str, dict[str, float], str]:
    """Turn one docker stats JSON entry into (status, values, detail).

    Called by `docker_samples` for each requested container found in the
    output. A stopped container is listed with "--" or zero usage, zero
    limit and zero PIDs; that is reported as "not_running" with no values,
    never as 0 % CPU and 0 bytes.
    """
    try:
        cpu = parse_percent(str(entry["CPUPerc"]))
        used, limit = parse_mem_usage(str(entry["MemUsage"]))
        mem_percent = parse_percent(str(entry["MemPerc"]))
    except (KeyError, ValueError) as exc:
        return INVALID, {}, _short(f"unparsable docker stats entry: {exc}")
    if cpu is None or used is None or not limit or str(entry.get("PIDs", "")).strip() in ("0", "--"):
        return NOT_RUNNING, {}, "docker stats lists the container, but it is not running"
    return OK, {"cpu_percent": cpu, "memory_bytes": used, "memory_limit_bytes": limit,
                "memory_percent": mem_percent}, ""


def parse_docker_output(stdout: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse `docker stats --format "{{json .}}"` output: one JSON object per line.

    Called by `docker_samples`. Returns the entries and the problems with
    lines that are not JSON objects; blank lines are ignored.
    """
    entries, problems = [], []
    for line in stdout.splitlines():
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            problems.append(_short(f"not JSON: {line}"))
            continue
        if isinstance(entry, dict):
            entries.append(entry)
        else:
            problems.append(_short(f"not a JSON object: {line}"))
    return entries, problems


def find_entry(entries: list[dict[str, Any]], requested: str) -> dict[str, Any] | None:
    """Return the docker stats entry for a requested container name or ID (prefix), or None.

    Called by `docker_samples`. Docker puts the identifier as given in the
    `Container` field; `Name` and the full `ID` (with `--no-trunc`) are
    checked as well.
    """
    for entry in entries:
        if requested in (entry.get("Container"), entry.get("Name")) or str(entry.get("ID", "")).startswith(requested):
            return entry
    return None


async def run_command(argv: list[str], timeout: float, *,
                      create: Callable[..., Awaitable[asyncio.subprocess.Process]] = asyncio.create_subprocess_exec,
                      ) -> CommandResult:
    """Run one command without a shell and return its output; never leave the process running.

    The default `Runner` of `run_sampler`, used for `docker stats`. A command
    that is not found gives an error result. After `timeout` seconds, or if
    the caller is cancelled, the process is killed and reaped (its pipes
    drained) before returning or re-raising; tests pass `create` to see the
    process object.
    """
    try:
        process = await create(*argv, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
                               stderr=asyncio.subprocess.PIPE)
    except OSError as exc:
        return CommandResult(None, "", "", _short(f"cannot run {argv[0]}: {type(exc).__name__}: {exc}"))
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout)
    except asyncio.TimeoutError:
        out, err = await _kill(process)
        return CommandResult(None, out, err, f"{argv[0]} did not finish within {timeout:g} s and was killed")
    except BaseException:
        await _kill(process)
        raise
    return CommandResult(process.returncode, stdout.decode("utf-8", "replace"), stderr.decode("utf-8", "replace"))


async def _kill(process: asyncio.subprocess.Process) -> tuple[str, str]:
    """Kill a process started by `run_command` if it still runs, reap it and return what it printed."""
    if process.returncode is None:
        try:
            process.kill()
        except ProcessLookupError:
            pass
    stdout, stderr = await process.communicate()
    return (stdout or b"").decode("utf-8", "replace"), (stderr or b"").decode("utf-8", "replace")


async def docker_samples(runner: Runner, containers: list[str], timeout: float, *, tick: int, elapsed: float,
                         timestamp: str) -> list[Sample]:
    """Read every requested container with one `docker stats --no-stream` call; one `Sample` each.

    Called by `sample_tick`. If that call fails (for example one container
    no longer exists, which makes Docker fail the whole call), each
    container missing from its output is read again on its own, so one
    vanished container does not blank the others. When Docker could not
    run at all or timed out, that error applies to every container and
    nothing is retried. A container still not found gets status "error"
    with Docker's message.
    """
    async def stats(names: list[str]) -> CommandResult:
        """Run docker stats for `names`."""
        return await runner([DOCKER, *DOCKER_STATS_ARGS, *names], timeout)

    first = await stats(containers)
    entries, problems = parse_docker_output(first.stdout)
    found = {name: find_entry(entries, name) for name in containers}
    failure = {name: "" for name in containers}
    missing = [name for name in containers if found[name] is None]
    if missing and first.returncode is None:
        # Docker could not run or timed out: the same error applies to every container, no retry.
        for name in missing:
            failure[name] = first.error
    elif missing and first.returncode != 0:
        retries = [first] if len(containers) == 1 else await asyncio.gather(*(stats([name]) for name in missing))
        for name, result in zip(missing, retries):
            if result is not first:
                more, more_problems = parse_docker_output(result.stdout)
                found[name] = find_entry(more, name)
                problems += more_problems
            if found[name] is None:
                failure[name] = _short(result.error or result.stderr or f"docker stats exited with {result.returncode}")
    samples = []
    for name in containers:
        entry = found[name]
        if entry is None:
            detail = failure[name] or "; ".join(problems) or "the container is not in the docker stats output"
            samples.append(Sample(tick, timestamp, elapsed, DOCKER, CONTAINER, name, ERROR, detail=_short(detail)))
            continue
        status, values, detail = docker_reading(entry)
        samples.append(Sample(tick, timestamp, elapsed, DOCKER, CONTAINER, name, status, **values,
                              container_name=str(entry.get("Name", "")), container_id=str(entry.get("ID", "")),
                              detail=detail))
    return samples


# ---------------------------------------------------------------------------
# Prometheus /metrics
# ---------------------------------------------------------------------------


def parse_process_metrics(text: str) -> dict[str, float | None]:
    """Read the process metrics from Prometheus text: resident memory, CPU seconds and start time.

    Called by `metrics_sample`. Each value is None when the endpoint does not
    expose it. Raises `ValueError` for text that is not exposition format.
    Samples are matched by sample name, whatever family the parser groups
    them in.
    """
    wanted = {RSS_METRIC: None, CPU_METRIC: None, START_METRIC: None}
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            if sample.name in wanted and not sample.labels:
                wanted[sample.name] = float(sample.value)
    return wanted


def cpu_percent_between(previous: tuple[float, float, float | None] | None, cpu_seconds: float, now: float,
                        start_time: float | None) -> tuple[float | None, bool]:
    """Return (CPU % of one core since the previous reading, reset?) for one endpoint.

    Called by `metrics_sample`. CPU % = Δcpu_seconds / Δtime x 100. There is
    no value for the first reading. A changed process start time or a
    counter that went down means the process restarted: (None, True).
    """
    if previous is None:
        return None, False
    prev_cpu, prev_time, prev_start = previous
    restarted = prev_start is not None and start_time is not None and abs(start_time - prev_start) > 1e-6
    if restarted or cpu_seconds < prev_cpu:
        return None, True
    elapsed = now - prev_time
    if elapsed <= 0:
        return None, False
    return (cpu_seconds - prev_cpu) / elapsed * 100.0, False


async def metrics_sample(http: httpx.AsyncClient, target: MetricsTarget, clock: Clock, *, tick: int, elapsed: float,
                         timestamp: str) -> Sample:
    """GET one endpoint's `/metrics` and turn it into a `Sample`; never raises for a bad endpoint.

    Called by `sample_tick` for each worker and scheduler target. Transport
    errors, non-200 answers, unparsable text, missing metrics and impossible
    values each give their own status with no values. The CPU % uses the
    time the answer arrived.
    """
    def row(status: str, detail: str = "", **values: Any) -> Sample:
        """Build this target's sample for this tick."""
        return Sample(tick, timestamp, elapsed, METRICS, target.role, target.label, status, detail=detail, **values)

    try:
        response = await http.get(target.url)
    except httpx.HTTPError as exc:
        return row(ERROR, _short(f"GET {target.url} failed: {type(exc).__name__}"))
    now = clock()
    if response.status_code != 200:
        return row(ERROR, f"GET {target.url} answered HTTP {response.status_code}")
    try:
        values = parse_process_metrics(response.text)
    except (ValueError, KeyError, IndexError) as exc:
        return row(INVALID, f"GET {target.url}: not Prometheus exposition format ({type(exc).__name__})")
    rss, cpu, start = values[RSS_METRIC], values[CPU_METRIC], values[START_METRIC]
    absent = [name for name in (RSS_METRIC, CPU_METRIC) if values[name] is None]
    if absent:
        return row(MISSING_METRICS, f"{target.url} has no {', '.join(absent)}")
    if not all(math.isfinite(v) and v >= 0 for v in (rss, cpu)) or (start is not None and not math.isfinite(start)):
        return row(INVALID, f"{target.url}: impossible value (rss={rss}, cpu_seconds={cpu}, start={start})")
    percent, reset = cpu_percent_between(target.previous, cpu, now, start)
    first = target.previous is None
    target.previous = (cpu, now, start)
    detail = "first reading: no CPU % yet" if first else ("process restarted: CPU % starts again" if reset else "")
    return row(RESET if reset else OK, detail, cpu_percent=percent, memory_bytes=rss, cpu_seconds_total=cpu)


# ---------------------------------------------------------------------------
# Sampling loop
# ---------------------------------------------------------------------------


async def sample_tick(args: argparse.Namespace, runner: Runner, http: httpx.AsyncClient, clock: Clock, *,
                      tick: int, elapsed: float) -> list[Sample]:
    """Read every target once, concurrently: one Docker call (if containers are given) and one GET per endpoint.

    Called by `run_sampler` at each tick. Returns the samples in a stable
    order: containers first, then the metrics targets in command-line order.
    """
    timestamp = utc_now()
    jobs = []
    if args.containers:
        jobs.append(docker_samples(runner, args.containers, args.docker_timeout, tick=tick, elapsed=elapsed,
                                   timestamp=timestamp))
    for target in args.metrics_targets:
        jobs.append(metrics_sample(http, target, clock, tick=tick, elapsed=elapsed, timestamp=timestamp))
    samples: list[Sample] = []
    for result in await asyncio.gather(*jobs):
        samples.extend(result if isinstance(result, list) else [result])
    return samples


def install_stop_signals(loop: asyncio.AbstractEventLoop, stop: asyncio.Event) -> list[signal.Signals]:
    """Make SIGTERM set `stop` (a normal finish) where the event loop supports it; return the signals installed.

    Called by `run_sampler`. On Windows `add_signal_handler` is not
    available, and nothing is installed there.
    """
    installed = []
    if hasattr(signal, "SIGTERM"):
        try:
            loop.add_signal_handler(signal.SIGTERM, stop.set)
            installed.append(signal.SIGTERM)
        except (NotImplementedError, RuntimeError, ValueError):
            pass
    return installed


async def run_sampler(
    args: argparse.Namespace, *, runner: Runner = run_command, transport: httpx.AsyncBaseTransport | None = None,
    clock: Clock = time.perf_counter, sleep: Sleep = asyncio.sleep, stop: asyncio.Event | None = None,
) -> tuple[dict[str, Any], list[Sample]]:
    """Sample every target until the duration ends or a stop is requested; return (report, samples).

    Called by `main`; tests pass a fake `runner`, an `httpx.MockTransport`,
    a fake `clock` with a matching `sleep`, and their own `stop` event.
    Ticks are at 0, interval, 2 x interval, ... from the start; a tick that
    takes longer than the interval skips the ticks it overran (counted in
    `skipped_ticks`) instead of sampling in a burst. While waiting, the stop
    file and the stop event are checked every 0.25 s. The HTTP client is
    closed by `async with` and Docker processes by `run_command`. On Ctrl+C,
    cancellation or an unexpected exception the samples so far are put into
    a partial report, raised as `SamplerInterrupted`.
    """
    stop = stop or asyncio.Event()
    loop = asyncio.get_running_loop()
    installed = install_stop_signals(loop, stop)
    started_at = utc_now()
    start = clock()
    samples: list[Sample] = []
    state = {"ticks": 0, "skipped": 0, "stopped_by": ""}

    def stop_reason() -> str:
        """Return why the sampler should stop now, or "" to continue."""
        if stop.is_set():
            return "stop signal"
        if args.stop_file is not None and args.stop_file.exists():
            return "stop file"
        return ""

    async def wait_until(deadline: float) -> str:
        """Wait until `deadline` (sampler clock) unless a stop is requested; return the stop reason or ""."""
        while True:
            reason = stop_reason()
            if reason:
                return reason
            remaining = deadline - clock()
            if remaining <= 0:
                return ""
            await sleep(min(STOP_POLL_S, remaining))

    try:
        async with httpx.AsyncClient(transport=transport, timeout=args.http_timeout) as http:
            tick = 0
            end = start + args.duration
            while True:
                due = start + tick * args.interval
                if due >= end:
                    state["stopped_by"] = await wait_until(end) or "duration"
                    break
                reason = await wait_until(due)
                if reason:
                    state["stopped_by"] = reason
                    break
                samples.extend(await sample_tick(args, runner, http, clock, tick=tick, elapsed=clock() - start))
                state["ticks"] += 1
                next_tick = max(tick + 1, math.ceil((clock() - start) / args.interval - 1e-9))
                state["skipped"] += next_tick - tick - 1
                tick = next_tick
    except (Exception, asyncio.CancelledError, KeyboardInterrupt) as exc:
        cancelled = isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt))
        reason = "interrupted (Ctrl+C or cancellation)" if cancelled else f"unexpected {type(exc).__name__}: {exc}"
        report = build_report(args, samples, started_at=started_at, elapsed=clock() - start, ticks=state["ticks"],
                              skipped=state["skipped"], stopped_by="interrupted")
        report.update(passed=False, interrupted=True,
                      interruption={"kind": "cancelled" if cancelled else "exception", "reason": reason,
                                    "exception_type": type(exc).__name__, "samples_saved": len(samples)})
        raise SamplerInterrupted(report, samples) from exc
    finally:
        for sig in installed:
            loop.remove_signal_handler(sig)
    report = build_report(args, samples, started_at=started_at, elapsed=clock() - start, ticks=state["ticks"],
                          skipped=state["skipped"], stopped_by=state["stopped_by"])
    return report, samples


# ---------------------------------------------------------------------------
# Report and output
# ---------------------------------------------------------------------------


def spread(values: list[float]) -> dict[str, float | int | None]:
    """Return the count, mean and peak (maximum) of `values`; None values for an empty list.

    Called by `target_summary` for CPU % and memory.
    """
    if not values:
        return {"count": 0, "mean": None, "peak": None}
    return {"count": len(values), "mean": statistics.fmean(values), "peak": max(values)}


def target_summary(role: str, target: str, source: str, rows: list[Sample]) -> dict[str, Any]:
    """Summarise one target's samples: counts by status, CPU % and memory mean and peak, first errors.

    Called by `build_report`. Only valid samples ("ok"/"reset") count for
    memory; CPU % counts only rows that have one.
    """
    by_status: dict[str, int] = {}
    for row in rows:
        by_status[row.status] = by_status.get(row.status, 0) + 1
    valid = [row for row in rows if row.status in VALID_STATUSES]
    limits = [row.memory_limit_bytes for row in valid if row.memory_limit_bytes is not None]
    errors = []
    for row in rows:
        if row.status not in VALID_STATUSES and row.detail and row.detail not in errors:
            errors.append(row.detail)
    return {
        "role": role, "target": target, "source": source,
        "samples": len(rows), "valid_samples": len(valid), "missing_samples": len(rows) - len(valid),
        "by_status": dict(sorted(by_status.items())),
        "cpu_percent": spread([row.cpu_percent for row in valid if row.cpu_percent is not None]),
        "memory_bytes": spread([row.memory_bytes for row in valid if row.memory_bytes is not None]),
        "memory_limit_bytes": limits[-1] if limits else None,
        "resets": by_status.get(RESET, 0),
        "first_errors": errors[:3],
    }


def build_report(args: argparse.Namespace, samples: list[Sample], *, started_at: str, elapsed: float, ticks: int,
                 skipped: int, stopped_by: str) -> dict[str, Any]:
    """Build the JSON report for finished and interrupted runs; the samples are kept in full.

    Called by `run_sampler`. A run passes when every target gave at least
    one valid sample.
    """
    keys = [(CONTAINER, name, DOCKER) for name in args.containers]
    keys += [(t.role, t.label, METRICS) for t in args.metrics_targets]
    targets = {f"{role}:{name}": target_summary(role, name, source, [s for s in samples
                                                                      if s.role == role and s.target == name])
               for role, name, source in keys}
    problems = [f"{key}: no valid sample" for key, summary in targets.items() if not summary["valid_samples"]]
    return {
        "sampler": "resources",
        "started_at_utc": started_at,
        "ended_at_utc": utc_now(),
        "elapsed_s": elapsed,
        "stopped_by": stopped_by,
        "config": {
            "interval_s": args.interval, "duration_s": args.duration,
            "stop_file": str(args.stop_file) if args.stop_file else None,
            "containers": list(args.containers),
            "metrics_targets": [{"role": t.role, "label": t.label, "url": t.url} for t in args.metrics_targets],
            "http_timeout_s": args.http_timeout, "docker_timeout_s": args.docker_timeout,
        },
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
        "units": {
            "cpu_percent": "percent of one CPU core: 100 = one fully busy core (can exceed 100 with several cores)",
            "memory_bytes": "bytes; docker: the container's memory usage as docker stats reports it; "
                            "metrics: the process's resident set size",
            "elapsed_s": "seconds since the sampler started (monotonic clock)",
        },
        "definitions": {
            "docker_cpu_percent": "docker stats CPUPerc over its own short window (about 1 s)",
            "metrics_cpu_percent": "change of process_cpu_seconds_total / elapsed time x 100 between two readings",
            "valid_sample": "status ok or reset (reset: the process restarted, memory valid, no CPU %)",
        },
        "ticks": ticks,
        "skipped_ticks": skipped,
        "sample_count": len(samples),
        "targets": targets,
        "passed": not problems,
        "problems": problems,
        "interrupted": False,
        "samples": [asdict(s) for s in samples],
    }


def write_csv(samples: list[Sample], path: Path) -> None:
    """Write one CSV row per sample and target, with the `Sample` fields as columns.

    Called by `write_outputs`; written atomically with `load_test.write_text_atomic`.
    Missing values are empty cells.
    """
    names = [f.name for f in fields(Sample)]
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=names)
    writer.writeheader()
    for sample in samples:
        writer.writerow({k: ("" if v is None else v) for k, v in asdict(sample).items()})
    m6a.write_text_atomic(path, buffer.getvalue(), newline="")


def write_outputs(args: argparse.Namespace, samples: list[Sample], report: dict[str, Any]) -> list[str]:
    """Write the CSV and then the JSON, each independently; return the write errors.

    Called by `main` for finished and interrupted runs. A CSV failure is
    recorded in the JSON's `output_errors` and never stops the JSON from
    being written.
    """
    errors: list[str] = []
    if args.csv:
        try:
            write_csv(samples, args.csv)
        except Exception as exc:
            errors.append(f"CSV {args.csv}: {type(exc).__name__}: {exc}")
        else:
            print(f"Samples written to {args.csv}")
    report["output_errors"] = list(errors)
    if args.json:
        try:
            m6a.write_json(report, args.json)
        except Exception as exc:
            errors.append(f"JSON {args.json}: {type(exc).__name__}: {exc}")
        else:
            print(f"Report written to {args.json}")
    for error in errors:
        print(f"Output not written: {error}", file=sys.stderr)
    return errors


def _fmt(value: float | None, scale: float = 1.0, unit: str = "") -> str:
    """Format a number for the console ("-" when missing), divided by `scale`."""
    return "-" if value is None else f"{value / scale:.1f}{unit}"


def format_summary(report: dict[str, Any]) -> str:
    """Render the report as one line per target and a result line; the JSON holds the detail.

    Called by `main`.
    """
    lines = [f"Resource sampling: {report['ticks']} ticks every {report['config']['interval_s']:g} s "
             f"({report['skipped_ticks']} skipped), {report['elapsed_s']:.1f} s, stopped by {report['stopped_by']}"]
    mib = 1024 * 1024
    for key, t in report["targets"].items():
        cpu, mem = t["cpu_percent"], t["memory_bytes"]
        lines.append(f"{key}: {t['valid_samples']}/{t['samples']} valid; CPU mean {_fmt(cpu['mean'], unit='%')} "
                     f"peak {_fmt(cpu['peak'], unit='%')}; memory mean {_fmt(mem['mean'], mib, ' MiB')} "
                     f"peak {_fmt(mem['peak'], mib, ' MiB')}"
                     + (f"; {t['first_errors'][0]}" if t["first_errors"] else ""))
    lines.append(f"Result: {'PASS' if report['passed'] else 'FAIL'}"
                 + (f" ({'; '.join(report['problems'])})" if report["problems"] else ""))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def parse_metrics_target(text: str, role: str, number: int) -> MetricsTarget:
    """Parse "[LABEL=]URL" into a `MetricsTarget`; the label defaults to "<role>-<number>".

    Called by `parse_args`; raises `ValueError` for a bad label or URL.
    """
    label, sep, url = text.partition("=")
    if not sep or "://" in label:
        label, url = f"{role}-{number}", text
    if not LABEL_PATTERN.match(label):
        raise ValueError(f"bad label {label!r} (letters, digits, '.', '_', '-')")
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"{url!r} is not an http(s) URL with a host")
    return MetricsTarget(role=role, label=label, url=url)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and validate the command line, enforcing the hard limits.

    Called by `main`. Invalid values end the program through `parser.error`
    (exit code 2) before anything is sampled. Adds `containers` and
    `metrics_targets` to the namespace.
    """
    parser = argparse.ArgumentParser(description="Sample CPU and memory of Docker containers and /metrics endpoints.")
    parser.add_argument("--container", action="append", default=[], metavar="NAME_OR_ID",
                        help="container to read with docker stats (repeatable)")
    parser.add_argument("--worker-metrics", action="append", default=[], metavar="[LABEL=]URL",
                        help="a worker's /metrics URL (repeatable)")
    parser.add_argument("--scheduler-metrics", action="append", default=[], metavar="[LABEL=]URL",
                        help="a scheduler's /metrics URL (repeatable)")
    parser.add_argument("--duration", type=float, required=True,
                        help=f"maximum sampling time in seconds (at most {MAX_DURATION_S:g})")
    parser.add_argument("--interval", type=float, default=DEFAULT_INTERVAL_S,
                        help=f"seconds between samples ({MIN_INTERVAL_S:g} to {MAX_INTERVAL_S:g})")
    parser.add_argument("--stop-file", type=Path, help="stop when this file appears (it must not exist at start)")
    parser.add_argument("--http-timeout", type=float, default=DEFAULT_HTTP_TIMEOUT_S, help="timeout of each GET")
    parser.add_argument("--docker-timeout", type=float, default=DEFAULT_DOCKER_TIMEOUT_S,
                        help="seconds before a docker stats call is killed")
    parser.add_argument("--allow-non-local", action="store_true", help="allow metrics URLs that are not on loopback")
    parser.add_argument("--csv", type=Path, help="write one row per sample and target")
    parser.add_argument("--json", type=Path, help="write the report")
    args = parser.parse_args(argv)

    for name, value in (("--duration", args.duration), ("--interval", args.interval),
                        ("--http-timeout", args.http_timeout), ("--docker-timeout", args.docker_timeout)):
        if not math.isfinite(value):
            parser.error(f"{name} must be finite")
    if not 0 < args.duration <= MAX_DURATION_S:
        parser.error(f"--duration must be greater than 0 and at most {MAX_DURATION_S:g}")
    if not MIN_INTERVAL_S <= args.interval <= MAX_INTERVAL_S:
        parser.error(f"--interval must be between {MIN_INTERVAL_S:g} and {MAX_INTERVAL_S:g}")
    if not 0 < args.http_timeout <= MAX_HTTP_TIMEOUT_S:
        parser.error(f"--http-timeout must be greater than 0 and at most {MAX_HTTP_TIMEOUT_S:g}")
    if not 0 < args.docker_timeout <= MAX_DOCKER_TIMEOUT_S:
        parser.error(f"--docker-timeout must be greater than 0 and at most {MAX_DOCKER_TIMEOUT_S:g}")

    if len(args.container) > MAX_CONTAINERS:
        parser.error(f"at most {MAX_CONTAINERS} --container values")
    if len(set(args.container)) != len(args.container):
        parser.error("--container values must be different")
    for name in args.container:
        if not CONTAINER_PATTERN.match(name):
            parser.error(f"--container {name!r} is not a container name or ID")
    targets: list[MetricsTarget] = []
    for role, values in ((WORKER, args.worker_metrics), (SCHEDULER, args.scheduler_metrics)):
        for number, text in enumerate(values, start=1):
            try:
                targets.append(parse_metrics_target(text, role, number))
            except ValueError as exc:
                parser.error(f"--{role}-metrics: {exc}")
    if len(targets) > MAX_METRICS_TARGETS:
        parser.error(f"at most {MAX_METRICS_TARGETS} metrics targets")
    if len({(t.role, t.label) for t in targets}) != len(targets):
        parser.error("metrics labels must be different within each role")
    if not args.allow_non_local:
        for t in targets:
            if not m6a.is_loopback_host(urlsplit(t.url).hostname):
                parser.error(f"{t.url} is not a loopback address; add --allow-non-local")
    if not args.container and not targets:
        parser.error("give at least one --container, --worker-metrics or --scheduler-metrics")
    args.containers = list(args.container)
    args.metrics_targets = targets
    return args


def main(argv: list[str] | None = None, *, runner: Runner = run_command,
         transport: httpx.AsyncBaseTransport | None = None, clock: Clock = time.perf_counter,
         sleep: Sleep = asyncio.sleep) -> int:
    """Run the sampler from the command line and return its exit code.

    Called from `__main__` (and by tests with a fake runner, a mock
    transport and a fake clock with its `sleep`). Checks the output paths and the stop file before sampling,
    runs `run_sampler`, prints the summary and writes the outputs; see the
    module docstring for the exit codes.
    """
    args = parse_args(argv)
    problem = m6a.prepare_outputs(args)
    if problem:
        print(f"Output not writable, nothing sampled: {problem}", file=sys.stderr)
        return EXIT_NOT_READY
    if args.stop_file is not None and args.stop_file.exists():
        print(f"Stop file {args.stop_file} already exists; remove it first, nothing sampled", file=sys.stderr)
        return EXIT_NOT_READY
    try:
        report, samples = asyncio.run(run_sampler(args, runner=runner, transport=transport, clock=clock, sleep=sleep))
    except SamplerInterrupted as stopped:
        print(f"Sampling did not finish ({stopped.report['interruption']['reason']}); saving "
              f"{len(stopped.samples)} sample(s) as evidence", file=sys.stderr)
        write_outputs(args, stopped.samples, stopped.report)
        if isinstance(stopped.__cause__, (KeyboardInterrupt, asyncio.CancelledError)):
            return EXIT_INTERRUPTED
        raise stopped.__cause__ from None
    except KeyboardInterrupt:
        print("Interrupted (Ctrl+C) before sampling started", file=sys.stderr)
        return EXIT_INTERRUPTED
    print(format_summary(report))
    if write_outputs(args, samples, report):
        return EXIT_OUTPUT_FAILED
    return EXIT_OK if report["passed"] else EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
