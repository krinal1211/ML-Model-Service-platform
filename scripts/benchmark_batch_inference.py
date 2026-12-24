"""Benchmark MobileNetV2 batch inference (`predict_batch`) on this machine's CPU.

Measures, for each (batch size, torch threads) configuration:

- batch latency: wall time of one `predict_batch` call on the whole batch
  (median and p95 over the timed iterations);
- per-image latency: median batch latency divided by the batch size;
- throughput: batch size / median batch latency, in images per second;
- process memory: working set right after the model loads (baseline) and the
  process's peak working set at the end (Windows `GetProcessMemoryInfo`).

Each configuration runs in its own fresh Python subprocess, one after another
(never concurrently), so memory figures are not mixed between configurations
and a stuck configuration is killed after `--timeout` seconds. The input is
deterministic synthetic JPEGs generated in memory with Pillow; nothing is
downloaded except the MobileNetV2 weights if they are not cached yet. The
timed call is the real end-to-end path: JPEG decode, preprocessing, one
stacked forward pass and top-5 ranking.

Run from the project root with the virtual environment active:

    python scripts/benchmark_batch_inference.py                       # all 8 configurations
    python scripts/benchmark_batch_inference.py --batch-sizes 8 --threads 2   # one configuration
    python scripts/benchmark_batch_inference.py --json results.json  # also save raw results
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_BATCH_SIZES = (1, 4, 8, 16)
DEFAULT_THREADS = (4, 2)
DEFAULT_WARMUP = 3
DEFAULT_ITERATIONS = 20
DEFAULT_TIMEOUT_SECONDS = 300.0
DEFAULT_IMAGE_SIZE = (640, 480)
DEFAULT_SEED = 1234
JPEG_QUALITY = 90
MAX_BATCH_SIZE = 64

# The child prints exactly one line starting with this marker, followed by JSON.
RESULT_MARKER = "BENCHMARK_RESULT "
MIB = 1024 * 1024


@dataclass
class ConfigResult:
    """Measurements of one (batch size, threads) configuration, or why it failed.

    Produced by `run_child` (inside the subprocess) or by `run_configuration`
    when the subprocess fails or times out; printed by `format_table` and
    optionally saved as JSON. Times are in milliseconds, memory in MiB.
    """

    batch_size: int
    threads: int
    ok: bool = True
    error: str | None = None
    iterations: int = 0
    warmup: int = 0
    median_batch_ms: float | None = None
    p95_batch_ms: float | None = None
    min_batch_ms: float | None = None
    median_per_image_ms: float | None = None
    throughput_images_per_s: float | None = None
    baseline_working_set_mib: float | None = None
    peak_working_set_mib: float | None = None
    model_load_seconds: float | None = None
    environment: dict[str, str] = field(default_factory=dict)


class _ProcessMemoryCounters(ctypes.Structure):
    """Windows `PROCESS_MEMORY_COUNTERS` structure (sizes in bytes).

    Filled by `GetProcessMemoryInfo` in `process_memory_bytes`.
    """

    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def process_memory_bytes() -> tuple[int, int] | None:
    """Return this process's (current working set, peak working set) in bytes.

    Called by `run_child` after the model loads and after the timed runs. On
    Windows it uses `K32GetProcessMemoryInfo` through ctypes, which counts all
    memory of the process, including PyTorch's native allocations (unlike
    `tracemalloc`). On Linux it reads VmRSS/VmHWM from `/proc/self/status`.
    Returns None where neither is available.
    """
    if sys.platform == "win32":
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.K32GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(_ProcessMemoryCounters), ctypes.c_ulong,
        ]
        kernel32.K32GetProcessMemoryInfo.restype = ctypes.c_int
        handle = kernel32.GetCurrentProcess()
        if not kernel32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            raise OSError(ctypes.get_last_error(), "GetProcessMemoryInfo failed")
        return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize)
    status = Path("/proc/self/status")
    if status.exists():
        values = {}
        for line in status.read_text().splitlines():
            key, _, rest = line.partition(":")
            if key in ("VmRSS", "VmHWM"):
                values[key] = int(rest.split()[0]) * 1024
        if len(values) == 2:
            return values["VmRSS"], values["VmHWM"]
    return None


def percentile_nearest_rank(values: list[float], percent: float) -> float:
    """Return the nearest-rank percentile of `values` (e.g. 95 for p95).

    Called by `summarize`; with 20 samples p95 is the 19th-smallest value.
    Raises `ValueError` for an empty list or a percent outside (0, 100].
    """
    if not values:
        raise ValueError("percentile of an empty list")
    if not 0 < percent <= 100:
        raise ValueError(f"percent must be in (0, 100], got {percent}")
    ordered = sorted(values)
    rank = math.ceil(percent / 100 * len(ordered))
    return ordered[rank - 1]


def summarize(batch_size: int, durations_s: list[float]) -> dict[str, float]:
    """Turn measured batch durations (seconds) into the reported latency and throughput.

    Called by `run_child` with the batch size and one duration per timed
    `predict_batch` call. Batch latency is the time for the whole batch;
    per-image latency and throughput divide by the actual batch size.
    """
    median_s = statistics.median(durations_s)
    return {
        "median_batch_ms": median_s * 1000,
        "p95_batch_ms": percentile_nearest_rank(durations_s, 95) * 1000,
        "min_batch_ms": min(durations_s) * 1000,
        "median_per_image_ms": median_s * 1000 / batch_size,
        "throughput_images_per_s": batch_size / median_s,
    }


def make_synthetic_images(count: int, size: tuple[int, int], seed: int) -> list[bytes]:
    """Generate `count` deterministic, distinct RGB JPEGs in memory.

    Called by `run_child`; the same seed always gives the same bytes, so runs
    are repeatable. Pixels are pseudo-random noise (no download, no user
    data); noise is harder to JPEG-decode than typical photos, so decode
    time is if anything pessimistic.
    """
    import random
    from io import BytesIO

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


def environment_info(threads: int) -> dict[str, str]:
    """Describe the software and CPU the measurement ran on.

    Called by `run_child` after torch is configured; stored with each result
    so saved numbers can be compared fairly later.
    """
    import torch
    import torchvision

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": str(os.cpu_count()),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "torch_threads": str(torch.get_num_threads()),
        "requested_threads": str(threads),
    }


def run_child(batch_size: int, threads: int, warmup: int, iterations: int, image_size: tuple[int, int], seed: int) -> ConfigResult:
    """Measure one configuration inside the current (fresh) process.

    Called by `main` when the script runs with `--child`. Applies the thread
    count with the project's `configure_torch_threads` before loading the
    real MobileNetV2 classifier, records the baseline working set, runs
    `warmup` untimed and `iterations` timed `predict_batch` calls on the same
    synthetic batch, checks every image was classified, and reads the peak
    working set at the end.
    """
    sys.path.insert(0, str(PROJECT_ROOT))
    from app.models.image_classification_model import MobileNetV2Classifier, configure_torch_threads

    configure_torch_threads(threads)
    started = time.perf_counter()
    classifier = MobileNetV2Classifier()
    load_seconds = time.perf_counter() - started
    baseline = process_memory_bytes()

    images = make_synthetic_images(batch_size, image_size, seed)

    def run_once() -> float:
        """Time one `predict_batch` call and verify all images were classified."""
        begin = time.perf_counter()
        results = classifier.predict_batch(images)
        elapsed = time.perf_counter() - begin
        failed = [i for i, r in enumerate(results) if not r.ok]
        if len(results) != batch_size or failed:
            raise RuntimeError(f"predict_batch did not classify every image (failed positions {failed}).")
        return elapsed

    for _ in range(warmup):
        run_once()
    durations = [run_once() for _ in range(iterations)]
    final = process_memory_bytes()

    result = ConfigResult(
        batch_size=batch_size,
        threads=threads,
        iterations=iterations,
        warmup=warmup,
        model_load_seconds=load_seconds,
        environment=environment_info(threads),
        **summarize(batch_size, durations),
    )
    if baseline is not None and final is not None:
        result.baseline_working_set_mib = baseline[0] / MIB
        result.peak_working_set_mib = final[1] / MIB
    return result


def run_configuration(
    batch_size: int, threads: int, args: argparse.Namespace, runner=subprocess.run
) -> ConfigResult:
    """Run one configuration in a fresh subprocess and collect its result.

    Called by `main` for each configuration, strictly one at a time. The
    child gets `OMP_NUM_THREADS`/`MKL_NUM_THREADS` set to the same count so
    native libraries agree with torch. A non-zero exit, a missing result line
    or exceeding `args.timeout` seconds (the child is then killed) returns a
    failed `ConfigResult` with the reason instead of raising. `runner` is
    injectable for tests.
    """
    command = [
        sys.executable, str(Path(__file__).resolve()), "--child",
        "--batch-sizes", str(batch_size), "--threads", str(threads),
        "--warmup", str(args.warmup), "--iterations", str(args.iterations),
        "--image-size", f"{args.image_size[0]}x{args.image_size[1]}", "--seed", str(args.seed),
    ]
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), PYTHONIOENCODING="utf-8")
    try:
        completed = runner(
            command, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True,
            encoding="utf-8", timeout=args.timeout, check=False,
        )
    except subprocess.TimeoutExpired:
        return ConfigResult(batch_size, threads, ok=False, error=f"timed out after {args.timeout:.0f} s (killed)")
    return parse_child_output(batch_size, threads, completed.returncode, completed.stdout, completed.stderr)


def parse_child_output(batch_size: int, threads: int, returncode: int, stdout: str, stderr: str) -> ConfigResult:
    """Extract the child's result line, or describe why there is none.

    Called by `run_configuration` with the finished subprocess's exit code and
    output; returns the parsed `ConfigResult` or a failed one carrying the
    last lines of stderr.
    """
    for line in reversed((stdout or "").splitlines()):
        if line.startswith(RESULT_MARKER):
            data = json.loads(line[len(RESULT_MARKER):])
            return ConfigResult(**data)
    tail = " | ".join((stderr or "").strip().splitlines()[-3:]) or "no output"
    return ConfigResult(batch_size, threads, ok=False, error=f"exit code {returncode}: {tail}")


def _fmt(value: float | None, digits: int = 1) -> str:
    """Format an optional number for the table ('n/a' when missing)."""
    return "n/a" if value is None else f"{value:.{digits}f}"


def format_table(results: list[ConfigResult]) -> str:
    """Render results as a Markdown table (one row per configuration).

    Called by `main` after all configurations ran; failed rows show the error.
    """
    lines = [
        "| Batch size | Torch threads | Median batch latency (ms) | P95 batch latency (ms) "
        "| Median per-image latency (ms) | Throughput (images/s) | Baseline memory (MiB) | Peak memory (MiB) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        if not r.ok:
            lines.append(f"| {r.batch_size} | {r.threads} | FAILED: {r.error} | | | | | |")
            continue
        lines.append(
            f"| {r.batch_size} | {r.threads} | {_fmt(r.median_batch_ms)} | {_fmt(r.p95_batch_ms)} "
            f"| {_fmt(r.median_per_image_ms)} | {_fmt(r.throughput_images_per_s)} "
            f"| {_fmt(r.baseline_working_set_mib, 0)} | {_fmt(r.peak_working_set_mib, 0)} |"
        )
    return "\n".join(lines)


def parse_image_size(text: str) -> tuple[int, int]:
    """Parse 'WIDTHxHEIGHT' (e.g. '640x480') into a positive (width, height).

    Used by argparse for `--image-size`; raises `ArgumentTypeError` otherwise.
    """
    try:
        width, height = (int(part) for part in text.lower().split("x"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected WIDTHxHEIGHT, got {text!r}") from exc
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError("image width and height must be positive")
    return width, height


def positive_int(text: str) -> int:
    """Parse a positive integer argument; raises `ArgumentTypeError` otherwise."""
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be greater than zero, got {value}")
    return value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options (see the module docstring for examples).

    Called by `main`. Batch sizes above `MAX_BATCH_SIZE` are refused to keep
    memory use safe on an 8 GB laptop; `--child` may only measure one
    configuration.
    """
    parser = argparse.ArgumentParser(description="Benchmark MobileNetV2 predict_batch on the CPU.")
    parser.add_argument("--batch-sizes", type=positive_int, nargs="+", default=list(DEFAULT_BATCH_SIZES))
    parser.add_argument("--threads", type=positive_int, nargs="+", default=list(DEFAULT_THREADS))
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP, help="untimed calls per configuration")
    parser.add_argument("--iterations", type=positive_int, default=DEFAULT_ITERATIONS, help="timed calls per configuration")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS, help="seconds before a configuration is killed")
    parser.add_argument("--image-size", type=parse_image_size, default=DEFAULT_IMAGE_SIZE, help="WIDTHxHEIGHT, default 640x480")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--json", type=Path, help="also write all results to this JSON file")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.warmup < 0:
        parser.error("--warmup must be zero or more")
    if args.timeout <= 0:
        parser.error("--timeout must be greater than zero")
    if max(args.batch_sizes) > MAX_BATCH_SIZE:
        parser.error(f"batch sizes above {MAX_BATCH_SIZE} are not allowed")
    if args.child and (len(args.batch_sizes) != 1 or len(args.threads) != 1):
        parser.error("--child measures exactly one batch size and one thread count")
    return args


def main(argv: list[str] | None = None) -> int:
    """Run the benchmark: as the parent (all configurations) or as one child.

    Called from the command line. The parent runs every (threads, batch size)
    pair sequentially in fresh subprocesses, prints progress and the results
    table, optionally saves JSON, and returns 1 if any configuration failed.
    The child measures one configuration and prints its result line.
    """
    args = parse_args(argv)
    if args.child:
        result = run_child(
            args.batch_sizes[0], args.threads[0], args.warmup, args.iterations, args.image_size, args.seed
        )
        print(RESULT_MARKER + json.dumps(asdict(result)), flush=True)
        return 0

    configurations = [(threads, size) for threads in args.threads for size in args.batch_sizes]
    print(
        f"Benchmarking {len(configurations)} configuration(s): warm-up {args.warmup}, "
        f"{args.iterations} timed iterations, {args.image_size[0]}x{args.image_size[1]} JPEGs, "
        f"timeout {args.timeout:.0f} s each.",
        flush=True,
    )
    results = []
    for number, (threads, size) in enumerate(configurations, start=1):
        print(f"[{number}/{len(configurations)}] batch size {size}, {threads} torch thread(s) ...", flush=True)
        result = run_configuration(size, threads, args)
        status = (
            f"median {result.median_batch_ms:.1f} ms, {result.throughput_images_per_s:.1f} images/s"
            if result.ok else f"FAILED ({result.error})"
        )
        print(f"    {status}", flush=True)
        results.append(result)

    print()
    print(format_table(results))
    if results and results[0].environment:
        env = results[0].environment
        print(f"\nPython {env['python']}, torch {env['torch']}, torchvision {env['torchvision']}, "
              f"{env['logical_cpus']} logical CPUs, {env['platform']}")
    if args.json:
        args.json.write_text(json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8")
        print(f"Raw results written to {args.json}")
    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
