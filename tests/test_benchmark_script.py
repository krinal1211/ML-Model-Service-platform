"""Fast tests for `scripts/benchmark_batch_inference.py` (no model is loaded).

They check the latency/throughput arithmetic, the p95 definition, argument
validation, synthetic-image determinism, the Windows memory reading, child
result parsing, and that a timed-out or crashed configuration is reported as
a failure instead of stopping the benchmark.
"""

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_batch_inference.py"


def load_script():
    """Import the benchmark script as a module (it lives outside the `app` package).

    Called once at import time of this test file; returns the module.
    """
    spec = importlib.util.spec_from_file_location("benchmark_batch_inference", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bench = load_script()


def test_p95_uses_nearest_rank():
    """p95 of 20 samples is the 19th-smallest; of 1 sample it is that sample."""
    values = [float(v) for v in range(1, 21)]
    assert bench.percentile_nearest_rank(values, 95) == 19.0
    assert bench.percentile_nearest_rank([7.0], 95) == 7.0
    with pytest.raises(ValueError):
        bench.percentile_nearest_rank([], 95)


def test_summary_separates_batch_and_per_image_latency():
    """Throughput and per-image latency divide by the real batch size; batch latency does not."""
    summary = bench.summarize(8, [0.2, 0.4, 0.3])

    assert summary["median_batch_ms"] == pytest.approx(300.0)
    assert summary["median_per_image_ms"] == pytest.approx(37.5)
    assert summary["throughput_images_per_s"] == pytest.approx(8 / 0.3)
    assert summary["p95_batch_ms"] == pytest.approx(400.0)
    assert summary["min_batch_ms"] == pytest.approx(200.0)


def test_synthetic_images_are_deterministic_distinct_jpegs():
    """The same seed gives identical bytes; images in one batch differ; all are JPEGs."""
    first = bench.make_synthetic_images(3, (32, 24), seed=7)
    again = bench.make_synthetic_images(3, (32, 24), seed=7)

    assert first == again
    assert len(set(first)) == 3
    assert all(image.startswith(b"\xff\xd8") for image in first)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows memory API")
def test_process_memory_reads_working_set_and_peak():
    """`GetProcessMemoryInfo` returns a positive working set no larger than the peak."""
    current, peak = bench.process_memory_bytes()
    assert 0 < current <= peak


def test_defaults_cover_all_eight_configurations():
    """With no options the benchmark runs batch sizes 1, 4, 8, 16 at 4 and 2 threads."""
    args = bench.parse_args([])
    assert args.batch_sizes == [1, 4, 8, 16]
    assert args.threads == [4, 2]
    assert args.warmup == 3 and args.iterations == 20


@pytest.mark.parametrize(
    "argv",
    [
        ["--batch-sizes", "0"],
        ["--batch-sizes", "65"],
        ["--threads", "-1"],
        ["--iterations", "0"],
        ["--warmup", "-1"],
        ["--timeout", "0"],
        ["--image-size", "640"],
        ["--child", "--batch-sizes", "1", "4"],
    ],
)
def test_invalid_arguments_are_refused(argv):
    """Bad values, oversized batches and multi-configuration children are rejected."""
    with pytest.raises(SystemExit):
        bench.parse_args(argv)


def args_for_runner() -> argparse.Namespace:
    """Build parsed arguments for `run_configuration` tests."""
    return bench.parse_args(["--timeout", "5", "--iterations", "2", "--warmup", "1"])


def test_timed_out_configuration_is_reported_as_failed():
    """A configuration that exceeds the timeout becomes a failed result, not an exception."""
    def runner(*_args, **kwargs):
        """Simulate a child killed by `subprocess.run` after its timeout."""
        raise subprocess.TimeoutExpired(cmd="child", timeout=kwargs["timeout"])

    result = bench.run_configuration(4, 2, args_for_runner(), runner=runner)

    assert result.ok is False
    assert "timed out after 5 s" in result.error


def test_child_command_runs_one_configuration_with_matching_threads():
    """The child gets one batch size and thread count, the timeout, and matching OMP/MKL threads."""
    seen = {}

    def runner(command, **kwargs):
        """Record the child command and environment, and return a valid result line."""
        seen["command"], seen["kwargs"] = command, kwargs
        payload = json.dumps({"batch_size": 4, "threads": 2, "median_batch_ms": 10.0})
        return subprocess.CompletedProcess(command, 0, stdout=f"log\n{bench.RESULT_MARKER}{payload}\n", stderr="")

    result = bench.run_configuration(4, 2, args_for_runner(), runner=runner)

    command = seen["command"]
    assert "--child" in command
    assert command[command.index("--batch-sizes") + 1] == "4"
    assert command[command.index("--threads") + 1] == "2"
    assert seen["kwargs"]["timeout"] == 5
    assert seen["kwargs"]["env"]["OMP_NUM_THREADS"] == "2"
    assert result.ok and result.median_batch_ms == 10.0


def test_crashed_child_reports_exit_code_and_stderr_tail():
    """A child without a result line is reported with its exit code and last stderr lines."""
    result = bench.parse_child_output(8, 4, 1, "partial output\n", "a\nb\nRuntimeError: boom\n")

    assert result.ok is False
    assert result.error.startswith("exit code 1")
    assert "RuntimeError: boom" in result.error


def test_table_has_one_row_per_configuration_and_shows_failures():
    """The Markdown table lists every configuration and marks failed ones."""
    ok = bench.ConfigResult(1, 4, median_batch_ms=10.0, p95_batch_ms=12.0, median_per_image_ms=10.0,
                            throughput_images_per_s=100.0, baseline_working_set_mib=200, peak_working_set_mib=250)
    failed = bench.ConfigResult(16, 2, ok=False, error="timed out after 300 s (killed)")

    table = bench.format_table([ok, failed]).splitlines()

    assert len(table) == 4
    assert table[2].startswith("| 1 | 4 | 10.0 | 12.0 | 10.0 | 100.0 | 200 | 250 |")
    assert "FAILED: timed out" in table[3]


def test_main_returns_nonzero_when_a_configuration_fails(monkeypatch: pytest.MonkeyPatch, capsys):
    """The parent finishes every configuration and exits with 1 if any failed."""
    calls = []

    def fake_run(size, threads, _args):
        """Fail the batch-16 configuration and succeed for the others."""
        calls.append((size, threads))
        if size == 16:
            return bench.ConfigResult(size, threads, ok=False, error="boom")
        return bench.ConfigResult(size, threads, median_batch_ms=1.0, throughput_images_per_s=1.0)

    monkeypatch.setattr(bench, "run_configuration", fake_run)

    assert bench.main(["--batch-sizes", "1", "16", "--threads", "2"]) == 1
    assert calls == [(1, 2), (16, 2)]
    assert "FAILED: boom" in capsys.readouterr().out
