"""Offline tests of the analysis and the time budget embedded in the M6 benchmark workflow.

`.github/workflows/m6-benchmark.yml` writes `m6_analyze.py` and `lib.sh` from
heredocs at run time. These tests extract both from the YAML, so they exercise
exactly the committed workflow code. M6a outputs are produced by the real
`scripts/load_test.py` summary and CSV writers from synthetic request records,
so their format is the real one. Nothing here starts a container or a broker,
or opens a network connection.

Covered: S2 and S4 accept a run only when every request succeeded (a job that
completes after the client's poll timeout is a failed request); S3 tolerates
only HTTP 429 in the burst; lost and pending jobs; skipped units; and the time
budget (worst cases from every capped helper call, step and job timeouts, the
`admit` gate and `healthy_workers` in lib.sh).
"""

import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml", reason="PyYAML (installed with uvicorn[standard]) is needed")

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_PATH = ROOT / ".github" / "workflows" / "m6-benchmark.yml"
sys.path.insert(0, str(ROOT / "scripts"))

import load_test as lt  # noqa: E402  (scripts/ is not a package)

WORKFLOW = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))
ENV = {key: str(value) for key, value in WORKFLOW["env"].items()}
JOB = WORKFLOW["jobs"]["benchmark"]
STEPS = JOB["steps"]


def step(prefix: str) -> dict:
    """Return the workflow step whose name starts with `prefix`."""
    return next(s for s in STEPS if s["name"].startswith(prefix))


def heredoc(marker: str) -> str:
    """Return the body of the `<<'MARKER'` heredoc written by the helper step."""
    match = re.search(rf"<<'{marker}'\n(.*?)\n{marker}\n", step("Write the helper library")["run"], re.S)
    assert match, f"heredoc {marker} not found"
    return match.group(1) + "\n"


@pytest.fixture(scope="module")
def analyzer(tmp_path_factory) -> Path:
    """Write the embedded m6_analyze.py to a temporary file and return its path."""
    path = tmp_path_factory.mktemp("analyzer") / "m6_analyze.py"
    path.write_text(heredoc("PYEOF"), encoding="utf-8")
    return path


@pytest.fixture
def evid(tmp_path: Path) -> Path:
    """Create an empty evidence tree laid out like the workflow's and return it."""
    root = tmp_path / "evidence"
    for name in ("s1", "s2", "s3", "s4", "resources", "analysis"):
        (root / name).mkdir(parents=True)
    return root


def run_analyzer(analyzer: Path, evid: Path, *args: str, **env: str) -> subprocess.CompletedProcess:
    """Run one analyzer subcommand the way the workflow's `py` helper does; return the result."""
    environ = {**os.environ, **ENV, "EVID": str(evid), **env}
    return subprocess.run([sys.executable, str(analyzer), *args], env=environ, cwd=ROOT,
                          capture_output=True, text=True, check=False)


def verdicts(evid: Path) -> dict[str, tuple[str, str]]:
    """Return {check: (status, detail)} from results.tsv; the last line of a check wins."""
    out = {}
    for line in (evid / "results.tsv").read_text(encoding="utf-8").splitlines():
        check, status, detail = (line.split("\t", 2) + ["", ""])[:3]
        out[check] = (status, detail)
    return out


def analysis(evid: Path, name: str) -> dict:
    """Return one saved analysis record."""
    return json.loads((evid / "analysis" / f"{name}.json").read_text(encoding="utf-8"))


# --- M6a evidence built with M6a's own writers -----------------------------------------------------

ACCEPTED = (lt.OK, lt.POLL_TIMEOUT, lt.JOB_FAILED)
HTTP_STATUS = {lt.OK: 202, lt.POLL_TIMEOUT: 202, lt.JOB_FAILED: 202, lt.HTTP_429: 429, lt.HTTP_5XX: 503,
               lt.HTTP_OTHER: 400, lt.BAD_RESPONSE: 202}


def jobs_records(rate: float, warmup: float, duration: float, failures: dict[int, str] | None = None):
    """Open-loop jobs-mode records like M6a's, plus the server's final job states.

    One arrival every 1/rate s. `failures` maps a request index to an outcome;
    every other request is a job accepted after 10 ms and seen COMPLETED 300 ms
    later. A poll-timeout job is one the client gave up on after POLL_TIMEOUT_S;
    on the server it still COMPLETED later. Returns (records, {job_id: status}).
    """
    poll_timeout = float(ENV["POLL_TIMEOUT_S"])
    records, server = [], {}
    for k in range(int(round((warmup + duration) * rate))):
        start = k / rate
        outcome = (failures or {}).get(k, lt.OK)
        accepted = outcome in ACCEPTED
        job_id = str(uuid.UUID(int=k + 1)) if accepted else ""
        end = start + (poll_timeout + 0.01 if outcome == lt.POLL_TIMEOUT else 0.31)
        records.append(lt.RequestRecord(
            index=k, phase=lt.WARMUP if start < warmup else lt.MEASURED, mode="jobs", outcome=outcome,
            start_offset_s=start, end_offset_s=end, scheduled_offset_s=start,
            accepted_offset_s=start + 0.01 if accepted else None, http_status=HTTP_STATUS.get(outcome),
            client_latency_ms=310.0 if outcome == lt.OK else None, submit_latency_ms=10.0 if accepted else None,
            server_latency_ms=200.0 if outcome == lt.OK else None, job_id=job_id,
            job_status={lt.OK: "COMPLETED", lt.JOB_FAILED: "FAILED", lt.POLL_TIMEOUT: "QUEUED"}.get(outcome, ""),
            polls=1 if accepted else 0, error="" if outcome == lt.OK else outcome))
        if accepted:
            server[job_id] = "FAILED" if outcome == lt.JOB_FAILED else "COMPLETED"
    return records, server


def predict_records(requests: list[tuple[float, str]], warmup: float):
    """Closed-loop predict records: one per (start offset, outcome); 200 ms each when ok."""
    return [lt.RequestRecord(
        index=k, phase=lt.WARMUP if start < warmup else lt.MEASURED, mode="predict", outcome=outcome,
        start_offset_s=start, end_offset_s=start + 0.2, http_status=200 if outcome == lt.OK else HTTP_STATUS.get(outcome),
        client_latency_ms=200.0 if outcome == lt.OK else None, error="" if outcome == lt.OK else outcome)
        for k, (start, outcome) in enumerate(requests)]


def write_m6a(evid: Path, directory: str, name: str, argv: list[str], records, *, server=None,
              drain: str = "drained=1 queues_idle=1") -> dict:
    """Write what one workflow M6a run leaves behind: CSV, JSON, exit code and the job files.

    The JSON comes from M6a's `build_summary` (marked finished, as `run_main`
    does) and the CSV from its `write_csv`; the exit code follows the error
    threshold as `main` would. In jobs mode the job files mirror lib.sh's
    `account_jobs`: the server's job IDs, their final states and the drain status.
    """
    args = lt.parse_args(argv)
    summary = lt.build_summary(records, args, started_at_utc="2026-12-28T00:00:00+00:00", max_in_flight_seen=4)
    summary["interrupted"] = False
    base = evid / directory
    lt.write_csv(records, base / f"{name}.csv")
    (base / f"{name}.json").write_text(json.dumps(summary), encoding="utf-8")
    with open(evid / "exit-codes.tsv", "a", encoding="utf-8") as handle:
        handle.write(f"{name}\t{1 if summary['threshold_exceeded'] else 0}\n")
    if server is not None:
        (base / f"{name}.server-jobs.txt").write_text("".join(f"{j}\n" for j in server), encoding="utf-8")
        (base / f"{name}.states.tsv").write_text("".join(f"{j}\t{st}\t1\n" for j, st in server.items()),
                                                 encoding="utf-8")
        (base / f"{name}.drain.txt").write_text(drain + "\n", encoding="utf-8")
    return summary


def s2_argv(rate: float) -> list[str]:
    """The M6a command line of one S2 rate, as the workflow builds it."""
    return ["--mode", "jobs", "--rate", f"{rate:g}", "--warmup", ENV["S2_WARMUP_S"], "--duration", ENV["S2_DURATION_S"],
            "--max-in-flight", ENV["S2_MAX_IN_FLIGHT"], "--poll-interval", ENV["S2_POLL_INTERVAL_S"],
            "--poll-timeout", ENV["POLL_TIMEOUT_S"], "--request-timeout", ENV["REQUEST_TIMEOUT_S"]]


def s2_rate(analyzer: Path, evid: Path, rate: float, failures=None, *, states=None, drain="drained=1 queues_idle=1"):
    """Write and analyze one S2 rate (`py m6a s2 ...`); return its analysis record.

    `states` overrides the server's final status of chosen job IDs.
    """
    records, server = jobs_records(rate, float(ENV["S2_WARMUP_S"]), float(ENV["S2_DURATION_S"]), failures)
    server.update(states or {})
    name = f"s2-rate{rate:g}"
    write_m6a(evid, "s2", name, s2_argv(rate), records, server=server, drain=drain)
    done = run_analyzer(analyzer, evid, "m6a", "s2", name, "sustained", f"{rate:g}")
    assert done.returncode == 0, done.stderr
    return analysis(evid, name)


def s2_verdict(analyzer: Path, evid: Path, rates: str) -> tuple[str, str]:
    """Run `py s2` for the given S2_RATES and return its (status, detail)."""
    done = run_analyzer(analyzer, evid, "s2", S2_RATES=rates)
    assert done.returncode == 0, done.stderr
    return verdicts(evid)["S2-SUSTAINED"]


def measured_index(rate: float, offset_in_window: float) -> int:
    """Index of the S2 request that starts `offset_in_window` seconds into the measured window."""
    return int(round((float(ENV["S2_WARMUP_S"]) + offset_in_window) * rate))


# --- S2 -------------------------------------------------------------------------------------------


def test_a_rate_where_every_request_succeeded_is_sustained_and_passes(analyzer, evid):
    """A clean run: every request ok, every job COMPLETED, backlog bounded -> sustained, PASS."""
    record = s2_rate(analyzer, evid, 2)
    assert record["requests"]["succeeded"] == record["requests"]["measured"] == 120
    assert record["all_phases"]["not_ok"] == 0 and record["backlog"]["bounded"] is True
    status, detail = s2_verdict(analyzer, evid, "2")
    assert status == "PASS", detail
    assert analysis(evid, "s2")["highest_sustained_rate"] == 2


def test_jobs_that_complete_after_the_client_poll_timeout_are_failed_requests(analyzer, evid):
    """Poll timeouts disqualify a rate even though the server completed those jobs later."""
    s2_rate(analyzer, evid, 2)
    timeouts = {measured_index(4, t): lt.POLL_TIMEOUT for t in (5, 20, 40)}
    record = s2_rate(analyzer, evid, 4, timeouts)
    jobs = record["jobs"]
    assert jobs["completed_after_client_poll_timeout"] == 3
    assert jobs["final_status"] == {"COMPLETED": jobs["created_on_server"]}  # all done on the server ...
    assert record["requests"]["succeeded"] == record["requests"]["measured"] - 3  # ... but not for the client
    assert record["client_latency"]["count"] == record["requests"]["succeeded"]  # latencies: successes only
    status, detail = s2_verdict(analyzer, evid, "2 4")
    rate4 = next(r for r in analysis(evid, "s2")["rates"] if r["rate"] == 4)
    assert rate4["sustained"] is False
    assert any("poll_timeout 3" in w for w in rate4["why_not"])
    assert any("after the client's poll timeout" in w for w in rate4["why_not"])
    assert analysis(evid, "s2")["highest_sustained_rate"] == 2
    assert status == "PASS", detail  # 2/s qualified; 4/s is reported as not sustained


def test_a_scenario_whose_only_rate_had_poll_timeouts_is_not_a_pass(analyzer, evid):
    """No false PASS: when no tested rate is sustained, S2 is INCONCLUSIVE."""
    s2_rate(analyzer, evid, 4, {measured_index(4, 30): lt.POLL_TIMEOUT})
    status, detail = s2_verdict(analyzer, evid, "4")
    assert status == "INCONCLUSIVE" and "no tested rate was sustained" in detail
    assert analysis(evid, "s2")["highest_sustained_rate"] is None


@pytest.mark.parametrize("outcome", [lt.REQUEST_TIMEOUT, lt.TRANSPORT_ERROR, lt.BAD_RESPONSE, lt.HTTP_OTHER,
                                     lt.DROPPED])
def test_any_other_failed_request_disqualifies_the_rate(analyzer, evid, outcome):
    """Timeouts, transport errors, bad responses, other HTTP errors and drops are failures, not successes."""
    record = s2_rate(analyzer, evid, 2, {measured_index(2, 30): outcome})
    assert record["requests"]["succeeded"] == record["requests"]["measured"] - 1
    status, _ = s2_verdict(analyzer, evid, "2")
    assert status != "PASS"
    assert analysis(evid, "s2")["rates"][0]["sustained"] is False


def test_a_failure_during_the_warm_up_also_disqualifies_the_rate(analyzer, evid):
    """Measured requests all succeeded, but a warm-up request failed: not sustained, not a PASS."""
    record = s2_rate(analyzer, evid, 2, {0: lt.TRANSPORT_ERROR})
    assert record["requests"]["succeeded"] == record["requests"]["measured"]
    status, _ = s2_verdict(analyzer, evid, "2")
    assert status != "PASS"
    assert any("transport_error 1" in w for w in analysis(evid, "s2")["rates"][0]["why_not"])


@pytest.mark.parametrize("outcome", [lt.JOB_FAILED, lt.HTTP_429, lt.HTTP_5XX])
def test_failed_jobs_and_http_429_or_5xx_fail_the_scenario(analyzer, evid, outcome):
    """With the raised limiter, 429/5xx are unexpected; a FAILED job is an application failure."""
    s2_rate(analyzer, evid, 2, {measured_index(2, 30): outcome})
    status, _ = s2_verdict(analyzer, evid, "2")
    assert status == "FAIL"


def test_an_unfinished_job_with_idle_queues_is_lost_and_fails(analyzer, evid):
    """A job the client gave up on, still QUEUED although the queues are idle, is lost: FAIL."""
    index = measured_index(2, 30)
    lost = str(uuid.UUID(int=index + 1))
    record = s2_rate(analyzer, evid, 2, {index: lt.POLL_TIMEOUT}, states={lost: "QUEUED"},
                     drain="drained=0 queues_idle=1")
    assert record["problems"] == []  # the only defect is the lost job
    assert record["jobs"]["lost"] == 1
    status, detail = s2_verdict(analyzer, evid, "2")
    assert status == "FAIL" and "lost" in detail


def test_an_unfinished_job_with_busy_queues_is_pending_not_passed(analyzer, evid):
    """A job the client gave up on, still queued at the drain deadline with busy queues, is pending."""
    index = measured_index(2, 30)
    pending = str(uuid.UUID(int=index + 1))
    record = s2_rate(analyzer, evid, 2, {index: lt.POLL_TIMEOUT}, states={pending: "QUEUED"},
                     drain="drained=0 queues_idle=0")
    assert record["jobs"]["pending_at_drain_deadline"] == 1 and record["jobs"]["lost"] == 0
    status, detail = s2_verdict(analyzer, evid, "2")
    assert status == "INCONCLUSIVE" and "still queued at the drain deadline" in detail


def test_a_rate_skipped_by_the_time_budget_is_inconclusive(analyzer, evid):
    """A rate the budget did not start keeps the scenario from passing."""
    s2_rate(analyzer, evid, 2)
    (evid / "skipped.tsv").write_text("s2-rate8\tworst case 416s; 100s left in the step\n", encoding="utf-8")
    status, detail = s2_verdict(analyzer, evid, "2 8")
    assert status == "INCONCLUSIVE" and "s2-rate8 skipped" in detail


def test_the_summary_reports_sustained_rates_and_late_completions_separately(analyzer, evid):
    """summary.md shows each rate's ok/measured, poll timeouts (completed later) and sustained verdict."""
    s2_rate(analyzer, evid, 2)
    s2_rate(analyzer, evid, 4, {measured_index(4, t): lt.POLL_TIMEOUT for t in (5, 20)})
    s2_verdict(analyzer, evid, "2 4")
    done = run_analyzer(analyzer, evid, "summary", S2_RATES="2 4")
    assert done.returncode == 0, done.stderr
    text = (evid / "summary.md").read_text(encoding="utf-8")
    section = text.split("## S2", 1)[1].split("## S3", 1)[0]
    rows = {line.split(" | ")[0]: line for line in section.splitlines() if line.startswith(("| 2 |", "| 4 |"))}
    assert "| 120 / 120 | 0 | 0 (0) |" in rows["| 2"] and rows["| 2"].endswith("| true | true |")
    assert "| 238 / 240 | 2 | 2 (2) |" in rows["| 4"] and rows["| 4"].endswith("| false |")
    assert "Highest sustained rate (every request ok, every job COMPLETED, backlog bounded): **2 jobs/s**" in text
    assert verdicts(evid)["SUMMARY"][0] == "FAIL"  # S1, S3 and S4 were never run in this test


# --- S4 -------------------------------------------------------------------------------------------


def s4_run(analyzer: Path, evid: Path, requests: list[tuple[float, str]], concurrency: int = 1):
    """Write and analyze one S4 run (`py m6a s4 ...`) and return the S4 (status, detail)."""
    warmup = float(ENV["S4_WARMUP_S"])
    name = f"s4-conc{concurrency}"
    write_m6a(evid, "s4", name, ["--mode", "predict", "--concurrency", str(concurrency), "--warmup", ENV["S4_WARMUP_S"],
                                 "--duration", ENV["S4_DURATION_S"], "--request-timeout", ENV["REQUEST_TIMEOUT_S"]],
              predict_records(requests, warmup))
    assert run_analyzer(analyzer, evid, "m6a", "s4", name, "predict", str(concurrency)).returncode == 0
    assert run_analyzer(analyzer, evid, "s4", S4_CONCURRENCY=str(concurrency)).returncode == 0
    return verdicts(evid)["S4-PREDICT"]


@pytest.mark.parametrize("outcome", [lt.REQUEST_TIMEOUT, lt.HTTP_5XX, lt.TRANSPORT_ERROR, lt.HTTP_OTHER,
                                     lt.BAD_RESPONSE, lt.HTTP_429])
def test_one_successful_and_one_failed_prediction_fails_s4(analyzer, evid, outcome):
    """One ok and one failed measured prediction: S4 must FAIL, whatever the failure."""
    status, detail = s4_run(analyzer, evid, [(6.0, lt.OK), (7.0, outcome)])
    assert status == "FAIL", detail
    assert "1/2 measured requests succeeded" in detail and f"{outcome} 1" in detail


def test_a_failed_warm_up_prediction_fails_s4(analyzer, evid):
    """Every request counts, the warm-up included."""
    status, detail = s4_run(analyzer, evid, [(1.0, lt.REQUEST_TIMEOUT), (6.0, lt.OK), (7.0, lt.OK)])
    assert status == "FAIL" and "request_timeout 1" in detail


def test_predictions_that_all_succeeded_pass_s4(analyzer, evid):
    """All predictions ok: PASS, with the latencies reported."""
    status, detail = s4_run(analyzer, evid, [(1.0, lt.OK)] + [(6.0 + k, lt.OK) for k in range(10)])
    assert status == "PASS", detail
    assert "10/10 ok" in detail and "p50/p95/p99 200.0/200.0/200.0 ms" in detail


# --- S3 -------------------------------------------------------------------------------------------


def s3_run(analyzer: Path, evid: Path, burst_failures: dict[int, str], recovery_failures=None):
    """Write and analyze the S3 burst (30 jobs in 1 s, 10 accepted) and recovery; return (status, detail)."""
    rate, poll, rt = float(ENV["S3_BURST_RATE"]), ENV["POLL_TIMEOUT_S"], ENV["REQUEST_TIMEOUT_S"]
    shed = {k: lt.HTTP_429 for k in range(10, 30)}
    records, server = jobs_records(rate, 0, float(ENV["S3_BURST_DURATION_S"]), {**shed, **burst_failures})
    write_m6a(evid, "s3", "s3-burst", ["--mode", "jobs", "--rate", f"{rate:g}", "--warmup", "0", "--duration",
                                       ENV["S3_BURST_DURATION_S"], "--max-in-flight", "32", "--poll-timeout", poll,
                                       "--max-error-rate", "1", "--request-timeout", rt], records, server=server)
    records, server = jobs_records(1, 0, float(ENV["S3_RECOVERY_DURATION_S"]), recovery_failures)
    write_m6a(evid, "s3", "s3-recovery", ["--mode", "jobs", "--rate", "1", "--warmup", "0", "--duration",
                                          ENV["S3_RECOVERY_DURATION_S"], "--poll-timeout", poll,
                                          "--request-timeout", rt], records, server=server)
    assert run_analyzer(analyzer, evid, "m6a", "s3", "s3-burst", "burst", f"{rate:g}").returncode == 0
    assert run_analyzer(analyzer, evid, "m6a", "s3", "s3-recovery", "recovery", "1").returncode == 0
    assert run_analyzer(analyzer, evid, "s3").returncode == 0
    return verdicts(evid)["S3-BURST"]


def test_a_burst_shed_with_429_and_a_clean_recovery_pass_s3(analyzer, evid):
    """10 accepted and completed, 20 HTTP 429, recovery 3/3: PASS."""
    status, detail = s3_run(analyzer, evid, {})
    assert status == "PASS", detail
    assert "10 accepted, 20 HTTP 429, 10 completed" in detail


@pytest.mark.parametrize("outcome", [lt.POLL_TIMEOUT, lt.REQUEST_TIMEOUT, lt.TRANSPORT_ERROR, lt.HTTP_5XX])
def test_a_burst_request_failing_other_than_with_429_fails_s3(analyzer, evid, outcome):
    """Only HTTP 429 is expected in the burst; any other failure is a FAIL."""
    status, detail = s3_run(analyzer, evid, {3: outcome})
    assert status == "FAIL" and "other than with HTTP 429" in detail


def test_a_recovery_poll_timeout_fails_s3(analyzer, evid):
    """The recovery run must be fully successful; a late-completing job is still a failed request."""
    status, detail = s3_run(analyzer, evid, {}, {1: lt.POLL_TIMEOUT})
    assert status == "FAIL" and "recovery: 2/3 measured requests succeeded" in detail


def test_skipped_s3_units_are_inconclusive(analyzer, evid):
    """S3 not started by the time budget: INCONCLUSIVE, never PASS."""
    (evid / "skipped.tsv").write_text("s3-restart\tworst case 246s\ns3-burst\tnot started\n"
                                      "s3-recovery\tnot started\n", encoding="utf-8")
    assert run_analyzer(analyzer, evid, "s3").returncode == 0
    assert verdicts(evid)["S3-BURST"][0] == "INCONCLUSIVE"


# --- time budget ------------------------------------------------------------------------------------


def env_num(name: str) -> float:
    """A numeric workflow setting."""
    return float(ENV[name])


def budget(analyzer: Path, kind: str) -> tuple[int, int]:
    """Return the analyzer's (worst case, run limit) of one unit, as lib.sh's `admit` reads them."""
    done = run_analyzer(analyzer, Path("."), "budget", kind)
    assert done.returncode == 0, done.stderr
    worst, limit = done.stdout.split()
    return int(worst), int(limit)


# Every capped call of each unit, enumerated from the workflow steps (H: an `hcap` call,
# HELPER_TIMEOUT_S + HELPER_KILL_AFTER_S; P: a `py` call, PY_TIMEOUT_S + HELPER_KILL_AFTER_S;
# curl: seconds of curl --max-time). The waits are listed separately as (timeout setting,
# interval, helper calls per check). LOCAL is the slack for local text tools.
LOCAL = 10
ACCOUNTING_H, ACCOUNTING_P = 1 + 3, 1  # account_jobs: job_keys; job_states, queues, queues_idle; py job-ids
DRAIN_WAIT = ("DRAIN_TIMEOUT_S", 5, 2)  # drained: queues_idle and job_states
UNIT_CALLS = {
    # rm, run, exec, logs, stats, logs --timestamps, stop, rm; py docker-stats; 2 metrics reads of 5 s
    "s1-batch": {"H": 8, "P": 1, "curl": 2 * 5, "extra": 20, "waits": [("WORKER_READY_TIMEOUT_S", 5, 1)]},
    # config, compose ps, rabbitmq-diagnostics, INFO, api_limiter, docker ps, 2 queue_field, queues;
    # cip and has_process_metrics (3 s) for the worker and each scheduler
    "stack": {"H": 9 + 1 + 4, "P": 0, "curl": (1 + 4) * 3, "extra": 0,
              "waits": [("STACK_READY_WAIT_S", 3, 3), ("STACK_READY_WAIT_S", 3, 1)]},
    "s2-run": {"H": 1 + ACCOUNTING_H, "P": ACCOUNTING_P + 1, "curl": 0, "extra": 0, "waits": [DRAIN_WAIT]},
    "s4-run": {"H": 0, "P": 1, "curl": 0, "extra": 0, "waits": []},
    "s3-restart": {"H": 1, "P": 0, "curl": 0, "extra": "S3_REFILL_WAIT_S", "waits": []},
    "s3-burst": {"H": 1 + ACCOUNTING_H, "P": ACCOUNTING_P + 1, "curl": 0, "extra": 0, "waits": [DRAIN_WAIT]},
    "s3-recovery": {"H": 1 + ACCOUNTING_H, "P": ACCOUNTING_P + 1, "curl": 0, "extra": "S3_REFILL_WAIT_S",
                    "waits": [DRAIN_WAIT]},
}


def expected_budget(kind: str) -> tuple[float, float]:
    """Independent restatement of each unit's worst case from UNIT_CALLS and the env bounds.

    worst = run limit + its KILL_AFTER_S grace (+ the sampler stop where a load runs)
    + every wait (timeout + interval + its checks' calls) + every capped call at its
    cap plus HELPER_KILL_AFTER_S + curl time + extra fixed waits + LOCAL.
    """
    e = env_num
    rt, poll, margin, kill = e("REQUEST_TIMEOUT_S"), e("POLL_TIMEOUT_S"), e("LOAD_START_MARGIN_S"), e("KILL_AFTER_S")
    grace = e("HELPER_KILL_AFTER_S")
    h, p, stop = e("HELPER_TIMEOUT_S") + grace, e("PY_TIMEOUT_S") + grace, e("SAMPLER_STOP_WAIT_S") + 6
    limits = {
        "s1-batch": e("M6B_LIMIT_S"),
        "stack": e("STACK_UP_TIMEOUT_S"),
        "s2-run": e("S2_WARMUP_S") + e("S2_DURATION_S") + rt + poll + margin,
        "s4-run": e("S4_WARMUP_S") + e("S4_DURATION_S") + rt + margin,
        "s3-restart": e("API_RESTART_TIMEOUT_S"),
        "s3-burst": e("S3_BURST_DURATION_S") + rt + poll + margin,
        "s3-recovery": e("S3_RECOVERY_DURATION_S") + rt + poll + margin,
    }
    calls, limit = UNIT_CALLS[kind], limits[kind]
    runs_load = kind not in ("stack", "s3-restart")
    extra = e(calls["extra"]) if isinstance(calls["extra"], str) else calls["extra"]
    waits = sum(e(timeout) + interval + per_check * h for timeout, interval, per_check in calls["waits"])
    worst = (limit + kill + (stop if runs_load else 0) + waits + calls["H"] * h + calls["P"] * p
             + calls["curl"] + extra + LOCAL)
    return worst, limit


UNITS = ["s1-batch", "stack", "s2-run", "s4-run", "s3-restart", "s3-burst", "s3-recovery"]


@pytest.mark.parametrize("kind", UNITS)
def test_each_unit_budget_matches_an_independent_calculation(analyzer, kind):
    """The analyzer's worst case and run limit equal the hand calculation from the env bounds."""
    worst, limit = expected_budget(kind)
    assert budget(analyzer, kind) == (math.ceil(worst), math.ceil(limit))


def test_the_reviewed_worst_cases(analyzer):
    """The current bounds give these worst cases (seconds): S2 486 per rate, S3 1068 in all."""
    assert {kind: budget(analyzer, kind)[0] for kind in UNITS} == {
        "s1-batch": 576, "stack": 916, "s2-run": 486, "s4-run": 146,
        "s3-restart": 226, "s3-burst": 417, "s3-recovery": 425,
    }
    assert budget(analyzer, "s2-run")[1] == 165 and budget(analyzer, "s3-burst")[1] == 96


def test_an_unknown_budget_unit_is_refused(analyzer):
    """`admit` must never get a number for a unit the budget does not know."""
    done = run_analyzer(analyzer, Path("."), "budget", "s9-run")
    assert done.returncode == 2 and not done.stdout.strip()


SCENARIO_STEPS = {
    "S1 - ": [("s1-batch", len(ENV["BATCH_SIZES"].split()))],
    "Start the Compose stack": [("stack", 1)],
    "S2 - ": [("s2-run", len(ENV["S2_RATES"].split()))],
    "S4 - ": [("s4-run", len(ENV["S4_CONCURRENCY"].split()))],
    "S3 - ": [("s3-restart", 1), ("s3-burst", 1), ("s3-recovery", 1)],
}


@pytest.mark.parametrize("prefix", list(SCENARIO_STEPS))
def test_each_scenario_step_timeout_holds_the_worst_case_of_all_its_units(analyzer, prefix):
    """timeout-minutes, less the analysis margin, covers every unit's worst case plus its admit; step_begin agrees.

    Each `admit` runs `py budget` (at most PY_TIMEOUT_S + HELPER_KILL_AFTER_S) before it reads the clock.
    """
    s = step(prefix)
    begin = re.search(r"^step_begin (\d+)$", s["run"], re.M)
    assert begin and int(begin.group(1)) == s["timeout-minutes"]
    admit_cost = env_num("PY_TIMEOUT_S") + env_num("HELPER_KILL_AFTER_S")
    worst = sum(count * (budget(analyzer, kind)[0] + admit_cost) for kind, count in SCENARIO_STEPS[prefix])
    assert s["timeout-minutes"] * 60 - env_num("STEP_MARGIN_S") >= worst
    for kind, _ in SCENARIO_STEPS[prefix]:
        assert re.search(rf"\badmit {kind} ", s["run"]), f"{prefix}: no admit for {kind}"


def test_setup_steps_and_the_cleanup_reserve_fit_the_job_timeout():
    """Setup timeouts + cleanup reserve + safety <= 55 min; the reserve is the sum of the always() steps."""
    assert JOB["timeout-minutes"] == int(ENV["JOB_TIMEOUT_MIN"]) == 55
    assert all("timeout-minutes" in s for s in STEPS), [s["name"] for s in STEPS if "timeout-minutes" not in s]
    always = [s for s in STEPS if s.get("if") == "${{ always() }}"]
    assert [s["name"] for s in always] == [
        "Collect evidence", "Tear down (background processes, containers, credentials)", "Write the benchmark summary",
        "Scan evidence for secrets", "Upload evidence", "Verdict"]
    assert sum(s["timeout-minutes"] for s in always) == int(ENV["CLEANUP_RESERVE_MIN"])
    scenario = [s for s in STEPS if any(s["name"].startswith(p) for p in SCENARIO_STEPS)]
    setup = [s for s in STEPS if s not in always and s not in scenario]
    assert STEPS.index(setup[-1]) < STEPS.index(scenario[0])  # every setup step runs before the scenarios
    setup_min = sum(s["timeout-minutes"] for s in setup)
    scenario_deadline_min = (int(ENV["JOB_TIMEOUT_MIN"]) - int(ENV["CLEANUP_RESERVE_MIN"])
                             - env_num("JOB_SAFETY_S") / 60)
    assert setup_min <= scenario_deadline_min  # setup can never eat the cleanup reserve
    assert setup_min + int(ENV["CLEANUP_RESERVE_MIN"]) + env_num("JOB_SAFETY_S") / 60 <= JOB["timeout-minutes"]


def test_inner_timeouts_fit_their_steps():
    """The build's and the broker pulls' own `timeout` limits fit inside their step timeouts."""
    build = step("Build the core and ml images")
    limits = [int(n) for n in re.findall(r"^timeout (\d+) docker", build["run"], re.M)]
    assert len(limits) == 3 and sum(limits) + 60 <= build["timeout-minutes"] * 60
    pulls = step("Pull Redis and RabbitMQ")
    limits = [int(n) for n in re.findall(r"^timeout (\d+) docker pull", pulls["run"], re.M)]
    assert len(limits) == 2 and sum(limits) + 30 <= pulls["timeout-minutes"] * 60
    teardown = step("Tear down")
    assert re.search(r"timeout 180 docker compose", teardown["run"]) and 180 + 30 <= teardown["timeout-minutes"] * 60


def test_every_load_run_uses_the_budgeted_limits():
    """Each M6a/M6b run gets UNIT_LIMIT, KILL_AFTER_S and REQUEST_TIMEOUT_S; jobs runs get POLL_TIMEOUT_S."""
    lib = heredoc("LIBEOF")
    assert '--kill-after="$KILL_AFTER_S" "$limit"' in lib and '--request-timeout "$REQUEST_TIMEOUT_S"' in lib
    for prefix in ("S2 - ", "S4 - ", "S3 - "):
        run = step(prefix)["run"]
        calls = re.findall(r"run_load (\S+) (\S+) ", run)
        assert calls, prefix
        for unit, limit in calls:
            assert limit == '"$UNIT_LIMIT"', (prefix, unit, limit)
        # A call continues over lines that end with a backslash.
        for block in re.findall(r"run_load (?:[^\n]*\\\n)*[^\n]*", run):
            if "--mode jobs" not in block:
                continue
            assert '--poll-timeout "$POLL_TIMEOUT_S"' in block, block
    s1 = step("S1 - ")["run"]
    assert 'timeout --signal=INT --kill-after="$KILL_AFTER_S" "$UNIT_LIMIT"' in s1
    for prefix, compose in (("Start the Compose stack", '"${DC_BENCH[@]}" up'), ("S3 - ", '"${DC[@]}" up')):
        assert f'timeout --kill-after="$KILL_AFTER_S" "$UNIT_LIMIT" {compose}' in step(prefix)["run"]
    # The bounds stay inside M6a's own hard limits.
    assert env_num("POLL_TIMEOUT_S") <= lt.MAX_POLL_TIMEOUT_SECONDS
    assert env_num("REQUEST_TIMEOUT_S") <= lt.MAX_REQUEST_TIMEOUT_SECONDS
    assert env_num("S2_WARMUP_S") + env_num("S2_DURATION_S") <= lt.MAX_TOTAL_SECONDS


BUDGETED_STEPS = ("S1 - ", "Start the Compose stack", "S2 - ", "S4 - ", "S3 - ")
EXTERNAL = re.compile(r'(?<![\w"-])docker (?:exec|run|rm|logs|stats|stop|ps|inspect|compose)\b|"\$\{DC(?:_BENCH)?\[@\]\}"')
CAPPED = re.compile(r'(?:\bhcap|timeout (?:--signal=INT )?--kill-after="\$[A-Z_]+" '
                    r'(?:"\$[A-Z_]+"|\$\(\( [A-Z_]+ \+ \d+ \)\))) $')


def code_lines(text: str) -> list[str]:
    """The non-comment lines of a shell text."""
    return [line for line in text.splitlines() if not line.lstrip().startswith("#")]


def test_every_external_call_in_a_budgeted_unit_is_capped():
    """Every docker/compose call in lib.sh and the scenario steps is capped with a SIGKILL grace; so is py.

    Without this, a single hung call would make a unit's worst case unbounded. GNU
    timeout without --kill-after only sends SIGTERM and then waits, so every
    `timeout` here must carry --kill-after (directly or through `hcap`); curl needs
    --max-time.
    """
    lib = [line for line in code_lines(heredoc("LIBEOF")) if not line.lstrip().startswith(("DC=", "DC_BENCH="))]
    texts = {"lib.sh": lib, **{p: code_lines(step(p)["run"]) for p in BUDGETED_STEPS}}
    uncapped = []
    for where, lines in texts.items():
        for line in lines:
            for match in EXTERNAL.finditer(line):
                if not CAPPED.search(line[:match.start()]):
                    uncapped.append(f"{where}: {line.strip()}")
            if "curl " in line and "--max-time" not in line:
                uncapped.append(f"{where}: {line.strip()}")
            if '"$VENV/bin/python"' in line and "--kill-after" not in line and "sample_resources.py" not in line:
                uncapped.append(f"{where}: {line.strip()}")
            # A `timeout` command (not a --*-timeout flag or a variable) must carry --kill-after.
            if re.search(r'(?<![\w-])timeout (?!--kill-after|--signal=INT --kill-after)(?=["$\d-])', line):
                uncapped.append(f"{where}: no --kill-after: {line.strip()}")
    assert uncapped == []
    lib = heredoc("LIBEOF")
    assert 'py() { timeout --kill-after="$HELPER_KILL_AFTER_S" "$PY_TIMEOUT_S" "$VENV/bin/python" "$PY" "$@"; }' in lib
    assert 'hcap() { timeout --kill-after="$HELPER_KILL_AFTER_S" "$HELPER_TIMEOUT_S" "$@"; }' in lib


def count(pattern: str, text: str) -> int:
    """Occurrences of a regular expression in the non-comment lines of a shell text."""
    return len(re.findall(pattern, "\n".join(code_lines(text))))


def test_the_enumerated_calls_match_the_steps():
    """The call counts of UNIT_CALLS are what the steps and lib.sh actually do.

    A new helper call in a unit changes one of these counts, so the budget
    cannot silently fall behind the workflow.
    """
    capped = r"\bhcap "
    s1 = step("S1 - ")["run"]
    # 9 capped sites: serving (the wait), rm x2, run, logs on the failure path, exec, logs, stats, logs
    # --timestamps; the success path uses all but serving and the failure logs (7) plus stop: 8 calls.
    assert count(capped, s1) == 9
    assert count(r'timeout --kill-after="\$HELPER_KILL_AFTER_S" \$\(\( HELPER_TIMEOUT_S \+ 20 \)\) docker stop -t 20', s1) == 1
    assert count(r"\bpy docker-stats\b", s1) == 1 and count(r"curl -fsS --max-time 5 ", s1) == 2
    assert count(r'wait_until "\$WORKER_READY_TIMEOUT_S" 5 ', s1) == 1
    stack = step("Start the Compose stack")["run"]
    assert count(capped, stack) == 4  # compose config, compose ps, rabbitmq-diagnostics, docker ps
    assert count(r"\brcli ", stack) == 1 and count(r"\bapi_limiter\b", stack) == 1  # INFO; the limiter
    assert count(r"\bqueue_field\b", stack) == 3 and count(r"(?m)^\s*queues \|", stack) == 1  # wait, message, DLQ; baseline
    assert count(r"\bcip\b", stack) == 2 and count(r"\bhas_process_metrics\b", stack) == 2  # worker + per scheduler
    assert count(r'wait_until "\$STACK_READY_WAIT_S" 3 ', stack) == 2
    lib = heredoc("LIBEOF")
    account = re.search(r"account_jobs\(\) \{\n(.*?)\n\}\n", lib, re.S).group(1)
    assert count(r"\bjob_keys\b", account) == 1 and count(r"\bpy job-ids\b", account) == 1
    assert count(r'wait_until "\$DRAIN_TIMEOUT_S" 5 ', account) == 1
    assert count(r"\bjob_states\b", account) == 1 and count(r"\bqueues >", account) == 1
    assert count(r"\bqueues_idle\b(?!=)", account) == 2  # in the drain check and once after it (not the printf text)
    workers = re.search(r"healthy_workers\(\) \{\n(.*?)\n\}\n", lib, re.S).group(1)
    assert count(r"\brcli ", workers) + count(capped, workers) == 3  # TIME, SCAN, one pipelined HMGET
    for prefix, units in (("S2 - ", 1), ("S3 - ", 2)):
        run = step(prefix)["run"]
        assert count(r"\bjob_keys >", run) == units and count(r"\baccount_jobs\b", run) == units
    assert count(r"\bapi_limiter\b", step("S3 - ")["run"]) == 1


# --- lib.sh in a POSIX bash (Git Bash on Windows) ---------------------------------------------------


def find_bash() -> str | None:
    """Return a POSIX bash for lib.sh: Git Bash on Windows (never the WSL launcher), else `bash`."""
    if os.name != "nt":
        return shutil.which("bash")
    git = shutil.which("git")
    if not git:
        return None
    for root in Path(git).resolve().parents[:3]:
        candidate = root / "bin" / "bash.exe"
        if candidate.is_file():
            return str(candidate)
    return None


BASH = find_bash()

FAKE_DOCKER = r"""#!/usr/bin/env bash
# Fake `docker exec [-i] ml-serving-redis redis-cli ...` for healthy_workers: a TIME of
# 1000 s 500 ms and the worker hashes given in FAKE_WORKERS ("key|capacity|state|hb_ms" each line).
shift; [[ "$1" == -i ]] && shift; shift 2
case "$*" in
  TIME) printf '1000\n500000\n' ;;
  "--scan --pattern worker:*") printf '%s\n' "$FAKE_WORKERS" | cut -d'|' -f1 ;;
  "") while read -r _ key _; do
        line=$(printf '%s\n' "$FAKE_WORKERS" | grep "^$key|" || true)
        IFS='|' read -r _ cap state hb <<< "$line"
        printf '%s\n%s\n%s\n' "$cap" "$state" "$hb"
      done ;;
  *) exit 1 ;;
esac
"""


def healthy_workers(tmp_path: Path, workers: list[str]) -> str:
    """Run lib.sh's healthy_workers against FAKE_DOCKER and return what it prints."""
    bindir = tmp_path / "bin"
    bindir.mkdir(parents=True)
    (bindir / "docker").write_text(FAKE_DOCKER, encoding="utf-8", newline="\n")
    lib = tmp_path / "lib.sh"
    lib.write_text(heredoc("LIBEOF"), encoding="utf-8", newline="\n")
    script = (f'export PATH="$(cd "{bindir.as_posix()}" && pwd):$PATH"; chmod +x "{bindir.as_posix()}/docker"\n'
              f'source "{lib.as_posix()}"\nhealthy_workers\n')
    env = {**os.environ, **ENV, "FAKE_WORKERS": "\n".join(workers)}
    done = subprocess.run([BASH, "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", script], env=env,
                          capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def run_bash(script: str, **env: str) -> tuple[subprocess.CompletedProcess, float]:
    """Run a bash script with the workflow env; return the result and its wall time in seconds."""
    started = time.monotonic()
    done = subprocess.run([BASH, "--noprofile", "--norc", "-c", script], env={**os.environ, **ENV, **env},
                          capture_output=True, text=True, check=False)
    return done, time.monotonic() - started


@pytest.mark.skipif(BASH is None, reason="no POSIX bash (Git Bash) found")
def test_timeout_without_kill_after_waits_for_a_child_that_ignores_sigterm():
    """Evidence for the grace: GNU timeout alone sends SIGTERM and then waits for the child.

    A child that ignores SIGTERM (as a stuck CLI might) outlives a 1 s timeout; with
    --kill-after it is killed (exit 137) one grace period later.
    """
    stubborn = "bash -c 'trap \"\" TERM; sleep 3'"
    plain, plain_s = run_bash(f'timeout 1 {stubborn}; echo "rc=$?"')
    graced, graced_s = run_bash(f'timeout --kill-after=1 1 {stubborn}; echo "rc=$?"')
    assert "rc=124" in plain.stdout and plain_s >= 2.5  # the SIGTERM was ignored: the full 3 s ran
    assert "rc=137" in graced.stdout and graced_s < 2.8  # SIGKILL 1 s after SIGTERM


@pytest.mark.skipif(BASH is None, reason="no POSIX bash (Git Bash) found")
def test_hcap_and_py_end_a_child_that_ignores_sigterm(tmp_path):
    """lib.sh's hcap and py end within cap + grace even when the child ignores SIGTERM."""
    lib = tmp_path / "lib.sh"
    lib.write_text(heredoc("LIBEOF"), encoding="utf-8", newline="\n")
    stubborn = "trap '' TERM; sleep 20"
    done, seconds = run_bash(f'source "{lib.as_posix()}"; hcap bash -c "{stubborn}"; echo "rc=$?"',
                             HELPER_TIMEOUT_S="1", HELPER_KILL_AFTER_S="1")
    assert "rc=137" in done.stdout and seconds < 6, (done.stdout, done.stderr, seconds)
    fake_python = tmp_path / "venv" / "bin" / "python"
    fake_python.parent.mkdir(parents=True)
    fake_python.write_text(f"#!/usr/bin/env bash\n{stubborn}\n", encoding="utf-8", newline="\n")
    done, seconds = run_bash(f'chmod +x "{fake_python.as_posix()}"; source "{lib.as_posix()}"; py budget s2-run; echo "rc=$?"',
                             VENV=(tmp_path / "venv").as_posix(), PY="unused", PY_TIMEOUT_S="1", HELPER_KILL_AFTER_S="1")
    assert "rc=137" in done.stdout and seconds < 6, (done.stdout, done.stderr, seconds)


@pytest.mark.skipif(BASH is None, reason="no POSIX bash (Git Bash) found")
def test_healthy_workers_counts_with_one_pipelined_lookup(tmp_path):
    """Active, capacity > 0 and a heartbeat at most 10 s old count; draining, stale, empty or missing do not."""
    now_ms = 1000 * 1000 + 500
    workers = [f"worker:a|2|active|{now_ms - 1500}", f"worker:b|2|draining|{now_ms - 1500}",
               f"worker:c|2|active|{now_ms - 10001}", f"worker:d|0|active|{now_ms}", "worker:e|||",
               f"worker:f|1|active|{now_ms - 10000}"]
    assert healthy_workers(tmp_path, workers) == "2"  # a and f
    assert healthy_workers(tmp_path / "none", []) == "0"


def admit(tmp_path: Path, *, worst: int, step_left: int, job_elapsed: int) -> tuple[str, str]:
    """Source the embedded lib.sh, stub `py budget`, call `admit`; return (stdout, skipped.tsv text).

    `step_left` is the time left before the step deadline; `job_elapsed` how long
    ago the job started. Runs with `-e -o pipefail`, like a workflow step.
    """
    tmp_path.mkdir(parents=True, exist_ok=True)
    lib = tmp_path / "lib.sh"
    lib.write_text(heredoc("LIBEOF"), encoding="utf-8", newline="\n")
    evid = tmp_path / "evidence"
    evid.mkdir()
    script = (f'source "{lib.as_posix()}"\n'
              f'py() {{ echo "{worst} 77"; }}\n'
              f'STEP_DEADLINE=$(( $(date +%s) + {step_left} ))\n'
              'if admit s2-run s2-rate2; then echo "admitted $UNIT_LIMIT"; else echo skipped; fi\n')
    env = {**os.environ, **ENV, "EVID": evid.as_posix(), "WORK": tmp_path.as_posix(),
           "JOB_START": str(int(time.time()) - job_elapsed)}
    done = subprocess.run([BASH, "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", script], env=env,
                          capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    skipped = (evid / "skipped.tsv").read_text(encoding="utf-8") if (evid / "skipped.tsv").exists() else ""
    return done.stdout, skipped


@pytest.mark.skipif(BASH is None, reason="no POSIX bash (Git Bash) found")
def test_admit_starts_a_unit_that_fits_and_sets_its_limit(tmp_path):
    """Worst case 400 s, 600 s left in the step, job just started: admitted with its run limit."""
    out, skipped = admit(tmp_path, worst=400, step_left=600, job_elapsed=60)
    assert "admitted 77" in out and skipped == ""


@pytest.mark.skipif(BASH is None, reason="no POSIX bash (Git Bash) found")
def test_admit_skips_a_unit_that_would_overrun_its_step(tmp_path):
    """Worst case 400 s but only 300 s left in the step: skipped and recorded."""
    out, skipped = admit(tmp_path, worst=400, step_left=300, job_elapsed=60)
    assert "skipped" in out and skipped.startswith("s2-rate2\tworst case 400s")


@pytest.mark.skipif(BASH is None, reason="no POSIX bash (Git Bash) found")
def test_admit_skips_a_unit_that_would_eat_the_cleanup_reserve(tmp_path):
    """Plenty of step time, but the job's scenario deadline (55 - 12 min - 60 s) is near: skipped."""
    deadline = (int(ENV["JOB_TIMEOUT_MIN"]) - int(ENV["CLEANUP_RESERVE_MIN"])) * 60 - int(ENV["JOB_SAFETY_S"])
    out, skipped = admit(tmp_path, worst=400, step_left=3000, job_elapsed=deadline - 300)
    assert "skipped" in out and "before the cleanup reserve" in skipped
    out, _ = admit(tmp_path / "later", worst=200, step_left=3000, job_elapsed=deadline - 300)
    assert "admitted 77" in out  # 200 s + the 30 s analysis margin still fits in the 300 s left


@pytest.mark.skipif(BASH is None, reason="no POSIX bash (Git Bash) found")
def test_admit_refuses_when_the_budget_cannot_be_computed(tmp_path):
    """No number from `py budget`: the unit is skipped, never started without a budget."""
    lib = tmp_path / "lib.sh"
    lib.write_text(heredoc("LIBEOF"), encoding="utf-8", newline="\n")
    (tmp_path / "evidence").mkdir()
    script = (f'source "{lib.as_posix()}"\npy() {{ return 2; }}\nSTEP_DEADLINE=$(( $(date +%s) + 3000 ))\n'
              'if admit s2-run s2-rate2; then echo admitted; else echo skipped; fi\n')
    env = {**os.environ, **ENV, "EVID": (tmp_path / "evidence").as_posix(), "JOB_START": "0"}
    done = subprocess.run([BASH, "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", script], env=env,
                          capture_output=True, text=True, check=False)
    assert done.returncode == 0 and "skipped" in done.stdout, done.stderr
    assert "no time budget for s2-run" in (tmp_path / "evidence" / "skipped.tsv").read_text(encoding="utf-8")
