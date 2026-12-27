"""Fast tests for `scripts/load_test.py`, the M6a HTTP load generator.

No API, Redis or RabbitMQ is used: every request goes to an in-memory fake
of the API's routes through `httpx.MockTransport`. The tests cover the
statistics (nearest-rank percentiles), the open-loop schedule and the
closed-loop pacing, job polling (completion, failure, poll errors and the
poll timeout, with a fake clock), outcome counting (429, 5xx, timeouts,
failed jobs, bad responses, dropped arrivals), the backlog verdict, the CSV
and JSON outputs (folder creation, path checks before any load, atomic
writes, a failed CSV not blocking the JSON), interrupted runs (cancellation,
a real SIGINT, unexpected exceptions: partial evidence is saved, unfinished
requests are cancelled, the run never passes), the exit codes and argument
validation. Runs that use real
time last well under a second each, and the synthetic images are tiny
except in the one test that checks the default 640x480 size.
"""

import argparse
import asyncio
import csv
import importlib.util
import inspect
import itertools
import json
import signal
import sys
import time
import uuid
from io import BytesIO
from pathlib import Path

import httpx
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "load_test.py"


def load_script():
    """Import the load-test script as a module (it lives outside the `app` package).

    Called once at import time of this test file; returns the module.
    """
    spec = importlib.util.spec_from_file_location("load_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


lt = load_script()

CREATED_AT = "2026-12-27T17:00:00.000000+00:00"
UPDATED_AT_200_MS = "2026-12-27T17:00:00.200000Z"


class FakeApi:
    """In-memory stand-in for the API's `/health`, `/v1/predict` and `/v1/jobs` routes.

    Used as the handler of an `httpx.MockTransport`. POST answers cycle
    through `post_statuses` (an int status, or an exception instance to
    raise). A submitted job answers QUEUED to its first `queued_polls`
    polls, then `final_status` (or QUEUED forever when `final_status` is
    None), with `updated_at` 200 ms after `created_at`. `delay` seconds of
    real sleep simulate the service time of each POST, and the highest
    number of POSTs handled at once is kept in `max_in_flight`.
    """

    def __init__(self, *, health=200, post_statuses=(200,), queued_polls=0, final_status="COMPLETED",
                 delay=0.0, job_body=None):
        """Store the scripted behaviour; see the class docstring for each option."""
        self.health = health
        self.post_statuses = itertools.cycle(post_statuses)
        self.queued_polls = queued_polls
        self.final_status = final_status
        self.delay = delay
        self.job_body = job_body
        self.polls = {}
        self.posts = 0
        self.gets = 0
        self.in_flight = 0
        self.max_in_flight = 0
        self.job_ids = (str(uuid.UUID(int=n)) for n in itertools.count(1))

    def transport(self) -> httpx.MockTransport:
        """Return a mock transport that routes every request to `handle`.

        Called by the tests to build clients or to pass into `lt.main`.
        """
        return httpx.MockTransport(self.handle)

    async def handle(self, request: httpx.Request) -> httpx.Response:
        """Answer one request like the real API would, following the scripted behaviour.

        Called by `httpx.MockTransport` for every request the script sends.
        """
        path = request.url.path
        if request.method == "GET" and path == "/health":
            return httpx.Response(self.health, json={"status": "ok"})
        if request.method == "POST":
            self.posts += 1
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            try:
                if self.delay:
                    await asyncio.sleep(self.delay)
                status = next(self.post_statuses)
                if isinstance(status, Exception):
                    raise status
                if path == "/v1/predict":
                    return httpx.Response(status, json={"predictions": []})
                if status != 202:
                    return httpx.Response(status, json={"detail": "scripted error"})
                if self.job_body is not None:
                    return httpx.Response(202, json=self.job_body)
                job_id = next(self.job_ids)
                self.polls[job_id] = 0
                return httpx.Response(202, json={"job_id": job_id, "status": "QUEUED",
                                                 "status_url": f"/v1/jobs/{job_id}"})
            finally:
                self.in_flight -= 1
        if request.method == "GET" and path.startswith("/v1/jobs/"):
            self.gets += 1
            job_id = path.rsplit("/", 1)[1]
            self.polls[job_id] += 1
            if self.final_status is None or self.polls[job_id] <= self.queued_polls:
                return httpx.Response(200, json=job_status_body(job_id, "QUEUED"))
            return httpx.Response(200, json=job_status_body(job_id, self.final_status))
        return httpx.Response(404, json={"detail": "not found"})


def job_status_body(job_id: str, status: str) -> dict:
    """Build a `GET /v1/jobs/{id}` body shaped like `JobStatusResponse`.

    Called by `FakeApi` and the polling tests; COMPLETED and FAILED bodies
    get `updated_at` 200 ms after `created_at`.
    """
    finished = status in ("COMPLETED", "FAILED")
    body = {"job_id": job_id, "status": status, "created_at": CREATED_AT,
            "updated_at": UPDATED_AT_200_MS if finished else CREATED_AT}
    if status == "COMPLETED":
        body["predictions"] = [{"label": "x", "score": 0.9}]
    if status == "FAILED":
        body["error"] = "Job image is no longer available."
    return body


class FakeClock:
    """Virtual clock: time moves only when a `sleep` finishes or a test advances `now`.

    Passed as the `clock` and `sleep` arguments of `poll_job` and `run_load`
    so that schedules, deadlines and lags can be checked exactly, without
    depending on the operating system's timer resolution.
    """

    def __init__(self) -> None:
        """Start the clock at 0 seconds."""
        self.now = 0.0

    def __call__(self) -> float:
        """Return the current virtual time in seconds."""
        return self.now

    async def sleep(self, seconds: float) -> None:
        """Sleep until `now + seconds`: let other ready tasks run once, then move the clock forward.

        If another task advanced the clock past the target meanwhile (a
        simulated blocked event loop), the clock stays where it is, like a
        real timer that fires late.
        """
        target = self.now + seconds
        await asyncio.sleep(0)
        self.now = max(self.now, target)


def scripted_client(responses) -> httpx.AsyncClient:
    """Return a client whose GETs answer from `responses` in order.

    Called by the polling tests; each item is an `httpx.Response` or an
    exception instance to raise.
    """
    answers = iter(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        """Return or raise the next scripted answer."""
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    return httpx.AsyncClient(base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(handler))


def poll(responses, *, interval=1.0, timeout=10.0):
    """Run `poll_job` against scripted answers with a fake clock.

    Called by the polling tests; returns the `PollResult` and the fake time
    at the end.
    """
    clock = FakeClock()

    async def go():
        """Poll one job and close the client afterwards."""
        async with scripted_client(responses) as client:
            return await lt.poll_job(client, "job", poll_interval=interval, poll_timeout=timeout,
                                     clock=clock, sleep=clock.sleep)

    return asyncio.run(go()), clock.now


def ok(status: str) -> httpx.Response:
    """Return a 200 job-status response with the given status."""
    return httpx.Response(200, json=job_status_body("job", status))


def read_csv_rows(path: Path) -> list[dict]:
    """Read a CSV written by the script into a list of dicts, closing the file afterwards.

    Called by `run_cli` and the output and interruption tests.
    """
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def run_cli(argv, api: FakeApi, tmp_path: Path):
    """Run `lt.main` with tiny images against `api`, writing CSV and JSON into `tmp_path`.

    Called by the end-to-end tests; returns the exit code, the summary dict
    and the CSV rows.
    """
    csv_path = tmp_path / "rows.csv"
    json_path = tmp_path / "summary.json"
    full = [*argv, "--images", "2", "--image-size", "32x24", "--csv", str(csv_path), "--json", str(json_path)]
    code = lt.main(full, transport=api.transport())
    summary = json.loads(json_path.read_text(encoding="utf-8")) if json_path.exists() else None
    rows = read_csv_rows(csv_path) if csv_path.exists() else None
    return code, summary, rows


# --- statistics and schedule -------------------------------------------------


def test_percentiles_use_nearest_rank():
    """p50/p95/p99 of 1..100 are 50, 95 and 99; one sample is its own percentile; bad input is refused."""
    values = [float(v) for v in range(1, 101)]
    assert lt.percentile_nearest_rank(values, 50) == 50.0
    assert lt.percentile_nearest_rank(values, 95) == 95.0
    assert lt.percentile_nearest_rank(values, 99) == 99.0
    assert lt.percentile_nearest_rank([7.0], 99) == 7.0
    assert lt.percentile_nearest_rank([3.0, 1.0, 2.0], 50) == 2.0
    with pytest.raises(ValueError):
        lt.percentile_nearest_rank([], 50)
    with pytest.raises(ValueError):
        lt.percentile_nearest_rank([1.0], 0)


def test_latency_stats_reports_none_without_samples():
    """An empty sample gives count 0 and None statistics, never 0 ms."""
    empty = lt.latency_stats([])
    assert empty["count"] == 0 and empty["p50_ms"] is None and empty["p99_ms"] is None
    stats = lt.latency_stats([10.0, 20.0, 30.0, 40.0])
    assert stats == {"count": 4, "min_ms": 10.0, "mean_ms": 25.0, "p50_ms": 20.0,
                     "p95_ms": 40.0, "p99_ms": 40.0, "max_ms": 40.0}


def test_arrival_schedule_is_exact_and_deterministic():
    """The open-loop schedule is k/rate below the total time, unaffected by float noise."""
    assert lt.arrival_offsets(4, 1.0) == [0.0, 0.25, 0.5, 0.75]
    assert len(lt.arrival_offsets(20, 0.4)) == 8  # 0.4 * 20 is 8.000000000000002
    assert len(lt.arrival_offsets(3, 1.0)) == 3
    assert len(lt.arrival_offsets(50, 300)) == 15000
    assert lt.arrival_offsets(2, 0.1) == [0.0]


def test_phase_boundary_counts_the_warmup_end_as_measured():
    """A start exactly at the end of the warm-up is measured; earlier starts are warm-up."""
    assert lt.phase_for_offset(0.099, 0.1) == lt.WARMUP
    assert lt.phase_for_offset(0.1, 0.1) == lt.MEASURED
    assert lt.phase_for_offset(0.0, 0.0) == lt.MEASURED


def test_synthetic_images_are_deterministic_640x480_jpegs():
    """The default images are 640x480 JPEGs; the same seed gives the same bytes and images differ."""
    from PIL import Image

    first = lt.make_synthetic_images(2, lt.DEFAULT_IMAGE_SIZE, seed=5)
    again = lt.make_synthetic_images(2, lt.DEFAULT_IMAGE_SIZE, seed=5)
    assert first == again
    assert first[0] != first[1]
    with Image.open(BytesIO(first[0])) as image:
        assert image.format == "JPEG" and image.size == (640, 480)


def test_http_status_and_exception_classification():
    """429, 5xx and other statuses map to their outcomes; httpx timeouts differ from connection errors."""
    assert lt.classify_http_status(429) == lt.HTTP_429
    assert lt.classify_http_status(503) == lt.HTTP_5XX
    assert lt.classify_http_status(500) == lt.HTTP_5XX
    assert lt.classify_http_status(400) == lt.HTTP_OTHER
    assert lt.classify_exception(httpx.ReadTimeout("slow")) == lt.REQUEST_TIMEOUT
    assert lt.classify_exception(httpx.PoolTimeout("pool")) == lt.REQUEST_TIMEOUT
    assert lt.classify_exception(httpx.ConnectError("refused")) == lt.TRANSPORT_ERROR


def test_server_latency_is_updated_minus_created():
    """`updated_at - created_at` is read in milliseconds; a missing or bad field gives None."""
    assert lt.parse_server_latency_ms(job_status_body("j", "COMPLETED")) == pytest.approx(200.0)
    assert lt.parse_server_latency_ms({"created_at": CREATED_AT}) is None
    assert lt.parse_server_latency_ms({"created_at": "yesterday", "updated_at": CREATED_AT}) is None
    assert lt.parse_server_latency_ms(None) is None


# --- polling (fake clock) ----------------------------------------------------


def test_poll_returns_when_the_job_completes():
    """QUEUED, PROCESSING, COMPLETED: three polls, two intervals of fake time, outcome ok."""
    result, elapsed = poll([ok("QUEUED"), ok("PROCESSING"), ok("COMPLETED")], interval=1.0)
    assert result.outcome == lt.OK and result.job_status == "COMPLETED"
    assert result.polls == 3 and result.poll_errors == 0
    assert elapsed == pytest.approx(2.0)
    assert lt.parse_server_latency_ms(result.body) == pytest.approx(200.0)


def test_poll_times_out_at_the_deadline():
    """A job that stays QUEUED is polled at 0, 1 and 2 s; at the 3 s deadline no request is sent and it times out."""
    result, elapsed = poll([ok("QUEUED")] * 10, interval=1.0, timeout=3.0)
    assert result.outcome == lt.POLL_TIMEOUT
    assert result.polls == 3 and result.job_status == "QUEUED"
    assert elapsed == pytest.approx(3.0)
    assert "not finished within 3 s" in result.error


def test_poll_keeps_going_after_poll_errors():
    """A 503, a connection error and an unknown status are poll errors; polling still sees COMPLETED."""
    answers = [httpx.Response(503), httpx.ConnectError("reset"), httpx.Response(200, json={"status": "WEIRD"}),
               ok("COMPLETED")]
    result, _ = poll(answers, interval=0.5)
    assert result.outcome == lt.OK
    assert result.polls == 4 and result.poll_errors == 3


def test_poll_reports_a_failed_job_with_its_error():
    """A FAILED job ends polling with the job_failed outcome and the job's error text."""
    result, _ = poll([ok("FAILED")])
    assert result.outcome == lt.JOB_FAILED
    assert result.error == "Job image is no longer available."


def test_poll_timeout_mentions_the_last_poll_error():
    """When every poll fails, the timeout message names the last poll error."""
    result, _ = poll([httpx.Response(500)] * 5, interval=1.0, timeout=2.0)
    assert result.outcome == lt.POLL_TIMEOUT and result.polls == 2 and result.poll_errors == 2
    assert "last poll error: poll HTTP 500" in result.error


# --- end-to-end runs against the fake API (real time, < 1 s each) -------------


def test_predict_open_loop_success_writes_csv_and_json(tmp_path, capsys):
    """Rate 20 for 0.1 s warm-up + 0.3 s: 8 requests, 6 measured, all 200; exit 0 with full outputs."""
    api = FakeApi(post_statuses=(200,))
    code, summary, rows = run_cli(["--mode", "predict", "--rate", "20", "--warmup", "0.1", "--duration", "0.3"],
                                  api, tmp_path)
    assert code == 0
    assert api.posts == 8
    assert summary["requests"] == {"total": 8, "warmup": 2, "measured": 6, "succeeded": 6,
                                   "max_in_flight_seen": summary["requests"]["max_in_flight_seen"]}
    assert summary["errors"]["total"] == 0 and summary["errors"]["rate"] == 0.0
    assert summary["throughput"]["offered_per_s"] == pytest.approx(20.0)
    assert summary["client_latency"]["count"] == 6
    assert {"p50_ms", "p95_ms", "p99_ms"} <= summary["client_latency"].keys()
    assert summary["backlog"]["bounded"] is None  # a 0.3 s window has only 4 backlog samples
    assert "insufficient samples" in summary["backlog"]["reason"]
    assert summary["throughput"]["measured_finished_after_window"] >= 0
    assert "definition" in summary["throughput"]
    assert "server_latency" not in summary and "polling" not in summary
    assert len(rows) == 8 and rows[0]["outcome"] == lt.OK and rows[0]["phase"] == lt.WARMUP
    assert rows[0]["scheduled_offset_s"] == "0.0"
    assert "Result: PASS" in capsys.readouterr().out


def test_jobs_mode_reports_client_and_server_latency(tmp_path):
    """Each job is QUEUED once, then COMPLETED: server latency 200 ms, client latency at least one poll interval."""
    api = FakeApi(post_statuses=(202,), queued_polls=1)
    code, summary, rows = run_cli(["--mode", "jobs", "--rate", "10", "--warmup", "0", "--duration", "0.3",
                                   "--poll-interval", "0.1"], api, tmp_path)
    assert code == 0
    assert summary["requests"]["measured"] == 3 and summary["requests"]["succeeded"] == 3
    assert api.gets == 6  # two polls per job
    assert summary["server_latency"]["p50_ms"] == pytest.approx(200.0)
    assert summary["server_latency"]["p99_ms"] == pytest.approx(200.0)
    # One 0.1 s poll interval, less up to one 15.6 ms tick: Windows asyncio timers run on time.monotonic.
    assert summary["client_latency"]["min_ms"] >= 80.0
    assert summary["submit_latency"]["count"] == 3
    polling = summary["polling"]
    assert polling["polls_total"] == 6 and polling["poll_errors_total"] == 0
    assert polling["poll_rate_per_s"] > 0 and polling["max_polls_per_s"] == 100
    assert all(row["job_status"] == "COMPLETED" and row["polls"] == "2" for row in rows)
    assert all(uuid.UUID(row["job_id"]) for row in rows)


def test_errors_are_counted_and_the_threshold_sets_the_exit_code(tmp_path):
    """Statuses 200, 429, 503, 400: one success, three errors; exit 1 by default, 0 when 100 % is allowed."""
    argv = ["--mode", "predict", "--rate", "20", "--warmup", "0", "--duration", "0.2"]
    code, summary, _ = run_cli(argv, FakeApi(post_statuses=(200, 429, 503, 400)), tmp_path)
    assert code == 1
    errors = summary["errors"]
    assert (errors["total"], errors["http_429"], errors["http_5xx"], errors["other"]) == (3, 1, 1, 1)
    assert errors["rate"] == pytest.approx(0.75)
    assert summary["client_latency"]["count"] == 1  # latencies only from successes
    assert summary["threshold_exceeded"] is True

    code, summary, _ = run_cli([*argv, "--max-error-rate", "1"], FakeApi(post_statuses=(200, 429, 503, 400)),
                               tmp_path)
    assert code == 0 and summary["threshold_exceeded"] is False


def test_timeouts_and_connection_errors_are_separate_outcomes(tmp_path):
    """An httpx read timeout counts as a timeout; a refused connection as another error."""
    api = FakeApi(post_statuses=(httpx.ReadTimeout("slow"), httpx.ConnectError("refused")))
    code, summary, _ = run_cli(["--mode", "predict", "--rate", "10", "--warmup", "0", "--duration", "0.2"],
                               api, tmp_path)
    assert code == 1
    assert summary["outcomes"][lt.REQUEST_TIMEOUT] == 1
    assert summary["outcomes"][lt.TRANSPORT_ERROR] == 1
    assert summary["errors"]["timeouts"] == 1 and summary["errors"]["other"] == 1


def test_failed_and_unfinished_jobs_are_counted(tmp_path):
    """FAILED jobs count as failed jobs; jobs that never finish hit the poll timeout and grow the backlog."""
    code, summary, _ = run_cli(["--mode", "jobs", "--rate", "10", "--warmup", "0", "--duration", "0.2"],
                               FakeApi(post_statuses=(202,), final_status="FAILED"), tmp_path)
    assert code == 1 and summary["errors"]["failed_jobs"] == 2
    assert summary["server_latency"]["count"] == 0  # only successful jobs give latencies

    code, summary, _ = run_cli(["--mode", "jobs", "--rate", "10", "--warmup", "0", "--duration", "0.3",
                                "--poll-interval", "0.1", "--poll-timeout", "0.2",
                                "--backlog-growth-tolerance", "0.5"],
                               FakeApi(post_statuses=(202,), final_status=None), tmp_path)
    assert code == 1
    assert summary["errors"]["poll_timeouts"] == 3 and summary["errors"]["timeouts"] == 3
    assert summary["backlog"]["samples"][-1] == 3
    assert summary["backlog"]["bounded"] is None  # 4 samples: no verdict (the pile-up is tested below)


def test_rejected_or_unreadable_submissions_are_not_polled(tmp_path):
    """A 429 on submit is never polled; a 202 without a valid job_id is a bad response."""
    api = FakeApi(post_statuses=(429,))
    code, summary, _ = run_cli(["--mode", "jobs", "--rate", "10", "--warmup", "0", "--duration", "0.2"],
                               api, tmp_path)
    assert code == 1 and summary["errors"]["http_429"] == 2 and api.gets == 0

    api = FakeApi(post_statuses=(202,), job_body={"job_id": "not-a-uuid"})
    code, summary, _ = run_cli(["--mode", "jobs", "--rate", "10", "--warmup", "0", "--duration", "0.1"],
                               api, tmp_path)
    assert code == 1 and summary["outcomes"][lt.BAD_RESPONSE] == 1 and api.gets == 0


def test_open_loop_drops_arrivals_at_the_in_flight_cap(tmp_path):
    """With 2 slots and 0.35 s responses, 8 of 10 arrivals are dropped; the backlog is not bounded."""
    api = FakeApi(post_statuses=(200,), delay=0.35)
    code, summary, rows = run_cli(["--mode", "predict", "--rate", "50", "--warmup", "0", "--duration", "0.2",
                                   "--max-in-flight", "2"], api, tmp_path)
    assert code == 1
    assert api.posts == 2 and api.max_in_flight == 2
    assert summary["outcomes"][lt.DROPPED] == 8
    assert summary["requests"]["max_in_flight_seen"] == 2
    assert summary["backlog"]["bounded"] is False
    assert "dropped" in summary["backlog"]["reason"]
    assert sum(row["outcome"] == lt.DROPPED for row in rows) == 8
    # Dropped arrivals are errors: they are counted in `other`, and the error identities still hold.
    req, err = summary["requests"], summary["errors"]
    assert err["other"] == 8 == summary["outcomes"][lt.DROPPED]
    assert err["total"] == (err["http_429"] + err["http_5xx"] + err["timeouts"] + err["failed_jobs"]
                            + err["other"]) == 8
    assert req["measured"] == req["succeeded"] + err["total"] == sum(summary["outcomes"].values()) == 10


def test_closed_loop_never_exceeds_its_concurrency(tmp_path):
    """Three clients with 50 ms responses never have more than three requests at the API at once."""
    api = FakeApi(post_statuses=(200,), delay=0.05)
    code, summary, _ = run_cli(["--mode", "predict", "--concurrency", "3", "--warmup", "0", "--duration", "0.3"],
                               api, tmp_path)
    assert code == 0
    assert api.max_in_flight <= 3
    assert summary["requests"]["max_in_flight_seen"] <= 3
    assert summary["requests"]["measured"] >= 3
    assert summary["config"]["load_model"] == "closed"
    assert summary["backlog"]["bounded"] is None and "closed loop" in summary["backlog"]["reason"]
    assert summary["generator"]["generator_saturated"] is None


def test_closed_loop_is_paced_to_the_rate_limit_even_against_an_instant_api(tmp_path):
    """Eight clients against instant answers still start at most about 50 requests per second."""
    api = FakeApi(post_statuses=(200,))
    code, summary, _ = run_cli(["--mode", "predict", "--concurrency", "8", "--warmup", "0", "--duration", "0.2"],
                               api, tmp_path)
    assert code == 0
    assert 1 <= api.posts <= 12  # 0.2 s at one start per 20 ms is 10, plus timing slack


def test_unhealthy_api_gets_no_load(tmp_path, capsys):
    """If /health is not 200, nothing is posted, no output files are written and the exit code is 2."""
    api = FakeApi(health=503)
    code, summary, rows = run_cli(["--mode", "predict", "--rate", "10", "--duration", "0.2"], api, tmp_path)
    assert code == 2
    assert api.posts == 0 and summary is None and rows is None
    assert "no load sent" in capsys.readouterr().err


# --- backlog verdict (pure) ---------------------------------------------------


def make_job(index: int, accepted: float, end: float, outcome: str) -> "lt.RequestRecord":
    """Build a measured jobs-mode record accepted and finished at the given offsets.

    Called by the backlog tests.
    """
    return lt.RequestRecord(index=index, phase=lt.MEASURED, mode="jobs", outcome=outcome, start_offset_s=accepted,
                            end_offset_s=end, accepted_offset_s=accepted)


def test_backlog_is_bounded_when_jobs_finish_and_unbounded_when_they_pile_up():
    """Jobs that finish in 0.2 s keep the backlog flat; jobs that never finish make it grow by one per second."""
    steady = [make_job(i, i * 0.5, i * 0.5 + 0.2, lt.OK) for i in range(20)]
    report = lt.backlog_report(steady, "jobs", 0.0, 10.0, tolerance=2.0)
    assert report["bounded"] is True and report["max"] <= 1

    piling = [make_job(i, float(i), 999.0, lt.POLL_TIMEOUT) for i in range(10)]
    report = lt.backlog_report(piling, "jobs", 0.0, 9.0, tolerance=2.0)
    assert report["samples"] == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert report["growth"] == pytest.approx(7.0)  # mean of 8..10 minus mean of 1..3
    assert report["bounded"] is False and "grew" in report["reason"]


def test_backlog_ignores_rejected_submissions():
    """A job rejected at submission (no 202) never enters the backlog."""
    rejected = lt.RequestRecord(index=0, phase=lt.MEASURED, mode="jobs", outcome=lt.HTTP_429,
                                start_offset_s=0.0, end_offset_s=0.01)
    report = lt.backlog_report([rejected], "jobs", 0.0, 9.0, tolerance=0.0)  # 10 samples: enough for a verdict
    assert report["max"] == 0 and report["bounded"] is True


# --- argument validation -------------------------------------------------------


def test_defaults_are_bounded_and_loopback():
    """The defaults use the local API, the 640x480 images and limits inside the hard caps."""
    args = lt.parse_args(["--mode", "jobs", "--rate", "2"])
    assert args.base_url == "http://127.0.0.1:8000"
    assert args.image_size == (640, 480) and args.images == 16
    assert args.warmup + args.duration <= lt.MAX_TOTAL_SECONDS
    assert args.max_in_flight <= lt.MAX_IN_FLIGHT
    assert args.poll_timeout <= lt.MAX_POLL_TIMEOUT_SECONDS
    assert args.max_error_rate == 0.0


@pytest.mark.parametrize(
    "extra",
    [
        [],  # neither --rate nor --concurrency
        ["--rate", "2", "--concurrency", "2"],
        ["--rate", "0"],
        ["--rate", "50.5"],
        ["--rate", "nan"],
        ["--rate", "2", "--duration", "0"],
        ["--rate", "2", "--duration", "301", "--warmup", "0"],
        ["--rate", "2", "--duration", "250", "--warmup", "60"],
        ["--rate", "2", "--warmup", "61"],
        ["--rate", "2", "--max-in-flight", "65"],
        ["--concurrency", "65", "--max-in-flight", "64"],
        ["--concurrency", "5", "--max-in-flight", "4"],
        ["--rate", "2", "--poll-timeout", "121"],
        ["--rate", "2", "--request-timeout", "121"],
        ["--rate", "2", "--poll-interval", "0.05"],
        ["--rate", "2", "--images", "0"],
        ["--rate", "2", "--images", "65"],
        ["--rate", "2", "--image-size", "640"],
        ["--rate", "2", "--image-size", "4096x480"],
        ["--rate", "2", "--max-error-rate", "1.5"],
        ["--rate", "2", "--backlog-growth-tolerance", "-1"],
        ["--rate", "2", "--base-url", "ftp://127.0.0.1:8000"],
        ["--rate", "2", "--base-url", "http://127.0.0.1:8000/?x=1"],
        ["--rate", "2", "--base-url", "http://example.com:8000"],
    ],
)
def test_invalid_arguments_are_refused(extra):
    """Every value outside the hard limits, or an unsafe base URL, ends with exit code 2 before any request."""
    with pytest.raises(SystemExit) as exc:
        lt.parse_args(["--mode", "predict", *extra])
    assert exc.value.code == 2


def test_limits_themselves_are_accepted():
    """The exact limits are allowed: 50 req/s, 64 in flight, 300 s in total, 120 s timeouts."""
    args = lt.parse_args(["--mode", "jobs", "--rate", "50", "--max-in-flight", "64", "--warmup", "60",
                          "--duration", "240", "--poll-timeout", "120", "--request-timeout", "120"])
    assert isinstance(args, argparse.Namespace)
    args = lt.parse_args(["--mode", "predict", "--concurrency", "64", "--max-in-flight", "64"])
    assert args.concurrency == 64


def test_non_local_hosts_need_an_explicit_flag():
    """A remote host is accepted only with --allow-non-local; localhost and ::1 count as local."""
    assert lt.parse_args(["--mode", "predict", "--rate", "1", "--base-url", "http://localhost:8000"])
    assert lt.parse_args(["--mode", "predict", "--rate", "1", "--base-url", "http://[::1]:8000"])
    args = lt.parse_args(["--mode", "predict", "--rate", "1", "--base-url", "http://10.0.0.5:8000",
                          "--allow-non-local"])
    assert args.allow_non_local is True


def test_script_never_talks_to_redis_or_rabbitmq_directly():
    """The script imports neither Redis nor RabbitMQ clients and names neither broker port."""
    source = SCRIPT.read_text(encoding="utf-8")
    for forbidden in ("import redis", "from redis", "aio_pika", "import pika", ":6379", ":5672", "app."):
        assert forbidden not in source


# --- corrective pass: clock, pacing, deadlines, lag, accounting -----------------


def test_default_clock_is_high_resolution_perf_counter():
    """`run_load` times everything with `time.perf_counter`, not the 15.6 ms Windows `time.monotonic`."""
    assert inspect.signature(lt.run_load).parameters["clock"].default is time.perf_counter
    assert time.get_clock_info("perf_counter").monotonic is True


def test_rate_pacer_hands_out_evenly_spaced_slots():
    """At 100 per second, five callers at the same moment wait 0, 10, 20, 30 and 40 ms; later callers do not wait."""
    clock = FakeClock()
    pacer = lt.RatePacer(100, clock, clock.sleep)
    assert [round(pacer.reserve(), 9) for _ in range(5)] == [0.0, 0.01, 0.02, 0.03, 0.04]
    clock.now = 1.0
    assert pacer.reserve() == 0.0
    assert round(pacer.reserve(), 9) == 0.01


def test_polls_of_many_jobs_together_stay_under_100_per_second():
    """Twenty jobs polling every 0.1 s (200/s unpaced) share the pacer and send at most 100 status requests per second."""
    gets = 0

    def handler(request: httpx.Request) -> httpx.Response:
        """Count each status request and keep every job QUEUED."""
        nonlocal gets
        gets += 1
        return ok("QUEUED")

    async def go() -> float:
        """Poll 20 jobs concurrently through one pacer and return the elapsed real time."""
        pacer = lt.RatePacer(lt.MAX_POLLS_PER_SECOND, time.perf_counter, asyncio.sleep)
        async with httpx.AsyncClient(base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(handler)) as client:
            started = time.perf_counter()
            results = await asyncio.gather(*(
                lt.poll_job(client, f"job-{n}", poll_interval=0.1, poll_timeout=0.4, clock=time.perf_counter,
                            sleep=asyncio.sleep, pacer=pacer)
                for n in range(20)))
            elapsed = time.perf_counter() - started
        assert all(r.outcome == lt.POLL_TIMEOUT for r in results)
        assert sum(r.polls for r in results) == gets
        return elapsed

    elapsed = asyncio.run(go())
    assert gets >= 20  # every job was polled at least once
    assert gets <= lt.MAX_POLLS_PER_SECOND * elapsed + 1  # slots are 10 ms apart, whatever the timer does


def deadline_client(clock: FakeClock, read_timeouts: list, *, slow: bool = False) -> httpx.AsyncClient:
    """Return a client that records each status request's read timeout; with `slow`, each GET uses all of it.

    Called by the poll-deadline tests. A slow GET advances the fake clock by
    its whole timeout and then raises `httpx.ReadTimeout`, like a server that
    never answers.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        """Record the timeout this GET was given, then answer QUEUED or time out."""
        timeout = request.extensions["timeout"]["read"]
        read_timeouts.append(timeout)
        if slow:
            clock.now += timeout
            raise httpx.ReadTimeout("no answer", request=request)
        return ok("QUEUED")

    return httpx.AsyncClient(base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(handler))


def test_each_status_request_timeout_is_bounded_by_the_remaining_time():
    """With a 2.5 s deadline and 1 s interval, the GETs get 2.5, 1.5 and 0.5 s; a smaller request timeout wins."""
    for request_timeout, expected in ((30.0, [2.5, 1.5, 0.5]), (1.0, [1.0, 1.0, 0.5])):
        clock = FakeClock()
        timeouts: list = []

        async def go():
            """Poll one never-finishing job against the recording client."""
            async with deadline_client(clock, timeouts) as client:
                return await lt.poll_job(client, "job", poll_interval=1.0, poll_timeout=2.5, clock=clock,
                                         sleep=clock.sleep, request_timeout=request_timeout)

        result = asyncio.run(go())
        assert result.outcome == lt.POLL_TIMEOUT
        assert timeouts == pytest.approx(expected)
        assert clock.now == pytest.approx(2.5)


def test_a_slow_status_request_cannot_run_past_the_poll_deadline():
    """A GET that never answers is cut off exactly at the 2.5 s deadline and polling ends there."""
    clock = FakeClock()
    timeouts: list = []

    async def go():
        """Poll one job whose status request hangs."""
        async with deadline_client(clock, timeouts, slow=True) as client:
            return await lt.poll_job(client, "job", poll_interval=1.0, poll_timeout=2.5, clock=clock,
                                     sleep=clock.sleep, request_timeout=120.0)

    result = asyncio.run(go())
    assert result.outcome == lt.POLL_TIMEOUT
    assert result.polls == 1 and result.poll_errors == 1
    assert timeouts == [pytest.approx(2.5)]
    assert clock.now == pytest.approx(2.5)  # not 2.5 s + the 120 s request timeout
    assert "ReadTimeout" in result.error


def fake_predict_factory(clock: FakeClock, blocking: dict[int, float]):
    """Return a stand-in for `run_predict_request` that answers instantly at virtual time.

    Called by the open-loop lag test. Request `i` in `blocking` holds the
    (virtual) event loop for that many seconds, like a slow response handler,
    which delays the starts of the requests scheduled after it.
    """

    async def fake(ctx, index, phase, scheduled):
        """Record a successful request that started at the current virtual time."""
        start = ctx.clock()
        clock.now += blocking.get(index, 0.0)
        return lt.RequestRecord(index=index, phase=phase, mode="predict", outcome=lt.OK,
                                start_offset_s=start - ctx.run_start, end_offset_s=ctx.clock() - ctx.run_start,
                                scheduled_offset_s=scheduled, client_latency_ms=0.0)

    return fake


def test_open_loop_lag_is_reported_and_keeps_the_scheduled_phase(monkeypatch):
    """A 0.25 s stall delays later starts; their phase follows the schedule, and the generator is flagged as saturated."""
    clock = FakeClock()
    monkeypatch.setattr(lt, "run_predict_request", fake_predict_factory(clock, {1: 0.25}))
    args = lt.parse_args(["--mode", "predict", "--rate", "10", "--warmup", "0.25", "--duration", "0.25"])
    records, _ = asyncio.run(lt.run_load(None, args, [b"img"], clock=clock, sleep=clock.sleep))

    assert [r.scheduled_offset_s for r in records] == pytest.approx([0.0, 0.1, 0.2, 0.3, 0.4])
    assert [r.start_offset_s for r in records] == pytest.approx([0.0, 0.1, 0.35, 0.35, 0.4])
    assert [r.phase for r in records] == [lt.WARMUP, lt.WARMUP, lt.WARMUP, lt.MEASURED, lt.MEASURED]
    summary = lt.build_summary(records, args, started_at_utc="t", max_in_flight_seen=1)
    generator = summary["generator"]
    assert generator["max_start_lag_s"] == pytest.approx(0.15)
    assert generator["p99_start_lag_s"] == pytest.approx(0.15)
    assert generator["saturation_threshold_s"] == pytest.approx(0.05)
    assert generator["generator_saturated"] is True
    assert summary["requests"]["measured"] == 2  # the late start of request 2 still counts as warm-up
    assert "WARNING: generator saturated" in lt.format_summary(summary)


def test_on_schedule_open_loop_is_not_saturated(monkeypatch):
    """Without stalls every start is on time: zero lag and no saturation flag."""
    clock = FakeClock()
    monkeypatch.setattr(lt, "run_predict_request", fake_predict_factory(clock, {}))
    args = lt.parse_args(["--mode", "predict", "--rate", "10", "--warmup", "0", "--duration", "0.5"])
    records, _ = asyncio.run(lt.run_load(None, args, [b"img"], clock=clock, sleep=clock.sleep))
    generator = lt.generator_report(records, args.rate)
    assert generator["max_start_lag_s"] == pytest.approx(0.0)
    assert generator["generator_saturated"] is False


def record(index, phase, start, end, outcome=lt.OK, latency=None):
    """Build a predict-mode record for the summary tests (latency defaults to end minus start)."""
    latency_ms = (end - start) * 1000 if latency is None else latency
    return lt.RequestRecord(index=index, phase=phase, mode="predict", outcome=outcome, start_offset_s=start,
                            end_offset_s=end, scheduled_offset_s=start, client_latency_ms=latency_ms)


def test_requests_finishing_after_the_window_count_in_latency_not_throughput():
    """A measured request that ends after the window adds a latency sample but no completion inside the window."""
    args = lt.parse_args(["--mode", "predict", "--rate", "1", "--warmup", "1", "--duration", "10"])
    records = [
        record(0, lt.WARMUP, 0.0, 1.5),  # warm-up request finishing inside the window
        record(1, lt.MEASURED, 2.0, 3.0),
        record(2, lt.MEASURED, 5.0, 5.1, outcome=lt.HTTP_429),
        record(3, lt.MEASURED, 10.5, 12.0),  # starts in the window (ends at 11 s), finishes after it
    ]
    summary = lt.build_summary(records, args, started_at_utc="t", max_in_flight_seen=1)
    tp = summary["throughput"]
    assert tp["completed_in_window"] == 2 and tp["completed_per_s"] == pytest.approx(0.2)
    assert tp["measured_finished_after_window"] == 1
    assert tp["offered_per_s"] == pytest.approx(0.3)
    assert summary["client_latency"]["count"] == 2
    assert summary["client_latency"]["max_ms"] == pytest.approx(1500.0)
    assert summary["requests"]["warmup"] == 1 and summary["requests"]["measured"] == 3


def test_every_request_is_accounted_for_exactly_once(tmp_path):
    """With six different answers, the outcomes sum to the measured count and the error parts sum to the total."""
    api = FakeApi(post_statuses=(200, 429, 503, 400, httpx.ReadTimeout("slow"), httpx.ConnectError("refused")))
    code, summary, rows = run_cli(["--mode", "predict", "--rate", "20", "--warmup", "0.1", "--duration", "0.3"],
                                  api, tmp_path)
    assert code == 1
    req, err, outcomes = summary["requests"], summary["errors"], summary["outcomes"]
    assert req["total"] == len(rows) == req["warmup"] + req["measured"] == 8
    assert sum(outcomes.values()) == req["measured"]
    assert req["succeeded"] + err["total"] == req["measured"]
    assert err["total"] == (err["http_429"] + err["http_5xx"] + err["timeouts"] + err["failed_jobs"]
                            + err["other"])
    assert err["timeouts"] == err["request_timeouts"] + err["poll_timeouts"]


def test_jobs_mode_closed_loop_polls_each_job_until_done(tmp_path):
    """Two closed-loop clients submit jobs one at a time and poll each to COMPLETED; never more than two in flight."""
    api = FakeApi(post_statuses=(202,), queued_polls=1)
    code, summary, rows = run_cli(["--mode", "jobs", "--concurrency", "2", "--warmup", "0", "--duration", "0.3",
                                   "--poll-interval", "0.1"], api, tmp_path)
    assert code == 0
    assert summary["requests"]["measured"] >= 2
    assert summary["requests"]["succeeded"] == summary["requests"]["measured"]
    assert summary["requests"]["max_in_flight_seen"] <= 2
    assert summary["polling"]["polls_total"] == 2 * len(rows) == api.gets
    assert all(row["outcome"] == lt.OK and row["polls"] == "2" for row in rows)
    assert summary["server_latency"]["p50_ms"] == pytest.approx(200.0)


@pytest.mark.parametrize("status", [200, 201, 400])
def test_job_submission_without_202_is_an_error_and_not_polled(tmp_path, status):
    """`POST /v1/jobs` answering 200, 201 or 400 instead of 202 is counted as another HTTP error; nothing is polled."""
    api = FakeApi(post_statuses=(status,))
    code, summary, _ = run_cli(["--mode", "jobs", "--rate", "10", "--warmup", "0", "--duration", "0.2"],
                               api, tmp_path)
    assert code == 1
    assert summary["outcomes"][lt.HTTP_OTHER] == 2 and summary["errors"]["other"] == 2
    assert api.gets == 0


def window_args(load: str = "--rate"):
    """Return parsed arguments for a 9 s measured window with no warm-up, open or closed loop."""
    value = "1" if load == "--rate" else "2"
    return lt.parse_args(["--mode", "jobs", load, value, "--warmup", "0", "--duration", "9"])


def test_backlog_verdict_edge_cases():
    """Closed loop and short windows give no verdict; drops always fail; the allowed growth scales with the level."""
    steady = [make_job(i, i * 0.5, i * 0.5 + 0.2, lt.OK) for i in range(20)]
    closed = lt.backlog_report(steady, "jobs", 0.0, 9.0, tolerance=2.0, closed_loop=True)
    assert closed["bounded"] is None and "closed loop" in closed["reason"]

    short = lt.backlog_report(steady, "jobs", 0.0, 4.0, tolerance=2.0)  # samples at 0..4 s: 5 samples
    assert len(short["samples"]) == 5 and short["bounded"] is None and "insufficient" in short["reason"]

    dropped = lt.RequestRecord(index=99, phase=lt.MEASURED, mode="jobs", outcome=lt.DROPPED,
                               start_offset_s=1.0, end_offset_s=1.0)
    assert lt.backlog_report([*steady, dropped], "jobs", 0.0, 4.0, tolerance=2.0)["bounded"] is False

    base = [make_job(i, -1.0, 999.0, lt.POLL_TIMEOUT) for i in range(100)]  # a steady backlog of 100
    plus5 = [make_job(100 + i, 6.5, 999.0, lt.POLL_TIMEOUT) for i in range(5)]
    report = lt.backlog_report(base + plus5, "jobs", 0.0, 9.0, tolerance=2.0)
    assert report["growth"] == pytest.approx(5.0) and report["allowed_growth"] == pytest.approx(10.0)
    assert report["bounded"] is True  # 5 > 2, but within 10 % of a backlog of 100

    plus12 = [make_job(100 + i, 6.5, 999.0, lt.POLL_TIMEOUT) for i in range(12)]
    assert lt.backlog_report(base + plus12, "jobs", 0.0, 9.0, tolerance=2.0)["bounded"] is False


def test_summary_marks_closed_loop_backlog_and_generator_as_not_applicable():
    """A closed-loop summary has no backlog verdict and no generator lag figures."""
    args = window_args("--concurrency")
    records = [make_job(i, float(i), float(i) + 0.2, lt.OK) for i in range(9)]
    summary = lt.build_summary(records, args, started_at_utc="t", max_in_flight_seen=2)
    assert summary["backlog"]["bounded"] is None
    assert summary["generator"] == {"max_start_lag_s": None, "p99_start_lag_s": None,
                                    "saturation_threshold_s": None, "generator_saturated": None}
    assert "no verdict" in lt.format_summary(summary)


# --- reliability: output paths, write failures, interruption --------------------


def test_missing_output_folders_are_created_and_a_normal_run_is_marked_complete(tmp_path):
    """Parent folders of `--csv` and `--json` are created; a finished run says interrupted=false, no output errors."""
    api = FakeApi(post_statuses=(200,))
    csv_path = tmp_path / "a" / "b" / "rows.csv"
    json_path = tmp_path / "c" / "summary.json"
    code = lt.main(["--mode", "predict", "--rate", "10", "--warmup", "0", "--duration", "0.2", "--images", "2",
                    "--image-size", "32x24", "--csv", str(csv_path), "--json", str(json_path)],
                   transport=api.transport())
    assert code == 0
    summary = json.loads(json_path.read_text(encoding="utf-8"))
    assert summary["interrupted"] is False and summary["output_errors"] == []
    assert len(read_csv_rows(csv_path)) == 2
    assert sorted(p.name for p in csv_path.parent.iterdir()) == ["rows.csv"]  # no probe or temp file left


@pytest.mark.parametrize("case", ["parent_is_a_file", "target_is_a_directory", "same_file"])
def test_unwritable_output_paths_stop_the_run_before_any_load(tmp_path, capsys, case):
    """A bad output path is refused with exit code 2 before the API gets a single request."""
    blocker = tmp_path / "blocker"
    blocker.write_text("not a folder", encoding="utf-8")
    paths = {
        "parent_is_a_file": (blocker / "rows.csv", tmp_path / "summary.json"),
        "target_is_a_directory": (tmp_path / "rows.csv", tmp_path),
        "same_file": (tmp_path / "out.txt", tmp_path / "out.txt"),
    }[case]
    api = FakeApi(post_statuses=(200,))
    code = lt.main(["--mode", "predict", "--rate", "10", "--warmup", "0", "--duration", "0.2",
                    "--csv", str(paths[0]), "--json", str(paths[1])], transport=api.transport())
    assert code == 2 and api.posts == 0
    assert "no load sent" in capsys.readouterr().err
    assert not (tmp_path / "rows.csv").exists() and not (tmp_path / "out.txt").exists()


def test_a_failed_csv_write_still_writes_the_json_with_the_error(tmp_path, monkeypatch, capsys):
    """If the CSV cannot be written, the JSON is still written and records why; the exit code is 3."""

    def broken_csv(records, path):
        """Stand-in for `write_csv` that fails like a full disk."""
        raise OSError("disk full")

    monkeypatch.setattr(lt, "write_csv", broken_csv)
    code, summary, rows = run_cli(["--mode", "predict", "--rate", "10", "--warmup", "0", "--duration", "0.2"],
                                  FakeApi(post_statuses=(200,)), tmp_path)
    assert code == 3 and rows is None
    assert summary["interrupted"] is False and summary["threshold_exceeded"] is False
    assert len(summary["output_errors"]) == 1 and "CSV" in summary["output_errors"][0]
    assert "disk full" in summary["output_errors"][0]
    assert "Output not written: CSV" in capsys.readouterr().err


def test_a_failed_json_write_keeps_the_csv(tmp_path, monkeypatch, capsys):
    """If the JSON cannot be written, the CSV is kept, the error is printed and the exit code is 3."""

    def broken_json(summary, path):
        """Stand-in for `write_json` that fails like a permission error."""
        raise PermissionError("read-only")

    monkeypatch.setattr(lt, "write_json", broken_json)
    code, summary, rows = run_cli(["--mode", "predict", "--rate", "10", "--warmup", "0", "--duration", "0.2"],
                                  FakeApi(post_statuses=(200,)), tmp_path)
    assert code == 3 and summary is None
    assert len(rows) == 2
    assert "Output not written: JSON" in capsys.readouterr().err


def test_a_failed_atomic_write_leaves_the_old_file_and_no_temporary_file(tmp_path):
    """A write that fails part-way leaves an existing file unchanged and removes its temporary file."""
    target = tmp_path / "summary.json"
    target.write_text("old", encoding="utf-8")
    with pytest.raises(TypeError):
        lt.write_text_atomic(target, 123, newline=None)  # not text: fails inside the write
    assert target.read_text(encoding="utf-8") == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["summary.json"]


class ScriptedPosts:
    """API stand-in whose n-th POST follows `script[n]`, for the interruption tests.

    "ok" answers 200 at once, "hang" never answers (until cancelled), "boom"
    raises an unexpected `RuntimeError` (a bug, not an HTTP error), and
    "sigint" sends SIGINT to this process (as Ctrl+C would) and then hangs.
    POSTs after the end of the script hang. `cancelled` counts hanging
    requests that were cancelled and `active` those still hanging.
    """

    def __init__(self, script):
        """Store the per-POST script; see the class docstring."""
        self.script = list(script)
        self.posts = 0
        self.cancelled = 0
        self.active = 0

    def transport(self) -> httpx.MockTransport:
        """Return a mock transport routed to `handle`."""
        return httpx.MockTransport(self.handle)

    async def handle(self, request: httpx.Request) -> httpx.Response:
        """Answer `/health` with 200 and each POST as scripted."""
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        self.posts += 1
        step = self.script[self.posts - 1] if self.posts <= len(self.script) else "hang"
        if step == "ok":
            return httpx.Response(200, json={"predictions": []})
        if step == "boom":
            raise RuntimeError("boom")
        if step == "sigint":
            signal.raise_signal(signal.SIGINT)
        self.active += 1
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        finally:
            self.active -= 1
        raise AssertionError("unreachable")


def interrupt_argv(tmp_path: Path, *load: str) -> list[str]:
    """Command line for the interruption tests: predict mode, 2 s, outputs in `tmp_path`."""
    return ["--mode", "predict", *load, "--warmup", "0", "--duration", "2", "--images", "1",
            "--image-size", "16x16", "--csv", str(tmp_path / "rows.csv"), "--json", str(tmp_path / "summary.json")]


def read_evidence(tmp_path: Path):
    """Return the JSON summary and the CSV rows that an interrupted run left in `tmp_path`."""
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    rows = read_csv_rows(tmp_path / "rows.csv")
    return summary, rows


def test_a_cancelled_run_saves_partial_evidence_and_cancels_unfinished_requests(tmp_path):
    """Cancelling mid-run writes the 3 finished requests, marks the summary interrupted and re-raises."""
    api = ScriptedPosts(["ok", "ok", "ok", "hang", "hang"])
    args = lt.parse_args(interrupt_argv(tmp_path, "--rate", "20"))

    async def go():
        """Cancel `run_main` once the fifth POST is in flight; return any tasks left behind."""
        task = asyncio.create_task(lt.run_main(args, [b"img"], api.transport()))
        while api.posts < 5:
            await asyncio.sleep(0.005)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]

    assert asyncio.run(go()) == []
    assert api.posts == 5 and api.cancelled == 2 and api.active == 0
    summary, rows = read_evidence(tmp_path)
    assert summary["interrupted"] is True and summary["threshold_exceeded"] is True
    assert summary["verdict"].startswith("run did not finish")
    info = summary["interruption"]
    assert info["kind"] == "cancelled" and info["stage"] == "load" and info["exception_type"] == "CancelledError"
    assert info["records_saved"] == 3 and info["unfinished_requests_cancelled"] == 2
    assert 0 < info["elapsed_s"] < info["planned_s"] == 2
    assert summary["requests"]["total"] == 3 and summary["output_errors"] == []
    assert [row["outcome"] for row in rows] == [lt.OK] * 3


def test_ctrl_c_saves_partial_evidence_and_exits_130(tmp_path, capsys):
    """A real SIGINT during the run (as Ctrl+C sends) saves the evidence, then `main` returns 130, never 0."""
    if signal.getsignal(signal.SIGINT) is not signal.default_int_handler:
        pytest.skip("SIGINT has a custom handler here, so asyncio.run would not install its own")
    api = ScriptedPosts(["ok", "ok", "ok", "hang", "sigint"])
    code = lt.main(interrupt_argv(tmp_path, "--rate", "20"), transport=api.transport())
    assert code == 130
    assert api.posts == 5 and api.cancelled == 2 and api.active == 0
    summary, rows = read_evidence(tmp_path)
    assert summary["interrupted"] is True and summary["interruption"]["kind"] == "cancelled"
    assert summary["interruption"]["records_saved"] == 3 == len(rows)
    assert summary["interruption"]["unfinished_requests_cancelled"] == 2
    assert "Interrupted (Ctrl+C)" in capsys.readouterr().err


def test_an_unexpected_exception_stops_the_open_loop_and_is_re_raised_after_saving_evidence(tmp_path, capsys):
    """A bug in one request stops new arrivals, the evidence names the exception, and the exception propagates."""
    api = ScriptedPosts(["ok", "ok", "ok", "boom"])
    with pytest.raises(RuntimeError, match="boom"):
        lt.main(interrupt_argv(tmp_path, "--rate", "20"), transport=api.transport())
    assert api.posts == 4  # no arrival after the failure
    summary, rows = read_evidence(tmp_path)
    info = summary["interruption"]
    assert summary["interrupted"] is True and summary["threshold_exceeded"] is True
    assert info["kind"] == "exception" and info["reason"] == "unexpected RuntimeError: boom"
    assert info["records_saved"] == 3 == len(rows) and info["unfinished_requests_cancelled"] == 0
    assert "saving 3 finished request(s) as evidence" in capsys.readouterr().err


def test_an_unexpected_exception_in_one_closed_loop_client_cancels_the_other_clients_request(tmp_path):
    """A closed-loop client that fails ends the run; the other client's in-flight request is cancelled by `run_main` itself.

    The pacer spaces starts 20 ms apart, so the order is fixed: client A's
    POST 1 succeeds at 0 ms, client B's POST 2 hangs from 20 ms, and A's
    POST 3 raises at 40 ms while B's request is still in flight. Everything
    is checked inside the coroutine, right after `run_main` raises, so a
    leaked task cannot be hidden by `asyncio.run` cancelling leftovers when
    it shuts down.
    """
    api = ScriptedPosts(["ok", "hang", "boom"])
    args = lt.parse_args(interrupt_argv(tmp_path, "--concurrency", "2"))

    async def go():
        """Run `run_main` until it raises, then return the state at that moment."""
        with pytest.raises(RuntimeError, match="boom"):
            await lt.run_main(args, [b"img"], api.transport())
        leftover = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        return leftover, api.active, api.cancelled, api.posts

    leftover, active, cancelled, posts = asyncio.run(go())
    assert leftover == [] and active == 0
    assert posts == 3 and cancelled == 1
    summary, rows = read_evidence(tmp_path)
    info = summary["interruption"]
    assert info["kind"] == "exception" and info["reason"] == "unexpected RuntimeError: boom"
    assert info["unfinished_requests_cancelled"] == 1
    assert info["records_saved"] == 1 == len(rows) and rows[0]["outcome"] == lt.OK
    assert summary["config"]["load_model"] == "closed"


def test_interruption_evidence_survives_a_failure_of_the_summary_itself(monkeypatch):
    """If the figures cannot be computed, the interrupted summary still records the interruption and that error."""

    def broken_summary(*args, **kwargs):
        """Stand-in for `build_summary` that fails."""
        raise ValueError("bad record")

    monkeypatch.setattr(lt, "build_summary", broken_summary)
    args = lt.parse_args(["--mode", "predict", "--rate", "10"])
    summary = lt.interrupted_summary([], args, KeyboardInterrupt(), stage="health_check", started_at_utc="",
                                     ctx=None)
    assert summary["interrupted"] is True and summary["threshold_exceeded"] is True
    assert summary["summary_error"] == "ValueError: bad record"
    assert summary["interruption"]["stage"] == "health_check"
    assert summary["interruption"]["records_saved"] == 0


def test_run_load_shares_one_poll_pacer_across_jobs_and_bounds_each_status_request(tmp_path):
    """End to end through `run_load`: 40 unfinished jobs (400 polls/s unpaced) stay at 100 polls/s, each GET <= 1 s.

    Every status request records the virtual time it was sent and the read
    timeout it was given. The pacer hands out slots 10 ms apart from the
    first poll, so the k-th poll can never be sent before `t0 + k / 100`;
    that holds at every point of the run, not only on average. The JSON
    polling rate must stay within the cap plus the one-poll boundary margin.
    With `--request-timeout 1` and `--poll-timeout 3`, each GET's timeout is
    capped by the request timeout, not by the up to 3 s left to the deadline.
    """
    clock = FakeClock()
    api = FakeApi(post_statuses=(202,), final_status=None)  # every job stays QUEUED until its poll timeout
    sent_at: list[float] = []
    read_timeouts: list[float] = []

    async def recording(request: httpx.Request) -> httpx.Response:
        """Record each status request's send time and timeout, then answer like `FakeApi`."""
        if request.method == "GET" and request.url.path.startswith("/v1/jobs/"):
            sent_at.append(clock.now)
            read_timeouts.append(request.extensions["timeout"]["read"])
        return await api.handle(request)

    args = lt.parse_args(["--mode", "jobs", "--rate", "50", "--warmup", "0", "--duration", "0.8",
                          "--max-in-flight", "64", "--poll-interval", "0.1", "--poll-timeout", "3",
                          "--request-timeout", "1"])

    async def go():
        """Run the load through `run_load` with the virtual clock."""
        async with httpx.AsyncClient(base_url="http://127.0.0.1:8000",
                                     transport=httpx.MockTransport(recording)) as client:
            return await lt.run_load(client, args, [b"img"], clock=clock, sleep=clock.sleep)

    records, _ = asyncio.run(go())
    assert len(records) == 40 and all(r.outcome == lt.POLL_TIMEOUT for r in records)
    assert len(sent_at) == api.gets == sum(r.polls for r in records)

    # F1: one pacer shared by all jobs. The k-th poll is never earlier than its slot.
    t0 = sent_at[0]
    spacing = 1 / lt.MAX_POLLS_PER_SECOND
    assert all(t >= t0 + k * spacing - 1e-9 for k, t in enumerate(sent_at))
    span = sent_at[-1] - t0
    assert len(sent_at) <= lt.MAX_POLLS_PER_SECOND * span + 1
    # The cap really was the limit: while all 40 jobs poll (from the last 202 to the first poll deadline)
    # they would send 400 polls/s unpaced; the shared pacer holds them at the cap, within the one-poll margin.
    busy_from = max(r.accepted_offset_s for r in records)
    busy_to = min(r.accepted_offset_s for r in records) + args.poll_timeout
    busy = sum(1 for t in sent_at if busy_from <= t < busy_to)
    assert busy_to - busy_from > 1.5
    assert 0.95 * lt.MAX_POLLS_PER_SECOND * (busy_to - busy_from) <= busy
    assert busy <= lt.MAX_POLLS_PER_SECOND * (busy_to - busy_from) + 1 + 1e-6  # 1e-6: float rounding of the window

    summary = lt.build_summary(records, args, started_at_utc="t", max_in_flight_seen=40)
    polling = summary["polling"]
    run_span = max(r.end_offset_s for r in records) - min(r.start_offset_s for r in records)
    assert polling["polls_total"] == len(sent_at)
    assert polling["poll_rate_per_s"] <= lt.MAX_POLLS_PER_SECOND + 1 / run_span

    # F2: every GET timeout is at most --request-timeout, and the cap was actually used.
    assert max(read_timeouts) <= 1.0 + 1e-9
    assert sum(1 for t in read_timeouts if t == pytest.approx(1.0)) > len(read_timeouts) // 2
