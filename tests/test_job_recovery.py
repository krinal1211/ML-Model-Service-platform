"""Unit tests for the M3.4b recovery sweep (`app.services.job_recovery`).

They use `FakeRecoveryStore` (an in-memory mirror of the recovery Lua rules
with a settable Redis clock) and `FakePublisher`, so every case is
deterministic and needs no sleeps. The real Lua script and a real
`JobPublisher` are exercised in `test_job_infrastructure_integration.py`.
"""

import asyncio
from uuid import UUID, uuid4

import pytest

from app.schemas.job import JobMessage
from app.services.job_queue import JobPublishFailedError, JobPublishUncertainError
from app.services.job_recovery import (
    STOP_MARK_LIMIT,
    STOP_PUBLISH_FAILED,
    STOP_REDIS_UNAVAILABLE,
    JobRecoverySweep,
    RecoverySettings,
    SweepReport,
)
from app.services.job_store import (
    JobRecordUnreadableError,
    JobStoreError,
    RecoveryKind,
    RecoveryMarkOutcome,
    RecoveryMarkResult,
)
from job_fakes import FakePublisher, FakeRecoveryStore

SETTINGS = RecoverySettings()  # 300 s stale, 60 s grace, 300 s re-mark interval, 100 marks


def build(store: FakeRecoveryStore | None = None, publisher: FakePublisher | None = None, **settings):
    """Return (sweep, store, publisher) wired with defaults or overrides.

    Called by every test.
    """
    store = store or FakeRecoveryStore()
    publisher = publisher or FakePublisher()
    sweep = JobRecoverySweep(store=store, publisher=publisher, settings=RecoverySettings(**settings))
    return sweep, store, publisher


def run(sweep: JobRecoverySweep) -> SweepReport:
    """Run one sweep synchronously and return its report.

    Called by tests.
    """
    return asyncio.run(sweep.sweep())


def original_message(store: FakeRecoveryStore, job_id: UUID) -> JobMessage:
    """Return the message the API originally published for a fake record.

    Called by tests to check that the republished message is the same:
    the API sends `submitted_at` equal to the record's `created_at`.
    """
    record = store.records[job_id]
    return JobMessage(
        job_id=job_id, image_ref=record["image_ref"], content_type=record["content_type"],
        submitted_at=record["created_at"],
    )


def without_recovery_fields(record: dict) -> dict:
    """Return a record minus the two internal recovery fields.

    Called by tests asserting that nothing else changed.
    """
    return {name: value for name, value in record.items() if name not in ("recovered_at", "recovery_count")}


# --- Candidates ----------------------------------------------------------------


def test_stale_queued_job_is_marked_and_its_original_message_republished() -> None:
    """Verify a QUEUED job 301 s old is marked once and the same message is published.

    Called by pytest; also asserts the mark used the observed `updated_at`
    and the 300 s threshold, and that no other field changed.
    """
    sweep, store, publisher = build()
    job_id = uuid4()
    before = dict(store.add_queued(job_id, age_seconds=301))

    report = run(sweep)

    assert (report.marked, report.published, report.stopped_early) == (1, 1, None)
    assert publisher.attempts == [original_message(store, job_id)]
    assert store.mark_calls == [{"job_id": job_id, "kind": RecoveryKind.QUEUED, "observed": before["updated_at"],
                                 "threshold": 300, "interval": 300}]
    assert without_recovery_fields(store.records[job_id]) == before
    assert store.records[job_id]["recovery_count"] == "1"


def test_fresh_queued_job_is_skipped() -> None:
    """Verify a QUEUED job 299 s old is refused by the mark (NOT_STALE) and not published.

    Called by pytest.
    """
    sweep, store, publisher = build()
    job_id = uuid4()
    before = dict(store.add_queued(job_id, age_seconds=299))

    report = run(sweep)

    assert report.skipped == {"NOT_STALE": 1} and report.marked == 0
    assert publisher.attempts == [] and store.records[job_id] == before


def test_expired_processing_job_is_marked_and_republished_without_touching_ownership() -> None:
    """Verify a lease expired 61 s ago is marked with its token and the 60 s grace, then published.

    Called by pytest; status, attempts, token and lease expiry stay identical.
    """
    sweep, store, publisher = build()
    job_id = uuid4()
    before = dict(store.add_processing(job_id, token="crashed", expired_seconds_ago=61))

    report = run(sweep)

    assert (report.marked, report.published) == (1, 1)
    assert publisher.attempts == [original_message(store, job_id)]
    assert store.mark_calls[0]["kind"] is RecoveryKind.PROCESSING
    assert (store.mark_calls[0]["observed"], store.mark_calls[0]["threshold"]) == ("crashed", 60)
    assert without_recovery_fields(store.records[job_id]) == before


@pytest.mark.parametrize("expired_seconds_ago", [-20, 0, 59], ids=["valid", "just-expired", "within-grace"])
def test_active_or_recently_expired_lease_is_skipped(expired_seconds_ago: float) -> None:
    """Verify a valid lease, or one expired less than 60 s ago, is LEASE_ACTIVE and not published.

    Called by pytest per lease age.
    """
    sweep, store, publisher = build()
    store.add_processing(uuid4(), token="live", expired_seconds_ago=expired_seconds_ago)

    report = run(sweep)

    assert report.skipped == {"LEASE_ACTIVE": 1} and publisher.attempts == []


@pytest.mark.parametrize("status", ["COMPLETED", "FAILED"])
def test_finished_jobs_are_ignored_without_a_mark(status: str) -> None:
    """Verify COMPLETED and FAILED jobs are skipped before any mark is attempted.

    Called by pytest per final status.
    """
    sweep, store, publisher = build()
    store.add(uuid4(), status, updated_at=store.iso(store.now - 9999))

    report = run(sweep)

    assert report.skipped == {"finished": 1}
    assert store.mark_calls == [] and publisher.attempts == []


def test_record_vanishing_between_scan_and_read_is_skipped_as_missing() -> None:
    """Verify a key that expired after SCAN returned it is counted as missing.

    Called by pytest; the next job in the same sweep is still recovered.
    """
    sweep, store, publisher = build()
    gone, stale = uuid4(), uuid4()
    store.add_queued(gone, age_seconds=999)
    store.add_queued(stale, age_seconds=999)
    store.before_read = lambda job_id: store.records.pop(gone, None) if job_id == gone else None

    report = run(sweep)

    assert report.skipped == {"missing": 1}
    assert [message.job_id for message in publisher.attempts] == [stale]


def test_record_vanishing_between_read_and_mark_never_publishes() -> None:
    """Verify a record deleted just before the atomic mark gives MISSING and no publish.

    Called by pytest.
    """
    sweep, store, publisher = build()
    job_id = uuid4()
    store.add_queued(job_id, age_seconds=999)
    store.before_mark = lambda _: store.records.pop(job_id)

    report = run(sweep)

    assert report.skipped == {"MISSING": 1} and publisher.attempts == []


@pytest.mark.parametrize(
    "change",
    [
        {"status": "PROCESSING", "lease_token": "new-owner"},
        {"updated_at": "2026-12-22T12:00:00+00:00"},
        {"status": "COMPLETED"},
    ],
    ids=["claimed-meanwhile", "released-meanwhile", "finished-meanwhile"],
)
def test_state_change_between_read_and_mark_is_refused_and_never_published(change: dict) -> None:
    """Verify the atomic mark, not the sweep's earlier reading, decides.

    Called by pytest per change made to the record right before the mark
    (as a worker claiming, releasing or finishing the job would).
    """
    sweep, store, publisher = build()
    job_id = uuid4()
    store.add_queued(job_id, age_seconds=999)
    store.before_mark = lambda _: store.records[job_id].update(change)

    report = run(sweep)

    assert report.marked == 0 and publisher.attempts == []
    assert "recovery_count" not in store.records[job_id]


@pytest.mark.parametrize("outcome", [o for o in RecoveryMarkOutcome if o is not RecoveryMarkOutcome.MARKED])
def test_every_refused_mark_outcome_never_publishes(outcome: RecoveryMarkOutcome) -> None:
    """Verify that each non-MARKED outcome is counted under its name and publishes nothing.

    Called by pytest per outcome, with the store's mark forced to return it.
    """
    sweep, store, publisher = build()
    store.add_queued(uuid4(), age_seconds=999)

    async def refuse(job_id, **_kwargs):
        """Return the forced refusal."""
        return RecoveryMarkResult(outcome)

    store.mark_for_recovery = refuse

    report = run(sweep)

    assert report.skipped == {outcome.value: 1} and report.marked == 0 and publisher.attempts == []


# --- Publishing failures and retries ----------------------------------------------


@pytest.mark.parametrize("error", [JobPublishFailedError("down"), JobPublishUncertainError("no confirm")])
def test_publish_failure_keeps_record_and_marker_and_stops_the_sweep(error: Exception) -> None:
    """Verify a failed publish leaves the job as it was (plus the marker) and marks nothing else.

    Called by pytest for a definite and an uncertain failure. Stopping
    avoids marking more jobs while RabbitMQ is probably down.
    """
    sweep, store, publisher = build(publisher=FakePublisher([error]))
    first, second = sorted((uuid4(), uuid4()), key=str)
    before = dict(store.add_queued(first, age_seconds=999))
    store.add_queued(second, age_seconds=999)

    report = run(sweep)

    assert (report.marked, report.published, report.publish_failures) == (1, 0, 1)
    assert report.stopped_early == STOP_PUBLISH_FAILED
    assert without_recovery_fields(store.records[first]) == before
    assert store.records[first]["recovery_count"] == "1"
    assert "recovery_count" not in store.records[second]


def test_failed_publish_is_retried_by_a_later_sweep_after_the_remark_interval() -> None:
    """Verify the marker blocks retries until 300 s later, then the job is republished.

    Called by pytest; the clock is advanced deterministically.
    """
    sweep, store, publisher = build(publisher=FakePublisher([JobPublishFailedError("down")]))
    job_id = uuid4()
    store.add_queued(job_id, age_seconds=999)
    run(sweep)

    store.now += 299
    too_soon = run(sweep)
    assert too_soon.skipped == {"RECENTLY_RECOVERED": 1} and too_soon.published == 0

    store.now += 1
    retried = run(sweep)
    assert (retried.marked, retried.published) == (1, 1)
    assert store.records[job_id]["recovery_count"] == "2"
    assert [message.job_id for message in publisher.attempts] == [job_id, job_id]


def test_recovery_count_never_fails_a_job() -> None:
    """Verify many failed republishes never change status: no exhaustion in M3.4b.

    Called by pytest; ten sweeps with a broken broker, each after the
    re-mark interval, leave the job QUEUED with recovery_count 10.
    """
    errors = [JobPublishFailedError("down")] * 10
    sweep, store, _publisher = build(publisher=FakePublisher(errors))
    job_id = uuid4()
    store.add_queued(job_id, age_seconds=999)

    for _ in range(10):
        run(sweep)
        store.now += 300

    assert store.records[job_id]["status"] == "QUEUED"
    assert store.records[job_id]["recovery_count"] == "10"


# --- Redis failures and per-job errors -----------------------------------------------


@pytest.mark.parametrize("operation", ["scan", "read", "mark"])
def test_redis_failure_abandons_the_sweep_without_raising(operation: str) -> None:
    """Verify a Redis outage at SCAN, read or mark ends the sweep quietly, and the next one works.

    Called by pytest per failing operation.
    """
    sweep, store, publisher = build()
    job_id = uuid4()
    store.add_queued(job_id, age_seconds=999)
    store.failures[operation] = JobStoreError("redis down")

    report = run(sweep)

    assert report.stopped_early == STOP_REDIS_UNAVAILABLE and publisher.attempts == []
    assert (run(sweep).published, publisher.attempts[0].job_id) == (1, job_id)


@pytest.mark.parametrize(
    "breakage",
    ["unreadable-key", "invalid-image-ref", "missing-created-at", "missing-lease-token", "unexpected-error"],
)
def test_one_broken_candidate_does_not_stop_later_candidates(breakage: str) -> None:
    """Verify a bad record or unexpected error is counted and the sweep carries on.

    Called by pytest per breakage, placed on the first scanned job; the
    second (healthy, stale) job must still be republished, and a record
    that cannot form a valid message is never marked.
    """
    sweep, store, publisher = build()
    broken, healthy = sorted((uuid4(), uuid4()), key=str)
    store.add_queued(healthy, age_seconds=999)
    if breakage == "missing-lease-token":
        store.add_processing(broken, token="t", expired_seconds_ago=999).pop("lease_token")
    else:
        record = store.add_queued(broken, age_seconds=999)
        if breakage == "invalid-image-ref":
            record["image_ref"] = "../../etc/passwd"
        elif breakage == "missing-created-at":
            record.pop("created_at")

    def before_read(job_id):
        """Raise the scripted error for the broken job only."""
        if job_id == broken and breakage == "unreadable-key":
            raise JobRecordUnreadableError("WRONGTYPE")
        if job_id == broken and breakage == "unexpected-error":
            raise RuntimeError("boom")

    store.before_read = before_read

    report = run(sweep)

    assert report.candidate_errors == 1 and report.stopped_early is None
    assert [message.job_id for message in publisher.attempts] == [healthy]
    assert "recovery_count" not in store.records[broken]


# --- Limits and SCAN behaviour -------------------------------------------------------------


def test_sweep_stops_after_100_marks_and_the_next_sweep_continues() -> None:
    """Verify at most 100 jobs are marked per sweep; the rest are handled next time.

    Called by pytest with 150 stale jobs (SCAN pages of 7); the second sweep
    republishes the remaining 50 and skips the 100 recently marked ones.
    """
    sweep, store, publisher = build(store=FakeRecoveryStore(page_size=7))
    for _ in range(150):
        store.add_queued(uuid4(), age_seconds=999)

    first = run(sweep)
    second = run(sweep)

    assert (first.marked, first.published, first.stopped_early) == (100, 100, STOP_MARK_LIMIT)
    assert (second.marked, second.published, second.stopped_early) == (50, 50, None)
    assert second.skipped == {"RECENTLY_RECOVERED": 100}
    assert len({message.job_id for message in publisher.attempts}) == 150


def test_limit_counts_successful_marks_not_scanned_or_refused_jobs() -> None:
    """Verify fresh jobs scanned along the way do not use up the mark limit.

    Called by pytest with a limit of 2, five fresh jobs and two stale ones.
    """
    sweep, store, publisher = build(max_marks_per_sweep=2)
    for _ in range(5):
        store.add_queued(uuid4(), age_seconds=10)
    for _ in range(2):
        store.add_queued(uuid4(), age_seconds=999)

    report = run(sweep)

    assert (report.marked, report.published) == (2, 2)
    assert report.skipped["NOT_STALE"] + report.marked == report.scanned


def test_duplicate_ids_from_scan_are_published_once_per_sweep() -> None:
    """Verify a job returned by several SCAN pages is marked and published only once.

    Called by pytest with scripted pages that repeat one ID three times.
    """
    sweep, store, publisher = build()
    job_id, other = uuid4(), uuid4()
    store.add_queued(job_id, age_seconds=999)
    store.add_queued(other, age_seconds=10)
    store.pages = [[job_id, other], [job_id], [other, job_id]]

    report = run(sweep)

    assert [message.job_id for message in publisher.attempts] == [job_id]
    assert report.skipped["duplicate in sweep"] == 2 and len(store.mark_calls) == 3


def test_sweep_follows_scan_cursors_until_zero_with_configured_count_and_pattern() -> None:
    """Verify SCAN is called page by page until cursor 0, with COUNT and MATCH from settings.

    Called by pytest with 7 jobs in pages of 3 (three SCAN calls).
    """
    sweep, store, _publisher = build(scan_count=50, scan_match="job:abc*")
    for _ in range(7):
        store.add_queued(uuid4(), age_seconds=10)

    report = run(sweep)

    assert report.scanned == 7
    assert [call["cursor"] for call in store.scan_calls] == [0, 3, 6]
    assert all(call["count"] == 50 and call["match"] == "job:abc*" for call in store.scan_calls)


def test_empty_redis_gives_an_empty_report() -> None:
    """Verify a sweep with no job keys does nothing and reports zeros.

    Called by pytest.
    """
    sweep, _store, publisher = build()

    assert run(sweep) == SweepReport()
    assert publisher.attempts == [] and publisher.closed is False


# --- Settings ------------------------------------------------------------------------------


def test_default_settings_match_the_design() -> None:
    """Verify the defaults: 300 s stale, 60 s grace, 300 s re-mark, 100 marks, COUNT 100, job:*.

    Called by pytest.
    """
    assert RecoverySettings() == RecoverySettings(
        queued_stale_seconds=300, processing_grace_seconds=60, remark_interval_seconds=300,
        max_marks_per_sweep=100, scan_count=100, scan_match="job:*",
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"queued_stale_seconds": -1},
        {"processing_grace_seconds": float("inf")},
        {"remark_interval_seconds": 0},
        {"max_marks_per_sweep": 0},
        {"scan_count": 0},
        {"scan_match": "other:*"},
    ],
    ids=["negative-stale", "infinite-grace", "zero-interval", "zero-limit", "zero-count", "foreign-pattern"],
)
def test_invalid_settings_are_rejected(overrides: dict) -> None:
    """Verify unsafe settings raise `ValueError` at construction.

    Called by pytest per invalid setting.
    """
    with pytest.raises(ValueError):
        RecoverySettings(**overrides)
