"""Tests for the M4.5c `WorkerSelector` and its selection rule, with the M5B1 random tie-break.

No Redis, network or gRPC: registry snapshots are built by hand, the worker
source is a small fake and the clock is a counter the tests move forward.
Random tie-breaks are made deterministic with `PickAt` (a fake random source
that records what it was offered) or a seeded `random.Random`; no test relies
on unseeded randomness. Each async test runs in its own `asyncio.run`, like
the rest of the suite.
"""

import asyncio
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import pytest

from app.services.worker_registry import (
    STATE_ACTIVE,
    STATE_DRAINING,
    WorkerHealth,
    WorkerRecord,
    WorkerRegistryUnavailableError,
    WorkerSnapshot,
)
from app.services import worker_selector
from app.services.worker_selector import (
    DEFAULT_PER_WORKER_LIMIT,
    DEFAULT_REGISTRY_CACHE_SECONDS,
    Reservation,
    SelectorSettings,
    WorkerChoice,
    WorkerSelector,
    choose_worker,
    estimate_load,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def snapshot(
    worker_id: str,
    *,
    active: int = 0,
    capacity: int = 16,
    health: WorkerHealth = WorkerHealth.HEALTHY,
    state: str = STATE_ACTIVE,
    port: int | None = None,
) -> WorkerSnapshot:
    """Build one registry snapshot for tests.

    Called by tests with the worker ID and the load/health to simulate; the
    address is derived from `port` (or the ID) so each worker has its own.
    """
    address = f"127.0.0.1:{port if port is not None else 50000 + sum(map(ord, worker_id)) % 1000}"
    record = WorkerRecord(
        worker_id=worker_id,
        address=address,
        active_jobs=active,
        capacity=capacity,
        state=state,
        registered_at_ms=1_000,
        last_heartbeat_ms=2_000,
    )
    return WorkerSnapshot(record=record, health=health, heartbeat_age_ms=500)


class FakeSource:
    """Stand-in for `WorkerRegistry.list_workers`: returns a settable list and counts reads.

    `error` (an exception) is raised by the next reads while set; `gate`
    (an `asyncio.Event`) makes each read wait until it is set.
    """

    def __init__(self, snapshots: list[WorkerSnapshot]) -> None:
        """Start with the given workers, no error and no gate.

        Called by tests with the initial registry contents.
        """
        self.snapshots = list(snapshots)
        self.reads = 0
        self.error: Exception | None = None
        self.gate: asyncio.Event | None = None

    async def list_workers(self) -> list[WorkerSnapshot]:
        """Count the read, wait for the gate if any, then raise or return the workers.

        Called by `WorkerSelector.refresh`.
        """
        self.reads += 1
        if self.gate is not None:
            await self.gate.wait()
        if self.error is not None:
            raise self.error
        return list(self.snapshots)


class PickAt:
    """Fake random source for tie-breaks: picks a fixed position and records every offer.

    `index` selects the element of each offered sequence (negative counts
    from the end); `offers` keeps the worker IDs of every sequence passed to
    `choice`, so tests can check exactly which workers were in the tie.
    """

    def __init__(self, index: int = 0) -> None:
        """Pick position `index` of every offered sequence; no offers recorded yet.

        Called by tests.
        """
        self.index = index
        self.offers: list[list[str]] = []

    def choice(self, seq):
        """Record the offered worker IDs and return the element at `index`.

        Called by `choose_worker` only when two or more workers tie.
        """
        self.offers.append([item.worker_id for item in seq])
        return seq[self.index]


class FakeClock:
    """Monotonic clock the tests advance by hand."""

    def __init__(self) -> None:
        """Start at time 100.0."""
        self.now = 100.0

    def __call__(self) -> float:
        """Return the current fake time (called by the selector)."""
        return self.now


def make_selector(snapshots, *, rng=None, **settings) -> tuple[WorkerSelector, FakeSource, FakeClock]:
    """Create a selector over a fake source and clock.

    Called by tests; `settings` become `SelectorSettings` fields and `rng`
    (optional) is the selector's random source for ties. Returns
    (selector, source, clock).
    """
    source, clock = FakeSource(snapshots), FakeClock()
    return WorkerSelector(source, SelectorSettings(**settings), clock=clock, rng=rng), source, clock


# --- estimate_load -----------------------------------------------------------


@pytest.mark.parametrize(
    ("reported", "local", "expected"),
    [(3, 3, 3), (0, 5, 5), (5, 0, 5), (2, 7, 7), (0, 0, 0)],
)
def test_estimate_load_takes_the_larger_figure_never_the_sum(reported, local, expected) -> None:
    """Reported and local counts are never added: the same calls would be counted twice."""
    assert estimate_load(reported, local) == expected


# --- choose_worker: eligibility --------------------------------------------


def test_only_healthy_workers_are_chosen() -> None:
    """DRAINING and UNRESPONSIVE workers are never chosen, even when idle."""
    workers = [
        snapshot("a-draining", health=WorkerHealth.DRAINING, capacity=0, state=STATE_DRAINING),
        snapshot("b-unresponsive", health=WorkerHealth.UNRESPONSIVE),
        snapshot("c-healthy", active=5),
    ]
    choice = choose_worker(workers, {}, per_worker_limit=8)
    assert choice is not None and choice.worker_id == "c-healthy"
    assert choose_worker(workers[:2], {}, per_worker_limit=8) is None


def test_draining_record_with_more_jobs_than_capacity_is_skipped_safely() -> None:
    """A draining heartbeat (capacity 0, active above it) neither raises nor is chosen."""
    workers = [snapshot("drainer", active=3, capacity=0, health=WorkerHealth.DRAINING, state=STATE_DRAINING)]
    assert choose_worker(workers, {"drainer": 1}, per_worker_limit=8) is None


@pytest.mark.parametrize(
    ("capacity", "per_worker_limit", "active", "eligible"),
    [
        (16, 8, 7, True),   # limit 8 from the scheduler
        (16, 8, 8, False),  # full at the scheduler limit
        (4, 8, 3, True),    # limit 4 from the worker's capacity
        (4, 8, 4, False),   # full at the worker's capacity
        (16, 8, 20, False),  # reported above capacity
    ],
)
def test_full_workers_are_skipped_using_the_lower_limit(capacity, per_worker_limit, active, eligible) -> None:
    """A worker is eligible only while its estimated load is below min(capacity, per_worker_limit)."""
    choice = choose_worker([snapshot("w", active=active, capacity=capacity)], {}, per_worker_limit=per_worker_limit)
    assert (choice is not None) is eligible
    if choice is not None:
        assert choice.limit == min(capacity, per_worker_limit)


def test_local_in_flight_can_make_a_worker_full() -> None:
    """A worker that reported 0 is full when this scheduler already has `limit` calls on it."""
    workers = [snapshot("w", active=0)]
    assert choose_worker(workers, {"w": 8}, per_worker_limit=8) is None
    assert choose_worker(workers, {"w": 7}, per_worker_limit=8).estimated_load == 7


def test_excluded_workers_are_skipped() -> None:
    """Worker IDs in `exclude` are never chosen; the next best worker is."""
    workers = [snapshot("a"), snapshot("b", active=3)]
    assert choose_worker(workers, {}, per_worker_limit=8, exclude={"a"}).worker_id == "b"
    assert choose_worker(workers, {}, per_worker_limit=8, exclude=["a", "b"]) is None


@pytest.mark.parametrize(
    "workers",
    [
        [],
        [snapshot("a", active=8), snapshot("b", active=9)],
        [snapshot("a", health=WorkerHealth.UNRESPONSIVE)],
    ],
    ids=["empty", "all-full", "none-healthy"],
)
def test_no_eligible_worker_returns_none(workers) -> None:
    """An empty registry, all-full workers or no healthy worker give None, not an error."""
    assert choose_worker(workers, {}, per_worker_limit=8) is None


# --- choose_worker: ordering ------------------------------------------------


def test_least_loaded_by_ratio_wins() -> None:
    """1 of 16 (6 %) beats 1 of 4 (25 %), even though both have one job."""
    workers = [snapshot("small", active=1, capacity=4), snapshot("big", active=1, capacity=16)]
    choice = choose_worker(workers, {}, per_worker_limit=16)
    assert choice == WorkerChoice("big", workers[1].record.address, estimated_load=1, limit=16)


def test_load_uses_max_of_reported_and_local() -> None:
    """Worker a reported 0 but has 3 local calls; b reported 2: b (2) is less loaded than a (3)."""
    workers = [snapshot("a", active=0), snapshot("b", active=2)]
    choice = choose_worker(workers, {"a": 3}, per_worker_limit=8)
    assert choice.worker_id == "b" and choice.estimated_load == 2


def test_equal_ratio_prefers_the_lower_load_without_a_random_draw() -> None:
    """A ratio tie (2/8 vs 1/4) is not a tie: the lower load wins and nothing is drawn."""
    rng = PickAt(0)
    ratio_tie = [snapshot("x", active=2, capacity=8), snapshot("y", active=1, capacity=4)]
    assert choose_worker(ratio_tie, {}, per_worker_limit=8, rng=rng).worker_id == "y"
    assert rng.offers == []


def test_choice_does_not_depend_on_input_order() -> None:
    """With the same random source, shuffling the snapshots never changes the chosen worker."""
    workers = [snapshot(f"w{i}", active=i % 3, capacity=8 + (i % 2) * 8) for i in range(10)]
    expected = choose_worker(workers, {"w0": 2}, per_worker_limit=8, rng=random.Random(3))
    shuffler = random.Random(7)
    for _ in range(20):
        shuffled = workers[:]
        shuffler.shuffle(shuffled)
        assert choose_worker(shuffled, {"w0": 2}, per_worker_limit=8, rng=random.Random(3)) == expected


# --- choose_worker: random tie-break (M5B1) ---------------------------------


def test_single_least_loaded_worker_is_chosen_without_a_random_draw() -> None:
    """With one clear least-loaded worker it is chosen, and the random source is never asked."""
    rng = PickAt(-1)
    workers = [snapshot("a", active=1), snapshot("b", active=0), snapshot("c", active=2)]
    assert choose_worker(workers, {}, per_worker_limit=8, rng=rng).worker_id == "b"
    assert rng.offers == []


def test_tie_offers_exactly_the_equally_least_loaded_eligible_workers() -> None:
    """Only idle, healthy, non-excluded, non-full workers enter the draw, sorted by ID; busier ones never do."""
    workers = [
        snapshot("w3"),
        snapshot("w1"),
        snapshot("w2"),
        snapshot("w4-busier", active=1),
        snapshot("w5-local-busy"),  # reported 0, but this scheduler has a call on it
        snapshot("w0-unresponsive", health=WorkerHealth.UNRESPONSIVE),
        snapshot("w0-draining", capacity=0, health=WorkerHealth.DRAINING, state=STATE_DRAINING),
        snapshot("w0-excluded"),
        snapshot("w0-full", capacity=1, active=1),
    ]
    rng = PickAt(0)
    choice = choose_worker(workers, {"w5-local-busy": 1}, per_worker_limit=8, exclude={"w0-excluded"}, rng=rng)
    assert rng.offers == [["w1", "w2", "w3"]]
    assert choice.worker_id == "w1" and choice.estimated_load == 0


@pytest.mark.parametrize(("index", "expected"), [(0, "w1"), (1, "w2"), (2, "w3")])
def test_every_tied_worker_can_be_chosen(index, expected) -> None:
    """Whatever the random source picks among the tied workers is the worker returned."""
    workers = [snapshot("w3"), snapshot("w1"), snapshot("w2")]
    addresses = {w.record.worker_id: w.record.address for w in workers}
    choice = choose_worker(workers, {}, per_worker_limit=8, rng=PickAt(index))
    assert choice.worker_id == expected and choice.address == addresses[expected]


def test_ties_are_compared_by_ratio_and_load_not_only_load() -> None:
    """Equal load with different limits is not a tie (1/16 beats 1/8); equal load and limit is."""
    rng = PickAt(-1)
    workers = [snapshot("a", active=1, capacity=8), snapshot("b", active=1, capacity=16), snapshot("c", active=1, capacity=16)]
    choice = choose_worker(workers, {}, per_worker_limit=16, rng=rng)
    assert rng.offers == [["b", "c"]] and choice.worker_id == "c"


def test_without_an_rng_ties_use_the_random_module(monkeypatch) -> None:
    """`choose_worker` without `rng` draws ties with `random.choice` (patched here, so nothing is random)."""
    offered: list[list[str]] = []

    def fake_choice(seq):
        """Record the offered worker IDs and pick the last one."""
        offered.append([item.worker_id for item in seq])
        return seq[-1]

    monkeypatch.setattr(worker_selector.random, "choice", fake_choice)
    choice = choose_worker([snapshot("b"), snapshot("a")], {}, per_worker_limit=8)
    assert offered == [["a", "b"]] and choice.worker_id == "b"


# --- WorkerSelector: reservations ---------------------------------------------


def test_reserve_counts_and_release_undoes_it_idempotently() -> None:
    """A reservation adds one in-flight call; releasing twice removes exactly one, never below zero."""
    selector, _source, _clock = make_selector([snapshot("a")])

    async def scenario():
        """Reserve one call, release it twice."""
        reservation = await selector.reserve()
        assert isinstance(reservation, Reservation) and reservation.choice.worker_id == "a"
        assert selector.in_flight("a") == 1 and not reservation.released
        reservation.release()
        reservation.release()
        return reservation

    reservation = asyncio.run(scenario())
    assert reservation.released
    assert selector.in_flight("a") == 0 and selector.total_in_flight == 0
    assert selector._in_flight == {}  # finished workers do not stay in the table


def test_reservations_spread_across_workers_until_all_are_full() -> None:
    """With two idle workers, limit 2 and ties going to the first ID, reservations go a, b, a, b, then None."""
    selector, _source, _clock = make_selector([snapshot("b"), snapshot("a")], per_worker_limit=2, rng=PickAt(0))

    async def scenario():
        """Reserve five times and return the chosen worker IDs (None when none is left)."""
        reservations = [await selector.reserve() for _ in range(5)]
        return [r.choice.worker_id if r else None for r in reservations]

    assert asyncio.run(scenario()) == ["a", "b", "a", "b", None]
    assert selector.in_flight("a") == selector.in_flight("b") == 2


def test_selector_uses_its_random_source_for_ties() -> None:
    """The selector's `rng` decides ties: picking the last tied ID gives b, a, b, a, then None."""
    rng = PickAt(-1)
    selector, _source, _clock = make_selector([snapshot("a"), snapshot("b")], per_worker_limit=2, rng=rng)

    async def scenario():
        """Reserve five times and return the chosen worker IDs (None when none is left)."""
        reservations = [await selector.reserve() for _ in range(5)]
        return [r.choice.worker_id if r else None for r in reservations]

    assert asyncio.run(scenario()) == ["b", "a", "b", "a", None]
    assert rng.offers == [["a", "b"], ["a", "b"]]  # only the two full ties were drawn


def test_idle_equal_workers_all_receive_reservations() -> None:
    """The P6 pattern (reserve, finish, reserve again on idle workers) now reaches every worker.

    Seeded, so the outcome is fixed: 60 reserve/release cycles over three idle
    workers. With the old worker-ID tie-break all 60 went to "w1".
    """
    selector, _source, _clock = make_selector(
        [snapshot("w1"), snapshot("w2"), snapshot("w3")], rng=random.Random(2026)
    )

    async def scenario():
        """Reserve and immediately release 60 times; count the chosen workers."""
        counts = {"w1": 0, "w2": 0, "w3": 0}
        for _ in range(60):
            reservation = await selector.reserve()
            counts[reservation.choice.worker_id] += 1
            reservation.release()
        return counts

    counts = asyncio.run(scenario())
    assert sum(counts.values()) == 60 and all(count > 0 for count in counts.values()), counts
    assert selector.total_in_flight == 0


def test_each_selector_gets_its_own_random_source() -> None:
    """Without `rng`, every selector creates a separate `random.Random`, so processes do not share tie-breaks."""
    first, second = WorkerSelector(FakeSource([])), WorkerSelector(FakeSource([]))
    assert isinstance(first._rng, random.Random) and isinstance(second._rng, random.Random)
    assert first._rng is not second._rng


def test_released_slot_is_reused() -> None:
    """After a full worker's reservation is released, it can be chosen again."""
    selector, _source, _clock = make_selector([snapshot("a")], per_worker_limit=1)

    async def scenario():
        """Fill the only slot, see None, release, then reserve again."""
        first = await selector.reserve()
        assert await selector.reserve() is None
        first.release()
        second = await selector.reserve()
        return second.choice.worker_id

    assert asyncio.run(scenario()) == "a"


def test_concurrent_reserves_never_exceed_the_limit() -> None:
    """20 reserve() calls started together, with a slow registry read, put at most `limit` on each worker."""
    selector, source, _clock = make_selector([snapshot("a"), snapshot("b", active=1), snapshot("c")], per_worker_limit=3)

    async def scenario():
        """Start 20 reservations while the registry read is blocked, then let it finish."""
        source.gate = asyncio.Event()
        tasks = [asyncio.create_task(selector.reserve()) for _ in range(20)]
        await asyncio.sleep(0)
        source.gate.set()
        return await asyncio.gather(*tasks)

    results = asyncio.run(scenario())
    granted = [r for r in results if r is not None]
    counts = {w: sum(r.choice.worker_id == w for r in granted) for w in "abc"}
    assert counts == {"a": 3, "b": 3, "c": 3}  # b reported 1 but max(1, local) still allows 3
    assert len(granted) == 9 and results.count(None) == 11
    assert source.reads == 1  # the waiting callers shared one registry read


def test_context_manager_releases_after_an_exception() -> None:
    """`with reservation:` releases the slot even when the block raises."""
    selector, _source, _clock = make_selector([snapshot("a")])

    async def scenario():
        """Reserve, then raise inside the `with` block."""
        reservation = await selector.reserve()
        with pytest.raises(RuntimeError):
            with reservation:
                assert selector.in_flight("a") == 1
                raise RuntimeError("call failed")
        return reservation

    assert asyncio.run(scenario()).released
    assert selector.in_flight("a") == 0


def test_exclude_applies_to_reserve() -> None:
    """`reserve(exclude=...)` skips those workers and returns None when nothing else is eligible."""
    selector, _source, _clock = make_selector([snapshot("a"), snapshot("b", active=5)])

    async def scenario():
        """Reserve excluding a, then excluding both."""
        first = await selector.reserve(exclude={"a"})
        second = await selector.reserve(exclude=("a", "b"))
        return first.choice.worker_id, second

    assert asyncio.run(scenario()) == ("b", None)
    assert selector.in_flight("a") == 0


# --- WorkerSelector: registry cache and failures -------------------------------


def test_registry_is_read_once_per_cache_period() -> None:
    """Reads are reused within `registry_cache_seconds`, repeated after it, and forced by `refresh()`."""
    selector, source, clock = make_selector([snapshot("a")])

    async def scenario():
        """Reserve at several fake times and once after a forced refresh."""
        await selector.reserve()
        clock.now += 0.5
        await selector.reserve()
        assert source.reads == 1
        clock.now += 0.5  # exactly 1.0 s after the read: expired
        await selector.reserve()
        assert source.reads == 2
        await selector.refresh()
        assert source.reads == 3

    asyncio.run(scenario())


def test_cached_view_is_used_until_it_expires() -> None:
    """A worker that turns DRAINING is still eligible from the cache, and dropped after the next read."""
    selector, source, clock = make_selector([snapshot("a")])

    async def scenario():
        """Reserve, change the registry, reserve within and after the cache period."""
        first = await selector.reserve()
        source.snapshots = [snapshot("a", capacity=0, health=WorkerHealth.DRAINING, state=STATE_DRAINING)]
        cached = await selector.reserve()
        clock.now += 1.0
        refreshed = await selector.reserve()
        return first, cached, refreshed

    first, cached, refreshed = asyncio.run(scenario())
    assert first.choice.worker_id == cached.choice.worker_id == "a"
    assert refreshed is None


def test_zero_cache_reads_on_every_reservation() -> None:
    """`registry_cache_seconds=0` reads the registry for every reservation."""
    selector, source, _clock = make_selector([snapshot("a")], registry_cache_seconds=0)

    async def scenario():
        """Reserve three times without moving the clock."""
        for _ in range(3):
            await selector.reserve()

    asyncio.run(scenario())
    assert source.reads == 3


def test_registry_failure_raises_and_reserves_nothing() -> None:
    """`WorkerRegistryUnavailableError` propagates; nothing is counted and no old data is used."""
    selector, source, clock = make_selector([snapshot("a")])

    async def scenario():
        """Reserve once, expire the cache, fail the next read, then recover."""
        ok = await selector.reserve()
        ok.release()
        clock.now += 1.0
        source.error = WorkerRegistryUnavailableError("redis down")
        with pytest.raises(WorkerRegistryUnavailableError):
            await selector.reserve()
        assert selector.total_in_flight == 0
        with pytest.raises(WorkerRegistryUnavailableError):  # still expired: tries again, no fallback
            await selector.reserve()
        source.error = None
        recovered = await selector.reserve()
        return recovered

    recovered = asyncio.run(scenario())
    assert recovered.choice.worker_id == "a"
    assert source.reads == 4


def test_first_reservation_failure_raises() -> None:
    """If the very first registry read fails, `reserve` raises (there is no cached view to fall back to)."""
    selector, source, _clock = make_selector([snapshot("a")])
    source.error = WorkerRegistryUnavailableError("redis down")
    with pytest.raises(WorkerRegistryUnavailableError):
        asyncio.run(selector.reserve())
    assert selector.total_in_flight == 0


def test_worker_gone_from_registry_still_releases_cleanly() -> None:
    """A reservation for a worker that has since disappeared releases normally; the worker is not chosen again."""
    selector, source, clock = make_selector([snapshot("a"), snapshot("b", active=4)])

    async def scenario():
        """Reserve on a, remove a from the registry, refresh, release, reserve again."""
        reservation = await selector.reserve()
        source.snapshots = [snapshot("b", active=4)]
        clock.now += 1.0
        nxt = await selector.reserve()
        reservation.release()
        return reservation, nxt

    reservation, nxt = asyncio.run(scenario())
    assert reservation.choice.worker_id == "a" and nxt.choice.worker_id == "b"
    assert selector.in_flight("a") == 0


# --- Settings and import weight -----------------------------------------------


def test_default_settings() -> None:
    """Defaults are a per-worker limit of 8 and a 1 s registry cache."""
    settings = SelectorSettings()
    assert settings.per_worker_limit == DEFAULT_PER_WORKER_LIMIT == 8
    assert settings.registry_cache_seconds == DEFAULT_REGISTRY_CACHE_SECONDS == 1.0
    assert WorkerSelector(FakeSource([])).settings == settings


@pytest.mark.parametrize(
    "options",
    [
        {"per_worker_limit": 0},
        {"per_worker_limit": -1},
        {"per_worker_limit": 2.5},
        {"per_worker_limit": True},
        {"registry_cache_seconds": -0.1},
        {"registry_cache_seconds": float("nan")},
        {"registry_cache_seconds": float("inf")},
        {"registry_cache_seconds": "1"},
    ],
)
def test_invalid_settings_are_rejected(options) -> None:
    """A limit below 1 or not an integer, and a negative/non-finite/non-numeric cache time, raise `ValueError`."""
    with pytest.raises(ValueError):
        SelectorSettings(**options)


def test_importing_the_selector_loads_no_ml_or_web_stack() -> None:
    """In a fresh process, `import app.services.worker_selector` loads no torch, torchvision, PIL or fastapi."""
    code = (
        "import json, sys\n"
        "import app.services.worker_selector\n"
        "heavy = ['torch', 'torchvision', 'PIL', 'fastapi']\n"
        "print(json.dumps([m for m in heavy if m in sys.modules]))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) == []
