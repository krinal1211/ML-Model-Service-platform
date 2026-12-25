"""Choose the inference worker for the next job from the worker registry (M4.5c).

`WorkerSelector.reserve()` reads the M4.4 worker registry (at most once per
`registry_cache_seconds`), picks the least-loaded eligible worker and counts
one in-flight call against it until the returned `Reservation` is released.
The scheduler (a later M4.5 step) will hold a reservation for the duration of
one `InferenceClient.predict` call.

Selection rule (`choose_worker`: no I/O and no side effects; randomness is
used only to break ties, from the random source it is given):

1. Only HEALTHY workers (fresh heartbeat, capacity above zero, not draining).
2. Skip worker IDs in `exclude` (e.g. a worker that just failed this job).
3. `limit = min(capacity, per_worker_limit)`.
4. `estimated_load = max(reported active_jobs, this scheduler's in-flight)`.
5. Eligible only if `estimated_load < limit` (full workers are skipped).
6. Least loaded by `estimated_load / limit` (compared exactly), then by
   `estimated_load`.
7. Workers that tie on both (M5B1): one of them is chosen at random. A worker
   with a higher load is never chosen over a lower-loaded one.
8. No eligible worker: `None`.

Why ties are random (M5B1): ties used to go to the lowest `worker_id`. With
`prefetch=1` a scheduler has no call of its own in flight when it chooses, and
the reported `active_jobs` come from heartbeats every 3 s, so equally idle
workers tie on almost every choice. Every scheduler then chose the same
worker (the P6 run sent all 8 jobs to one of two workers). Each
`WorkerSelector` draws from its own `random.Random`, seeded independently, so
different scheduler processes do not repeat each other's choices. The tied
workers are sorted by `worker_id` before the draw, so with a given random
source the result does not depend on the order of the registry snapshots.

Why `max` and not a sum: a worker's reported `active_jobs` already includes
this scheduler's calls that were in flight at its last heartbeat, so adding
the local count would count them twice. The local count is exact and
current for this scheduler's own calls; the reported value also covers other
callers but can be up to one heartbeat interval (plus the cache age) old.
`max` never double-counts, follows a burst of new calls immediately, and
when calls have finished since the heartbeat it over-estimates (the safe
direction) only until the next heartbeat. A worker that died still looks
HEALTHY until its heartbeat times out; callers detect that through the
client's `WorkerUnavailableError` and retry with the worker in `exclude`.

The module is torch-free: it imports only the registry's data types.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
import random
import time
from typing import Protocol

from app.services.worker_registry import WorkerHealth, WorkerSnapshot

DEFAULT_PER_WORKER_LIMIT = 8
DEFAULT_REGISTRY_CACHE_SECONDS = 1.0


class WorkerSource(Protocol):
    """Where the selector reads workers from (`WorkerRegistry`, or a fake in tests)."""

    async def list_workers(self) -> list[WorkerSnapshot]:
        """Return every registered worker with its health; may raise `WorkerRegistryUnavailableError`."""


class ChoiceSource(Protocol):
    """Where a random tie-break comes from: `random.Random`, the `random` module, or a fake in tests."""

    def choice(self, seq: Sequence[WorkerChoice]) -> WorkerChoice:
        """Return one element of the non-empty `seq`."""


@dataclass(frozen=True)
class SelectorSettings:
    """Validated selector tuning.

    `per_worker_limit`: most calls this scheduler sends to one worker at the
    same time (8 = twice the default batch size of 4; untuned). The worker's
    own reported capacity also applies, whichever is lower.
    `registry_cache_seconds`: how long one registry read is reused (1 s);
    0 reads the registry on every reservation. Raises `ValueError` otherwise.
    """

    per_worker_limit: int = DEFAULT_PER_WORKER_LIMIT
    registry_cache_seconds: float = DEFAULT_REGISTRY_CACHE_SECONDS

    def __post_init__(self) -> None:
        """Reject a limit below 1 and a negative or non-finite cache time."""
        if isinstance(self.per_worker_limit, bool) or not isinstance(self.per_worker_limit, int) or self.per_worker_limit < 1:
            raise ValueError("per_worker_limit must be an integer of at least 1.")
        cache = self.registry_cache_seconds
        if isinstance(cache, bool) or not isinstance(cache, (int, float)) or not math.isfinite(cache) or cache < 0:
            raise ValueError("registry_cache_seconds must be a finite number of seconds, 0 or more.")


@dataclass(frozen=True)
class WorkerChoice:
    """The worker chosen for one call, with the load figures used to choose it."""

    worker_id: str
    address: str
    estimated_load: int
    limit: int


def estimate_load(reported_active_jobs: int, local_in_flight: int) -> int:
    """Return a worker's load without double-counting: the larger of the two figures.

    Called by `choose_worker` with the heartbeat-reported `active_jobs` and
    this scheduler's current in-flight calls to that worker.
    """
    return max(reported_active_jobs, local_in_flight)


def choose_worker(
    snapshots: Iterable[WorkerSnapshot],
    in_flight: Mapping[str, int],
    *,
    per_worker_limit: int,
    exclude: Iterable[str] = (),
    rng: ChoiceSource | None = None,
) -> WorkerChoice | None:
    """Apply the selection rule in the module docstring and return the best worker, or None.

    Called by `WorkerSelector.reserve` (and tests) with registry snapshots,
    this scheduler's in-flight count per worker ID, the per-worker limit,
    worker IDs to skip and the random source for ties (`rng`; the `random`
    module when None). Only the equally least-loaded eligible workers, sorted
    by `worker_id`, are passed to `rng.choice`, and only when there are two
    or more of them. Reads nothing else and changes nothing.
    """
    excluded = frozenset(exclude)
    tied: list[WorkerChoice] = []
    for snapshot in snapshots:
        record = snapshot.record
        if snapshot.health is not WorkerHealth.HEALTHY or record.worker_id in excluded:
            continue
        limit = min(record.capacity, per_worker_limit)
        load = estimate_load(record.active_jobs, in_flight.get(record.worker_id, 0))
        if limit < 1 or load >= limit:
            continue
        candidate = WorkerChoice(record.worker_id, record.address, load, limit)
        order = _compare_load(candidate, tied[0]) if tied else -1
        if order < 0:
            tied = [candidate]
        elif order == 0:
            tied.append(candidate)
    if not tied:
        return None
    if len(tied) == 1:
        return tied[0]
    tied.sort(key=lambda choice: choice.worker_id)
    return (rng if rng is not None else random).choice(tied)


def _compare_load(a: WorkerChoice, b: WorkerChoice) -> int:
    """Return -1 if `a` is less loaded than `b`, 1 if more, 0 if they tie.

    Called by `choose_worker`. Compares load ratios exactly with integers
    (`a.load * b.limit` vs `b.load * a.limit`), then the load itself, so the
    result never depends on float rounding. The worker ID plays no part:
    workers that tie here are drawn at random.
    """
    left, right = a.estimated_load * b.limit, b.estimated_load * a.limit
    if left != right:
        return -1 if left < right else 1
    if a.estimated_load != b.estimated_load:
        return -1 if a.estimated_load < b.estimated_load else 1
    return 0


class Reservation:
    """One in-flight call counted against a chosen worker until `release()`.

    Returned by `WorkerSelector.reserve`. Use as a context manager (`with`)
    or call `release()` yourself; releasing more than once has no effect.
    """

    def __init__(self, choice: WorkerChoice, on_release: Callable[[str], None]) -> None:
        """Store the choice and the selector callback that undoes the count.

        Called by `WorkerSelector.reserve`; returns nothing.
        """
        self.choice = choice
        self._on_release = on_release
        self._released = False

    @property
    def released(self) -> bool:
        """Report whether this reservation has been released."""
        return self._released

    def release(self) -> None:
        """Give the worker's slot back to the selector; later calls do nothing.

        Called by the owner when its call to the worker has finished (in any way).
        """
        if self._released:
            return
        self._released = True
        self._on_release(self.choice.worker_id)

    def __enter__(self) -> Reservation:
        """Return the reservation for use in a `with` block."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Release the reservation when the `with` block ends, even after an exception."""
        self.release()


class WorkerSelector:
    """Reserve the least-loaded eligible worker (random among ties), tracking this scheduler's in-flight calls."""

    def __init__(
        self,
        source: WorkerSource,
        settings: SelectorSettings | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        rng: ChoiceSource | None = None,
    ) -> None:
        """Configure the selector; nothing is read until the first `reserve`.

        Called by the scheduler (`create_scheduler`) or tests with a worker
        source (the `WorkerRegistry`), optional settings, an injectable
        monotonic clock and an injectable random source for ties. Without
        `rng`, each selector gets its own `random.Random()`, seeded from the
        operating system, so scheduler processes break ties independently.
        """
        self.source = source
        self.settings = settings or SelectorSettings()
        self._clock = clock
        self._rng: ChoiceSource = rng if rng is not None else random.Random()
        self._snapshots: list[WorkerSnapshot] = []
        self._read_at: float | None = None
        self._in_flight: dict[str, int] = {}
        self._refresh_lock = asyncio.Lock()

    def in_flight(self, worker_id: str) -> int:
        """Return this scheduler's current reserved calls to `worker_id` (0 if none)."""
        return self._in_flight.get(worker_id, 0)

    @property
    def total_in_flight(self) -> int:
        """Return this scheduler's reserved calls across all workers."""
        return sum(self._in_flight.values())

    async def refresh(self) -> None:
        """Read the registry now and cache the result.

        Called by `reserve` when the cache has expired (or by the owner to
        force a read). If the read raises (e.g. `WorkerRegistryUnavailableError`),
        the error propagates and the cache is left unchanged but stays expired,
        so the next `reserve` tries again.
        """
        snapshots = await self.source.list_workers()
        self._snapshots = list(snapshots)
        self._read_at = self._clock()

    def _cache_expired(self) -> bool:
        """Return True if there is no cached read or it is older than `registry_cache_seconds`."""
        if self._read_at is None:
            return True
        return self._clock() - self._read_at >= self.settings.registry_cache_seconds

    async def reserve(self, *, exclude: Iterable[str] = ()) -> Reservation | None:
        """Choose a worker and count one in-flight call against it, or return None.

        Called by the scheduler before each worker call, with worker IDs to
        skip. Refreshes the registry first if the cache has expired (the only
        `await`; concurrent callers share one read through a lock); the choice and the count increment then happen without any
        `await` in between, so concurrent `reserve` calls on one event loop
        can never put more than the limit on a worker. Returns None when no
        worker is eligible; raises `WorkerRegistryUnavailableError` if the
        registry cannot be read (there is no fallback to old data).
        """
        excluded = frozenset(exclude)
        if self._cache_expired():
            async with self._refresh_lock:
                if self._cache_expired():  # another caller may have refreshed meanwhile
                    await self.refresh()
        choice = choose_worker(
            self._snapshots,
            self._in_flight,
            per_worker_limit=self.settings.per_worker_limit,
            exclude=excluded,
            rng=self._rng,
        )
        if choice is None:
            return None
        self._in_flight[choice.worker_id] = self._in_flight.get(choice.worker_id, 0) + 1
        return Reservation(choice, self._release)

    def _release(self, worker_id: str) -> None:
        """Decrement a worker's in-flight count, dropping it at zero (never below).

        Called once per reservation by `Reservation.release`.
        """
        remaining = self._in_flight.get(worker_id, 0) - 1
        if remaining > 0:
            self._in_flight[worker_id] = remaining
        else:
            self._in_flight.pop(worker_id, None)
