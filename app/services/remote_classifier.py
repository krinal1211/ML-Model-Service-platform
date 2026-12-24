"""Classify job images on remote gRPC inference workers (M4.5d1).

Joins the M4.5c `WorkerSelector` (which worker, and how many calls it has)
and the M4.5b `InferenceClient` (one call to one worker) into the M4.5a
`Classifier` interface that `JobProcessor` uses:

- `InferenceClientPool` keeps one reusable `InferenceClient` per worker
  address. Clients are never closed while the process runs (closing one would
  cut off other jobs' calls on it); `close()` closes them all at shutdown,
  after in-flight work has drained.
- `RemoteClassifier.acquire()` reserves capacity on the least-loaded worker
  and returns a `RemoteSlot`, or None when no worker is eligible. `JobProcessor`
  will call it *before* claiming a job (M4.5d2), so "no worker" never costs an
  attempt. `RemoteClassifier.classify()` does acquire + classify + release in
  one call, for callers without that pre-claim step.
- `RemoteSlot.classify()` sends the image to the reserved worker, with
  bounded failover inside the same job attempt:

| Error from the worker call                     | What the slot does                          |
|------------------------------------------------|---------------------------------------------|
| `WorkerUnavailableError`, `WorkerOverloadedError` (`retry_elsewhere`) | release that worker, reserve another one (excluding every worker already tried) and call it, at most `max_worker_tries` (2) calls in total |
| ...no other eligible worker, or the registry read fails | raise the last worker error             |
| ...the last allowed try also fails             | raise that try's error                      |
| `InferenceTimeoutError`, `RemoteInferenceError`, `InvalidImageError` | raise at once, no failover   |
| the calling task is cancelled                  | release the reservation, re-raise `CancelledError` |

Failover never touches Redis, so trying a second worker does not count an
extra job attempt; whatever is finally raised goes through `JobProcessor`'s
existing permanent/temporary handling. A slot holds at most one reservation
at a time and releases each one as soon as its call ends; `release()` is
idempotent and safe in a `finally`.

All objects must be created and used on one event loop (`grpc.aio` channels
belong to the loop that first uses them). The module is torch-free.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
import logging
from uuid import UUID

from app.core.config import Settings
from app.services.classifier import LabeledScore
from app.services.inference_client import (
    DEFAULT_TIMEOUT_SECONDS,
    InferenceClient,
    InferenceClientError,
    WorkerUnavailableError,
)
from app.services.worker_registry import WorkerRegistryUnavailableError
from app.services.worker_selector import Reservation, WorkerSelector

logger = logging.getLogger(__name__)

DEFAULT_MAX_WORKER_TRIES = 2

ClientFactory = Callable[[str], InferenceClient]


class NoWorkerAvailableError(Exception):
    """No HEALTHY inference worker had free capacity for the job.

    Raised by `RemoteClassifier.classify` (the path without a pre-claim
    `acquire`). It is a temporary failure for `JobProcessor`.
    """


class InferenceClientPool:
    """One reusable `InferenceClient` per worker address, closed together at shutdown."""

    def __init__(self, client_factory: ClientFactory) -> None:
        """Store the factory that builds a client for an address; no client is created yet.

        Called by the scheduler (M4.5e) or tests. `client_factory(address)`
        must return a new, unconnected client (see `from_settings`).
        """
        self._client_factory = client_factory
        self._clients: dict[str, InferenceClient] = {}
        self._closed = False

    @classmethod
    def from_settings(cls, config: Settings, *, timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS) -> InferenceClientPool:
        """Build a pool whose clients use the worker server's message limits from `config`.

        Called by the scheduler (M4.5e) with the application settings and the
        per-call deadline; returns an empty pool.
        """
        return cls(lambda address: InferenceClient.from_settings(address, config, timeout_seconds=timeout_seconds))

    @property
    def closed(self) -> bool:
        """Report whether `close` has been called."""
        return self._closed

    @property
    def addresses(self) -> list[str]:
        """Return the addresses that currently have a client, in creation order."""
        return list(self._clients)

    def get(self, address: str) -> InferenceClient:
        """Return the client for `address`, creating it on first use.

        Called by `RemoteSlot.classify` for each worker call. No `await`, so
        concurrent callers on one loop always share a single client per
        address. Raises `WorkerUnavailableError` once the pool is closed.
        """
        if self._closed:
            raise WorkerUnavailableError(f"Inference client pool is closed; cannot call {address}.", address=address)
        client = self._clients.get(address)
        if client is None:
            client = self._client_factory(address)
            self._clients[address] = client
        return client

    async def close(self) -> None:
        """Close every client once; later calls do nothing.

        Called by the owner at process shutdown, after in-flight calls have
        drained. All clients are closed even if one `close()` fails; the
        first such error is logged, not raised, so shutdown can continue.
        """
        if self._closed:
            return
        self._closed = True
        clients, self._clients = list(self._clients.values()), {}
        results = await asyncio.gather(*(client.close() for client in clients), return_exceptions=True)
        for client, result in zip(clients, results):
            if isinstance(result, Exception):
                logger.warning("Closing the inference client for %s failed: %s", client.address, result)


def _validate_tries(value: int) -> int:
    """Return `value` if it is an integer of at least 1; otherwise raise `ValueError`.

    Called by `RemoteClassifier.__init__`.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("max_worker_tries must be an integer of at least 1.")
    return value


class RemoteSlot:
    """Capacity reserved on one worker for one job, used by a single `classify` call.

    Created by `RemoteClassifier.acquire`. The owner must call `release()`
    when done (idempotent), whether or not `classify` ran or succeeded.
    """

    def __init__(
        self,
        reservation: Reservation,
        selector: WorkerSelector,
        pool: InferenceClientPool,
        *,
        max_worker_tries: int,
    ) -> None:
        """Hold the first worker's reservation with what is needed to fail over.

        Called by `RemoteClassifier.acquire`; returns nothing.
        """
        self._reservation: Reservation | None = reservation
        self._selector = selector
        self._pool = pool
        self._max_worker_tries = max_worker_tries
        self._used = False
        self._released = False
        self.tried_worker_ids: list[str] = []

    @property
    def worker_id(self) -> str | None:
        """Return the worker currently reserved, or None once nothing is held."""
        return self._reservation.choice.worker_id if self._reservation is not None else None

    @property
    def released(self) -> bool:
        """Report whether `release()` has been called."""
        return self._released

    async def classify(self, image_bytes: bytes, *, job_id: UUID) -> Sequence[LabeledScore]:
        """Send the image to the reserved worker, failing over as in the module docstring.

        Called once by `JobProcessor.process` (M4.5d2) or `RemoteClassifier.classify`
        with the job's image and UUID; returns the worker's predictions.
        Raises the worker call's error (see the module table), or
        `RuntimeError` if the slot was already used or released.
        """
        if self._used or self._released or self._reservation is None:
            raise RuntimeError("A RemoteSlot can classify only once, before it is released.")
        self._used = True
        reservation = self._reservation
        while True:
            worker_id, address = reservation.choice.worker_id, reservation.choice.address
            self.tried_worker_ids.append(worker_id)
            try:
                return await self._pool.get(address).predict(job_id, image_bytes)
            except InferenceClientError as exc:
                if not exc.retry_elsewhere or len(self.tried_worker_ids) >= self._max_worker_tries:
                    raise
                error = exc
            finally:
                reservation.release()
                self._reservation = None
            reservation = await self._reserve_next(error, job_id)

    async def _reserve_next(self, error: InferenceClientError, job_id: UUID) -> Reservation:
        """Reserve another worker after `error`, excluding every worker already tried.

        Called by `classify` between tries. Raises `error` (the last worker
        error) when no other worker is eligible, the registry cannot be read,
        or the slot was released meanwhile; otherwise returns and holds the
        new reservation. A cancellation while reading the registry reserves
        nothing and propagates.
        """
        try:
            reservation = await self._selector.reserve(exclude=self.tried_worker_ids)
        except WorkerRegistryUnavailableError as registry_error:
            logger.warning(
                "Job %s: worker %s failed (%s) and the registry could not be read for failover: %s",
                job_id, error.address, type(error).__name__, registry_error,
            )
            raise error from None
        if reservation is None:
            logger.info(
                "Job %s: worker %s failed (%s); no other worker is available for failover.",
                job_id, error.address, type(error).__name__,
            )
            raise error
        if self._released:
            reservation.release()
            raise error
        logger.info(
            "Job %s: worker %s failed (%s); failing over to worker %s.",
            job_id, error.address, type(error).__name__, reservation.choice.worker_id,
        )
        self._reservation = reservation
        return reservation

    def release(self) -> None:
        """Release any reservation still held; later calls do nothing.

        Called by the owner in a `finally` after the job is handled (success,
        failure, cancellation, or when the job was never claimed).
        """
        self._released = True
        reservation, self._reservation = self._reservation, None
        if reservation is not None:
            reservation.release()


class RemoteClassifier:
    """`Classifier` that runs inference on the registry's workers over gRPC."""

    def __init__(
        self,
        selector: WorkerSelector,
        pool: InferenceClientPool,
        *,
        max_worker_tries: int = DEFAULT_MAX_WORKER_TRIES,
    ) -> None:
        """Store the worker selector, the client pool and the failover bound.

        Called by the scheduler (M4.5e) or tests. `max_worker_tries` is the
        most worker calls per job attempt (2 = one failover); raises
        `ValueError` below 1.
        """
        self.selector = selector
        self.pool = pool
        self.max_worker_tries = _validate_tries(max_worker_tries)

    async def acquire(self) -> RemoteSlot | None:
        """Reserve capacity on the least-loaded eligible worker, or return None if there is none.

        Called by `JobProcessor.process` before claiming a job (M4.5d2).
        Raises `WorkerRegistryUnavailableError` if the registry cannot be read.
        """
        reservation = await self.selector.reserve()
        if reservation is None:
            return None
        return RemoteSlot(reservation, self.selector, self.pool, max_worker_tries=self.max_worker_tries)

    async def classify(self, image_bytes: bytes, *, job_id: UUID) -> Sequence[LabeledScore]:
        """Acquire a slot, classify the image on it and always release it.

        Called by callers that use the plain `Classifier` protocol. Raises
        `NoWorkerAvailableError` when no worker is eligible,
        `WorkerRegistryUnavailableError` when the registry cannot be read,
        and otherwise whatever `RemoteSlot.classify` raises.
        """
        slot = await self.acquire()
        if slot is None:
            raise NoWorkerAvailableError("No inference worker has free capacity.")
        try:
            return await slot.classify(image_bytes, job_id=job_id)
        finally:
            slot.release()
