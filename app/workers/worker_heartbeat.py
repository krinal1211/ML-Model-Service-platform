"""Heartbeats from a gRPC inference worker to the WorkerManager (M4.4d).

`WorkerHeartbeatSender` runs inside the inference worker process
(`app.workers.inference_server`). Once the worker's gRPC server is serving, it
calls `WorkerManager.Heartbeat` immediately and then every
`WORKER_HEARTBEAT_INTERVAL_SECONDS` (3 s by default) with:

- `worker_id`: unique per process start (`{hostname}-{pid}-{8 hex}`);
- `address`: the host clients should dial plus the *actual* bound port (so a
  worker started on port 0 advertises the port the OS chose);
- `active_jobs`: the servicer's current in-flight `Predict` calls;
- `capacity`: the server's `max_concurrent_rpcs`.

Heartbeats never affect inference. Each call has a deadline shorter than the
interval, and calls run one at a time (one loop, plus a lock shared with the
final heartbeat), so they never overlap. A manager that is down or slow only
produces warnings, throttled to one per `warning_interval_seconds`, and the
sender keeps trying; the worker starts and serves even if no manager exists.

On shutdown the worker calls `drain()` right after it stops accepting new
calls: the periodic loop stops and one best-effort heartbeat with
`capacity=0` (and the current `active_jobs`) tells the registry the worker is
DRAINING, so a scheduler stops choosing it before the record times out.
`close()` then closes the gRPC channel.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import secrets
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass

import grpc

from app.core.config import Settings
from app.generated import inference_pb2, inference_pb2_grpc
from app.services.worker_registry import validate_address, validate_worker_id

logger = logging.getLogger(__name__)

# Longest hostname part kept in a worker ID, leaving room for "-{pid}-{8 hex}".
MAX_HOSTNAME_PART = 64
# Per-call deadline: at most this, and always below the interval.
MAX_RPC_TIMEOUT_SECONDS = 2.0
RPC_TIMEOUT_FRACTION = 0.8
# At most one "manager unreachable" warning per this many seconds.
DEFAULT_WARNING_INTERVAL_SECONDS = 30.0

_UNSAFE_ID_CHARACTERS = re.compile(r"[^A-Za-z0-9._-]+")


def generate_worker_id(hostname: str | None = None, pid: int | None = None, suffix: str | None = None) -> str:
    """Return a new worker ID `{hostname}-{pid}-{suffix}`, unique per process start.

    Called once at inference-worker startup (tests pass fixed parts). The
    hostname is reduced to the characters the registry allows and shortened;
    the PID tells processes on one host apart and the 8 random hex digits make
    a restarted process with a reused PID a new worker. Raises
    `WorkerRegistryValidationError` if the result is somehow invalid.
    """
    host = _UNSAFE_ID_CHARACTERS.sub("-", hostname if hostname is not None else socket.gethostname()).strip("-.")
    host = (host or "worker")[:MAX_HOSTNAME_PART]
    worker_id = f"{host}-{os.getpid() if pid is None else pid}-{suffix or secrets.token_hex(4)}"
    validate_worker_id(worker_id)
    return worker_id


def advertise_address(host: str, port: int) -> str:
    """Return the `host:port` clients should dial, bracketing IPv6 hosts.

    Called when the sender is created, with the advertised host and the
    actual bound port. Raises `WorkerRegistryValidationError` (a `ValueError`)
    for addresses the registry would refuse, such as a wildcard host.
    """
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    address = f"{host}:{port}"
    validate_address(address)
    return address


@dataclass(frozen=True)
class HeartbeatSenderSettings:
    """Validated heartbeat settings for one inference worker.

    `enabled`: whether to send heartbeats at all. `manager_address`: where
    the WorkerManager listens. `advertise_host`: the host part of the address
    this worker reports. `interval_seconds`: time between heartbeat starts.
    `rpc_timeout_seconds`: per-call deadline, below the interval so calls
    cannot pile up. `warning_interval_seconds`: warning throttle. Raises
    `ValueError` for invalid values.
    """

    manager_address: str = "127.0.0.1:50052"
    advertise_host: str = "127.0.0.1"
    interval_seconds: float = 3.0
    rpc_timeout_seconds: float = MAX_RPC_TIMEOUT_SECONDS
    warning_interval_seconds: float = DEFAULT_WARNING_INTERVAL_SECONDS
    enabled: bool = True

    def __post_init__(self) -> None:
        """Reject invalid timing, and an advertise host that no client could dial."""
        if self.interval_seconds <= 0:
            raise ValueError(f"heartbeat interval must be positive, got {self.interval_seconds}.")
        if not 0 < self.rpc_timeout_seconds < self.interval_seconds:
            raise ValueError("heartbeat rpc_timeout_seconds must be positive and shorter than the interval.")
        if self.warning_interval_seconds <= 0:
            raise ValueError("heartbeat warning_interval_seconds must be positive.")
        if not self.manager_address.strip():
            raise ValueError("worker manager address must not be empty.")
        if self.enabled:
            try:
                advertise_address(self.advertise_host, 1)
            except ValueError as exc:
                raise ValueError(
                    f"Cannot advertise worker host {self.advertise_host!r}: {exc} "
                    "Set WORKER_ADVERTISE_HOST to a host clients can dial."
                ) from exc

    @classmethod
    def from_settings(cls, config: Settings) -> HeartbeatSenderSettings:
        """Build validated settings from application `Settings`.

        Called by `run_inference_server` before the model loads, so a bad
        value fails fast. The advertised host is `WORKER_ADVERTISE_HOST`, or
        `WORKER_GRPC_HOST` when that is empty. The deadline is derived: 80 % of
        the interval, at most 2 s.
        """
        interval = float(config.worker_heartbeat_interval_seconds)
        return cls(
            manager_address=f"{config.worker_manager_host}:{config.worker_manager_port}",
            advertise_host=config.worker_advertise_host.strip() or config.worker_grpc_host,
            interval_seconds=interval,
            rpc_timeout_seconds=min(MAX_RPC_TIMEOUT_SECONDS, interval * RPC_TIMEOUT_FRACTION),
            enabled=config.worker_heartbeat_enabled,
        )


def describe_rpc_failure(code: grpc.StatusCode, rpc_timeout_seconds: float) -> str:
    """Return an accurate, short reason for a failed heartbeat RPC.

    Called by `WorkerHeartbeatSender.send_once` with the gRPC status code and
    the RPC deadline; the text goes into the throttled warning. gRPC reports
    a refused or broken connection as UNAVAILABLE and an expired client-side
    deadline as DEADLINE_EXCEEDED, so neither means the manager answered.
    """
    if code == grpc.StatusCode.UNAVAILABLE:
        return "gRPC UNAVAILABLE (manager unreachable or not serving)"
    if code == grpc.StatusCode.DEADLINE_EXCEEDED:
        return f"gRPC DEADLINE_EXCEEDED (no reply within the {rpc_timeout_seconds:.1f} s RPC deadline)"
    return f"gRPC {code.name}"


class WorkerHeartbeatSender:
    """Send this worker's heartbeats to the WorkerManager until shutdown."""

    def __init__(
        self,
        *,
        worker_id: str,
        address: str,
        capacity: int,
        active_jobs: Callable[[], int],
        settings: HeartbeatSenderSettings,
        channel_factory: Callable[[str], grpc.aio.Channel] = grpc.aio.insecure_channel,
        stub_factory: Callable[[grpc.aio.Channel], inference_pb2_grpc.WorkerManagerStub] = (
            inference_pb2_grpc.WorkerManagerStub
        ),
    ) -> None:
        """Keep the identity, load source and settings; nothing is sent until `start`.

        Called by `run_inference_server` once the real port is known (tests
        pass fake channel/stub factories). `active_jobs` is read for every
        heartbeat, so it always reports the current in-flight count.
        """
        self.worker_id = worker_id
        self.address = address
        self.capacity = capacity
        self._active_jobs = active_jobs
        self.settings = settings
        self._channel_factory = channel_factory
        self._stub_factory = stub_factory
        self._channel: grpc.aio.Channel | None = None
        self._stub = None
        self._task: asyncio.Task | None = None
        self._send_lock = asyncio.Lock()
        self._stopped = False
        self._closed = False
        self.sent = 0
        self.failures = 0
        self.last_active_jobs = 0
        self._consecutive_failures = 0
        self._last_warning_at: float | None = None
        self._suppressed_warnings = 0

    def start(self) -> None:
        """Open the channel and start the loop; the first heartbeat goes out immediately.

        Called by `run_inference_server` after the gRPC server is serving.
        Never blocks on the manager (the channel connects lazily), so worker
        startup cannot fail or stall because the manager is down.
        """
        if self._task is not None or self._closed:
            return
        self._channel = self._channel_factory(self.settings.manager_address)
        self._stub = self._stub_factory(self._channel)
        self._task = asyncio.create_task(self._run(), name=f"heartbeat-{self.worker_id}")
        logger.info(
            "Sending heartbeats as %s (address %s, capacity %d) to %s every %.0f s.",
            self.worker_id, self.address, self.capacity, self.settings.manager_address, self.settings.interval_seconds,
        )

    async def _run(self) -> None:
        """Send a heartbeat, then wait out the rest of the interval; repeat until stopped.

        The loop's own task; one call at a time, so heartbeats never overlap.
        Intervals are measured from the start of each heartbeat.
        """
        while not self._stopped:
            started = time.monotonic()
            await self.send_once(self.capacity)
            await asyncio.sleep(max(0.0, self.settings.interval_seconds - (time.monotonic() - started)))

    async def send_once(self, capacity: int) -> bool:
        """Send one heartbeat with `capacity` and the current active jobs; return True if accepted.

        Called by the loop (normal capacity) and by `drain` (capacity 0). The
        lock keeps calls from overlapping. Never raises for RPC or connection
        problems or a failing `active_jobs` callback (that heartbeat is
        skipped rather than sent with a guessed load): they are counted and
        logged with throttling.
        """
        if self._stub is None:
            return False
        async with self._send_lock:
            try:
                active_jobs = max(0, int(self._active_jobs()))
            except Exception as exc:  # noqa: BLE001 - a broken load callback must not end the loop
                self._record_failure(f"active-jobs callback raised {type(exc).__name__}; heartbeat skipped")
                return False
            self.last_active_jobs = active_jobs
            request = inference_pb2.HeartbeatRequest(
                worker_id=self.worker_id, address=self.address, active_jobs=active_jobs, capacity=capacity,
            )
            try:
                response = await self._stub.Heartbeat(request, timeout=self.settings.rpc_timeout_seconds)
            except grpc.aio.AioRpcError as exc:
                self._record_failure(describe_rpc_failure(exc.code(), self.settings.rpc_timeout_seconds))
                return False
            except Exception as exc:  # noqa: BLE001 - a heartbeat must never break the worker
                self._record_failure(f"{type(exc).__name__}")
                return False
            if not response.accepted:
                self._record_failure("heartbeat refused (worker ID already live at another address)")
                return False
            self._record_success()
            return True

    def _record_success(self) -> None:
        """Count an accepted heartbeat and log recovery after failures."""
        self.sent += 1
        if self._consecutive_failures:
            logger.info(
                "Worker manager reachable again after %d failed heartbeat(s).", self._consecutive_failures
            )
        self._consecutive_failures = 0
        self._last_warning_at = None
        self._suppressed_warnings = 0

    def _record_failure(self, reason: str) -> None:
        """Count a failed heartbeat and log a warning at most once per warning interval.

        The first failure after a success always warns; later ones are
        counted and summarised in the next warning.
        """
        self.failures += 1
        self._consecutive_failures += 1
        now = time.monotonic()
        if self._last_warning_at is not None and now - self._last_warning_at < self.settings.warning_interval_seconds:
            self._suppressed_warnings += 1
            return
        extra = f" ({self._suppressed_warnings} similar warning(s) suppressed)" if self._suppressed_warnings else ""
        logger.warning(
            "Heartbeat to worker manager %s failed: %s; inference continues, retrying every %.0f s%s.",
            self.settings.manager_address, reason, self.settings.interval_seconds, extra,
        )
        self._last_warning_at = now
        self._suppressed_warnings = 0

    async def _stop_loop(self) -> None:
        """Stop the periodic loop, cancelling a heartbeat that is still in flight."""
        self._stopped = True
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def drain(self) -> bool:
        """Stop periodic heartbeats and send one final heartbeat with capacity 0.

        Called by `stop_worker_server` right after the servicer stops
        accepting calls. The final heartbeat keeps the current `active_jobs`
        so the registry shows a DRAINING worker still finishing work. Best
        effort: bounded by the RPC deadline, never raises; returns True if the
        manager accepted it.
        """
        if self._stub is None or self._closed:
            return False
        await self._stop_loop()
        accepted = await self.send_once(0)
        if accepted:
            logger.info("Reported draining to the worker manager (active jobs %d).", self.last_active_jobs)
        return accepted

    async def close(self) -> None:
        """Stop the loop (if still running) and close the gRPC channel; safe to call twice.

        Called by `stop_worker_server` after the drain, and on every exit path.
        """
        if self._closed:
            return
        await self._stop_loop()
        self._closed = True
        if self._channel is not None:
            await self._channel.close()


def create_heartbeat_sender(
    heartbeat_settings: HeartbeatSenderSettings, *, port: int, capacity: int, active_jobs: Callable[[], int]
) -> WorkerHeartbeatSender | None:
    """Build the sender for a started worker, or None when heartbeats are disabled.

    Called by `run_inference_server` with the actual bound port, the server's
    `max_concurrent_rpcs` and the servicer's in-flight counter.
    """
    if not heartbeat_settings.enabled:
        logger.info("Heartbeats disabled (WORKER_HEARTBEAT_ENABLED=false); running standalone.")
        return None
    return WorkerHeartbeatSender(
        worker_id=generate_worker_id(),
        address=advertise_address(heartbeat_settings.advertise_host, port),
        capacity=capacity,
        active_jobs=active_jobs,
        settings=heartbeat_settings,
    )
