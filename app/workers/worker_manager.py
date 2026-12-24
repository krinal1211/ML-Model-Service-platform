"""WorkerManager process: receives worker heartbeats over gRPC (M4.4).

Run from the project root (Redis must be running and `.env` present):

    python -m app.workers.worker_manager

It serves the `WorkerManager.Heartbeat` RPC of `proto/inference.proto` on
`WORKER_MANAGER_HOST:WORKER_MANAGER_PORT` (default 127.0.0.1:50052) and stores
each heartbeat in the Redis worker registry (`WorkerRegistry`). It is a small
process: no PyTorch, no model, no FastAPI and no RabbitMQ connection. The
scheduler (a later milestone) will read the registry; gRPC inference workers
send their heartbeats through `WorkerHeartbeatSender` (M4.4d).

Status codes:

| Outcome                                         | Response / status         |
|-------------------------------------------------|---------------------------|
| heartbeat stored (registered or updated)        | `accepted=True`           |
| worker ID already live at another address       | `accepted=False`          |
| invalid worker_id / address / load              | INVALID_ARGUMENT          |
| Redis unreachable or failing                    | UNAVAILABLE               |
| manager shutting down                           | UNAVAILABLE               |
| any unexpected error                            | INTERNAL (generic detail) |

Validation details are the registry's fixed messages; exception text and
stack traces only go to the log.

Lifecycle (`run_worker_manager`): validate settings → create the registry on
the shared Redis client (it connects lazily, so the manager starts even while
Redis is down and answers UNAVAILABLE until it is back) → build, bind and start
the gRPC server → serve until SIGINT/SIGTERM → refuse new heartbeats with
UNAVAILABLE → wait up to the grace period for in-flight heartbeats → stop gRPC
→ close the Redis client.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import grpc

from app.core.config import Settings, settings
from app.core.grpc_options import grpc_message_options
from app.generated import inference_pb2, inference_pb2_grpc
from app.services.job_store import create_redis_client
from app.services.worker_registry import (
    HeartbeatResult,
    RegistrySettings,
    WorkerRegistry,
    WorkerRegistryUnavailableError,
    WorkerRegistryValidationError,
    validate_address,
    validate_load,
    validate_worker_id,
)
from app.workers.maintenance import install_stop_handlers

logger = logging.getLogger(__name__)

# Fixed client-facing messages: never include exception text or internals.
DETAIL_REGISTRY_UNAVAILABLE = "Worker registry is unavailable."
DETAIL_SHUTTING_DOWN = "Worker manager is shutting down."
DETAIL_INTERNAL = "Internal worker manager error."

# A heartbeat is a few dozen bytes; refuse anything far larger.
MANAGER_MAX_MESSAGE_BYTES = 64 * 1024
# Heartbeats are short Redis calls; this bounds the calls handled at once
# (gRPC answers more with RESOURCE_EXHAUSTED).
MANAGER_MAX_CONCURRENT_RPCS = 64
# After draining, how long gRPC may take to send the last responses.
SERVER_STOP_GRACE_SECONDS = 1.0


@dataclass(frozen=True)
class ManagerServerSettings:
    """Validated settings for the WorkerManager's gRPC server.

    `host`/`port`: listen address (port 0 asks the OS for a free port, used by
    tests). `shutdown_grace_seconds`: how long shutdown waits for in-flight
    heartbeats. `max_concurrent_rpcs` and `max_message_bytes` are fixed
    protections, not configured. Raises `ValueError` for invalid values.
    """

    host: str = "127.0.0.1"
    port: int = 50052
    shutdown_grace_seconds: float = 5.0
    max_concurrent_rpcs: int = MANAGER_MAX_CONCURRENT_RPCS
    max_message_bytes: int = MANAGER_MAX_MESSAGE_BYTES

    def __post_init__(self) -> None:
        """Reject invalid server settings with a message naming the field."""
        if not self.host.strip():
            raise ValueError("worker manager host must not be empty.")
        if not 0 <= self.port <= 65535:
            raise ValueError(f"worker manager port must be between 0 and 65535, got {self.port}.")
        if self.shutdown_grace_seconds <= 0:
            raise ValueError(
                f"worker manager shutdown_grace_seconds must be positive, got {self.shutdown_grace_seconds}."
            )
        if self.max_concurrent_rpcs < 1:
            raise ValueError(f"max_concurrent_rpcs must be at least 1, got {self.max_concurrent_rpcs}.")
        if self.max_message_bytes < 1:
            raise ValueError(f"max_message_bytes must be positive, got {self.max_message_bytes}.")

    @property
    def address(self) -> str:
        """Return the `host:port` listen address for `add_insecure_port`."""
        return f"{self.host}:{self.port}"

    @classmethod
    def from_settings(cls, config: Settings) -> ManagerServerSettings:
        """Build validated server settings from the `WORKER_MANAGER_*` settings.

        Called by `run_worker_manager` before anything is created.
        """
        return cls(
            host=config.worker_manager_host,
            port=config.worker_manager_port,
            shutdown_grace_seconds=float(config.worker_manager_shutdown_grace_seconds),
        )


def validate_heartbeat_request(request: inference_pb2.HeartbeatRequest) -> str | None:
    """Return a client-safe reason why a heartbeat is invalid, or None if it is valid.

    Called by `WorkerManagerServicer.Heartbeat` before contacting Redis. Uses
    the registry's own validators (the same rules `record_heartbeat` applies),
    so the two can never disagree; their messages are fixed strings.
    """
    try:
        validate_worker_id(request.worker_id)
        validate_address(request.address)
        validate_load(request.active_jobs, request.capacity)
    except WorkerRegistryValidationError as exc:
        return str(exc)
    return None


def to_heartbeat_response(result: HeartbeatResult) -> inference_pb2.HeartbeatResponse:
    """Map a registry `HeartbeatResult` to the Protobuf response.

    Called by `Heartbeat`. REGISTERED/UPDATED become `accepted=True`; a
    refused duplicate worker ID becomes `accepted=False` (a normal answer,
    not an error, so the worker can log it and keep its own state).
    """
    return inference_pb2.HeartbeatResponse(accepted=result.accepted)


class WorkerManagerServicer(inference_pb2_grpc.WorkerManagerServicer):
    """gRPC `WorkerManager` service: validates heartbeats and stores them in the registry."""

    def __init__(self, registry: WorkerRegistry) -> None:
        """Keep the registry; start accepting heartbeats with no call in flight.

        Called by `start_worker_manager` (tests pass a fake registry).
        """
        self.registry = registry
        self._closing = False
        self._in_flight = 0
        self._idle = asyncio.Event()
        self._idle.set()

    @property
    def in_flight(self) -> int:
        """Number of `Heartbeat` calls currently being handled."""
        return self._in_flight

    @property
    def closing(self) -> bool:
        """True once shutdown has begun and new heartbeats are refused."""
        return self._closing

    def begin_shutdown(self) -> None:
        """Refuse new heartbeats with UNAVAILABLE from now on.

        Called by `stop_worker_manager` while the gRPC server still runs, so
        new callers get a clear answer instead of hanging.
        """
        self._closing = True

    async def wait_until_idle(self, timeout: float) -> bool:
        """Wait until no heartbeat is in flight; return False if `timeout` passed first.

        Called by `stop_worker_manager` during the drain phase.
        """
        try:
            await asyncio.wait_for(self._idle.wait(), timeout)
        except TimeoutError:
            return False
        return True

    async def Heartbeat(
        self, request: inference_pb2.HeartbeatRequest, context: grpc.aio.ServicerContext
    ) -> inference_pb2.HeartbeatResponse:
        """Store one worker heartbeat and say whether it was accepted.

        Called by gRPC for each worker report. Invalid input is answered with
        INVALID_ARGUMENT without contacting Redis; Redis failures with
        UNAVAILABLE (the worker retries at its next interval); anything
        unexpected with a generic INTERNAL. `context.abort` raises, so each
        abort sits in an `except` clause and is never caught by the broad
        handler.
        """
        if self._closing:
            await context.abort(grpc.StatusCode.UNAVAILABLE, DETAIL_SHUTTING_DOWN)
        reason = validate_heartbeat_request(request)
        if reason is not None:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, reason)

        self._in_flight += 1
        self._idle.clear()
        try:
            result = await self.registry.record_heartbeat(
                request.worker_id, request.address, request.active_jobs, request.capacity
            )
        except WorkerRegistryValidationError as exc:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
        except WorkerRegistryUnavailableError:
            logger.warning("Heartbeat from %s not stored: Redis unavailable.", request.worker_id)
            await context.abort(grpc.StatusCode.UNAVAILABLE, DETAIL_REGISTRY_UNAVAILABLE)
        except Exception:
            logger.exception("Unexpected error storing heartbeat from %s.", request.worker_id)
            await context.abort(grpc.StatusCode.INTERNAL, DETAIL_INTERNAL)
        finally:
            self._in_flight -= 1
            if self._in_flight == 0:
                self._idle.set()

        if not result.accepted:
            logger.warning(
                "Refused heartbeat from %s at %s: the ID is live at %s.",
                request.worker_id, request.address, result.conflicting_address,
            )
        return to_heartbeat_response(result)


class ManagerBindError(RuntimeError):
    """Raised when the WorkerManager cannot listen on the configured address."""


@dataclass
class RunningWorkerManager:
    """Handles of a started manager: gRPC server, servicer and bound address.

    Returned by `start_worker_manager` and passed to `stop_worker_manager`;
    `port` is the real port (useful when the configured port is 0).
    """

    server: grpc.aio.Server
    servicer: WorkerManagerServicer
    host: str
    port: int


async def build_manager_server(
    servicer: WorkerManagerServicer, server_settings: ManagerServerSettings
) -> tuple[grpc.aio.Server, int]:
    """Create the `grpc.aio` server, register the servicer and bind the address.

    Called by `start_worker_manager`. Applies the small message limit and the
    concurrent-call limit. Returns the unstarted server and the bound port
    (the OS-chosen one for port 0). If binding fails, the server is stopped and
    `ManagerBindError` is raised with the address.
    """
    server = grpc.aio.server(
        options=grpc_message_options(server_settings.max_message_bytes),
        maximum_concurrent_rpcs=server_settings.max_concurrent_rpcs,
    )
    inference_pb2_grpc.add_WorkerManagerServicer_to_server(servicer, server)
    try:
        port = server.add_insecure_port(server_settings.address)
    except RuntimeError as exc:
        await server.stop(None)
        raise ManagerBindError(f"Cannot listen on {server_settings.address}: {exc}") from exc
    if port == 0:
        await server.stop(None)
        raise ManagerBindError(f"Cannot listen on {server_settings.address}.")
    return server, port


async def start_worker_manager(
    registry: WorkerRegistry, server_settings: ManagerServerSettings
) -> RunningWorkerManager:
    """Build, bind and start the gRPC server around a registry.

    Called by `run_worker_manager`. If starting fails after binding, the
    server is stopped before the error is re-raised. The registry is owned
    (and closed) by the caller.
    """
    servicer = WorkerManagerServicer(registry)
    server, port = await build_manager_server(servicer, server_settings)
    try:
        await server.start()
    except BaseException:
        await server.stop(None)
        raise
    return RunningWorkerManager(server=server, servicer=servicer, host=server_settings.host, port=port)


async def stop_worker_manager(running: RunningWorkerManager, grace_seconds: float) -> None:
    """Stop the manager gracefully.

    Called by `run_worker_manager` when asked to stop:
    1. new heartbeats are answered with UNAVAILABLE while gRPC keeps running;
    2. in-flight heartbeats get up to `grace_seconds` to finish (each is one
       Redis call, bounded by `REDIS_TIMEOUT_SECONDS`);
    3. gRPC is stopped, with `SERVER_STOP_GRACE_SECONDS` to flush responses.
    """
    logger.info("Shutting down: refusing new heartbeats (grace %.0f s).", grace_seconds)
    running.servicer.begin_shutdown()
    if not await running.servicer.wait_until_idle(grace_seconds):
        logger.warning(
            "%d heartbeat(s) still running after %.0f s; cancelling them.", running.servicer.in_flight, grace_seconds
        )
    await running.server.stop(SERVER_STOP_GRACE_SECONDS)


def create_registry(config: Settings, registry_settings: RegistrySettings) -> WorkerRegistry:
    """Create the registry on the project's shared Redis client.

    Default `registry_factory` of `run_worker_manager`. The client comes from
    `create_redis_client` (one attempt per call, so a Redis outage fails a
    heartbeat within about `REDIS_TIMEOUT_SECONDS`) and connects lazily.
    """
    return WorkerRegistry(create_redis_client(config), registry_settings)


async def close_registry(registry: WorkerRegistry) -> None:
    """Close the registry's Redis client; never raises.

    Called by `run_worker_manager` on exit; errors are only logged.
    """
    try:
        await registry.close()
    except Exception:
        logger.warning("Ignoring error while closing the worker registry.", exc_info=True)


async def run_worker_manager(
    config: Settings = settings,
    *,
    stop: asyncio.Event | None = None,
    registry_factory: Callable[[Settings, RegistrySettings], WorkerRegistry] = create_registry,
    on_ready: Callable[[RunningWorkerManager], Awaitable[None] | None] | None = None,
) -> None:
    """Run the manager: validate, create the registry, serve until `stop` is set, shut down.

    Called by `serve` (tests call it directly with their own `stop` event and
    registry factory). Both the server and the registry settings are
    validated before anything is created, so configuration mistakes fail fast
    with `ValueError`. `on_ready` is called once the server is serving (tests
    use it to learn the port). A bind failure raises `ManagerBindError`; the
    Redis client is closed on every exit path.
    """
    server_settings = ManagerServerSettings.from_settings(config)
    registry_settings = RegistrySettings.from_settings(config)
    stop = stop or asyncio.Event()

    registry = registry_factory(config, registry_settings)
    try:
        running = await start_worker_manager(registry, server_settings)
        try:
            logger.info(
                "Worker manager serving on %s:%d (heartbeat timeout %.0f s, record TTL %.0f s).",
                running.host, running.port,
                registry_settings.healthy_timeout_seconds, registry_settings.record_ttl_seconds,
            )
            if on_ready is not None:
                result = on_ready(running)
                if asyncio.iscoroutine(result):
                    await result
            await stop.wait()
        finally:
            await stop_worker_manager(running, server_settings.shutdown_grace_seconds)
    finally:
        await close_registry(registry)
        logger.info("Worker manager stopped.")


async def serve(
    config: Settings = settings,
    *,
    registry_factory: Callable[[Settings, RegistrySettings], WorkerRegistry] = create_registry,
    on_ready: Callable[[RunningWorkerManager], Awaitable[None] | None] | None = None,
) -> None:
    """Run the manager with SIGINT/SIGTERM handlers that trigger graceful shutdown.

    Called by `main`. Uses the project's `install_stop_handlers` (shared with
    the maintenance process and the inference worker), which falls back to
    `signal.signal` on Windows, and restores the previous handlers afterwards.
    """
    stop = asyncio.Event()
    restore = install_stop_handlers(stop)
    try:
        await run_worker_manager(config, stop=stop, registry_factory=registry_factory, on_ready=on_ready)
    finally:
        restore()


def main() -> None:
    """Command-line entry point: `python -m app.workers.worker_manager`.

    Configures logging and runs until SIGINT/SIGTERM (Ctrl+C). Configuration
    and bind errors are logged as one clear line and exit with status 1.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        asyncio.run(serve())
    except (ValueError, ManagerBindError) as exc:
        logger.error("Worker manager failed to start: %s", exc)
        sys.exit(1)
    except KeyboardInterrupt:
        logger.info("Worker manager interrupted.")


if __name__ == "__main__":
    main()
