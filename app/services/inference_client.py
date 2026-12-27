"""Async gRPC client for one inference worker's `Predict` RPC (M4.5b).

`InferenceClient` sends one job's image to the worker at a given address and
returns its predictions as `RemotePrediction` items (label and score), which
satisfy the `LabeledScore` shape `JobProcessor` reads. The future scheduler
will use it to dispatch jobs: choosing the worker, keeping one client per
address and failing over belong to later M4.5 steps.

The module is torch-free: it imports only gRPC, the generated stubs and
standard-library-only project modules, so a scheduler process can use it
without loading PyTorch, torchvision, PIL or FastAPI.

Error mapping (the worker server's status codes are described in
`app.workers.inference_server`):

| Outcome                                   | Raised                  | retry_elsewhere |
|-------------------------------------------|-------------------------|-----------------|
| INVALID_ARGUMENT, or empty/oversize image | `InvalidImageError`     | (permanent)     |
| UNAVAILABLE, CANCELLED, client closed     | `WorkerUnavailableError`| True            |
| RESOURCE_EXHAUSTED from the server        | `WorkerOverloadedError` | True            |
| DEADLINE_EXCEEDED                         | `InferenceTimeoutError` | False           |
| INTERNAL, UNKNOWN, other codes, malformed | `RemoteInferenceError`  | False           |

`retry_elsewhere` is True when the worker most likely never ran the
inference, so trying another worker in the same attempt is cheap. Retrying
is correct in every case, because workers never write job state.
`InvalidImageError` is the same class local inference raises, so
`JobProcessor` treats it as a permanent failure. Cancelling the calling task
raises `asyncio.CancelledError` unchanged.

Connection setup is limited separately from the call deadline (T2): one
connection attempt may take at most `connect_timeout_ms` (default 5 s,
`DEFAULT_CONNECT_TIMEOUT_MS`) instead of gRPC's default of 20 s. A call to a
worker address that never answers then fails with UNAVAILABLE after about
5 s and fails over; the request never reached a worker. This is verified
against a local TCP server that accepts connections but never answers; that
a killed Docker worker container behaves the same way is still to be
confirmed by the next Compose fault drill. Inference itself keeps the full
per-call deadline (30 s by default).
"""

from __future__ import annotations

from collections.abc import Callable
import asyncio
from dataclasses import dataclass
import math
from uuid import UUID

import grpc

from app.core.config import Settings
from app.core.grpc_options import grpc_connect_timeout_options, grpc_message_options
from app.generated import inference_pb2, inference_pb2_grpc
from app.services.image_errors import InvalidImageError

DEFAULT_TIMEOUT_SECONDS = 30.0
# Most time one gRPC connection attempt to a worker may take (TCP connect plus
# the HTTP/2 handshake), in milliseconds; gRPC's own default is 20 s. 5 s still
# allows two TCP SYN retransmissions (Linux resends at about 1 s and 3 s) on a
# slow network, while a call to a dead worker address fails over 4 times sooner.
DEFAULT_CONNECT_TIMEOUT_MS = 5000
# gRPC channel arguments are C ints.
_MAX_CONNECT_TIMEOUT_MS = 2**31 - 1

ChannelFactory = Callable[..., grpc.aio.Channel]


@dataclass(frozen=True)
class RemotePrediction:
    """One prediction returned by a worker; satisfies `LabeledScore`."""

    label: str
    score: float


class InferenceClientError(Exception):
    """Base class for failed remote inference calls (all temporary for a job).

    `address` is the worker that was called, `code` the gRPC status (None
    when no RPC was answered, e.g. a malformed response or a closed client)
    and `retry_elsewhere` whether another worker may be tried at once.
    """

    retry_elsewhere = False

    def __init__(self, message: str, *, address: str, code: grpc.StatusCode | None = None) -> None:
        """Store the worker address and status code with a readable message.

        Called by `InferenceClient` when a call fails; returns nothing.
        """
        super().__init__(message)
        self.address = address
        self.code = code


class WorkerUnavailableError(InferenceClientError):
    """The worker could not be reached, is shutting down, or the client is closed."""

    retry_elsewhere = True


class WorkerOverloadedError(InferenceClientError):
    """The worker refused the call because it is at its concurrent-RPC limit."""

    retry_elsewhere = True


class InferenceTimeoutError(InferenceClientError):
    """No reply arrived within the call's deadline (the worker may still be computing)."""


class RemoteInferenceError(InferenceClientError):
    """The worker reported an inference failure, or answered with a malformed response."""


_ERRORS_BY_CODE: dict[grpc.StatusCode, type[InferenceClientError]] = {
    grpc.StatusCode.UNAVAILABLE: WorkerUnavailableError,
    grpc.StatusCode.CANCELLED: WorkerUnavailableError,
    grpc.StatusCode.RESOURCE_EXHAUSTED: WorkerOverloadedError,
    grpc.StatusCode.DEADLINE_EXCEEDED: InferenceTimeoutError,
}


def _validate_timeout(value: float, name: str) -> float:
    """Return `value` as a float if it is a finite positive number.

    Called by `InferenceClient.__init__` and `predict`; raises `ValueError`
    otherwise, so a bad deadline is caught before any RPC.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive number of seconds.")
    return float(value)


def _validate_connect_timeout_ms(value: int) -> int:
    """Return `value` if it is a whole number of milliseconds from 1 to 2**31 - 1.

    Called by `InferenceClient.__init__`; raises `ValueError` for zero,
    negative, too large, boolean, float (including infinity and NaN) or
    non-numeric values, so a bad setting is caught before any channel exists.
    """
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= _MAX_CONNECT_TIMEOUT_MS:
        raise ValueError(f"connect_timeout_ms must be a whole number of milliseconds from 1 to {_MAX_CONNECT_TIMEOUT_MS}.")
    return value


class InferenceClient:
    """Call the `Predict` RPC of one inference worker over a reusable channel."""

    def __init__(
        self,
        address: str,
        *,
        max_message_bytes: int,
        max_image_bytes: int,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        connect_timeout_ms: int = DEFAULT_CONNECT_TIMEOUT_MS,
        channel_factory: ChannelFactory = grpc.aio.insecure_channel,
    ) -> None:
        """Configure the client for `address` without connecting yet.

        Called by the scheduler (later) or tests. `max_message_bytes` sets the
        channel's send/receive limits (normally `Settings.grpc_max_message_bytes`,
        the same as the worker's); `max_image_bytes` is the largest image
        accepted (normally `Settings.max_upload_bytes`). `timeout_seconds` is
        the default deadline per call. `connect_timeout_ms` is the most time
        one connection attempt may take (see `DEFAULT_CONNECT_TIMEOUT_MS` and
        `grpc_connect_timeout_options`). `channel_factory` is injectable for
        tests. The channel is created on the first `predict`, because a
        `grpc.aio` channel belongs to the event loop that creates it. Raises
        `ValueError` for an empty address, invalid limits or an invalid
        timeout.
        """
        if not address or not address.strip():
            raise ValueError("address must be a non-empty host:port.")
        if max_image_bytes <= 0 or max_message_bytes <= max_image_bytes:
            raise ValueError("max_message_bytes must be larger than a positive max_image_bytes.")
        self.address = address
        self.max_message_bytes = max_message_bytes
        self.max_image_bytes = max_image_bytes
        self.timeout_seconds = _validate_timeout(timeout_seconds, "timeout_seconds")
        self.connect_timeout_ms = _validate_connect_timeout_ms(connect_timeout_ms)
        self._channel_factory = channel_factory
        self._channel: grpc.aio.Channel | None = None
        self._stub: inference_pb2_grpc.InferenceStub | None = None
        self._closed = False

    @classmethod
    def from_settings(
        cls, address: str, config: Settings, *, timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    ) -> InferenceClient:
        """Build a client whose limits match the worker server's settings.

        Called by the scheduler (later) or tests with a worker address and the
        application settings; returns a new, unconnected client with the
        default connection timeout (`DEFAULT_CONNECT_TIMEOUT_MS`).
        """
        return cls(
            address,
            max_message_bytes=config.grpc_max_message_bytes,
            max_image_bytes=config.max_upload_bytes,
            timeout_seconds=timeout_seconds,
        )

    @property
    def closed(self) -> bool:
        """Report whether `close` has been called."""
        return self._closed

    def _get_stub(self) -> inference_pb2_grpc.InferenceStub:
        """Return the stub, creating the channel on first use.

        Called by `predict` inside the running event loop. The channel gets
        the message limits and the connection timeout. Raises
        `WorkerUnavailableError` once the client is closed.
        """
        if self._closed:
            raise WorkerUnavailableError(f"Inference client for {self.address} is closed.", address=self.address)
        if self._stub is None:
            options = grpc_message_options(self.max_message_bytes) + grpc_connect_timeout_options(self.connect_timeout_ms)
            self._channel = self._channel_factory(self.address, options=options)
            self._stub = inference_pb2_grpc.InferenceStub(self._channel)
        return self._stub

    async def predict(
        self, job_id: UUID, image_bytes: bytes, *, timeout_seconds: float | None = None
    ) -> list[RemotePrediction]:
        """Classify one job's image on the worker and return its predictions, best first.

        Called by the scheduler (later) or tests with the job's UUID and raw
        image bytes; `timeout_seconds` overrides the default deadline for this
        call. An empty or oversize image raises `InvalidImageError` without
        an RPC (an oversize message would otherwise fail inside gRPC with a
        misleading RESOURCE_EXHAUSTED). Failed calls raise the errors in the
        module docstring; cancelling the caller raises `CancelledError`.
        """
        timeout = self.timeout_seconds if timeout_seconds is None else _validate_timeout(timeout_seconds, "timeout_seconds")
        if not image_bytes:
            raise InvalidImageError("Image is empty.")
        if len(image_bytes) > self.max_image_bytes:
            raise InvalidImageError("Image exceeds the upload size limit.")
        stub = self._get_stub()
        request = inference_pb2.PredictRequest(job_id=str(job_id), image=bytes(image_bytes))
        try:
            response = await stub.Predict(request, timeout=timeout)
        except grpc.aio.AioRpcError as exc:
            raise self._map_rpc_error(exc, timeout) from None
        except asyncio.CancelledError:
            # grpc.aio reports a call ended by `close()` as a bare
            # CancelledError. Only if this task itself is not being cancelled
            # is it turned into an ordinary, retryable error; a real
            # cancellation of the caller always propagates unchanged.
            task = asyncio.current_task()
            if self._closed and task is not None and task.cancelling() == 0:
                raise WorkerUnavailableError(
                    f"Inference client for {self.address} was closed during the call.", address=self.address
                ) from None
            raise
        return self._parse_response(response, job_id)

    def _map_rpc_error(self, exc: grpc.aio.AioRpcError, timeout: float) -> Exception:
        """Translate a failed RPC into the client's exception for its status code.

        Called by `predict`; returns (does not raise) the exception. The
        message holds the address, the code name and the server's generic
        detail string.
        """
        code = exc.code()
        if code is grpc.StatusCode.INVALID_ARGUMENT:
            return InvalidImageError(f"Worker {self.address} rejected the image: {exc.details()}")
        if code is grpc.StatusCode.DEADLINE_EXCEEDED:
            message = f"Worker {self.address}: no reply within the {timeout:.1f} s deadline (DEADLINE_EXCEEDED)."
        else:
            message = f"Worker {self.address}: gRPC {code.name}: {exc.details()}"
        error_class = _ERRORS_BY_CODE.get(code, RemoteInferenceError)
        return error_class(message, address=self.address, code=code)

    def _parse_response(self, response: inference_pb2.PredictResponse, job_id: UUID) -> list[RemotePrediction]:
        """Check a `PredictResponse` and convert it to `RemotePrediction` items.

        Called by `predict` after a successful RPC. The echoed `job_id` must
        match, there must be at least one prediction, and each label must be
        non-empty with a finite score between 0 and 1; otherwise
        `RemoteInferenceError` is raised.
        """
        if response.job_id != str(job_id):
            raise self._malformed("job_id in the response does not match the request")
        if not response.predictions:
            raise self._malformed("the response contains no predictions")
        items: list[RemotePrediction] = []
        for prediction in response.predictions:
            if not prediction.label or not math.isfinite(prediction.score) or not 0.0 <= prediction.score <= 1.0:
                raise self._malformed("a prediction has an empty label or a score outside 0..1")
            items.append(RemotePrediction(label=prediction.label, score=prediction.score))
        return items

    def _malformed(self, reason: str) -> RemoteInferenceError:
        """Build the error for a response that breaks the contract.

        Called by `_parse_response` with a short reason; returns the error.
        """
        return RemoteInferenceError(f"Worker {self.address} sent a malformed response: {reason}.", address=self.address)

    async def close(self) -> None:
        """Close the channel if one was opened; safe to call more than once.

        Called by the owner at shutdown (or by `__aexit__`). Calls still in
        progress on this channel end with `WorkerUnavailableError`; later
        `predict` calls raise it at once (grpc.aio ends them with a bare
        `CancelledError`, which `predict` converts unless its own task is
        being cancelled).
        """
        self._closed = True
        channel, self._channel, self._stub = self._channel, None, None
        if channel is not None:
            await channel.close()

    async def __aenter__(self) -> InferenceClient:
        """Return the client for use in `async with`."""
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        """Close the client when the `async with` block ends."""
        await self.close()
