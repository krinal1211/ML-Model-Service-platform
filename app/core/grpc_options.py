"""gRPC channel and server options shared by the worker and its clients (M4.3).

This module deliberately imports nothing heavy (no torch, no model code), so
gRPC clients such as `scripts/grpc_predict_smoke.py` and the future scheduler
can use the same message limits as the worker server without loading the ML
stack. The worker server re-exports `grpc_message_options` from
`app.workers.inference_server`, so existing imports keep working.
`grpc_connect_timeout_options` is for clients only (T2).
"""

from __future__ import annotations


def grpc_message_options(max_message_bytes: int) -> list[tuple[str, int]]:
    """Return gRPC channel/server options that raise both message limits.

    Used by the worker server (`build_server`), by gRPC clients (the smoke-test
    client, tests, later the scheduler) so sender and receiver agree. The value
    normally comes from `Settings.grpc_max_message_bytes` (upload limit +
    1 MiB). gRPC's default receive limit is 4 MB, which is smaller than the
    10 MB upload limit.
    """
    return [
        ("grpc.max_receive_message_length", max_message_bytes),
        ("grpc.max_send_message_length", max_message_bytes),
    ]


def grpc_connect_timeout_options(connect_timeout_ms: int) -> list[tuple[str, int]]:
    """Return the client channel option that limits how long one connection attempt may take.

    Used by `InferenceClient` when it creates its channel (client side only;
    the worker server makes no outgoing connections). `connect_timeout_ms` is
    validated by the caller. A call made while the channel is still
    connecting waits for that attempt, so this bounds how long a call to an
    address that never answers can wait before it fails with UNAVAILABLE.
    """
    # The option name is misleading. gRPC core reads "grpc.min_reconnect_backoff_ms"
    # as its MINIMUM CONNECT TIMEOUT: how long one connection attempt (TCP connect
    # plus the server's HTTP/2 SETTINGS frame) may take before it is abandoned.
    # It is not the wait between attempts; that backoff is set by
    # grpc.initial_reconnect_backoff_ms / grpc.max_reconnect_backoff_ms, which stay
    # at gRPC's defaults. gRPC's default connect timeout is 20 s: in the M3 Compose
    # drill, calls to a just-killed worker container waited exactly 20 s before
    # failing over. Why the connection attempt got no answer at all is not
    # confirmed; most likely the dead container's address silently drops it,
    # instead of refusing it as a closed port does. Checked with grpcio
    # 1.86.1: against an address that never answers, a call fails with UNAVAILABLE
    # after 20.0 s by default and after 3.0 s with this option set to 3000.
    return [("grpc.min_reconnect_backoff_ms", connect_timeout_ms)]
