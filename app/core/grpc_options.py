"""gRPC channel and server options shared by the worker and its clients (M4.3).

This module deliberately imports nothing heavy (no torch, no model code), so
gRPC clients such as `scripts/grpc_predict_smoke.py` and the future scheduler
can use the same message limits as the worker server without loading the ML
stack. The worker server re-exports `grpc_message_options` from
`app.workers.inference_server`, so existing imports keep working.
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
