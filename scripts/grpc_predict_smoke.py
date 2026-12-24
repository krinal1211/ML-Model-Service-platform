"""Smoke-test client for a running gRPC inference worker (M4.3).

Start the worker first, in another terminal (stop the old RabbitMQ worker so
only one model copy is loaded):

    python -m app.workers.inference_server

Then, from the project root:

    python scripts/grpc_predict_smoke.py                 # host/port from settings
    python scripts/grpc_predict_smoke.py --port 50051 --timeout 30

It runs five checks against the worker over gRPC and prints PASS/FAIL for each:

1. `Health` returns SERVING.
2. One generated JPEG gets a `PredictResponse` echoing its job_id with five
   labelled predictions (scores in [0, 1], highest first).
3. Eight concurrent `Predict` calls with different images each get their own
   job_id back, and each top-1 prediction matches a one-at-a-time request for
   the same image (the worker log shows the batch sizes it used).
4. Corrupt image bytes are answered with INVALID_ARGUMENT.
5. `Health` is still SERVING afterwards.

Exit code: 0 if every check passed, 1 if any failed, 2 if the worker could not
be reached. The script never loads the model, never starts a server and never
touches Redis or RabbitMQ; it only uses the generated stub, Pillow and the
project's message-size setting. Images are generated deterministically, so
nothing is downloaded.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import math
import random
import sys
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    # Allow `python scripts/grpc_predict_smoke.py` from the project root.
    sys.path.insert(0, str(PROJECT_ROOT))

import grpc  # noqa: E402
from PIL import Image  # noqa: E402

from app.core.config import settings  # noqa: E402
from app.core.grpc_options import grpc_message_options  # noqa: E402
from app.generated import inference_pb2, inference_pb2_grpc  # noqa: E402

EXPECTED_PREDICTIONS = 5
CONCURRENT_REQUESTS = 8
# Batched and single-image forward passes sum in a different order, so scores
# may differ in the last decimal places (see the M4.1 docs); labels must not.
SCORE_TOLERANCE = 1e-3
CORRUPT_IMAGE = b"this is not an image"
DEFAULT_TIMEOUT_SECONDS = 30.0

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_UNREACHABLE = 2


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one smoke check: its name, whether it passed and a short detail."""

    name: str
    passed: bool
    detail: str


@dataclass
class SmokeReport:
    """All check results of one run, and whether the worker was reachable at all."""

    results: list[CheckResult]
    reachable: bool = True

    @property
    def passed(self) -> bool:
        """True when the worker was reachable and every check passed."""
        return self.reachable and all(result.passed for result in self.results)


class CheckFailed(Exception):
    """Raised inside a check to fail it with a readable reason."""


def make_test_image(seed: int, size: tuple[int, int] = (320, 240)) -> bytes:
    """Return a deterministic JPEG for `seed` (same seed → same bytes).

    Called by the checks to build distinct request images without any
    download. A small grid of seeded random colours is scaled up (nearest
    neighbour) to `size`, giving blocky images that differ clearly per seed.
    """
    rng = random.Random(seed)
    small = Image.frombytes("RGB", (16, 12), rng.randbytes(16 * 12 * 3))
    buffer = io.BytesIO()
    small.resize(size, Image.NEAREST).save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def new_job_id() -> str:
    """Return a fresh canonical UUID string, as the worker requires for job_id."""
    return str(uuid.uuid4())


def validate_response(response: inference_pb2.PredictResponse, job_id: str) -> None:
    """Check one `PredictResponse` belongs to `job_id` and has valid predictions.

    Used by the single and concurrent checks. Raises `CheckFailed` unless the
    job_id is echoed, there are exactly five predictions, every label is
    non-empty, every score is a finite value in [0, 1], and scores are sorted
    highest first.
    """
    if response.job_id != job_id:
        raise CheckFailed(f"job_id echoed as {response.job_id!r}, expected {job_id!r}")
    predictions = list(response.predictions)
    if len(predictions) != EXPECTED_PREDICTIONS:
        raise CheckFailed(f"got {len(predictions)} predictions, expected {EXPECTED_PREDICTIONS}")
    for prediction in predictions:
        if not prediction.label.strip():
            raise CheckFailed("a prediction has an empty label")
        if not (math.isfinite(prediction.score) and 0.0 <= prediction.score <= 1.0):
            raise CheckFailed(f"score {prediction.score!r} is outside [0, 1]")
    scores = [prediction.score for prediction in predictions]
    if scores != sorted(scores, reverse=True):
        raise CheckFailed("predictions are not sorted by score, highest first")


async def predict(stub, image: bytes, timeout: float) -> tuple[str, inference_pb2.PredictResponse]:
    """Send one `Predict` call with a fresh job_id and return (job_id, response)."""
    job_id = new_job_id()
    response = await stub.Predict(inference_pb2.PredictRequest(job_id=job_id, image=image), timeout=timeout)
    return job_id, response


async def check_health(stub, timeout: float) -> str:
    """Pass when `Health` reports SERVING; used by checks 1 and 5."""
    response = await stub.Health(inference_pb2.HealthRequest(), timeout=timeout)
    if response.status != inference_pb2.SERVING:
        raise CheckFailed(f"status is {inference_pb2.ServingStatus.Name(response.status)}")
    return "SERVING"


async def check_single_prediction(stub, timeout: float) -> str:
    """Check 2: one generated JPEG gets a valid five-label response for its job_id."""
    job_id, response = await predict(stub, make_test_image(0), timeout)
    validate_response(response, job_id)
    top = response.predictions[0]
    return f"top-1 {top.label!r} ({top.score:.3f})"


async def check_concurrent_predictions(stub, timeout: float) -> str:
    """Check 3: eight concurrent calls each get their own job_id and predictions.

    First sends each image alone (one at a time) as a reference, then all
    eight at once so the worker can batch them. Every concurrent response must
    echo its own job_id, be valid, and have the same top-1 label as the
    reference for the same image, with a score within `SCORE_TOLERANCE`.
    """
    images = [make_test_image(seed) for seed in range(1, CONCURRENT_REQUESTS + 1)]
    references = []
    for image in images:
        job_id, response = await predict(stub, image, timeout)
        validate_response(response, job_id)
        references.append(response.predictions[0])

    outcomes = await asyncio.gather(*(predict(stub, image, timeout) for image in images))
    if len({job_id for job_id, _ in outcomes}) != CONCURRENT_REQUESTS:
        raise CheckFailed("concurrent requests did not use distinct job_ids")
    for index, ((job_id, response), reference) in enumerate(zip(outcomes, references), start=1):
        try:
            validate_response(response, job_id)
        except CheckFailed as error:
            raise CheckFailed(f"request {index}: {error}") from None
        top = response.predictions[0]
        if top.label != reference.label:
            raise CheckFailed(f"request {index}: top-1 {top.label!r} differs from solo {reference.label!r}")
        if abs(top.score - reference.score) > SCORE_TOLERANCE:
            raise CheckFailed(f"request {index}: top-1 score {top.score:.6f} vs solo {reference.score:.6f}")
    distinct = len({reference.label for reference in references})
    return f"{CONCURRENT_REQUESTS} responses matched their own job_id and solo top-1 ({distinct} distinct top-1 labels)"


async def check_corrupt_image(stub, timeout: float) -> str:
    """Check 4: corrupt image bytes must be answered with INVALID_ARGUMENT."""
    try:
        await stub.Predict(inference_pb2.PredictRequest(job_id=new_job_id(), image=CORRUPT_IMAGE), timeout=timeout)
    except grpc.aio.AioRpcError as error:
        if error.code() == grpc.StatusCode.INVALID_ARGUMENT:
            return f"INVALID_ARGUMENT ({error.details()})"
        raise CheckFailed(f"got {error.code().name}, expected INVALID_ARGUMENT") from None
    raise CheckFailed("corrupt image was accepted")


async def run_check(name: str, check: Callable[[], Awaitable[str]]) -> CheckResult:
    """Run one check and turn its outcome into a `CheckResult`.

    A `CheckFailed` or an unexpected gRPC status fails only this check; any
    other exception propagates (it is a bug in the script, not a worker result).
    """
    try:
        detail = await check()
    except CheckFailed as error:
        return CheckResult(name, False, str(error))
    except grpc.aio.AioRpcError as error:
        return CheckResult(name, False, f"RPC failed with {error.code().name}: {error.details()}")
    return CheckResult(name, True, detail)


async def run_checks(host: str, port: int, *, timeout: float, max_message_bytes: int) -> SmokeReport:
    """Run all five checks against the worker at `host:port`.

    Called by `main` (and by the tests with an in-process server). The channel
    uses the project's gRPC message limits and is closed by `async with`
    whatever happens. If the first `Health` call cannot reach the worker
    (UNAVAILABLE or DEADLINE_EXCEEDED), the remaining checks are skipped and
    the report is marked unreachable.
    """
    target = f"{host}:{port}"
    async with grpc.aio.insecure_channel(target, options=grpc_message_options(max_message_bytes)) as channel:
        stub = inference_pb2_grpc.InferenceStub(channel)
        first = await run_check("Health is SERVING", lambda: check_health(stub, timeout))
        if not first.passed and ("UNAVAILABLE" in first.detail or "DEADLINE_EXCEEDED" in first.detail):
            return SmokeReport([first], reachable=False)
        results = [first]
        results.append(await run_check("Single prediction", lambda: check_single_prediction(stub, timeout)))
        results.append(await run_check(
            f"{CONCURRENT_REQUESTS} concurrent predictions", lambda: check_concurrent_predictions(stub, timeout)
        ))
        results.append(await run_check("Corrupt image rejected", lambda: check_corrupt_image(stub, timeout)))
        results.append(await run_check("Health still SERVING", lambda: check_health(stub, timeout)))
        return SmokeReport(results)


def print_report(report: SmokeReport, target: str) -> None:
    """Print one PASS/FAIL line per check and a summary line."""
    for result in report.results:
        print(f"[{'PASS' if result.passed else 'FAIL'}] {result.name}: {result.detail}")
    if not report.reachable:
        print(f"Could not reach the worker at {target}. Is `python -m app.workers.inference_server` running?")
        return
    passed = sum(result.passed for result in report.results)
    print(f"{passed}/{len(report.results)} checks passed against {target}.")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse --host, --port and --timeout; defaults come from the worker settings."""
    parser = argparse.ArgumentParser(description="Smoke-test a running gRPC inference worker.")
    parser.add_argument("--host", default=settings.worker_grpc_host, help="worker host (default: WORKER_GRPC_HOST)")
    parser.add_argument("--port", type=int, default=settings.worker_grpc_port, help="worker port (default: WORKER_GRPC_PORT)")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS, help="per-call deadline in seconds")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    return args


def main(argv: list[str] | None = None) -> int:
    """Run the smoke test from the command line and return the exit code (0, 1 or 2)."""
    args = parse_args(argv)
    target = f"{args.host}:{args.port}"
    report = asyncio.run(
        run_checks(args.host, args.port, timeout=args.timeout, max_message_bytes=settings.grpc_max_message_bytes)
    )
    print_report(report, target)
    if not report.reachable:
        return EXIT_UNREACHABLE
    return EXIT_OK if report.passed else EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
