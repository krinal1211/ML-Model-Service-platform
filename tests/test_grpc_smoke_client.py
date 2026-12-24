"""Tests for `scripts/grpc_predict_smoke.py` against in-process gRPC servers.

No model is loaded. The "healthy" server is the real `InferenceGrpcServicer`
and `DynamicBatcher` around a fake predictor that gives five deterministic
predictions per image and rejects non-JPEG bytes like the real model does.
Misbehaving servers check that each smoke check can fail, an unreachable
worker gives exit code 2, the channel is always closed, and importing the
script never imports torch.
"""

import asyncio
import hashlib
import importlib.util
import socket
import subprocess
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import grpc
import pytest

from app.core.config import GRPC_MESSAGE_MARGIN_BYTES
from app.core.grpc_options import grpc_message_options
from app.generated import inference_pb2, inference_pb2_grpc
from app.models.image_classification_model import BatchItemResult, ClassPrediction
from app.services.image_preprocessing import InvalidImageError
from app.workers.batcher import BatcherSettings, DynamicBatcher
from app.workers.inference_server import InferenceGrpcServicer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "grpc_predict_smoke.py"
IMAGE_LIMIT = 10 * 1024 * 1024
MESSAGE_LIMIT = IMAGE_LIMIT + GRPC_MESSAGE_MARGIN_BYTES
TIMEOUT = 5.0


def load_script():
    """Import the smoke script as a module (it lives outside the `app` package)."""
    spec = importlib.util.spec_from_file_location("grpc_predict_smoke", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


smoke = load_script()


class FiveLabelPredictor:
    """Thread-safe fake `predict_batch`: five predictions per image, labelled by its hash.

    JPEG bytes (starting with FF D8) get labels derived from the image's
    SHA-256, so different images get different labels and the same image
    always gets the same ones. Scores get a tiny batch-size-dependent offset
    (below the script's tolerance), like batched kernels on the real model.
    Anything else gets a per-image `InvalidImageError`. Records batch sizes.
    """

    def __init__(self) -> None:
        """Start with no recorded batches."""
        self.batch_sizes: list[int] = []
        self._lock = threading.Lock()

    def predict_batch(self, images):
        """Record the batch size and return one result per image."""
        with self._lock:
            self.batch_sizes.append(len(images))
        return [self._result(image, len(images)) for image in images]

    @staticmethod
    def _result(image: bytes, batch_size: int) -> BatchItemResult:
        """Build the fake result for one image of a batch of `batch_size`."""
        if not image.startswith(b"\xff\xd8"):
            return BatchItemResult(error=InvalidImageError("cannot decode"))
        digest = hashlib.sha256(image).hexdigest()[:8]
        offset = 1e-6 * (batch_size - 1)
        scores = [0.5, 0.2, 0.1, 0.05, 0.01]
        return BatchItemResult(
            predictions=[
                ClassPrediction(class_id=rank, label=f"{digest}-{rank}", score=score - offset)
                for rank, score in enumerate(scores)
            ]
        )


class MisbehavingServicer(inference_pb2_grpc.InferenceServicer):
    """A broken worker used to prove each smoke check can fail.

    `mode` selects the defect: "few_predictions", "wrong_job_id",
    "accepts_corrupt", "unsorted", "not_serving", or "swapped" (answers a
    concurrent call with another image's labels).
    """

    def __init__(self, mode: str) -> None:
        """Remember which defect to simulate and count Predict calls."""
        self.mode = mode
        self.calls = 0

    async def Health(self, request, context):
        """Report SERVING unless the defect is "not_serving"."""
        status = inference_pb2.NOT_SERVING if self.mode == "not_serving" else inference_pb2.SERVING
        return inference_pb2.HealthResponse(status=status)

    async def Predict(self, request, context):
        """Answer like a worker would, except for the selected defect."""
        self.calls += 1
        if not request.image.startswith(b"\xff\xd8") and self.mode != "accepts_corrupt":
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Image could not be decoded.")
        label = hashlib.sha256(request.image).hexdigest()[:8]
        if self.mode == "swapped" and self.calls > 9:
            label = f"other-{self.calls}"
        count = 3 if self.mode == "few_predictions" else 5
        scores = [0.5, 0.2, 0.1, 0.05, 0.01][:count]
        if self.mode == "unsorted":
            scores = list(reversed(scores))
        job_id = "00000000-0000-0000-0000-000000000000" if self.mode == "wrong_job_id" else request.job_id
        return inference_pb2.PredictResponse(
            job_id=job_id,
            predictions=[inference_pb2.Prediction(label=f"{label}-{i}", score=s) for i, s in enumerate(scores)],
        )


@asynccontextmanager
async def grpc_server(servicer):
    """Serve `servicer` on 127.0.0.1 with an ephemeral port; yield the port."""
    server = grpc.aio.server(options=grpc_message_options(MESSAGE_LIMIT))
    inference_pb2_grpc.add_InferenceServicer_to_server(servicer, server)
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    try:
        yield port
    finally:
        await server.stop(0)


async def run_against(port: int):
    """Run every smoke check against 127.0.0.1:`port` with test limits."""
    return await smoke.run_checks("127.0.0.1", port, timeout=TIMEOUT, max_message_bytes=MESSAGE_LIMIT)


def free_port() -> int:
    """Return a localhost port that nothing is listening on (bound, then released)."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_all_checks_pass_against_a_healthy_worker():
    """Real servicer + batcher + fake predictor: five PASS results, and batching happened."""
    predictor = FiveLabelPredictor()

    async def scenario():
        """Serve the real servicer and batcher, then run every check."""
        async with DynamicBatcher(predictor, BatcherSettings(max_batch_size=4, max_wait_ms=20)) as batcher:
            async with grpc_server(InferenceGrpcServicer(batcher, max_image_bytes=IMAGE_LIMIT)) as port:
                return await run_against(port)

    report = asyncio.run(scenario())
    assert report.reachable and report.passed, report.results
    assert [result.name for result in report.results] == [
        "Health is SERVING",
        "Single prediction",
        "8 concurrent predictions",
        "Corrupt image rejected",
        "Health still SERVING",
    ]
    assert max(predictor.batch_sizes) > 1  # the concurrent calls were grouped


@pytest.mark.parametrize(
    ("mode", "failing_checks"),
    [
        ("few_predictions", {"Single prediction", "8 concurrent predictions"}),
        ("wrong_job_id", {"Single prediction", "8 concurrent predictions"}),
        ("unsorted", {"Single prediction", "8 concurrent predictions"}),
        ("accepts_corrupt", {"Corrupt image rejected"}),
        ("swapped", {"8 concurrent predictions"}),
        ("not_serving", {"Health is SERVING", "Health still SERVING"}),
    ],
)
def test_each_defect_fails_only_the_matching_checks(mode, failing_checks):
    """A broken worker fails exactly the checks that cover its defect."""

    async def scenario():
        """Serve the broken worker and run every check against it."""
        async with grpc_server(MisbehavingServicer(mode)) as port:
            return await run_against(port)

    report = asyncio.run(scenario())
    assert report.reachable and not report.passed
    assert {result.name for result in report.results if not result.passed} == failing_checks


def test_unreachable_worker_stops_after_the_first_check():
    """Nothing listening: one FAIL result, report marked unreachable."""
    report = asyncio.run(run_against(free_port()))
    assert not report.reachable and not report.passed
    assert len(report.results) == 1 and "UNAVAILABLE" in report.results[0].detail


def test_main_exit_codes(monkeypatch, capsys):
    """main returns 0 when all pass, 1 when any fail, 2 when unreachable, and prints PASS/FAIL."""
    passing = smoke.SmokeReport([smoke.CheckResult("a", True, "ok")])
    failing = smoke.SmokeReport([smoke.CheckResult("a", True, "ok"), smoke.CheckResult("b", False, "bad")])

    for report, expected in ((passing, 0), (failing, 1)):
        async def fake_run_checks(*args, report=report, **kwargs):
            """Return the prepared report instead of contacting a worker."""
            return report

        monkeypatch.setattr(smoke, "run_checks", fake_run_checks)
        assert smoke.main(["--port", "50051"]) == expected
    output = capsys.readouterr().out
    assert "[PASS] a: ok" in output and "[FAIL] b: bad" in output and "1/2 checks passed" in output

    monkeypatch.undo()
    assert smoke.main(["--host", "127.0.0.1", "--port", str(free_port()), "--timeout", "2"]) == 2
    assert "Could not reach the worker" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [["--port", "0"], ["--port", "70000"], ["--timeout", "0"]])
def test_invalid_arguments_are_rejected(argv):
    """Out-of-range port or non-positive timeout exits with an argparse error."""
    with pytest.raises(SystemExit) as info:
        smoke.parse_args(argv)
    assert info.value.code == 2


def test_channel_is_closed_even_when_a_check_raises(monkeypatch):
    """An unexpected error inside a check still closes the gRPC channel."""
    closed = []
    real_channel = grpc.aio.insecure_channel

    class RecordingChannel:
        """Wrap a real channel and record when it is closed."""

        def __init__(self, *args, **kwargs):
            """Create the real channel."""
            self.channel = real_channel(*args, **kwargs)

        def unary_unary(self, *args, **kwargs):
            """Delegate stub creation to the real channel."""
            return self.channel.unary_unary(*args, **kwargs)

        async def __aenter__(self):
            """Enter the context, yielding this wrapper."""
            return self

        async def __aexit__(self, *exc):
            """Close the real channel and record it."""
            await self.channel.close()
            closed.append(True)

    async def broken_check(stub, timeout):
        """Simulate a bug in a check."""
        raise RuntimeError("boom")

    monkeypatch.setattr(smoke.grpc.aio, "insecure_channel", RecordingChannel)
    monkeypatch.setattr(smoke, "check_single_prediction", broken_check)

    async def scenario():
        """Run the checks; the broken check raises out of `run_checks`."""
        async with grpc_server(MisbehavingServicer("none")) as port:
            await run_against(port)

    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(scenario())
    assert closed == [True]


def test_generated_images_are_deterministic_jpegs():
    """Same seed → identical JPEG bytes; different seeds → different images."""
    first = smoke.make_test_image(3)
    assert first == smoke.make_test_image(3)
    assert first.startswith(b"\xff\xd8")
    assert len({smoke.make_test_image(seed) for seed in range(1, 9)}) == 8


def test_importing_the_script_does_not_import_torch():
    """The smoke client must not load the ML stack (no torch, no model code)."""
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('smoke', r'{SCRIPT}')\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "sys.modules['smoke'] = module\n"
        "spec.loader.exec_module(module)\n"
        "bad = [m for m in ('torch', 'torchvision', 'app.models.image_classification_model',\n"
        "       'app.workers.inference_server', 'redis', 'aio_pika') if m in sys.modules]\n"
        "print(bad)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"
