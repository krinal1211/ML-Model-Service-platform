"""The classification interface used by `JobProcessor` (M4.5a).

`JobProcessor` only needs "image bytes in, ranked labels out". Defining that
as a small async `Classifier` protocol lets the same processor run either:

- in the RabbitMQ worker, with `LocalClassifier` wrapping the in-process
  MobileNetV2 `InferenceService` (unchanged M2/M3 behaviour), or
- in the M4.5 scheduler, with a remote classifier that sends the image to a
  gRPC inference worker (a later M4.5 step).

This module is deliberately torch-free: it must not import
`InferenceService`, the model, PyTorch, torchvision, PIL or FastAPI, so a
scheduler process can use `JobProcessor` without loading the model stack.

Error contract for every classifier: raise `InvalidImageError` (from
`app.services.image_errors`) when the image cannot be decoded, which
`JobProcessor` treats as a permanent failure; any other exception is treated
as temporary and retried.
"""

import asyncio
from collections.abc import Sequence
from typing import Protocol
from uuid import UUID


class LabeledScore(Protocol):
    """One ranked prediction: what `JobProcessor` reads from each result item.

    The model's `ClassPrediction` (label, score, class_id) satisfies it, as
    will predictions decoded from a gRPC `PredictResponse`.
    """

    @property
    def label(self) -> str:
        """Human-readable class label, e.g. "golden retriever"."""

    @property
    def score(self) -> float:
        """Probability for this label, between 0 and 1."""


class Classifier(Protocol):
    """Asynchronously classify one job's image (local or remote backend)."""

    async def classify(self, image_bytes: bytes, *, job_id: UUID) -> Sequence[LabeledScore]:
        """Return the top predictions for `image_bytes`, best first.

        Called by `JobProcessor.process` while the job's lease heartbeat runs.
        `job_id` identifies the job (a remote backend sends it to the worker;
        a local one may ignore it). Raises `InvalidImageError` for an
        undecodable image; any other exception means a temporary failure.
        """


class SyncPredictor(Protocol):
    """A blocking predictor, such as the existing `InferenceService`."""

    def predict(self, image: bytes) -> Sequence[LabeledScore]:
        """Classify one image synchronously and return its top predictions."""


class LocalClassifier:
    """Run a blocking in-process predictor without blocking the event loop.

    Adapts the existing synchronous `InferenceService.predict` to the async
    `Classifier` protocol. Created by `JobProcessor` when it is given the
    legacy `inference_service=` argument (the RabbitMQ worker's path).
    """

    def __init__(self, predictor: SyncPredictor) -> None:
        """Store the blocking predictor that `classify` will call.

        Called by `JobProcessor.__init__` (or tests) with an object providing
        `predict(bytes)`; returns nothing.
        """
        self.predictor = predictor

    async def classify(self, image_bytes: bytes, *, job_id: UUID) -> Sequence[LabeledScore]:
        """Run `predictor.predict(image_bytes)` in a worker thread and return its result.

        Called by `JobProcessor.process`. This is the same
        `asyncio.to_thread` call the processor made before M4.5a. `job_id`
        is accepted for the protocol and not used. The result and any
        exception (including `InvalidImageError`) are passed through
        unchanged. If the awaiting task is cancelled, the thread cannot be
        interrupted: it finishes in the background and its result is dropped.
        """
        return await asyncio.to_thread(self.predictor.predict, image_bytes)
