"""Standalone CPU image classification with pretrained MobileNetV2."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from PIL import Image

import torch
from torch import nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from app.services.image_preprocessing import ImagePreprocessor, InvalidImageError

# Number of ranked classes returned per image (fewer if the model has fewer).
TOP_K = 5


class ModelLoadError(RuntimeError):
    """Raised when the pretrained model cannot be initialized."""


@dataclass(frozen=True)
class ClassPrediction:
    """One class label and its softmax probability."""

    class_id: int
    label: str
    score: float


@dataclass(frozen=True)
class BatchItemResult:
    """Outcome for one image of a batch: its predictions, or why it was rejected.

    Returned by `MobileNetV2Classifier.predict_batch` (one per input image,
    in input order). Exactly one of `predictions` and `error` is set; `error`
    is the `InvalidImageError` raised while decoding or preprocessing that
    image, so callers can fail that item permanently and keep the others.
    """

    predictions: list[ClassPrediction] | None = None
    error: InvalidImageError | None = None

    @property
    def ok(self) -> bool:
        """Return True when this image was classified (no per-image error).

        Called by batch callers to choose between `predictions` and `error`.
        """
        return self.error is None


def configure_torch_threads(num_threads: int) -> None:
    """Set PyTorch's intra-op CPU thread count once for this process.

    Called once at process startup, before the model serves requests, by
    `app.main.create_inference_service` (API) and
    `app.workers.inference_worker.create_job_processor` (worker) with the
    `TORCH_NUM_THREADS` setting; never per request. The global setting is only
    changed when it differs from the current value. Raises `ValueError` for a
    value below 1.
    """
    if num_threads < 1:
        raise ValueError(f"num_threads must be at least 1, got {num_threads}.")
    if torch.get_num_threads() != num_threads:
        torch.set_num_threads(num_threads)


def load_mobilenet_v2(
    weights: MobileNet_V2_Weights = MobileNet_V2_Weights.DEFAULT,
) -> nn.Module:
    """Construct MobileNetV2 with the requested pretrained weights.

    Called by classifier setup with weights; returns the model module to the classifier.
    """
    try:
        return mobilenet_v2(weights=weights)
    except Exception as exc:
        raise ModelLoadError(
            "Could not load pretrained MobileNetV2 weights. Check network access "
            "for the first download, then try again."
        ) from exc


class MobileNetV2Classifier:
    """Reuse one pretrained MobileNetV2 instance for image predictions."""

    def __init__(
        self,
        *,
        weights: Any = MobileNet_V2_Weights.DEFAULT,
        model: nn.Module | None = None,
        preprocessor: ImagePreprocessor | None = None,
    ) -> None:
        """Initialize one reusable CPU classifier and its preprocessing resources.

        Called by the app factory or tests with optional dependencies; stores them for `predict` and returns nothing.
        """
        self.weights = weights
        self.device = torch.device("cpu")
        try:
            self.model = model if model is not None else load_mobilenet_v2(weights)
            self.model.to(self.device)
            self.model.eval()
            self.preprocessor = preprocessor or ImagePreprocessor(weights)
            self.categories: list[str] = list(weights.meta["categories"])
        except ModelLoadError:
            raise
        except Exception as exc:
            raise ModelLoadError("Could not initialize the image classifier.") from exc

    def predict(self, image: Image.Image | bytes | bytearray) -> list[ClassPrediction]:
        """Run CPU inference and rank up to five class predictions.

        Called by `InferenceService` with an image; returns labels and scores to that service.
        """
        image_tensor = self.preprocessor.preprocess(image)
        batch = image_tensor.unsqueeze(0).to(self.device)

        with torch.inference_mode():
            logits = self.model(batch)
            if logits.ndim != 2 or logits.shape[0] != 1:
                raise ValueError("The model must return logits shaped (1, classes).")

            probabilities = torch.softmax(logits, dim=1)[0]
            result_count = min(TOP_K, probabilities.numel())
            scores, class_ids = torch.topk(probabilities, k=result_count)

        return self._rank(scores, class_ids)

    def predict_batch(
        self, images: Sequence[Image.Image | bytes | bytearray]
    ) -> list[BatchItemResult]:
        """Classify several images with one forward pass, isolating bad images.

        Called by `InferenceService.predict_batch` (later by the worker's
        dynamic batcher) with a sequence of PIL images or image bytes; returns
        one `BatchItemResult` per input, in input order. Each image is
        preprocessed on its own, so an undecodable image becomes that item's
        `InvalidImageError` without affecting the others. The valid tensors
        (each `[3, 224, 224]`) are stacked into `[N, 3, 224, 224]` and run
        through the model once; each output row is ranked independently. An
        empty input, or one with no valid image, runs no forward pass. Errors
        of the forward pass itself (or unexpected preprocessing errors) have no
        single culprit and are raised for the whole batch.
        """
        results: list[BatchItemResult | None] = [None] * len(images)
        tensors: list[torch.Tensor] = []
        positions: list[int] = []
        for index, image in enumerate(images):
            try:
                tensors.append(self.preprocessor.preprocess(image))
            except InvalidImageError as exc:
                results[index] = BatchItemResult(error=exc)
                continue
            positions.append(index)

        if tensors:
            batch = torch.stack(tensors).to(self.device)
            with torch.inference_mode():
                logits = self.model(batch)
                if logits.ndim != 2 or logits.shape[0] != len(tensors):
                    raise ValueError("The model must return logits shaped (batch, classes).")

                probabilities = torch.softmax(logits, dim=1)
                result_count = min(TOP_K, probabilities.shape[1])
                scores, class_ids = torch.topk(probabilities, k=result_count, dim=1)

            for row, index in enumerate(positions):
                results[index] = BatchItemResult(predictions=self._rank(scores[row], class_ids[row]))
        return results

    def _rank(self, scores: torch.Tensor, class_ids: torch.Tensor) -> list[ClassPrediction]:
        """Turn one image's top-k scores and class ids into labelled predictions.

        Called by `predict` and `predict_batch` with 1-D tensors already sorted
        best first (from `torch.topk`); returns `ClassPrediction` items in that
        order. Raises `ValueError` if a class id has no label.
        """
        predictions: list[ClassPrediction] = []
        for score, class_id in zip(scores.cpu().tolist(), class_ids.cpu().tolist()):
            if class_id >= len(self.categories):
                raise ValueError("Model output has no matching class label.")
            predictions.append(
                ClassPrediction(
                    class_id=class_id,
                    label=self.categories[class_id],
                    score=float(score),
                )
            )
        return predictions
