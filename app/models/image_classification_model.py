"""Standalone CPU image classification with pretrained MobileNetV2."""

from dataclasses import dataclass
from typing import Any

from PIL import Image

import torch
from torch import nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from app.services.image_preprocessing import ImagePreprocessor


class ModelLoadError(RuntimeError):
    """Raised when the pretrained model cannot be initialized."""


@dataclass(frozen=True)
class ClassPrediction:
    """One class label and its softmax probability."""

    class_id: int
    label: str
    score: float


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
            result_count = min(5, probabilities.numel())
            scores, class_ids = torch.topk(probabilities, k=result_count)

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
