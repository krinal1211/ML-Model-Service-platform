"""Application service that adapts uploads to the existing classifier."""

from collections.abc import Sequence

from fastapi import UploadFile
from PIL import Image
from starlette.datastructures import UploadFile as StarletteUploadFile

from app.models.image_classification_model import (
    BatchItemResult,
    ClassPrediction,
    MobileNetV2Classifier,
)
from app.services.image_preprocessing import InvalidImageError


class InferenceServiceError(RuntimeError):
    """Raised when classification fails for a reason other than invalid input."""


class InferenceService:
    """Reuse one classifier to produce structured predictions for image inputs."""

    def __init__(self, classifier: MobileNetV2Classifier) -> None:
        """Retain the classifier that handles service prediction requests.

        Called by the app factory with a classifier; stores it for `predict` and returns nothing.
        """
        self.classifier = classifier

    def predict(
        self,
        image: UploadFile | Image.Image | bytes | bytearray,
    ) -> list[ClassPrediction]:
        """Adapt an uploaded or decoded image to the existing classifier.

        Called by the route with an upload, PIL image, or bytes; returns predictions to the route.
        """
        try:
            if isinstance(image, StarletteUploadFile):
                image.file.seek(0)
                image_input = image.file.read()
            else:
                image_input = image

            return self.classifier.predict(image_input)
        except InvalidImageError:
            raise
        except Exception as exc:
            raise InferenceServiceError("Image classification failed.") from exc

    def predict_batch(
        self,
        images: Sequence[Image.Image | bytes | bytearray],
    ) -> list[BatchItemResult]:
        """Classify several images in one model call, keeping per-image errors.

        Called by batch callers (the worker's dynamic batcher in a later M4
        step) with PIL images or image bytes; returns the classifier's
        `BatchItemResult` list in input order, where an undecodable image is
        that item's `InvalidImageError`. A failure of the batch as a whole
        (forward pass, unexpected error) is raised as `InferenceServiceError`,
        the same temporary-error type `predict` uses.
        """
        try:
            return self.classifier.predict_batch(images)
        except Exception as exc:
            raise InferenceServiceError("Batch image classification failed.") from exc
