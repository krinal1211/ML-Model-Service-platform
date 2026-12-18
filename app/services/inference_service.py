"""Application service that adapts uploads to the existing classifier."""

from fastapi import UploadFile
from PIL import Image
from starlette.datastructures import UploadFile as StarletteUploadFile

from app.models.image_classification_model import (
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
