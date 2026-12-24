"""Image validation and preprocessing for MobileNetV2 input."""

from io import BytesIO

from PIL import Image, UnidentifiedImageError
import torch
from torchvision.models import MobileNet_V2_Weights

# Defined in a torch-free module (M4.5a); re-exported here so existing
# `from app.services.image_preprocessing import InvalidImageError` keeps working.
from app.services.image_errors import InvalidImageError

__all__ = ["ImagePreprocessor", "InvalidImageError"]


class ImagePreprocessor:
    """Convert image input using the official transform for selected weights."""

    def __init__(
        self,
        weights: MobileNet_V2_Weights = MobileNet_V2_Weights.DEFAULT,
    ) -> None:
        """Prepare the official image transform associated with the pretrained weights.

        Called by classifier setup with weights; stores the transform for `preprocess` and returns nothing.
        """
        self.transform = weights.transforms()

    def preprocess(self, image: Image.Image | bytes | bytearray) -> torch.Tensor:
        """Validate and transform image data for MobileNetV2.

        Called by the classifier with a PIL image or bytes; returns the transformed tensor to the model.
        """
        try:
            if isinstance(image, Image.Image):
                image.load()
                rgb_image = image.convert("RGB")
            elif isinstance(image, (bytes, bytearray)):
                with Image.open(BytesIO(image)) as decoded_image:
                    decoded_image.load()
                    rgb_image = decoded_image.convert("RGB")
            else:
                raise InvalidImageError("Image input must be a PIL image or image bytes.")

            return self.transform(rgb_image)
        except InvalidImageError:
            raise
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
            raise InvalidImageError("Input is not a valid, decodable image.") from exc
