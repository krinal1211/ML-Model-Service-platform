"""Image validation and preprocessing for MobileNetV2 input."""

from io import BytesIO

from PIL import Image, UnidentifiedImageError
import torch
from torchvision.models import MobileNet_V2_Weights


class InvalidImageError(ValueError):
    """Raised when input is not a decodable image."""


class ImagePreprocessor:
    """Convert image input using the official transform for selected weights."""

    def __init__(
        self,
        weights: MobileNet_V2_Weights = MobileNet_V2_Weights.DEFAULT,
    ) -> None:
        self.transform = weights.transforms()

    def preprocess(self, image: Image.Image | bytes | bytearray) -> torch.Tensor:
        """Validate an image, convert it to RGB, and return a transformed tensor."""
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
