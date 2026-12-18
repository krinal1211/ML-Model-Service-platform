"""Isolated tests for image preprocessing and classifier output."""

from io import BytesIO

from PIL import Image
import pytest
import torch
from torch import nn

from app.models.image_classification_model import (
    ModelLoadError,
    MobileNetV2Classifier,
    load_mobilenet_v2,
)
from app.services.image_preprocessing import ImagePreprocessor, InvalidImageError
from torchvision.models import MobileNet_V2_Weights


class FakeWeights:
    """Small weight-like object so prediction tests never download model weights."""

    def __init__(self, class_count: int = 8) -> None:
        """Create fake weight metadata for isolated classifier tests.

        Called by tests with a class count; stores labels consumed by predictions and returns nothing.
        """
        self.meta = {"categories": [f"class-{index}" for index in range(class_count)]}

    @staticmethod
    def transforms():
        """Provide a deterministic replacement for pretrained image transforms.

        Called by `ImagePreprocessor` with no input; returns the test transform callable.
        """
        return FakeWeights._transform

    @staticmethod
    def _transform(_image: Image.Image) -> torch.Tensor:
        """Create a model-shaped tensor for isolated preprocessing tests.

        Called with a PIL image by the preprocessor; returns a fixed tensor to the classifier.
        """
        return torch.zeros((3, 224, 224), dtype=torch.float32)


class FakeClassifierModel(nn.Module):
    def __init__(self, logits: list[float]) -> None:
        """Set fixed logits for deterministic classifier tests.

        Called with logits by tests; stores the buffer consumed by `forward` and returns nothing.
        """
        super().__init__()
        self.register_buffer("logits", torch.tensor([logits], dtype=torch.float32))
        self.saw_inference_mode = False

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        """Stand in for network inference with fixed test logits.

        Called by the classifier with a batch; returns matching logits and records inference mode.
        """
        self.saw_inference_mode = torch.is_inference_mode_enabled()
        return self.logits.expand(batch.shape[0], -1)


def make_png_bytes(mode: str = "L") -> bytes:
    """Create a small PNG input for preprocessing tests.

    Called with an image mode by tests; returns encoded bytes to the preprocessor.
    """
    image = Image.new(mode, (32, 24), color=128)
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def test_preprocess_valid_image_returns_rgb_model_tensor() -> None:
    """Verify valid grayscale input becomes a model-ready RGB tensor.

    Called by pytest with no input; asserts the transform output shape and dtype, then returns nothing.
    """
    preprocessor = ImagePreprocessor(MobileNet_V2_Weights.DEFAULT)

    tensor = preprocessor.preprocess(make_png_bytes())

    assert tensor.shape == (3, 224, 224)
    assert tensor.dtype == torch.float32


def test_preprocess_rejects_invalid_image_bytes() -> None:
    """Verify corrupt bytes are rejected by image preprocessing.

    Called by pytest with no input; asserts `InvalidImageError` and returns nothing.
    """
    preprocessor = ImagePreprocessor(MobileNet_V2_Weights.DEFAULT)

    with pytest.raises(InvalidImageError, match="valid, decodable image"):
        preprocessor.preprocess(b"not an image")


def test_predict_returns_ranked_top_five_results_without_loading_weights() -> None:
    """Verify top-five results, ranking, and inference mode without loading weights.

    Called by pytest with no input; asserts the classifier contract using a fake model and returns nothing.
    """
    weights = FakeWeights(class_count=8)
    model = FakeClassifierModel([0.1, 0.2, 0.3, 0.4, 5.0, 1.0, 0.8, 0.7])
    classifier = MobileNetV2Classifier(weights=weights, model=model)

    predictions = classifier.predict(make_png_bytes())

    assert len(predictions) == 5
    assert all(prediction.class_id >= 0 for prediction in predictions)
    assert all(prediction.label.startswith("class-") for prediction in predictions)
    assert all(0.0 <= prediction.score <= 1.0 for prediction in predictions)
    assert [item.score for item in predictions] == sorted(
        (item.score for item in predictions), reverse=True
    )
    assert model.training is False
    assert model.saw_inference_mode is True
    assert classifier.device.type == "cpu"


def test_predict_returns_fewer_than_five_when_model_has_fewer_classes() -> None:
    """Verify prediction count is capped by the available class count.

    Called by pytest with no input; asserts fake-model output and returns nothing.
    """
    classifier = MobileNetV2Classifier(
        weights=FakeWeights(class_count=3),
        model=FakeClassifierModel([0.1, 0.2, 0.3]),
    )

    predictions = classifier.predict(make_png_bytes())

    assert len(predictions) == 3
    assert predictions[0].label == "class-2"


def test_model_loading_failure_has_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify model-loading failures are wrapped in a clear domain error.

    Called by pytest with monkeypatch; asserts `ModelLoadError` and returns nothing.
    """
    def fail_to_load(*_args, **_kwargs):
        """Simulate unavailable pretrained weights for the patched loader.

        Called with loader arguments by the test; raises an operating-system error.
        """
        raise OSError("weights unavailable")

    monkeypatch.setattr(
        "app.models.image_classification_model.mobilenet_v2", fail_to_load
    )

    with pytest.raises(ModelLoadError, match="Could not load pretrained MobileNetV2"):
        load_mobilenet_v2()
