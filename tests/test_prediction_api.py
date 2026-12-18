"""API tests using the real preprocessing path and a tiny injected model."""

from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image
import pytest
import torch
from torch import nn

import app.main as main_module
from app.models.image_classification_model import ModelLoadError, MobileNetV2Classifier
from app.services.inference_service import InferenceService


class FakePredictionModel(nn.Module):
    """Deterministic logits stand in for the network without downloading weights."""

    def __init__(self) -> None:
        """Create a deterministic fake network for API requests.

        Called by the fixture with no input; stores logits and test controls for `forward`, returns nothing.
        """
        super().__init__()
        self.register_buffer("logits", torch.arange(1000, dtype=torch.float32))
        self.calls = 0
        self.should_fail = False

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        """Return deterministic model output or simulate an inference failure.

        Called by the classifier with a tensor batch; returns logits to the classifier or raises the test error.
        """
        self.calls += 1
        if self.should_fail:
            raise RuntimeError("simulated inference failure")
        return self.logits.unsqueeze(0).expand(batch.shape[0], -1)


def make_png_bytes() -> bytes:
    """Create a valid image body for endpoint tests.

    Called by tests with no input; returns PNG bytes for multipart upload requests.
    """
    output = BytesIO()
    Image.new("RGB", (48, 32), color=(120, 80, 40)).save(output, format="PNG")
    return output.getvalue()


@pytest.fixture
def api_context(monkeypatch: pytest.MonkeyPatch):
    """Build an API client whose lifespan uses an injected fake inference service.

    Called by pytest with monkeypatch; yields the client, model, service, and service-initialization counter.
    """
    model = FakePredictionModel()
    service = InferenceService(MobileNetV2Classifier(model=model))
    factory_calls = 0

    def build_service() -> InferenceService:
        """Supply the fixture's one shared service to application lifespan.

        Called by lifespan with no input; increments the counter and returns the fake service.
        """
        nonlocal factory_calls
        factory_calls += 1
        return service

    monkeypatch.setattr(main_module, "create_inference_service", build_service)
    with TestClient(main_module.app) as client:
        yield client, model, service, lambda: factory_calls


def test_valid_image_upload_reuses_lifespan_service(api_context) -> None:
    """Verify repeated image uploads reuse the lifespan-created service.

    Called by pytest with the API fixture; asserts two responses and one initialization, then returns nothing.
    """
    client, model, _service, factory_call_count = api_context

    first = client.post(
        "/v1/predict",
        files={"file": ("sample.png", make_png_bytes(), "image/png")},
    )
    second = client.post(
        "/v1/predict",
        files={"file": ("sample.png", make_png_bytes(), "image/png")},
    )

    assert first.status_code == 200
    assert second.status_code == 200
    assert factory_call_count() == 1
    assert model.calls == 2


def test_prediction_response_has_top_five_label_score_items(api_context) -> None:
    """Verify successful predictions follow the response schema.

    Called by pytest with the API fixture; asserts up to five label-score items and returns nothing.
    """
    client, _model, _service, _factory_call_count = api_context

    response = client.post(
        "/v1/predict",
        files={"file": ("sample.png", make_png_bytes(), "image/png")},
    )

    assert response.status_code == 200
    body = response.json()
    assert list(body) == ["predictions"]
    assert len(body["predictions"]) == 5
    assert all(set(item) == {"label", "score"} for item in body["predictions"])
    assert all(isinstance(item["label"], str) for item in body["predictions"])
    assert all(0.0 <= item["score"] <= 1.0 for item in body["predictions"])


def test_unsupported_upload_media_type_returns_415(api_context) -> None:
    """Verify unsupported upload media is rejected before model inference.

    Called by pytest with the API fixture; asserts HTTP 415 and no model call, then returns nothing.
    """
    client, model, _service, _factory_call_count = api_context

    response = client.post(
        "/v1/predict",
        files={"file": ("notes.txt", b"not an image", "text/plain")},
    )

    assert response.status_code == 415
    assert model.calls == 0


def test_invalid_image_content_returns_400(api_context) -> None:
    """Verify invalid image bytes are rejected by preprocessing.

    Called by pytest with the API fixture; asserts HTTP 400 and no model call, then returns nothing.
    """
    client, model, _service, _factory_call_count = api_context

    response = client.post(
        "/v1/predict",
        files={"file": ("broken.png", b"not a decodable image", "image/png")},
    )

    assert response.status_code == 400
    assert model.calls == 0


def test_inference_failure_returns_500(api_context) -> None:
    """Verify classifier errors map to a safe HTTP response.

    Called by pytest with the API fixture; asserts HTTP 500 and its public detail, then returns nothing.
    """
    client, model, _service, _factory_call_count = api_context
    model.should_fail = True

    response = client.post(
        "/v1/predict",
        files={"file": ("sample.png", make_png_bytes(), "image/png")},
    )

    assert response.status_code == 500
    assert response.json() == {"detail": "Image inference failed."}


def test_health_endpoint_still_returns_ok(api_context) -> None:
    """Verify the health route remains available with prediction lifespan enabled.

    Called by pytest with the API fixture; asserts its status and body, then returns nothing.
    """
    client, _model, _service, _factory_call_count = api_context

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_model_initialization_failure_stops_startup_clearly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify model initialization errors stop application startup clearly.

    Called by pytest with monkeypatch; asserts the lifespan runtime error and returns nothing.
    """
    def fail_to_initialize() -> InferenceService:
        """Simulate a pretrained-weight failure in the lifespan factory.

        Called by lifespan with no input; raises `ModelLoadError` to the startup handler.
        """
        raise ModelLoadError("weights unavailable")

    monkeypatch.setattr(main_module, "create_inference_service", fail_to_initialize)

    with pytest.raises(RuntimeError, match="Application startup failed"):
        with TestClient(main_module.app):
            pass
