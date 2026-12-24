"""Tests for M4.1 batch inference: `predict_batch`, the shared ranking and torch threads.

They use small fake or seeded models (no weight download) and check ordering,
per-image error isolation, the stacked `[N, 3, 224, 224]` shape, one forward
pass per batch, equivalence with single-image `predict`, whole-batch failures,
and that `TORCH_NUM_THREADS` is applied once at API and worker startup.
"""

import asyncio
from io import BytesIO

from PIL import Image
import pytest
import torch
from torch import nn
from torchvision.models import MobileNet_V2_Weights

import app.main as main_module
import app.models.image_classification_model as model_module
from app.models.image_classification_model import (
    TOP_K,
    BatchItemResult,
    MobileNetV2Classifier,
    configure_torch_threads,
)
from app.services.image_preprocessing import InvalidImageError
from app.services.inference_service import InferenceService, InferenceServiceError
import app.workers.inference_worker as worker_module

CORRUPT = b"not an image"


def make_image_bytes(value: int = 128, size: tuple[int, int] = (32, 24), mode: str = "L", fmt: str = "PNG") -> bytes:
    """Encode a small solid-colour image for batch tests.

    Called by tests with a pixel value, size, mode and format; returns the
    encoded bytes the classifier decodes.
    """
    image = Image.new(mode, size, color=value)
    output = BytesIO()
    image.save(output, format=fmt)
    return output.getvalue()


class LabelledWeights:
    """Weight-like object with custom labels and a selectable transform.

    Passed as `weights` to `MobileNetV2Classifier` so no real weights load.
    With `real_transform=True` it uses MobileNetV2's official transform
    (resize 232, crop 224, normalize); otherwise a transform that fills the
    `[3, 224, 224]` tensor with the image's first pixel value, so a model can
    tell which input produced which batch row.
    """

    def __init__(self, class_count: int, real_transform: bool = False) -> None:
        """Store `class_count` labels and choose the transform.

        Called by tests and helpers with the class count and transform choice.
        """
        self.meta = {"categories": [f"class-{index}" for index in range(class_count)]}
        self._real = real_transform

    def transforms(self):
        """Return the transform `ImagePreprocessor` applies to each RGB image.

        Called once by `ImagePreprocessor.__init__`.
        """
        if self._real:
            return MobileNet_V2_Weights.DEFAULT.transforms()
        return self._fill_with_pixel_value

    @staticmethod
    def _fill_with_pixel_value(image: Image.Image) -> torch.Tensor:
        """Encode the image's identity (its first pixel value) into a model-shaped tensor.

        Called by the preprocessor with an RGB PIL image; returns `[3, 224, 224]`.
        """
        return torch.full((3, 224, 224), float(image.getpixel((0, 0))[0]))


class RecordingModel(nn.Module):
    """Fake network that records every batch and returns chosen logits.

    By default row i of the output puts its highest logit on the class equal
    to that row's input value (see `LabelledWeights`), so tests can check
    which input ended up in which result. `fail` makes the forward pass raise,
    and `rows_delta` returns the wrong number of rows.
    """

    def __init__(self, class_count: int, *, fail: bool = False, rows_delta: int = 0) -> None:
        """Set the class count and failure options; start with no calls.

        Called by tests with the class count and optional failure switches.
        """
        super().__init__()
        self.class_count = class_count
        self.fail = fail
        self.rows_delta = rows_delta
        self.shapes: list[tuple[int, ...]] = []
        self.saw_inference_mode = False

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        """Record the batch shape and return per-row logits (or fail).

        Called by the classifier with the stacked batch tensor.
        """
        self.shapes.append(tuple(batch.shape))
        self.saw_inference_mode = torch.is_inference_mode_enabled()
        if self.fail:
            raise RuntimeError("simulated forward failure")
        rows = batch.shape[0] + self.rows_delta
        logits = torch.zeros((rows, self.class_count))
        for row in range(min(rows, batch.shape[0])):
            target = int(round(batch[row].flatten()[0].item())) % self.class_count
            logits[row, target] = 10.0
            logits[row, (target + 1) % self.class_count] = 5.0
        return logits


def classifier_with(model: nn.Module, class_count: int = 10, real_transform: bool = False) -> MobileNetV2Classifier:
    """Build a classifier around a fake model and `LabelledWeights`.

    Called by tests; returns a classifier that never loads real weights.
    """
    return MobileNetV2Classifier(weights=LabelledWeights(class_count, real_transform), model=model)


def top_label(result: BatchItemResult) -> str:
    """Return the best label of a successful batch result.

    Called by tests after checking the result is `ok`.
    """
    assert result.ok and result.predictions
    return result.predictions[0].label


def test_empty_batch_returns_no_results_and_runs_no_forward_pass():
    """An empty batch returns [] without calling the model."""
    model = RecordingModel(10)
    assert classifier_with(model).predict_batch([]) == []
    assert model.shapes == []


def test_single_image_batch_runs_one_forward_pass_of_size_one():
    """A batch of one image gives one successful result from a `[1, 3, 224, 224]` pass."""
    model = RecordingModel(10)
    results = classifier_with(model).predict_batch([make_image_bytes(3)])

    assert len(results) == 1
    assert results[0].ok and results[0].error is None
    assert top_label(results[0]) == "class-3"
    assert len(results[0].predictions) == TOP_K
    assert model.shapes == [(1, 3, 224, 224)]


def test_multiple_valid_images_use_one_forward_pass_and_rank_each_row():
    """Several valid images are stacked into one pass; each gets its own ranked top-5."""
    model = RecordingModel(10)
    results = classifier_with(model).predict_batch([make_image_bytes(v) for v in (1, 2, 3, 4)])

    assert model.shapes == [(4, 3, 224, 224)]
    assert [top_label(r) for r in results] == ["class-1", "class-2", "class-3", "class-4"]
    for result in results:
        scores = [p.score for p in result.predictions]
        assert len(scores) == TOP_K
        assert scores == sorted(scores, reverse=True)
        assert all(0.0 <= s <= 1.0 for s in scores)
    assert model.saw_inference_mode is True
    assert model.training is False


def test_mixed_batch_isolates_corrupt_images_and_keeps_input_order():
    """Corrupt images fail individually; valid ones succeed in their original positions."""
    model = RecordingModel(10)
    images = [make_image_bytes(7), CORRUPT, make_image_bytes(2), b"", make_image_bytes(5)]

    results = classifier_with(model).predict_batch(images)

    assert [r.ok for r in results] == [True, False, True, False, True]
    assert [top_label(results[i]) for i in (0, 2, 4)] == ["class-7", "class-2", "class-5"]
    for index in (1, 3):
        assert isinstance(results[index].error, InvalidImageError)
        assert results[index].predictions is None
    assert model.shapes == [(3, 3, 224, 224)]


def test_all_invalid_batch_returns_errors_without_a_forward_pass():
    """When every image is invalid, each gets its error and the model is never called."""
    model = RecordingModel(10)
    results = classifier_with(model).predict_batch([CORRUPT, b"\x00\x01", b""])

    assert len(results) == 3
    assert all(not r.ok and isinstance(r.error, InvalidImageError) for r in results)
    assert model.shapes == []


def test_batch_accepts_pil_images_and_bytes_together():
    """A batch may mix decoded PIL images and encoded bytes, like `predict`."""
    model = RecordingModel(10)
    pil_image = Image.new("RGB", (16, 16), color=(6, 0, 0))
    results = classifier_with(model).predict_batch([pil_image, make_image_bytes(8)])

    assert [top_label(r) for r in results] == ["class-6", "class-8"]
    assert model.shapes == [(2, 3, 224, 224)]


def test_real_transform_stacks_differently_sized_images_into_224_batch():
    """With MobileNetV2's real transform, images of any size and mode stack to `[N, 3, 224, 224]`."""
    model = RecordingModel(1000)
    images = [
        make_image_bytes(10, (32, 24), "L"),
        make_image_bytes(20, (640, 480), "RGB", "JPEG"),
        make_image_bytes(30, (100, 300), "RGBA"),
    ]
    results = classifier_with(model, class_count=1000, real_transform=True).predict_batch(images)

    assert model.shapes == [(3, 3, 224, 224)]
    assert all(r.ok and len(r.predictions) == TOP_K for r in results)


def test_batch_returns_fewer_than_five_when_model_has_fewer_classes():
    """The top-k per image is capped by the class count, as in `predict`."""
    model = RecordingModel(3)
    results = classifier_with(model, class_count=3).predict_batch([make_image_bytes(1), make_image_bytes(2)])

    assert [len(r.predictions) for r in results] == [3, 3]
    assert [top_label(r) for r in results] == ["class-1", "class-2"]


def seeded_network() -> nn.Module:
    """Build a small, deterministic real CNN (10 classes) for equivalence tests.

    Called by the equivalence tests; uses real convolution and linear layers
    with seeded random weights so batched and single passes go through the
    same kind of floating-point kernels as MobileNetV2.
    """
    torch.manual_seed(1234)
    return nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=5, stride=4),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(8, 10),
    )


def test_single_image_and_batch_of_one_give_equivalent_predictions():
    """`predict(x)` and `predict_batch([x])` return the same labels and (nearly) the same scores."""
    classifier = classifier_with(seeded_network(), class_count=10, real_transform=True)
    image = make_image_bytes(90, (64, 48), "RGB", "JPEG")

    single = classifier.predict(image)
    batched = classifier.predict_batch([image])[0].predictions

    assert [(p.class_id, p.label) for p in batched] == [(p.class_id, p.label) for p in single]
    assert [p.score for p in batched] == pytest.approx([p.score for p in single], abs=1e-6)


def test_each_batch_item_matches_its_single_image_prediction():
    """Every item of a larger batch matches classifying that image on its own."""
    classifier = classifier_with(seeded_network(), class_count=10, real_transform=True)
    images = [make_image_bytes(v, (50 + v, 40), "RGB", "PNG") for v in (15, 120, 240)]

    batched = classifier.predict_batch(images)

    for image, result in zip(images, batched):
        single = classifier.predict(image)
        assert [p.class_id for p in result.predictions] == [p.class_id for p in single]
        assert [p.score for p in result.predictions] == pytest.approx([p.score for p in single], abs=1e-5)


def test_forward_failure_fails_the_whole_batch():
    """A forward-pass error has no single culprit: the classifier raises it for the batch."""
    model = RecordingModel(10, fail=True)
    with pytest.raises(RuntimeError, match="simulated forward failure"):
        classifier_with(model).predict_batch([make_image_bytes(1), make_image_bytes(2)])
    assert model.shapes == [(2, 3, 224, 224)]


def test_wrong_number_of_output_rows_is_rejected():
    """Logits whose row count differs from the batch size are refused, not mis-assigned."""
    with pytest.raises(ValueError, match=r"\(batch, classes\)"):
        classifier_with(RecordingModel(10, rows_delta=1)).predict_batch([make_image_bytes(1)])


def test_service_batch_keeps_per_image_errors_as_results():
    """`InferenceService.predict_batch` returns invalid images as results instead of raising."""
    service = InferenceService(classifier_with(RecordingModel(10)))
    results = service.predict_batch([make_image_bytes(4), CORRUPT])

    assert top_label(results[0]) == "class-4"
    assert isinstance(results[1].error, InvalidImageError)


@pytest.mark.parametrize("model", [RecordingModel(10, fail=True), RecordingModel(10, rows_delta=-1)])
def test_service_batch_wraps_whole_batch_failures(model):
    """Whole-batch failures surface as `InferenceServiceError`, the temporary-error type."""
    service = InferenceService(classifier_with(model))
    with pytest.raises(InferenceServiceError, match="Batch image classification failed"):
        service.predict_batch([make_image_bytes(1), make_image_bytes(2)])


def test_single_image_predict_still_requires_exactly_one_row():
    """`predict` keeps its original `(1, classes)` check after the ranking refactor."""
    with pytest.raises(ValueError, match=r"\(1, classes\)"):
        classifier_with(RecordingModel(10, rows_delta=1)).predict(make_image_bytes(1))


def test_single_image_predict_ranking_is_unchanged():
    """`predict` still returns the top-5 labels in softmax order from the shared helper."""
    predictions = classifier_with(RecordingModel(10)).predict(make_image_bytes(4))

    assert [p.label for p in predictions][:2] == ["class-4", "class-5"]
    expected = torch.softmax(torch.tensor([10.0, 5.0] + [0.0] * 8), dim=0)
    assert predictions[0].score == pytest.approx(expected[0].item())
    assert predictions[1].score == pytest.approx(expected[1].item())
    assert len(predictions) == TOP_K


class ThreadRecorder:
    """Stand-in for `torch.get_num_threads` / `torch.set_num_threads`.

    Installed by the thread tests with monkeypatch so the real process-wide
    torch setting is never changed; records each `set` call.
    """

    def __init__(self, current: int) -> None:
        """Start with the given current thread count and no set calls."""
        self.current = current
        self.set_calls: list[int] = []

    def get(self) -> int:
        """Return the recorded current thread count."""
        return self.current

    def set(self, value: int) -> None:
        """Record a set call and update the current count."""
        self.set_calls.append(value)
        self.current = value


@pytest.fixture
def threads(monkeypatch: pytest.MonkeyPatch) -> ThreadRecorder:
    """Replace torch's thread getters and setters with a `ThreadRecorder` starting at 4.

    Called by pytest for the thread tests; returns the recorder.
    """
    recorder = ThreadRecorder(current=4)
    monkeypatch.setattr(model_module.torch, "get_num_threads", recorder.get)
    monkeypatch.setattr(model_module.torch, "set_num_threads", recorder.set)
    return recorder


def test_configure_torch_threads_changes_the_setting_only_when_needed(threads):
    """The global setting is changed only when it differs from the requested value."""
    configure_torch_threads(4)
    assert threads.set_calls == []
    configure_torch_threads(2)
    configure_torch_threads(2)
    assert threads.set_calls == [2]


@pytest.mark.parametrize("value", [0, -1])
def test_configure_torch_threads_rejects_values_below_one(threads, value):
    """Thread counts below 1 are refused before torch is touched."""
    with pytest.raises(ValueError, match="at least 1"):
        configure_torch_threads(value)
    assert threads.set_calls == []


def test_api_startup_applies_thread_setting_before_loading_the_model(monkeypatch: pytest.MonkeyPatch):
    """`create_inference_service` applies `TORCH_NUM_THREADS` once, before the classifier is built."""
    events: list[tuple[str, int | None]] = []
    monkeypatch.setattr(main_module, "configure_torch_threads", lambda n: events.append(("threads", n)))
    monkeypatch.setattr(
        main_module,
        "MobileNetV2Classifier",
        lambda: events.append(("model", None)) or classifier_with(RecordingModel(10)),
    )

    service = main_module.create_inference_service()

    assert isinstance(service, InferenceService)
    assert events == [("threads", main_module.settings.torch_num_threads), ("model", None)]


def test_worker_startup_applies_thread_setting_before_loading_the_model(monkeypatch: pytest.MonkeyPatch):
    """`create_job_processor` applies `TORCH_NUM_THREADS` once, before the classifier is built."""
    events: list[tuple[str, int | None]] = []
    monkeypatch.setattr(worker_module, "configure_torch_threads", lambda n: events.append(("threads", n)))
    monkeypatch.setattr(
        worker_module,
        "MobileNetV2Classifier",
        lambda: events.append(("model", None)) or classifier_with(RecordingModel(10)),
    )

    _processor, store = worker_module.create_job_processor(worker_module.settings)
    try:
        assert events == [("threads", worker_module.settings.torch_num_threads), ("model", None)]
    finally:
        asyncio.run(store.close())


def test_thread_setting_defaults_to_four():
    """`TORCH_NUM_THREADS` defaults to 4 when unset, matching the previous torch default here."""
    import os

    if os.getenv("TORCH_NUM_THREADS"):
        pytest.skip("TORCH_NUM_THREADS is set in this environment.")
    assert main_module.settings.torch_num_threads == 4
