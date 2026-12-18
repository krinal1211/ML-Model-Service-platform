# Miniature Distributed ML Model Serving Platform

A local-first M.Tech CSE project that will grow into a miniature distributed machine-learning inference platform. The target is CPU-based development on Windows 11 with an Intel i5-10300H and 8 GB RAM.

## Implementation status

- **M0 complete:** modular FastAPI application and `GET /health` endpoint.
- **M1 Part 1 complete:** standalone MobileNetV2 image classifier and image preprocessing.
- **M1 Part 2 complete locally:** `POST /v1/predict` uploads an image and returns predictions from the existing classifier. The model is initialized once during FastAPI lifespan startup.
- **Not implemented:** queues, distributed workers, dynamic batching, result storage, recovery, monitoring, autoscaling, Docker, or Kubernetes.

## Initial architecture

The ASGI server loads `app.main:app`. During FastAPI lifespan startup, the entry point initializes one classifier and stores an `InferenceService` on `app.state`. The prediction route receives that service through dependency injection. The existing health route remains independent of inference.

```text
HTTP client -> Uvicorn -> FastAPI app
  -> GET /health -> health response -> JSON
  -> POST /v1/predict -> UploadFile -> inference service -> existing preprocessing and classifier -> response -> JSON
```

## Folder structure

```text
app/
  api/routes/       Health and image prediction endpoints
  core/             Shared configuration
  models/
    image_classification_model.py  Reused model and top-five inference
  schemas/          Pydantic API models
    prediction.py   Prediction response validation
  services/
    image_preprocessing.py         Image validation and transforms
    inference_service.py           Reuses the classifier for API requests
  main.py           FastAPI application entry point
tests/
  test_health.py
  test_image_classification.py     Isolated M1 preprocessing/inference tests
docs/               Project design notes (for future milestones)
requirements.txt    Python dependencies
README.md           Project guide
```

## M1 Part 1: standalone image inference

### What MobileNetV2 is and why we chose it

MobileNetV2 is a convolutional neural network designed to classify images with relatively low compute and parameter requirements. The Torchvision ImageNet V2 weights contain about 3.5 million parameters and a 13.6 MB weights file, a practical starting point for CPU experiments on this laptop. This is a pretrained general-purpose classifier, not a model trained on a project-specific dataset.

The first real model initialization downloads the official pretrained weights from the PyTorch model host. Torchvision caches them locally, so subsequent initializations can reuse the cached file. Tests inject a small fake network and do not download weights.

### Image preprocessing

`ImagePreprocessor` accepts a Pillow image or encoded image bytes. It fully decodes the input, rejects invalid image data, and converts grayscale or other color modes to RGB. It then calls `MobileNet_V2_Weights.DEFAULT.transforms()` so resizing, center cropping, conversion to tensor, and normalization match the selected pretrained weights. No normalization values are guessed or duplicated in our code. ([Torchvision MobileNetV2 weights and transforms](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v2.html))

### Inference flow

```text
Pillow image or bytes
  -> image validation and official weights transform
  -> CPU tensor with shape (3, 224, 224)
  -> batch dimension added: (1, 3, 224, 224)
  -> one reused, eval-mode MobileNetV2 model
  -> inference_mode + softmax + top-k
  -> up to five class labels and scores
```

The classifier constructs and retains the model once. Each `predict` call preprocesses its input and uses that same model under `torch.inference_mode()`. Scores are softmax probabilities over ImageNet classes; they are not a claim of accuracy for arbitrary images or a custom dataset.

After installing the dependencies, a standalone prediction can be run from the project root (replace the path with a local image):

```python
from PIL import Image

from app.models.image_classification_model import MobileNetV2Classifier

classifier = MobileNetV2Classifier()  # loads pretrained weights once
with Image.open("sample.jpg") as image:
    predictions = classifier.predict(image)

for prediction in predictions:
    print(prediction.label, f"{prediction.score:.4f}")
```

### M1 Part 2: FastAPI prediction endpoint

`POST /v1/predict` accepts one multipart form field named `file`. Supported media types are JPEG, PNG, WebP, GIF, BMP, and TIFF. The route checks the declared media type, while the existing Pillow preprocessing decodes the content so a renamed or malformed file is rejected.

Example response:

```json
{
  "predictions": [
    {"label": "tabby", "score": 0.62},
    {"label": "tiger cat", "score": 0.18}
  ]
}
```

Unsupported media types return HTTP 415, invalid image contents return HTTP 400, and inference failures return HTTP 500. `InferenceService` adapts the upload to the existing classifier; it does not create a model. FastAPI lifespan creates one service and classifier before accepting requests, and dependency injection provides the same instance to each prediction request. Startup fails clearly if the pretrained model cannot initialize.

`UploadFile` represents a multipart upload as a spooled temporary file. Small uploads can stay in memory and larger uploads can spill to disk. The synchronous route reads it and runs CPU inference in FastAPI's worker thread pool.

To try the endpoint in Swagger UI, start the server, open <http://127.0.0.1:8000/docs>, expand **POST /v1/predict**, select **Try it out**, choose an image in the `file` field, and click **Execute**. The response body contains up to five `label` and `score` pairs. You can also send the same multipart request with `curl.exe -F file=@C:/path/to/image.jpg http://127.0.0.1:8000/v1/predict`.

## Requirements

- Windows 11
- Python 3.11 or newer
- Git (for version control)

## Installation (Windows Command Prompt)

From the project folder:

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Python 3.11 is supported by PyTorch on Windows. The PyTorch and Torchvision versions above are a matched pair, and this install selects CPU-only wheels, so CUDA is not required. The pretrained MobileNetV2 weights are downloaded on the first real model initialization (about 13.6 MB) and cached locally. ([PyTorch Windows installation guidance](https://pytorch.org/get-started/locally/), [official CPU wheel version pair](https://pytorch.org/get-started/previous-versions/))

## Run the application

With the virtual environment active:

```cmd
python -m uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000/health>. The expected response is `{"status":"ok"}`. Interactive API documentation is at <http://127.0.0.1:8000/docs>.

## Run tests

```cmd
python -m pytest -q
```

The tests send an in-process HTTP request to `/health` and exercise image preprocessing and prediction result structure. Prediction tests inject a fake model, so running pytest does not download the pretrained weights. No separate server is needed for pytest.
