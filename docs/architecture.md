# M1 Part 2 architecture: FastAPI image inference

## Startup and model lifetime

Uvicorn loads `app.main:app`. FastAPI's lifespan handler calls `create_inference_service()` once when the application process starts. That factory constructs one `MobileNetV2Classifier`, which loads the pretrained weights (from the Torchvision cache after the first download) and keeps the model in CPU memory. The resulting `InferenceService` is stored on `app.state.inference_service`. If initialization fails, startup raises a clear error and the server does not accept prediction requests.

The route dependency `get_inference_service()` reads the service from app state for each request. Dependency injection means FastAPI supplies that shared object to the route instead of the route creating a model itself. At shutdown, lifespan clears the app's reference to the service.

## Prediction request lifecycle

```text
Client sends multipart/form-data with field "file"
  -> POST /v1/predict (UploadFile)
  -> route checks declared image media type
  -> InferenceService reads upload bytes and calls the existing classifier
  -> existing ImagePreprocessor decodes, validates, converts to RGB, transforms
  -> existing MobileNetV2Classifier performs CPU inference
  -> route maps labels and scores into PredictionResponse
  -> FastAPI validates and serializes JSON
```

The sync route uses FastAPI's worker thread pool for file reading and CPU inference, leaving the async server event loop available to handle other I/O. This milestone does not add batching or background queues.

## API contract

- `GET /health`: returns `{"status":"ok"}` and does not call the model.
- `POST /v1/predict`: accepts one multipart field named `file` with JPEG, PNG, WebP, GIF, BMP, or TIFF content.
- Success response: `{"predictions":[{"label":"tabby","score":0.62}]}` with up to five results.
- Unsupported declared media type: HTTP 415.
- Invalid image contents: HTTP 400.
- Inference failure: HTTP 500 with a generic response detail; the cause is logged server-side.

The MIME type check rejects unsupported formats early. It is not trusted as proof that the bytes are an image; Pillow's existing preprocessing performs the actual decode and validation.

## Module responsibilities

- `app/main.py`: creates the FastAPI app and owns the classifier/service lifespan.
- `app/api/routes/prediction.py`: validates upload media type, resolves the shared service, and maps expected errors to HTTP status codes.
- `app/services/inference_service.py`: adapts an `UploadFile`, Pillow image, or image bytes to the existing classifier and normalizes unexpected failures.
- `app/models/image_classification_model.py`: owns model loading and prediction; unchanged from M1 Part 1.
- `app/services/image_preprocessing.py`: owns image decoding and the official pretrained-weight transforms; unchanged from M1 Part 1.
- `app/schemas/prediction.py`: validates prediction labels, probability scores, and the one-to-five result list.
- `app/api/routes/health.py`: existing health check; unchanged.

Tests replace the lifespan service factory with an injected classifier containing deterministic fake logits. This exercises the real route, upload parser, image preprocessing, and response schema without redownloading pretrained weights.
