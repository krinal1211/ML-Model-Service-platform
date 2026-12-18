"""HTTP endpoint for MobileNetV2 image predictions."""

import logging

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status

from app.schemas.prediction import PredictionItem, PredictionResponse
from app.services.image_preprocessing import InvalidImageError
from app.services.inference_service import InferenceService, InferenceServiceError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["predictions"])

SUPPORTED_IMAGE_TYPES = {
    "image/bmp",
    "image/gif",
    "image/jpeg",
    "image/png",
    "image/tiff",
    "image/webp",
}


def get_inference_service(request: Request) -> InferenceService:
    """Resolve the app-wide inference service for dependency injection.

    Called by FastAPI with the request; returns app state to the route or raises HTTP 503.
    """
    inference_service = getattr(request.app.state, "inference_service", None)
    if inference_service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Inference service is not available.",
        )
    return inference_service


@router.post("/predict", response_model=PredictionResponse)
def predict_image(
    file: UploadFile = File(..., description="Image to classify"),
    inference_service: InferenceService = Depends(get_inference_service),
) -> PredictionResponse:
    """Validate an image upload and return its prediction response.

    Called by FastAPI with an upload and injected service; returns `PredictionResponse` to the client.
    """
    media_type = (file.content_type or "").split(";", maxsplit=1)[0].strip().lower()
    if media_type not in SUPPORTED_IMAGE_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Unsupported image type. Upload JPEG, PNG, WebP, GIF, BMP, or TIFF.",
        )

    try:
        predictions = inference_service.predict(file)
    except InvalidImageError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is not a valid image.",
        ) from exc
    except InferenceServiceError as exc:
        logger.exception("Image inference failed.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Image inference failed.",
        ) from exc

    return PredictionResponse(
        predictions=[
            PredictionItem(label=prediction.label, score=prediction.score)
            for prediction in predictions
        ]
    )
