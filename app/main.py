"""FastAPI application entry point and shared model lifecycle."""

from contextlib import asynccontextmanager
from collections.abc import AsyncIterator
import logging

from fastapi import FastAPI

from app.api.routes.health import router as health_router
from app.api.routes.prediction import router as prediction_router
from app.core.config import settings
from app.models.image_classification_model import MobileNetV2Classifier
from app.services.inference_service import InferenceService

logger = logging.getLogger(__name__)


def create_inference_service() -> InferenceService:
    """Build the classifier service shared by this application process.

    Called by lifespan with no input; returns the service for app state and prediction routes.
    """
    return InferenceService(MobileNetV2Classifier())


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage the inference service for one FastAPI application lifetime.

    Called by FastAPI with the app; stores the service before serving, yields, then clears it at shutdown.
    """
    try:
        app.state.inference_service = create_inference_service()
    except Exception as exc:
        logger.exception("MobileNetV2 inference service failed to initialize.")
        raise RuntimeError(
            "Application startup failed because the inference service could not initialize."
        ) from exc

    yield

    app.state.inference_service = None

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="A local-first miniature ML serving platform with image inference.",
    lifespan=lifespan,
)

app.include_router(health_router)
app.include_router(prediction_router)
