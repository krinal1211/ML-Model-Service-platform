"""FastAPI application entry point and shared model lifecycle."""

from contextlib import asynccontextmanager
from collections.abc import AsyncIterator
import logging

from fastapi import FastAPI

from app.api import rate_limit
from app.api.rate_limit import RateLimitMiddleware
from app.api.routes.health import router as health_router
from app.api.routes.jobs import router as jobs_router
from app.api.routes.prediction import router as prediction_router
from app.core.config import settings
from app.models.image_classification_model import MobileNetV2Classifier, configure_torch_threads
from app.services.image_storage import LocalImageStorage
from app.services.inference_service import InferenceService
from app.services.job_queue import create_job_publisher
from app.services.job_service import JobService
from app.services.job_store import JobStore, create_redis_client

logger = logging.getLogger(__name__)


def create_inference_service() -> InferenceService:
    """Build the classifier service shared by this application process.

    Called by lifespan with no input; returns the service for app state and
    prediction routes. Applies `TORCH_NUM_THREADS` once before the model loads.
    """
    configure_torch_threads(settings.torch_num_threads)
    return InferenceService(MobileNetV2Classifier())


def create_job_service() -> JobService:
    """Build the asynchronous job-submission service from settings.

    Called by lifespan with no input; returns a `JobService` for app state and
    the jobs route. No network I/O happens here: Redis and RabbitMQ connect on
    first use, so `/health` keeps working when they are down. `/v1/predict`
    does not use this service, but while rate limiting is enabled
    (`RATE_LIMIT_ENABLED`) it needs Redis for its token bucket and answers 503
    without it; see `app.api.rate_limit`.
    """
    return JobService(
        storage=LocalImageStorage(settings.image_storage_dir),
        store=JobStore(create_redis_client(settings), settings.job_ttl_seconds),
        publisher=create_job_publisher(settings),
        max_upload_bytes=settings.max_upload_bytes,
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage the inference, job and rate-limit state for one application lifetime.

    Called by FastAPI with the app; stores both services and the rate-limit
    state (`app.state.rate_limit`, read by `RateLimitMiddleware`) before
    serving, yields, then closes the job service and the limiter's own Redis
    client and clears all three at shutdown.
    """
    try:
        app.state.inference_service = create_inference_service()
    except Exception as exc:
        logger.exception("MobileNetV2 inference service failed to initialize.")
        raise RuntimeError(
            "Application startup failed because the inference service could not initialize."
        ) from exc

    job_service = create_job_service()
    app.state.job_service = job_service

    rate_limit_state = rate_limit.create_rate_limit_state(settings)
    app.state.rate_limit = rate_limit_state

    try:
        yield
    finally:
        try:
            await job_service.close()
        finally:
            try:
                await rate_limit_state.close()
            except Exception:
                logger.exception("Rate-limiter Redis client failed to close cleanly.")
            app.state.rate_limit = None
            app.state.job_service = None
            app.state.inference_service = None

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="A local-first miniature ML serving platform with image inference.",
    lifespan=lifespan,
)

# M3R: token bucket for POST /v1/jobs and POST /v1/predict; runs before the
# routes read the upload. Registered once, here.
app.add_middleware(RateLimitMiddleware)

app.include_router(health_router)
app.include_router(prediction_router)
app.include_router(jobs_router)
