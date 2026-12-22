"""HTTP endpoints for submitting asynchronous image-classification jobs and reading their status."""

import logging
from uuid import UUID

from fastapi import APIRouter, Depends, File, HTTPException, Request, Response, UploadFile, status

from app.core.media_types import IMAGE_EXTENSIONS_BY_MEDIA_TYPE, normalize_media_type
from app.schemas.job import JobStatusResponse, JobSubmissionResponse
from app.services.image_preprocessing import InvalidImageError
from app.services.job_service import (
    JobRecordInvalidError,
    JobService,
    JobSubmissionUncertainError,
    JobSubmissionUnavailableError,
)
from app.services.job_store import JobStoreError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["jobs"])


def get_job_service(request: Request) -> JobService:
    """Resolve the app-wide job service for dependency injection.

    Called by FastAPI with the request; returns the service created during
    lifespan startup, or raises HTTP 503 if it is not available.
    """
    job_service = getattr(request.app.state, "job_service", None)
    if job_service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Job service is not available.",
        )
    return job_service


@router.post(
    "/jobs",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=JobSubmissionResponse,
    responses={
        400: {"description": "Empty or invalid image content"},
        413: {"description": "Upload larger than the configured limit"},
        415: {"description": "Unsupported image media type"},
        503: {"description": "Job storage or queue unavailable, or queue state unknown"},
    },
)
async def submit_job(
    response: Response,
    file: UploadFile = File(..., description="Image to classify asynchronously"),
    job_service: JobService = Depends(get_job_service),
) -> JobSubmissionResponse:
    """Accept an image upload as a queued job and return its ID immediately.

    Called by FastAPI with the multipart upload and injected service. Checks
    the media type (415), size (413) and content (400), then delegates to
    `JobService.submit`. Returns 202 with the job ID and a `Location` header
    pointing at the job's status URL; maps queue/storage problems to 503.
    """
    media_type = normalize_media_type(file.content_type)
    if media_type not in IMAGE_EXTENSIONS_BY_MEDIA_TYPE:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Unsupported image type. Upload JPEG, PNG, WebP, GIF, BMP, or TIFF.",
        )

    # Read at most one byte past the limit: enough to detect oversize uploads
    # without loading an arbitrarily large file into memory.
    data = await file.read(job_service.max_upload_bytes + 1)
    if len(data) > job_service.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Image exceeds the {job_service.max_upload_bytes}-byte upload limit.",
        )
    if not data:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")

    try:
        submission = await job_service.submit(data, media_type)
    except InvalidImageError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is not a valid image.",
        ) from exc
    except JobSubmissionUncertainError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "message": "Job queue state is unknown. Check the job status before resubmitting.",
                "job_id": str(exc.job_id),
            },
        ) from exc
    except JobSubmissionUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Job service is temporarily unavailable. Please retry.",
        ) from exc

    response.headers["Location"] = submission.status_url
    return submission


@router.get(
    "/jobs/{job_id}",
    response_model=JobStatusResponse,
    responses={
        404: {"description": "Unknown job, or its record has expired"},
        422: {"description": "job_id is not a valid UUID"},
        500: {"description": "Stored job record is invalid"},
        503: {"description": "Job store (Redis) unavailable"},
    },
)
async def get_job_status(
    job_id: UUID,
    job_service: JobService = Depends(get_job_service),
) -> JobStatusResponse:
    """Return a job's current status, with predictions or an error when finished.

    Called by FastAPI for `GET /v1/jobs/{job_id}`; FastAPI has already parsed
    `job_id` as a UUID (422 otherwise). Returns 200 with `JobStatusResponse`,
    404 for unknown or expired jobs, 503 when Redis is unavailable, and 500
    for a corrupt record.
    """
    try:
        job_status = await job_service.get_status(job_id)
    except JobStoreError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Job status is temporarily unavailable. Please retry.",
        ) from exc
    except JobRecordInvalidError as exc:
        logger.exception("Job %s: stored record is invalid.", job_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Job record could not be read.",
        ) from exc

    if job_status is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found. It may never have existed or its result has expired.",
        )
    return job_status
