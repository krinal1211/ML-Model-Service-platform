"""Validated models for asynchronous jobs: API responses and queue messages."""

from enum import StrEnum
from typing import Literal, Self
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from app.core.media_types import IMAGE_EXTENSIONS_BY_MEDIA_TYPE, build_image_ref
from app.schemas.prediction import PredictionItem


class JobStatus(StrEnum):
    """Lifecycle states of an asynchronous inference job.

    QUEUED -> PROCESSING -> COMPLETED, or FAILED; a temporary error can send
    a PROCESSING job back to QUEUED for another attempt.
    """

    QUEUED = "QUEUED"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"

    @property
    def is_terminal(self) -> bool:
        """Report whether this state is final and must never change again.

        Called by the worker (duplicate-delivery checks) and the status schema
        with no input; returns True for COMPLETED and FAILED.
        """
        return self in (JobStatus.COMPLETED, JobStatus.FAILED)


class JobSubmissionResponse(BaseModel):
    """Body of the 202 Accepted response to `POST /v1/jobs`."""

    job_id: UUID
    status: JobStatus
    status_url: str = Field(min_length=1)


class JobStatusResponse(BaseModel):
    """Body of `GET /v1/jobs/{job_id}`: current state plus result or error."""

    job_id: UUID
    status: JobStatus
    created_at: AwareDatetime
    updated_at: AwareDatetime
    predictions: list[PredictionItem] | None = Field(default=None, min_length=1, max_length=5)
    error: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def check_result_matches_status(self) -> Self:
        """Ensure results and errors only appear with the matching status.

        Called by Pydantic after field validation; returns the model when
        predictions exist only for COMPLETED and an error only for FAILED,
        otherwise raises `ValueError` (reported as a validation error).
        """
        if (self.predictions is not None) != (self.status is JobStatus.COMPLETED):
            raise ValueError("predictions must be present exactly when status is COMPLETED.")
        if (self.error is not None) != (self.status is JobStatus.FAILED):
            raise ValueError("error must be present exactly when status is FAILED.")
        return self


class JobMessage(BaseModel):
    """JSON body of one RabbitMQ job message: metadata and an image reference.

    Image bytes are never sent through the broker; the worker loads them from
    shared storage using `image_ref`.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    job_id: UUID
    image_ref: str
    content_type: str
    submitted_at: AwareDatetime

    @model_validator(mode="after")
    def check_image_ref_belongs_to_job(self) -> Self:
        """Ensure the message's image reference matches its job and media type.

        Called by Pydantic after field validation (on publish and on consume);
        returns the model when `image_ref` equals the reference built from
        `job_id` and a supported `content_type`, otherwise raises `ValueError`.
        """
        if self.content_type not in IMAGE_EXTENSIONS_BY_MEDIA_TYPE:
            raise ValueError("content_type must be a supported image media type.")
        if self.image_ref != build_image_ref(self.job_id, self.content_type):
            raise ValueError("image_ref must be '<job_id>.<extension>' for this job.")
        return self
