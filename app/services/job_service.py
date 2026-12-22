"""Job submission: validate an image, store it, record it, and queue it.

Order: save image -> create Redis record (QUEUED) -> publish with confirm.
Redis is written before publishing so a fast worker never receives a message
for a job that has no record yet.

Cleanup rule: data is deleted only when the message was definitely not
queued. If publication may have succeeded, everything is kept (the worker
handles duplicates, and Redis' TTL eventually removes abandoned records).
"""

import asyncio
from collections.abc import Callable
from datetime import datetime, timezone
from io import BytesIO
import json
import logging
from typing import Protocol
from uuid import UUID, uuid4

from PIL import Image, UnidentifiedImageError

from app.core.media_types import normalize_media_type
from app.schemas.job import JobMessage, JobStatus, JobStatusResponse, JobSubmissionResponse
from app.services.image_preprocessing import InvalidImageError
from app.services.image_storage import ImageStorageError, LocalImageStorage
from app.services.job_queue import JobPublishFailedError, JobPublishUncertainError
from app.services.job_store import JobStoreError, NewJobRecord

logger = logging.getLogger(__name__)


class JobSubmissionError(RuntimeError):
    """Base class for submission failures after input validation passed."""


class JobSubmissionUnavailableError(JobSubmissionError):
    """The job was definitely not accepted; the client can safely retry."""


class JobSubmissionUncertainError(JobSubmissionError):
    """The job may have been queued; the client should check its status."""

    def __init__(self, job_id: UUID) -> None:
        """Remember which job has an unknown queue state.

        Called by `JobService.submit` with the job ID; the route returns it to
        the client so they can poll `GET /v1/jobs/{job_id}` instead of
        resubmitting blindly.
        """
        super().__init__(f"Job {job_id} may or may not have been queued.")
        self.job_id = job_id


class JobRecordInvalidError(RuntimeError):
    """A stored job record cannot be turned into a valid status response."""


# Shown for a FAILED record that lacks an error message (should not happen).
DEFAULT_FAILED_ERROR = "Job failed."


def build_status_response(job_id: UUID, fields: dict[str, str]) -> JobStatusResponse:
    """Convert a raw Redis job hash into the public `JobStatusResponse`.

    Called by `JobService.get_status` with the job ID and hash fields. Only
    public fields are exposed: predictions only for COMPLETED, an error only
    for FAILED; internal fields (lease, attempts, image_ref, last_error) are
    never returned. Raises `JobRecordInvalidError` if the record is corrupt.
    """
    try:
        status = JobStatus(fields["status"])
        predictions = json.loads(fields["result"]) if status is JobStatus.COMPLETED else None
        error = (fields.get("error") or DEFAULT_FAILED_ERROR) if status is JobStatus.FAILED else None
        return JobStatusResponse(
            job_id=job_id,
            status=status,
            created_at=fields["created_at"],
            updated_at=fields["updated_at"],
            predictions=predictions,
            error=error,
        )
    except (KeyError, TypeError, ValueError) as exc:  # ValidationError is a ValueError
        raise JobRecordInvalidError(f"Job {job_id} has an invalid Redis record.") from exc


class JobRecordStore(Protocol):
    """The Redis operations `JobService` needs (real `JobStore` or a test fake)."""

    async def create(self, record: NewJobRecord) -> None:
        """Persist a new QUEUED record with a TTL, or raise `JobStoreError`."""

    async def get(self, job_id: UUID) -> dict[str, str] | None:
        """Return a record's hash fields, None if absent, or raise `JobStoreError`."""

    async def delete(self, job_id: UUID) -> None:
        """Remove a record, or raise `JobStoreError`."""

    async def close(self) -> None:
        """Release Redis connections at application shutdown."""


class JobMessagePublisher(Protocol):
    """The RabbitMQ operations `JobService` needs (real `JobPublisher` or a fake)."""

    async def publish(self, message: JobMessage) -> None:
        """Queue a message or raise `JobPublishFailedError`/`JobPublishUncertainError`."""

    async def close(self) -> None:
        """Release the broker connection at application shutdown."""


def utc_now() -> datetime:
    """Return the current time as a timezone-aware UTC datetime.

    Called by `JobService` (default clock) with no input.
    """
    return datetime.now(timezone.utc)


def verify_image_bytes(data: bytes) -> None:
    """Cheaply confirm that bytes are a readable image, without running the model.

    Called by `JobService.submit` (in a worker thread) with upload bytes;
    returns nothing or raises the existing `InvalidImageError`, so broken
    uploads get HTTP 400 instead of becoming FAILED jobs in the queue.
    """
    try:
        with Image.open(BytesIO(data)) as image:
            image.verify()
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise InvalidImageError("Input is not a valid, decodable image.") from exc


class JobService:
    """Accept image jobs and hand them to the queue reliably."""

    def __init__(
        self,
        *,
        storage: LocalImageStorage,
        store: JobRecordStore,
        publisher: JobMessagePublisher,
        max_upload_bytes: int,
        clock: Callable[[], datetime] = utc_now,
        id_factory: Callable[[], UUID] = uuid4,
    ) -> None:
        """Wire the storage, Redis store and publisher used for submissions.

        Called by the app's job-service factory (or tests with fakes); `clock`
        and `id_factory` are injectable so tests get predictable values.
        """
        self.storage = storage
        self.store = store
        self.publisher = publisher
        self.max_upload_bytes = max_upload_bytes
        self.clock = clock
        self.id_factory = id_factory

    async def submit(self, data: bytes, content_type: str) -> JobSubmissionResponse:
        """Validate, store, record and queue one image job.

        Called by `POST /v1/jobs` with upload bytes (already size-checked) and
        the media type. Returns the QUEUED submission response. Raises
        `InvalidImageError` or `UnsupportedImageTypeError` for bad input,
        `JobSubmissionUnavailableError` when the job definitely was not queued,
        and `JobSubmissionUncertainError` when it may have been.
        """
        media_type = normalize_media_type(content_type)
        await asyncio.to_thread(verify_image_bytes, data)

        job_id = self.id_factory()
        submitted_at = self.clock()

        # 1. Save the image. Failure: nothing else exists yet.
        try:
            image_ref = await asyncio.to_thread(self.storage.save, job_id, media_type, data)
        except ImageStorageError as exc:
            logger.exception("Job %s: image could not be saved.", job_id)
            raise JobSubmissionUnavailableError("Image storage is unavailable.") from exc

        # 2. Create the QUEUED record. Failure: no message exists, so only the
        #    image needs removing.
        try:
            await self.store.create(
                NewJobRecord(
                    job_id=job_id,
                    image_ref=image_ref,
                    content_type=media_type,
                    created_at=submitted_at,
                )
            )
        except JobStoreError as exc:
            logger.exception("Job %s: Redis record could not be created.", job_id)
            await self._delete_image_quietly(job_id, image_ref)
            raise JobSubmissionUnavailableError("Job store is unavailable.") from exc

        # 3. Publish and wait for the broker's confirm.
        message = JobMessage(
            job_id=job_id,
            image_ref=image_ref,
            content_type=media_type,
            submitted_at=submitted_at,
        )
        await self._publish_with_safe_cleanup(message)

        return JobSubmissionResponse(
            job_id=job_id,
            status=JobStatus.QUEUED,
            status_url=f"/v1/jobs/{job_id}",
        )

    async def get_status(self, job_id: UUID) -> JobStatusResponse | None:
        """Look up a job's current status, result or error.

        Called by `GET /v1/jobs/{job_id}` with a validated UUID. Returns the
        status response, or None when the job is unknown or its record has
        expired. Raises `JobStoreError` when Redis is unavailable and
        `JobRecordInvalidError` when the stored record is corrupt.
        """
        fields = await self.store.get(job_id)
        if fields is None:
            return None
        return build_status_response(job_id, fields)

    async def close(self) -> None:
        """Close the publisher and Redis connections, logging any errors.

        Called by FastAPI lifespan shutdown with no input; each component is
        closed even if the other fails, and nothing is raised.
        """
        for component in (self.publisher, self.store):
            try:
                await component.close()
            except Exception:
                logger.warning("Ignoring error while closing %r.", component, exc_info=True)

    async def _publish_with_safe_cleanup(self, message: JobMessage) -> None:
        """Publish a message, retrying once when the first outcome is unknown.

        Called by `submit` after the record exists. A definite first failure
        deletes the record and image. An uncertain first attempt is retried
        once (a duplicate message is harmless: the worker skips finished
        jobs). Once any attempt was uncertain, data is never deleted.
        """
        try:
            await self.publisher.publish(message)
            return
        except JobPublishFailedError as exc:
            logger.warning("Job %s: message definitely not queued; cleaning up.", message.job_id)
            await self._delete_record_quietly(message.job_id)
            await self._delete_image_quietly(message.job_id, message.image_ref)
            raise JobSubmissionUnavailableError("Job queue is unavailable.") from exc
        except JobPublishUncertainError:
            logger.warning("Job %s: publish unconfirmed; retrying once.", message.job_id)

        try:
            await self.publisher.publish(message)
        except (JobPublishFailedError, JobPublishUncertainError) as exc:
            # The first attempt may already be in the queue: keep all data.
            logger.error("Job %s: queue state unknown; keeping record and image.", message.job_id)
            raise JobSubmissionUncertainError(message.job_id) from exc

    async def _delete_record_quietly(self, job_id: UUID) -> None:
        """Best-effort record deletion that never hides the original error.

        Called during cleanup with the job ID; logs failures and relies on the
        record's TTL to remove it later.
        """
        try:
            await self.store.delete(job_id)
        except JobStoreError:
            logger.warning("Job %s: record cleanup failed; TTL will remove it.", job_id, exc_info=True)

    async def _delete_image_quietly(self, job_id: UUID, image_ref: str) -> None:
        """Best-effort image deletion that never hides the original error.

        Called during cleanup with the job ID and image reference; logs
        failures, leaving an orphaned file for a future cleanup task.
        """
        try:
            await asyncio.to_thread(self.storage.delete, image_ref)
        except ImageStorageError:
            logger.warning("Job %s: image cleanup failed; file left orphaned.", job_id, exc_info=True)
