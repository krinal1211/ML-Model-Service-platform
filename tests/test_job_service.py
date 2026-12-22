"""Unit tests for job submission ordering, failure handling and safe cleanup."""

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

import pytest

from app.core.media_types import UnsupportedImageTypeError
from app.schemas.job import JobStatus
from app.services.image_preprocessing import InvalidImageError
from app.services.image_storage import ImageStorageError, LocalImageStorage
from app.services.job_queue import JobPublishFailedError, JobPublishUncertainError
from app.services.job_service import (
    JobService,
    JobSubmissionUncertainError,
    JobSubmissionUnavailableError,
)
from app.services.job_store import JobStoreError
from job_fakes import FakeJobStore, FakePublisher, make_png_bytes

JOB_ID = UUID("3f2a6c1e-8b4d-4f0a-9c2e-1d5b7a9e0f11")
NOW = datetime(2026, 12, 22, 10, 15, tzinfo=timezone.utc)
IMAGE_REF = f"{JOB_ID}.png"


def build_service(
    tmp_path: Path, publisher: FakePublisher | None = None
) -> tuple[JobService, FakeJobStore, FakePublisher, LocalImageStorage]:
    """Create a `JobService` wired to fakes with a fixed job ID and clock.

    Called by each test with a temporary folder and optional scripted
    publisher; returns the service and its collaborators for assertions.
    """
    storage = LocalImageStorage(tmp_path)
    store = FakeJobStore()
    publisher = publisher or FakePublisher()
    service = JobService(
        storage=storage,
        store=store,
        publisher=publisher,
        max_upload_bytes=1024 * 1024,
        clock=lambda: NOW,
        id_factory=lambda: JOB_ID,
    )
    return service, store, publisher, storage


def submit(service: JobService, data: bytes | None = None, content_type: str = "image/png"):
    """Run `JobService.submit` synchronously for a test.

    Called by tests with the service and optional bytes/type; returns the
    submission response or raises whatever `submit` raises.
    """
    return asyncio.run(service.submit(data if data is not None else make_png_bytes(), content_type))


def test_successful_submission_saves_records_and_publishes(tmp_path: Path) -> None:
    """Verify the happy path writes image, record and message consistently.

    Called by pytest with a temporary folder; asserts the response, the stored
    file, the QUEUED record fields and the single published message.
    """
    service, store, publisher, _storage = build_service(tmp_path)

    response = submit(service)

    assert response.job_id == JOB_ID
    assert response.status is JobStatus.QUEUED
    assert response.status_url == f"/v1/jobs/{JOB_ID}"
    assert (tmp_path / IMAGE_REF).read_bytes() == make_png_bytes()
    record = store.records[JOB_ID]
    assert (record.image_ref, record.content_type, record.created_at) == (IMAGE_REF, "image/png", NOW)
    assert record.to_redis_fields()["status"] == "QUEUED"
    assert record.to_redis_fields()["attempts"] == "0"
    [message] = publisher.attempts
    assert (message.job_id, message.image_ref, message.submitted_at) == (JOB_ID, IMAGE_REF, NOW)


def test_media_type_parameters_are_normalized(tmp_path: Path) -> None:
    """Verify `image/PNG; charset=x` is stored and queued as `image/png`.

    Called by pytest with a temporary folder; asserts the normalized type in
    the record and message.
    """
    service, store, publisher, _storage = build_service(tmp_path)

    submit(service, content_type="IMAGE/PNG; charset=binary")

    assert store.records[JOB_ID].content_type == "image/png"
    assert publisher.attempts[0].content_type == "image/png"


def test_invalid_image_is_rejected_before_anything_is_stored(tmp_path: Path) -> None:
    """Verify undecodable bytes raise `InvalidImageError` with no side effects.

    Called by pytest with a temporary folder; asserts no file, record or message.
    """
    service, store, publisher, _storage = build_service(tmp_path)

    with pytest.raises(InvalidImageError):
        submit(service, data=b"not an image")

    assert list(tmp_path.iterdir()) == [] and store.records == {} and publisher.attempts == []


def test_unsupported_media_type_is_rejected(tmp_path: Path) -> None:
    """Verify the service itself refuses unsupported types (defence in depth).

    Called by pytest with a temporary folder; asserts the error and no record.
    """
    service, store, _publisher, _storage = build_service(tmp_path)

    with pytest.raises(UnsupportedImageTypeError):
        submit(service, content_type="text/plain")

    assert store.records == {}


def test_storage_failure_creates_nothing_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify an image-save failure stops before Redis and RabbitMQ.

    Called by pytest with a temporary folder and monkeypatch; asserts
    `JobSubmissionUnavailableError`, no record and no publish.
    """
    service, store, publisher, storage = build_service(tmp_path)

    def fail_save(*_args, **_kwargs) -> str:
        """Simulate a disk failure in `LocalImageStorage.save`.

        Called by `JobService.submit`; raises `ImageStorageError`.
        """
        raise ImageStorageError("disk full")

    monkeypatch.setattr(storage, "save", fail_save)

    with pytest.raises(JobSubmissionUnavailableError):
        submit(service)

    assert store.records == {} and publisher.attempts == []


def test_redis_failure_removes_image_and_skips_publish(tmp_path: Path) -> None:
    """Verify a record-creation failure deletes the saved image and never publishes.

    Called by pytest with a temporary folder; asserts the error, an empty
    storage folder and no publish attempt.
    """
    service, store, publisher, _storage = build_service(tmp_path)
    store.fail_create = JobStoreError("redis down")

    with pytest.raises(JobSubmissionUnavailableError):
        submit(service)

    assert list(tmp_path.iterdir()) == [] and publisher.attempts == []


def test_definite_publish_failure_cleans_up_record_and_image(tmp_path: Path) -> None:
    """Verify data is removed only when the message was definitely not queued.

    Called by pytest with a temporary folder; asserts the error, one publish
    attempt (no retry), and deleted record and image.
    """
    publisher = FakePublisher([JobPublishFailedError("broker unreachable")])
    service, store, _publisher, _storage = build_service(tmp_path, publisher)

    with pytest.raises(JobSubmissionUnavailableError):
        submit(service)

    assert len(publisher.attempts) == 1
    assert store.deleted == [JOB_ID] and store.records == {}
    assert list(tmp_path.iterdir()) == []


def test_cleanup_failure_does_not_hide_publish_failure(tmp_path: Path) -> None:
    """Verify a failing record cleanup still reports the original unavailability.

    Called by pytest with a temporary folder; asserts
    `JobSubmissionUnavailableError` and that image cleanup still ran.
    """
    publisher = FakePublisher([JobPublishFailedError("broker unreachable")])
    service, store, _publisher, _storage = build_service(tmp_path, publisher)
    store.fail_delete = JobStoreError("redis down too")

    with pytest.raises(JobSubmissionUnavailableError):
        submit(service)

    assert list(tmp_path.iterdir()) == []


def test_uncertain_publish_is_retried_once_and_keeps_data(tmp_path: Path) -> None:
    """Verify an unconfirmed publish is retried and succeeds without cleanup.

    Called by pytest with a temporary folder; asserts success after two
    attempts with the same message, and that record and image remain.
    """
    publisher = FakePublisher([JobPublishUncertainError("no confirm")])
    service, store, _publisher, _storage = build_service(tmp_path, publisher)

    response = submit(service)

    assert response.status is JobStatus.QUEUED
    assert len(publisher.attempts) == 2 and publisher.attempts[0] == publisher.attempts[1]
    assert JOB_ID in store.records and store.deleted == []
    assert (tmp_path / IMAGE_REF).exists()


@pytest.mark.parametrize(
    "second_outcome",
    [JobPublishUncertainError("still no confirm"), JobPublishFailedError("broker gone")],
)
def test_uncertain_publish_never_deletes_data(tmp_path: Path, second_outcome: Exception) -> None:
    """Verify that after an uncertain attempt, no failure ever triggers cleanup.

    Called by pytest with a temporary folder and the retry's outcome; asserts
    `JobSubmissionUncertainError` carrying the job ID, and that the record and
    image are kept because the first message may already be queued.
    """
    publisher = FakePublisher([JobPublishUncertainError("no confirm"), second_outcome])
    service, store, _publisher, _storage = build_service(tmp_path, publisher)

    with pytest.raises(JobSubmissionUncertainError) as error:
        submit(service)

    assert error.value.job_id == JOB_ID
    assert len(publisher.attempts) == 2
    assert JOB_ID in store.records and store.deleted == []
    assert (tmp_path / IMAGE_REF).exists()


def test_close_closes_publisher_and_store(tmp_path: Path) -> None:
    """Verify shutdown closes both connections.

    Called by pytest with a temporary folder; asserts both fakes were closed.
    """
    service, store, publisher, _storage = build_service(tmp_path)

    asyncio.run(service.close())

    assert publisher.closed and store.closed
