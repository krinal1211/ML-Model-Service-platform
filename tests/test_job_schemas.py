"""Unit tests for asynchronous job schemas and the RabbitMQ message contract."""

from datetime import datetime, timezone
from uuid import UUID

from pydantic import ValidationError
import pytest

from app.schemas.job import JobMessage, JobStatus, JobStatusResponse, JobSubmissionResponse

JOB_ID = UUID("3f2a6c1e-8b4d-4f0a-9c2e-1d5b7a9e0f11")
NOW = datetime(2026, 12, 22, 10, 15, tzinfo=timezone.utc)
PREDICTIONS = [{"label": "tabby", "score": 0.62}, {"label": "tiger cat", "score": 0.18}]


def make_status(**overrides) -> dict:
    """Build valid status-response fields for a COMPLETED job.

    Called by status tests with field overrides; returns a dict for
    `JobStatusResponse` so each test changes only what it checks.
    """
    fields = {
        "job_id": JOB_ID,
        "status": JobStatus.COMPLETED,
        "created_at": NOW,
        "updated_at": NOW,
        "predictions": PREDICTIONS,
        "error": None,
    }
    fields.update(overrides)
    return fields


def make_message(**overrides) -> dict:
    """Build valid queue-message fields for a PNG job.

    Called by message tests with field overrides; returns a dict for
    `JobMessage` so each test changes only what it checks.
    """
    fields = {
        "job_id": JOB_ID,
        "image_ref": f"{JOB_ID}.png",
        "content_type": "image/png",
        "submitted_at": NOW,
    }
    fields.update(overrides)
    return fields


def test_job_status_values_and_terminal_states() -> None:
    """Verify the four lifecycle values and which of them are final.

    Called by pytest with no input; asserts string values and `is_terminal`,
    then returns nothing.
    """
    assert [status.value for status in JobStatus] == [
        "QUEUED",
        "PROCESSING",
        "COMPLETED",
        "FAILED",
    ]
    assert [status for status in JobStatus if status.is_terminal] == [
        JobStatus.COMPLETED,
        JobStatus.FAILED,
    ]


def test_submission_response_serializes_to_json() -> None:
    """Verify the 202 body exposes the job ID as a string and the QUEUED state.

    Called by pytest with no input; asserts the JSON-mode dump, then returns
    nothing.
    """
    response = JobSubmissionResponse(
        job_id=JOB_ID, status=JobStatus.QUEUED, status_url=f"/v1/jobs/{JOB_ID}"
    )

    assert response.model_dump(mode="json") == {
        "job_id": str(JOB_ID),
        "status": "QUEUED",
        "status_url": f"/v1/jobs/{JOB_ID}",
    }


def test_completed_status_carries_predictions() -> None:
    """Verify a COMPLETED status response accepts prediction items.

    Called by pytest with no input; asserts the parsed predictions and absent
    error, then returns nothing.
    """
    response = JobStatusResponse(**make_status())

    assert [item.label for item in response.predictions] == ["tabby", "tiger cat"]
    assert response.error is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"predictions": None},
        {"status": JobStatus.QUEUED},
        {"status": JobStatus.PROCESSING},
        {"status": JobStatus.FAILED, "predictions": None},
        {"error": "should not be here"},
        {"predictions": []},
    ],
)
def test_status_response_rejects_inconsistent_result_fields(overrides: dict) -> None:
    """Verify predictions and errors cannot contradict the job status.

    Called by pytest with one inconsistent combination; asserts a
    `ValidationError`, then returns nothing.
    """
    with pytest.raises(ValidationError):
        JobStatusResponse(**make_status(**overrides))


@pytest.mark.parametrize("status", [JobStatus.QUEUED, JobStatus.PROCESSING])
def test_pending_status_has_no_result_or_error(status: JobStatus) -> None:
    """Verify unfinished jobs validate with neither predictions nor error.

    Called by pytest with a non-terminal status; asserts the response is
    accepted, then returns nothing.
    """
    response = JobStatusResponse(**make_status(status=status, predictions=None))

    assert response.predictions is None and response.error is None


def test_failed_status_carries_error() -> None:
    """Verify a FAILED status response accepts an error message.

    Called by pytest with no input; asserts the error field, then returns
    nothing.
    """
    response = JobStatusResponse(
        **make_status(status=JobStatus.FAILED, predictions=None, error="Invalid image.")
    )

    assert response.error == "Invalid image."


def test_status_response_rejects_naive_timestamps() -> None:
    """Verify timestamps must carry a time zone, so UTC is never ambiguous.

    Called by pytest with no input; asserts a `ValidationError`, then returns
    nothing.
    """
    with pytest.raises(ValidationError):
        JobStatusResponse(**make_status(created_at=datetime(2026, 12, 22, 10, 15)))


def test_message_round_trips_through_json() -> None:
    """Verify a message survives the JSON encoding used on the queue.

    Called by pytest with no input; asserts the decoded model equals the
    original and defaults to schema version 1, then returns nothing.
    """
    message = JobMessage(**make_message())

    decoded = JobMessage.model_validate_json(message.model_dump_json())

    assert decoded == message
    assert decoded.schema_version == 1


@pytest.mark.parametrize(
    "overrides",
    [
        {"image_ref": "3f2a6c1e-0000-4000-8000-000000000000.png"},
        {"image_ref": f"{JOB_ID}.jpg"},
        {"image_ref": f"../{JOB_ID}.png"},
        {"content_type": "text/plain", "image_ref": f"{JOB_ID}.txt"},
        {"content_type": "IMAGE/PNG"},
        {"schema_version": 2},
        {"submitted_at": datetime(2026, 12, 22, 10, 15)},
        {"image_bytes": "aGVsbG8="},
    ],
)
def test_message_rejects_invalid_contents(overrides: dict) -> None:
    """Verify malformed or mismatched messages fail validation.

    Called by pytest with one invalid field set (wrong job reference, wrong
    extension, unsafe path, unsupported or non-canonical type, unknown version,
    naive time, extra field); asserts a `ValidationError`.
    """
    with pytest.raises(ValidationError):
        JobMessage(**make_message(**overrides))


def test_message_is_immutable() -> None:
    """Verify consumers cannot accidentally modify a received message.

    Called by pytest with no input; asserts assignment raises a
    `ValidationError`, then returns nothing.
    """
    message = JobMessage(**make_message())

    with pytest.raises(ValidationError):
        message.job_id = UUID(int=0)
