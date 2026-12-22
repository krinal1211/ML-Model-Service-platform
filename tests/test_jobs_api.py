"""API tests for `POST /v1/jobs` and `GET /v1/jobs/{job_id}` using in-memory fakes."""

import json
from pathlib import Path
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
import pytest

import app.main as main_module
from app.services.job_queue import JobPublishFailedError, JobPublishUncertainError
from app.services.image_storage import LocalImageStorage
from app.services.job_service import JobService
from app.services.job_store import JobStoreError
from job_fakes import FakeJobStore, FakePublisher, make_png_bytes

UPLOAD_LIMIT = 2048


@pytest.fixture
def jobs_context(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Start the app with a fake job service and no real model.

    Called by pytest with monkeypatch and a temporary folder; yields the test
    client, fake store, fake publisher and storage folder, and closes the app
    (running lifespan shutdown) afterwards.
    """
    store = FakeJobStore()
    publisher = FakePublisher()
    service = JobService(
        storage=LocalImageStorage(tmp_path),
        store=store,
        publisher=publisher,
        max_upload_bytes=UPLOAD_LIMIT,
    )
    monkeypatch.setattr(main_module, "create_inference_service", lambda: object())
    monkeypatch.setattr(main_module, "create_job_service", lambda: service)
    with TestClient(main_module.app) as client:
        yield client, store, publisher, tmp_path
    assert store.closed and publisher.closed


def post_image(client: TestClient, body: bytes, content_type: str = "image/png"):
    """Send one multipart upload to `POST /v1/jobs`.

    Called by tests with the client, file bytes and declared type; returns the
    HTTP response.
    """
    return client.post("/v1/jobs", files={"file": ("upload", body, content_type)})


def test_valid_upload_returns_202_with_job_id_and_location(jobs_context) -> None:
    """Verify a valid image is accepted, queued once and stored.

    Called by pytest with the jobs fixture; asserts status 202, body, Location
    header, one published message and one stored file.
    """
    client, store, publisher, storage_dir = jobs_context

    response = post_image(client, make_png_bytes())

    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "QUEUED"
    assert body["status_url"] == f"/v1/jobs/{body['job_id']}"
    assert response.headers["location"] == body["status_url"]
    assert [str(message.job_id) for message in publisher.attempts] == [body["job_id"]]
    assert len(store.records) == 1
    assert [path.name for path in storage_dir.iterdir()] == [f"{body['job_id']}.png"]


def test_each_submission_gets_a_new_job_id(jobs_context) -> None:
    """Verify two uploads of the same image become two distinct jobs.

    Called by pytest with the jobs fixture; asserts different job IDs.
    """
    client, _store, _publisher, _storage_dir = jobs_context

    first = post_image(client, make_png_bytes()).json()["job_id"]
    second = post_image(client, make_png_bytes()).json()["job_id"]

    assert first != second


def test_unsupported_media_type_returns_415(jobs_context) -> None:
    """Verify non-image uploads are rejected before reaching the service.

    Called by pytest with the jobs fixture; asserts 415 and no publish.
    """
    client, _store, publisher, _storage_dir = jobs_context

    response = post_image(client, b"hello", "text/plain")

    assert response.status_code == 415 and publisher.attempts == []


def test_oversized_upload_returns_413(jobs_context) -> None:
    """Verify uploads above the limit are rejected without storing anything.

    Called by pytest with the jobs fixture; asserts 413, no publish, no file.
    """
    client, _store, publisher, storage_dir = jobs_context

    response = post_image(client, b"\0" * (UPLOAD_LIMIT + 1))

    assert response.status_code == 413
    assert publisher.attempts == [] and list(storage_dir.iterdir()) == []


@pytest.mark.parametrize("body", [b"", b"not a decodable image"])
def test_empty_or_invalid_image_returns_400(jobs_context, body: bytes) -> None:
    """Verify empty or corrupt image content is rejected with 400.

    Called by pytest with the jobs fixture and a bad body; asserts 400 and no
    queued job.
    """
    client, _store, publisher, _storage_dir = jobs_context

    response = post_image(client, body)

    assert response.status_code == 400 and publisher.attempts == []


def test_redis_unavailable_returns_503(jobs_context) -> None:
    """Verify a Redis failure maps to a retryable 503 with a generic message.

    Called by pytest with the jobs fixture; asserts 503 and the public detail.
    """
    client, store, _publisher, _storage_dir = jobs_context
    store.fail_create = JobStoreError("redis down")

    response = post_image(client, make_png_bytes())

    assert response.status_code == 503
    assert response.json() == {"detail": "Job service is temporarily unavailable. Please retry."}


def test_queue_unavailable_returns_503(jobs_context) -> None:
    """Verify a definite publish failure maps to a retryable 503.

    Called by pytest with the jobs fixture; asserts 503 and that the image
    was cleaned up.
    """
    client, _store, publisher, storage_dir = jobs_context
    publisher.outcomes = [JobPublishFailedError("broker down")]

    response = post_image(client, make_png_bytes())

    assert response.status_code == 503 and list(storage_dir.iterdir()) == []


def test_uncertain_queue_state_returns_503_with_job_id(jobs_context) -> None:
    """Verify an unknown queue outcome returns the job ID so the client can check it.

    Called by pytest with the jobs fixture; asserts 503, the job ID in the
    detail, and that the image was kept.
    """
    client, _store, publisher, storage_dir = jobs_context
    publisher.outcomes = [JobPublishUncertainError("no confirm"), JobPublishUncertainError("again")]

    response = post_image(client, make_png_bytes())

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["job_id"] == str(publisher.attempts[0].job_id)
    assert [path.name for path in storage_dir.iterdir()] == [f"{detail['job_id']}.png"]


def test_missing_job_service_returns_503(jobs_context) -> None:
    """Verify the route reports 503 when no job service is in app state.

    Called by pytest with the jobs fixture; temporarily clears the service and
    asserts 503.
    """
    client, _store, _publisher, _storage_dir = jobs_context
    service = client.app.state.job_service
    client.app.state.job_service = None
    try:
        response = post_image(client, make_png_bytes())
    finally:
        client.app.state.job_service = service

    assert response.status_code == 503


def test_health_still_ok_with_jobs_wired(jobs_context) -> None:
    """Verify the existing health endpoint is unaffected by the jobs router.

    Called by pytest with the jobs fixture; asserts 200 and `{"status": "ok"}`.
    """
    client, _store, _publisher, _storage_dir = jobs_context

    response = client.get("/health")

    assert response.status_code == 200 and response.json() == {"status": "ok"}


# --- GET /v1/jobs/{job_id} ---------------------------------------------------

STATUS_FIELDS = {"job_id", "status", "created_at", "updated_at", "predictions", "error"}
KNOWN_JOB_ID = UUID("3f2a6c1e-8b4d-4f0a-9c2e-1d5b7a9e0f11")
CREATED_AT = "2026-12-22T10:15:00+00:00"
UPDATED_AT = "2026-12-22T10:15:02+00:00"
PREDICTIONS = [{"label": "tabby", "score": 0.62}, {"label": "tiger cat", "score": 0.18}]


def put_hash(store, status: str, **extra: str) -> None:
    """Place a Redis-style job hash for `KNOWN_JOB_ID` in the fake store.

    Called by status tests with the status and any extra fields (result,
    error, lease fields...); mirrors what the API and worker write.
    """
    store.hashes[KNOWN_JOB_ID] = {
        "job_id": str(KNOWN_JOB_ID),
        "status": status,
        "image_ref": f"{KNOWN_JOB_ID}.png",
        "content_type": "image/png",
        "created_at": CREATED_AT,
        "updated_at": UPDATED_AT,
        "attempts": "1",
        **extra,
    }


def get_status(client: TestClient, job_id: object = KNOWN_JOB_ID):
    """Call `GET /v1/jobs/{job_id}`.

    Called by status tests with the client and a job ID (or any path text);
    returns the HTTP response.
    """
    return client.get(f"/v1/jobs/{job_id}")


def test_submitted_job_is_readable_as_queued(jobs_context) -> None:
    """Verify the `status_url` returned by POST now resolves to a QUEUED status.

    Called by pytest with the jobs fixture; asserts 200, the public fields
    only, and no predictions or error.
    """
    client, _store, _publisher, _storage_dir = jobs_context
    status_url = post_image(client, make_png_bytes()).json()["status_url"]

    response = client.get(status_url)

    body = response.json()
    assert response.status_code == 200
    assert set(body) == STATUS_FIELDS
    assert body["status"] == "QUEUED" and body["predictions"] is None and body["error"] is None


def test_processing_job_hides_internal_fields(jobs_context) -> None:
    """Verify a PROCESSING job exposes no lease, attempt or storage details.

    Called by pytest with the jobs fixture; asserts 200, PROCESSING, and only
    the public response fields.
    """
    client, store, _publisher, _storage_dir = jobs_context
    put_hash(store, "PROCESSING", lease_token="secret-token", lease_expires_at="1797920604.5")

    response = get_status(client)

    body = response.json()
    assert response.status_code == 200 and body["status"] == "PROCESSING"
    assert set(body) == STATUS_FIELDS
    assert "secret-token" not in response.text and "image_ref" not in response.text


@pytest.mark.parametrize("status_value", ["QUEUED", "PROCESSING"])
def test_recovery_fields_are_never_exposed(jobs_context, status_value: str) -> None:
    """Verify the internal M3.4 recovery marker fields stay out of the status response.

    Called by pytest per recoverable status with the jobs fixture; asserts
    only the public fields are returned and neither marker value appears.
    """
    client, store, _publisher, _storage_dir = jobs_context
    put_hash(store, status_value, recovered_at="1797920604.123456", recovery_count="2")

    response = get_status(client)

    assert response.status_code == 200 and set(response.json()) == STATUS_FIELDS
    assert "recovered_at" not in response.text and "1797920604.123456" not in response.text
    assert "recovery_count" not in response.text


def test_requeued_job_does_not_expose_last_error(jobs_context) -> None:
    """Verify a job back in QUEUED after a temporary error shows no error.

    Called by pytest with the jobs fixture; asserts `error` is null because
    errors are only reported for FAILED jobs.
    """
    client, store, _publisher, _storage_dir = jobs_context
    put_hash(store, "QUEUED", attempts="2", last_error="InferenceServiceError")

    body = get_status(client).json()

    assert body["status"] == "QUEUED" and body["error"] is None and body["predictions"] is None


def test_completed_job_returns_predictions(jobs_context) -> None:
    """Verify a COMPLETED job returns its stored predictions and no error.

    Called by pytest with the jobs fixture; asserts 200, the predictions,
    timestamps and job ID.
    """
    client, store, _publisher, _storage_dir = jobs_context
    put_hash(store, "COMPLETED", result=json.dumps(PREDICTIONS))

    response = get_status(client)

    body = response.json()
    assert response.status_code == 200
    assert body["status"] == "COMPLETED" and body["predictions"] == PREDICTIONS and body["error"] is None
    assert body["job_id"] == str(KNOWN_JOB_ID)
    assert body["created_at"].startswith("2026-12-22T10:15:00")
    assert body["updated_at"].startswith("2026-12-22T10:15:02")


def test_failed_job_returns_error_without_predictions(jobs_context) -> None:
    """Verify a FAILED job returns its public error and no predictions.

    Called by pytest with the jobs fixture; asserts 200 and the error text.
    """
    client, store, _publisher, _storage_dir = jobs_context
    put_hash(store, "FAILED", error="Uploaded image could not be decoded.")

    body = get_status(client).json()

    assert body["status"] == "FAILED"
    assert body["error"] == "Uploaded image could not be decoded." and body["predictions"] is None


def test_failed_job_without_message_gets_default_error(jobs_context) -> None:
    """Verify a FAILED record missing its message still returns a valid error.

    Called by pytest with the jobs fixture; asserts the default text.
    """
    client, store, _publisher, _storage_dir = jobs_context
    put_hash(store, "FAILED")

    assert get_status(client).json()["error"] == "Job failed."


def test_unknown_or_expired_job_returns_404(jobs_context) -> None:
    """Verify a job ID with no Redis record returns 404.

    Called by pytest with the jobs fixture; asserts 404 and the detail.
    """
    client, _store, _publisher, _storage_dir = jobs_context

    response = get_status(client, uuid4())

    assert response.status_code == 404
    assert "not found" in response.json()["detail"]


@pytest.mark.parametrize("bad_id", ["not-a-uuid", "123", "3f2a6c1e-8b4d-4f0a-9c2e-1d5b7a9e0fzz"])
def test_invalid_uuid_returns_422(jobs_context, bad_id: str) -> None:
    """Verify malformed job IDs are rejected by validation before Redis is used.

    Called by pytest with the jobs fixture and a bad ID; asserts 422 even
    though Redis is configured to fail (proving it was never called).
    """
    client, store, _publisher, _storage_dir = jobs_context
    store.fail_get = JobStoreError("should not be called")

    assert get_status(client, bad_id).status_code == 422


@pytest.mark.parametrize("spelling", [str(KNOWN_JOB_ID).upper(), KNOWN_JOB_ID.hex])
def test_non_canonical_uuid_spelling_finds_the_job(jobs_context, spelling: str) -> None:
    """Verify uppercase or dash-less UUIDs resolve to the same canonical record.

    Called by pytest with the jobs fixture and an alternative spelling;
    asserts 200 and the canonical job ID in the body.
    """
    client, store, _publisher, _storage_dir = jobs_context
    put_hash(store, "QUEUED")

    response = get_status(client, spelling)

    assert response.status_code == 200 and response.json()["job_id"] == str(KNOWN_JOB_ID)


def test_redis_unavailable_returns_503_for_status(jobs_context) -> None:
    """Verify a Redis failure during lookup maps to a retryable 503.

    Called by pytest with the jobs fixture; asserts 503 and the detail.
    """
    client, store, _publisher, _storage_dir = jobs_context
    store.fail_get = JobStoreError("redis down")

    response = get_status(client)

    assert response.status_code == 503
    assert response.json() == {"detail": "Job status is temporarily unavailable. Please retry."}


@pytest.mark.parametrize(
    "fields",
    [
        {"status": "COMPLETED"},  # result missing
        {"status": "COMPLETED", "result": "{not json"},
        {"status": "COMPLETED", "result": "[]"},  # empty predictions violate the schema
        {"status": "UNKNOWN"},
        {"status": "QUEUED", "created_at": "yesterday"},
    ],
)
def test_corrupt_record_returns_500(jobs_context, fields: dict) -> None:
    """Verify a record that cannot form a valid response gives a generic 500.

    Called by pytest with the jobs fixture and corrupt fields; asserts 500
    with a detail that reveals nothing about the record.
    """
    client, store, _publisher, _storage_dir = jobs_context
    put_hash(store, "QUEUED")
    store.hashes[KNOWN_JOB_ID].update(fields)

    response = get_status(client)

    assert response.status_code == 500
    assert response.json() == {"detail": "Job record could not be read."}


def test_status_without_job_service_returns_503(jobs_context) -> None:
    """Verify the status route reports 503 when no job service is in app state.

    Called by pytest with the jobs fixture; temporarily clears the service.
    """
    client, _store, _publisher, _storage_dir = jobs_context
    service = client.app.state.job_service
    client.app.state.job_service = None
    try:
        response = get_status(client)
    finally:
        client.app.state.job_service = service

    assert response.status_code == 503
