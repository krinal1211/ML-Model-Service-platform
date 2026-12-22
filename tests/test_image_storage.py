"""Unit tests for local job-image storage (no Redis or RabbitMQ needed)."""

from pathlib import Path
from uuid import UUID, uuid4

import pytest

from app.api.routes.prediction import SUPPORTED_IMAGE_TYPES
from app.core.config import PROJECT_ROOT, resolve_project_path
from app.core.media_types import (
    IMAGE_EXTENSIONS_BY_MEDIA_TYPE,
    UnsupportedImageTypeError,
    build_image_ref,
)
import app.services.image_storage as image_storage_module
from app.services.image_storage import (
    ImageNotFoundError,
    ImageStorageError,
    InvalidImageRefError,
    LocalImageStorage,
    validate_image_ref,
)

JOB_ID = UUID("3f2a6c1e-8b4d-4f0a-9c2e-1d5b7a9e0f11")
IMAGE_BYTES = b"\x89PNG\r\n\x1a\n fake image body"


def test_save_then_read_round_trips_bytes(tmp_path: Path) -> None:
    """Verify a saved image is stored under its reference and read back intact.

    Called by pytest with a temporary folder; asserts the returned reference,
    the file location and the bytes, then returns nothing.
    """
    storage = LocalImageStorage(tmp_path)

    image_ref = storage.save(JOB_ID, "image/png", IMAGE_BYTES)

    assert image_ref == f"{JOB_ID}.png"
    assert (tmp_path / image_ref).read_bytes() == IMAGE_BYTES
    assert storage.read(image_ref) == IMAGE_BYTES


def test_save_creates_missing_folder_and_leaves_no_temp_files(tmp_path: Path) -> None:
    """Verify `save` creates the storage folder and cleans up its temp file.

    Called by pytest with a temporary folder; asserts the folder holds only the
    final image, then returns nothing.
    """
    root = tmp_path / "data" / "images"
    storage = LocalImageStorage(root)

    image_ref = storage.save(JOB_ID, "image/png", IMAGE_BYTES)

    assert [path.name for path in root.iterdir()] == [image_ref]


@pytest.mark.parametrize(
    ("content_type", "extension"),
    [("image/jpeg", "jpg"), ("IMAGE/PNG; charset=binary", "png"), ("image/webp", "webp")],
)
def test_build_image_ref_normalizes_media_type(content_type: str, extension: str) -> None:
    """Verify media-type parameters and casing do not change the extension.

    Called by pytest with a raw media type and expected extension; asserts the
    built reference, then returns nothing.
    """
    assert build_image_ref(JOB_ID, content_type) == f"{JOB_ID}.{extension}"


def test_unsupported_media_type_is_rejected_without_writing(tmp_path: Path) -> None:
    """Verify unsupported uploads raise before anything is written.

    Called by pytest with a temporary folder; asserts the error and an empty
    folder, then returns nothing.
    """
    storage = LocalImageStorage(tmp_path)

    with pytest.raises(UnsupportedImageTypeError):
        storage.save(JOB_ID, "text/plain", IMAGE_BYTES)

    assert list(tmp_path.iterdir()) == []


def test_empty_image_data_is_rejected(tmp_path: Path) -> None:
    """Verify an empty upload cannot be stored as a job image.

    Called by pytest with a temporary folder; asserts `ValueError` and no file,
    then returns nothing.
    """
    storage = LocalImageStorage(tmp_path)

    with pytest.raises(ValueError, match="must not be empty"):
        storage.save(JOB_ID, "image/png", b"")

    assert list(tmp_path.iterdir()) == []


def test_failed_rename_leaves_no_partial_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify a write failure is reported and removes the temporary file.

    Called by pytest with a temporary folder and monkeypatch; simulates a
    failing rename and asserts `ImageStorageError` and an empty folder.
    """
    def fail_replace(*_args, **_kwargs) -> None:
        """Simulate a disk error during the final rename.

        Called by `LocalImageStorage.save` in place of `os.replace`; raises
        `OSError` to exercise cleanup.
        """
        raise OSError("disk full")

    monkeypatch.setattr(image_storage_module.os, "replace", fail_replace)
    storage = LocalImageStorage(tmp_path)

    with pytest.raises(ImageStorageError, match="Could not save"):
        storage.save(JOB_ID, "image/png", IMAGE_BYTES)

    assert list(tmp_path.iterdir()) == []


def test_read_missing_image_raises_not_found(tmp_path: Path) -> None:
    """Verify reading a valid but absent reference raises `ImageNotFoundError`.

    Called by pytest with a temporary folder; asserts the error type the worker
    treats as a permanent failure, then returns nothing.
    """
    storage = LocalImageStorage(tmp_path)

    with pytest.raises(ImageNotFoundError):
        storage.read(f"{uuid4()}.png")


def test_delete_is_idempotent(tmp_path: Path) -> None:
    """Verify deleting twice is safe, as needed for duplicate deliveries.

    Called by pytest with a temporary folder; asserts True then False and that
    the file is gone, then returns nothing.
    """
    storage = LocalImageStorage(tmp_path)
    image_ref = storage.save(JOB_ID, "image/png", IMAGE_BYTES)

    assert storage.delete(image_ref) is True
    assert storage.delete(image_ref) is False
    assert not (tmp_path / image_ref).exists()


@pytest.mark.parametrize(
    "bad_ref",
    [
        "../secret.png",
        f"../{JOB_ID}.png",
        f"sub/{JOB_ID}.png",
        f"C:/{JOB_ID}.png",
        f"{str(JOB_ID).upper()}.png",
        f"{JOB_ID.hex}.png",
        f"{JOB_ID}.exe",
        f"{JOB_ID}",
        ".tmp-abc.part",
        "",
    ],
)
def test_unsafe_or_malformed_refs_are_rejected(tmp_path: Path, bad_ref: str) -> None:
    """Verify read and delete refuse references outside the `<uuid>.<ext>` form.

    Called by pytest with a temporary folder and one bad reference; asserts
    `InvalidImageRefError` from validation, read and delete.
    """
    storage = LocalImageStorage(tmp_path)

    with pytest.raises(InvalidImageRefError):
        validate_image_ref(bad_ref)
    with pytest.raises(InvalidImageRefError):
        storage.read(bad_ref)
    with pytest.raises(InvalidImageRefError):
        storage.delete(bad_ref)


def test_supported_types_match_synchronous_endpoint() -> None:
    """Verify async jobs accept exactly the media types `/v1/predict` accepts.

    Called by pytest with no input; asserts the two sets are equal so they
    cannot drift apart, then returns nothing.
    """
    assert set(IMAGE_EXTENSIONS_BY_MEDIA_TYPE) == SUPPORTED_IMAGE_TYPES


def test_relative_storage_path_resolves_from_project_root(tmp_path: Path) -> None:
    """Verify configured paths do not depend on the current working directory.

    Called by pytest with a temporary folder; asserts relative paths anchor at
    the project root and absolute paths are unchanged, then returns nothing.
    """
    assert resolve_project_path("data/images") == PROJECT_ROOT / "data" / "images"
    assert resolve_project_path(str(tmp_path)) == tmp_path
