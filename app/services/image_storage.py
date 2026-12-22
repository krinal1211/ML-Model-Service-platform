"""Local file storage for job images shared by the API and the worker.

The API saves an upload under a reference such as `<job_id>.png` and puts only
that reference in the RabbitMQ message; the worker uses the same reference to
read the image. References are relative names, never absolute paths, so the
storage folder can move (e.g. to a Docker volume in M4) without code changes.
"""

import os
from pathlib import Path
import re
import tempfile
from uuid import UUID

from app.core.media_types import IMAGE_EXTENSIONS_BY_MEDIA_TYPE, build_image_ref

# A valid reference is exactly "<canonical lowercase UUID>.<known extension>".
# Anything else (slashes, "..", absolute paths, temp files) is rejected, which
# prevents a message from pointing at files outside the storage folder.
_IMAGE_REF_PATTERN = re.compile(
    r"^(?P<job_id>[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})"
    r"\.(?P<extension>[a-z]+)$"
)
_ALLOWED_EXTENSIONS = frozenset(IMAGE_EXTENSIONS_BY_MEDIA_TYPE.values())
_TEMP_PREFIX = ".tmp-"


class ImageStorageError(RuntimeError):
    """Raised when an image cannot be written to or read from storage."""


class ImageNotFoundError(ImageStorageError):
    """Raised when a valid image reference has no stored file."""


class InvalidImageRefError(ValueError):
    """Raised when an image reference is not a safe `<uuid>.<ext>` name."""


def validate_image_ref(image_ref: str) -> str:
    """Check that an image reference is a safe, canonical storage name.

    Called by `LocalImageStorage` before every file access with a reference
    from the API or a queue message; returns it unchanged or raises
    `InvalidImageRefError`.
    """
    match = _IMAGE_REF_PATTERN.fullmatch(image_ref) if isinstance(image_ref, str) else None
    if (
        match is None
        or match["extension"] not in _ALLOWED_EXTENSIONS
        or str(UUID(match["job_id"])) != match["job_id"]
    ):
        raise InvalidImageRefError("Image reference must look like '<uuid>.<extension>'.")
    return image_ref


class LocalImageStorage:
    """Store job images as files in one folder shared by the API and worker."""

    def __init__(self, root: Path | str) -> None:
        """Remember the storage folder without touching the filesystem yet.

        Called by the app/worker factories (or tests with `tmp_path`) with the
        folder path; stores the absolute root used by every operation.
        """
        self.root = Path(root).resolve()

    def save(self, job_id: UUID, content_type: str, data: bytes) -> str:
        """Atomically write an uploaded image and return its reference.

        Called by the job submission service with the job ID, upload media type
        and image bytes. Data goes to a temporary file that is flushed to disk
        and then renamed, so a reader never sees a half-written image. Returns
        the reference to put in Redis and RabbitMQ; raises
        `UnsupportedImageTypeError`, `ValueError` for empty data, or
        `ImageStorageError` when the write fails (no partial file is left).
        """
        image_ref = build_image_ref(job_id, content_type)
        if not data:
            raise ValueError("Image data must not be empty.")

        temp_path: Path | None = None
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                dir=self.root, prefix=_TEMP_PREFIX, suffix=".part", delete=False
            ) as temp_file:
                temp_path = Path(temp_file.name)
                temp_file.write(data)
                temp_file.flush()
                os.fsync(temp_file.fileno())
            os.replace(temp_path, self.root / image_ref)
        except OSError as exc:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
            raise ImageStorageError("Could not save the job image.") from exc
        return image_ref

    def read(self, image_ref: str) -> bytes:
        """Load the bytes of a stored image.

        Called by the worker with the reference from a queue message; returns
        the image bytes for `InferenceService.predict`, or raises
        `InvalidImageRefError`, `ImageNotFoundError` (a permanent job failure)
        or `ImageStorageError` for other read problems.
        """
        path = self._path_for(image_ref)
        try:
            return path.read_bytes()
        except FileNotFoundError as exc:
            raise ImageNotFoundError(f"Stored image {image_ref!r} does not exist.") from exc
        except OSError as exc:
            raise ImageStorageError(f"Could not read stored image {image_ref!r}.") from exc

    def delete(self, image_ref: str) -> bool:
        """Remove a stored image; safe to call more than once.

        Called by the worker after a job reaches a final state, or by the
        submission service when a job could definitely not be queued. Returns
        True if a file was removed and False if it was already gone, so
        duplicate deliveries do not cause errors.
        """
        path = self._path_for(image_ref)
        try:
            path.unlink()
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise ImageStorageError(f"Could not delete stored image {image_ref!r}.") from exc
        return True

    def _path_for(self, image_ref: str) -> Path:
        """Map a validated reference to its file inside the storage folder.

        Called by `read` and `delete` with a reference; returns the file path
        or raises `InvalidImageRefError`, so callers can never escape `root`.
        """
        return self.root / validate_image_ref(image_ref)
