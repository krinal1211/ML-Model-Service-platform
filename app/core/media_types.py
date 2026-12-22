"""Shared image media-type rules used by schemas, services and routes.

Standard-library only, so any layer can import it without pulling in
storage, PyTorch or network clients.
"""

from uuid import UUID

# Supported upload media types and the file extension used for each.
# Kept identical to the synchronous endpoint's SUPPORTED_IMAGE_TYPES
# (a unit test guards against the two lists drifting apart).
IMAGE_EXTENSIONS_BY_MEDIA_TYPE: dict[str, str] = {
    "image/bmp": "bmp",
    "image/gif": "gif",
    "image/jpeg": "jpg",
    "image/png": "png",
    "image/tiff": "tiff",
    "image/webp": "webp",
}


class UnsupportedImageTypeError(ValueError):
    """Raised when a media type has no supported image extension."""


def normalize_media_type(content_type: str | None) -> str:
    """Reduce a Content-Type header value to its lowercase media type.

    Called by `build_image_ref` and the jobs route with a raw value such as
    `"image/PNG; charset=binary"`; returns `"image/png"`, or `""` when empty.
    """
    return (content_type or "").split(";", maxsplit=1)[0].strip().lower()


def build_image_ref(job_id: UUID, content_type: str) -> str:
    """Create the storage reference (`"<job_id>.<ext>"`) for one job's image.

    Called by `LocalImageStorage.save` and `JobMessage` validation with a job ID
    and media type; returns the reference or raises `UnsupportedImageTypeError`
    for media types the platform does not accept.
    """
    media_type = normalize_media_type(content_type)
    extension = IMAGE_EXTENSIONS_BY_MEDIA_TYPE.get(media_type)
    if extension is None:
        raise UnsupportedImageTypeError(f"Unsupported image media type: {media_type!r}")
    return f"{job_id}.{extension}"
