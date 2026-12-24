"""Image error types shared by the API, workers and the scheduler (M4.5a).

Standard-library only, so torch-free processes (such as the job processor
used by the scheduler) can catch these errors without importing PIL, PyTorch
or torchvision. `app.services.image_preprocessing` re-exports the same class,
so existing imports from there keep working.
"""


class InvalidImageError(ValueError):
    """Raised when input is not a decodable image."""
