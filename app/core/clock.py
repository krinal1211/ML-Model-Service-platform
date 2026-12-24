"""Shared wall-clock helper (M4.5a).

Standard-library only, so any layer can import it without pulling in PIL,
PyTorch or network clients. `app.services.job_service` re-exports
`utc_now`, so existing imports from there keep working.
"""

from datetime import datetime, timezone


def utc_now() -> datetime:
    """Return the current time as a timezone-aware UTC datetime.

    Called by `JobService` and `JobProcessor` (their default clock) with no
    input.
    """
    return datetime.now(timezone.utc)
