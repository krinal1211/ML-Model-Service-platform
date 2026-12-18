"""Health-check endpoint."""

from fastapi import APIRouter

from app.schemas.health import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def read_health() -> HealthResponse:
    """Report that the HTTP application can respond.

    Called by FastAPI for `GET /health` with no input; returns the health response to the client.
    """
    return HealthResponse(status="ok")
