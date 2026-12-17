"""Schemas for the health API."""

from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Response returned when the API process is healthy."""

    status: Literal["ok"]
