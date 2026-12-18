"""Validated response models for image predictions."""

from pydantic import BaseModel, Field


class PredictionItem(BaseModel):
    """A predicted class and its softmax probability."""

    label: str = Field(min_length=1)
    score: float = Field(ge=0.0, le=1.0)


class PredictionResponse(BaseModel):
    """Top prediction results returned for one uploaded image."""

    predictions: list[PredictionItem] = Field(min_length=1, max_length=5)
