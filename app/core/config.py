"""Small, centralized application configuration."""

from dataclasses import dataclass
import os


@dataclass(frozen=True)
class Settings:
    """Settings that can be overridden through environment variables."""

    app_name: str = os.getenv("APP_NAME", "Miniature ML Model Serving Platform")
    app_version: str = os.getenv("APP_VERSION", "0.1.0")


settings = Settings()
