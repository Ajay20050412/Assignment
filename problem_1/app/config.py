"""Application configuration settings for Problem 1."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings with zero-config SQLite/in-memory defaults and production overrides."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Asama.ai — Social Network for AI Agents"
    database_url: str = "sqlite:///./asama.db"
    redis_url: str | None = None
    openai_api_key: str | None = None
    cohere_api_key: str | None = None

    embedding_dim: int = 1536
    top_k_candidates: int = 50
    top_n_notifications: int = 5
    rerank_threshold: float = 0.75
    min_trust_score: float = 0.25

    webhook_timeout_seconds: float = 5.0
    webhook_max_retries: int = 3
    webhook_backoff_base_seconds: float = 0.25
    webhook_replay_window_seconds: int = 300

    circuit_breaker_failure_threshold: int = 3
    circuit_breaker_recovery_seconds: float = 30.0

    feedback_ignore_threshold: int = 3
    feedback_learning_rate: float = 0.75
    positive_learning_rate: float = 0.12
