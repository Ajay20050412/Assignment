"""Configuration settings for the Local Linux Hardware Q&A Assistant."""

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings prioritizing private offline execution via Ollama."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    offline_only: bool = True
    llm_provider: Literal["ollama", "openai", "anthropic", "deterministic"] = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"

    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-3-5-haiku-latest"

    privilege_mode: Literal["auto", "sudo", "daemon", "unprivileged"] = "auto"
    daemon_socket_path: str = "/run/hw-assistant/daemon.sock"
    command_timeout_seconds: float = 10.0
    max_tool_iterations: int = 4
