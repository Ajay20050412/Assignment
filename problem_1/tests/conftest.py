from pathlib import Path

import pytest

from app.config import Settings
from app.db.database import configure_database
from app.main import create_app
from app.runtime import reset_runtime


@pytest.fixture()
def test_env(tmp_path: Path):
    """Provide an isolated SQLite database and fresh PlatformRuntime per test."""
    db_file = tmp_path / "test_asama.db"
    db_url = f"sqlite:///{db_file}"
    configure_database(db_url)
    settings = Settings(
        database_url=db_url,
        webhook_backoff_base_seconds=0.01,
        webhook_max_retries=3,
        circuit_breaker_failure_threshold=2,
        circuit_breaker_recovery_seconds=0.2,
        feedback_ignore_threshold=3,
    )
    runtime = reset_runtime(settings)
    app = create_app()
    return app, runtime, settings
