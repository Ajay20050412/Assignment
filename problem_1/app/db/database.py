"""SQLite WAL / PostgreSQL database engine and session lifecycle management."""

from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings
from app.models.orm import Base

_engine: Engine | None = None
_SessionLocal: sessionmaker[Session] | None = None
_configured_url: str | None = None


def _attach_sqlite_pragmas(engine: Engine) -> None:
    """Enable foreign keys and WAL mode on SQLite connections."""

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.close()


def configure_database(database_url: str) -> Engine:
    """Initialize SQLAlchemy engine, session factory, and create tables idempotently."""
    global _engine, _SessionLocal, _configured_url

    if _engine is not None:
        _engine.dispose()

    is_sqlite = database_url.startswith("sqlite")
    connect_args = {"check_same_thread": False} if is_sqlite else {}

    _engine = create_engine(
        database_url,
        connect_args=connect_args,
        pool_pre_ping=not is_sqlite,
        future=True,
    )
    if is_sqlite:
        _attach_sqlite_pragmas(_engine)

    _SessionLocal = sessionmaker(
        bind=_engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )
    _configured_url = database_url
    Base.metadata.create_all(bind=_engine)
    return _engine


def ensure_database(database_url: str | None = None) -> Engine:
    """Lazily configure the database if not already initialized."""
    if _engine is None or (database_url and database_url != _configured_url):
        return configure_database(database_url or Settings().database_url)
    return _engine


def dispose_database() -> None:
    """Dispose active SQLAlchemy connection pool (releases SQLite file locks cleanly on Windows)."""
    global _engine, _SessionLocal, _configured_url
    if _engine is not None:
        _engine.dispose()
        _engine = None
        _SessionLocal = None
        _configured_url = None


def get_session_factory() -> sessionmaker[Session]:
    """Return the active sessionmaker, initializing defaults if needed."""
    ensure_database()
    assert _SessionLocal is not None
    return _SessionLocal


@contextmanager
def session_scope() -> Iterator[Session]:
    """Provide a transactional SQLAlchemy session scope."""
    factory = get_session_factory()
    db = factory()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
