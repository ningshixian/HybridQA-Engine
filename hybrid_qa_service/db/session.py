from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from sqlalchemy import Engine, create_engine, inspect, text
from sqlalchemy.orm import Session, sessionmaker

from hybrid_qa_service.core.config import Settings, get_settings


def create_postgres_engine(settings: Settings | None = None) -> Engine:
    resolved = settings or get_settings()
    url = resolved.resolved_postgres_url
    for prefix in ("sqlite+pysqlite:///", "sqlite:///"):
        if url.startswith(prefix):
            db_path = url[len(prefix) :]
            if db_path != ":memory:":
                Path(db_path).parent.mkdir(parents=True, exist_ok=True)
            break
    return create_engine(url, future=True)


def create_mysql_engine(settings: Settings | None = None) -> Engine:
    resolved = settings or get_settings()
    return create_engine(resolved.mysql.url, future=True)


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False, future=True)


@lru_cache(maxsize=1)
def get_postgres_engine() -> Engine:
    return create_postgres_engine(get_settings())


@lru_cache(maxsize=1)
def get_mysql_engine() -> Engine:
    return create_mysql_engine(get_settings())


@lru_cache(maxsize=1)
def get_session_factory() -> sessionmaker[Session]:
    return create_session_factory(get_postgres_engine())


@contextmanager
def session_scope(session_factory: sessionmaker[Session] | None = None) -> Iterator[Session]:
    """Provide a transactional SQLAlchemy session with commit/rollback/close lifecycle."""
    factory = session_factory or get_session_factory()
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def ensure_audit_routing_columns(engine: Engine) -> None:
    """Backfill Phase 2 routing audit columns on pre-existing local SQLite/SQL tables."""
    inspector = inspect(engine)
    if "query_audit_logs" not in inspector.get_table_names():
        return
    existing = {col["name"] for col in inspector.get_columns("query_audit_logs")}
    missing_ddls = {
        "route_name": "ALTER TABLE query_audit_logs ADD COLUMN route_name VARCHAR(64)",
        "calibrated_prob": "ALTER TABLE query_audit_logs ADD COLUMN calibrated_prob FLOAT",
        "router_tier": "ALTER TABLE query_audit_logs ADD COLUMN router_tier VARCHAR(32)",
    }
    to_run = [ddl for col, ddl in missing_ddls.items() if col not in existing]
    if not to_run:
        return
    with engine.begin() as conn:
        for ddl in to_run:
            conn.execute(text(ddl))


def reset_db_caches() -> None:
    get_session_factory.cache_clear()
    get_postgres_engine.cache_clear()
    get_mysql_engine.cache_clear()
