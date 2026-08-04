"""Database connection utilities for AltScore."""

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from contextlib import contextmanager

import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent.parent.parent))
from config.settings import DATABASE_URL
from src.utils.logger import get_logger

log = get_logger(__name__)


def get_engine(echo: bool = False):
    """Create a SQLAlchemy engine connected to PostgreSQL.
    
    Args:
        echo: If True, log all SQL statements.
        
    Returns:
        SQLAlchemy Engine instance.
    """
    engine = create_engine(DATABASE_URL, echo=echo, pool_pre_ping=True)
    log.info(f"Database engine created for: {DATABASE_URL.split('@')[-1]}")
    return engine


@contextmanager
def get_session():
    """Context manager for database sessions with automatic commit/rollback.
    
    Yields:
        SQLAlchemy Session instance.
    """
    engine = get_engine()
    Session = sessionmaker(bind=engine)
    session = Session()
    try:
        yield session
        session.commit()
    except Exception as e:
        session.rollback()
        log.error(f"Database session error: {e}")
        raise
    finally:
        session.close()


def test_connection() -> bool:
    """Test the database connection.
    
    Returns:
        True if connection is successful, False otherwise.
    """
    try:
        engine = get_engine()
        with engine.connect() as conn:
            result = conn.execute(text("SELECT 1"))
            result.fetchone()
        log.info("Database connection test: SUCCESS ✅")
        return True
    except Exception as e:
        log.error(f"Database connection test: FAILED ❌ — {e}")
        return False


def create_schema(schema_name: str = "raw") -> None:
    """Create a database schema if it doesn't exist.
    
    Args:
        schema_name: Name of the schema to create.
    """
    engine = get_engine()
    with engine.connect() as conn:
        conn.execute(text(f"CREATE SCHEMA IF NOT EXISTS {schema_name}"))
        conn.commit()
    log.info(f"Schema '{schema_name}' ensured.")


if __name__ == "__main__":
    test_connection()
