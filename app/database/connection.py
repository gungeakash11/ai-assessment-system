"""
connection.py
-------------
Async SQLAlchemy engine and session factory for PostgreSQL + pgvector.

The DATABASE_URL is loaded exclusively from the .env file via python-dotenv.
There is no hardcoded fallback URL — the application will raise a clear error
if the DATABASE_URL environment variable is not configured.

Usage:
    The `get_db` async generator is injected into FastAPI route handlers
    via Depends(get_db), providing a scoped AsyncSession per request.
"""

import os
import logging
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise EnvironmentError(
        "DATABASE_URL environment variable is not set. "
        "Copy .env.example to .env and configure your database connection string."
    )

# echo=False in production reduces log noise; set to True only for debugging SQL queries
engine = create_async_engine(DATABASE_URL, echo=False)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


async def get_db():
    """
    FastAPI dependency that yields a scoped async database session.
    The session is automatically closed when the request finishes.
    """
    async with AsyncSessionLocal() as session:
        yield session
