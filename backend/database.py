import os
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy.orm import DeclarativeBase

def normalize_database_url(url: str) -> str:
    """Return a SQLAlchemy async URL.

    Render, Heroku, and some Docker secrets hand out ``postgres://`` or
    ``postgresql://``; the async engine needs the explicit ``+asyncpg``
    driver or it raises "The asyncio extension requires an async driver".
    """
    if url.startswith("postgres://"):
        return "postgresql+asyncpg://" + url[len("postgres://") :]
    if url.startswith("postgresql://"):
        return "postgresql+asyncpg://" + url[len("postgresql://") :]
    return url


DATABASE_URL = normalize_database_url(
    os.environ.get(
        "DATABASE_URL",
        "postgresql+asyncpg://isl_user:isl_password@localhost:5433/isl_avatar",
    )
)

engine = create_async_engine(DATABASE_URL, echo=False, pool_size=5, max_overflow=5, pool_pre_ping=True, pool_timeout=5,
    connect_args={"timeout": 5, "command_timeout": 15})
AsyncSessionLocal = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


async def get_db():
    async with AsyncSessionLocal() as session:
        try:
            yield session
        finally:
            await session.close()
