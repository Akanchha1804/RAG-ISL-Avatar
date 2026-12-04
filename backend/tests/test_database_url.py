"""Database URL normalisation for managed Postgres providers."""

from database import normalize_database_url


def test_postgres_scheme_gets_async_driver():
    assert (
        normalize_database_url("postgres://u:p@host:5432/db")
        == "postgresql+asyncpg://u:p@host:5432/db"
    )
    assert (
        normalize_database_url("postgresql://u:p@host:5432/db")
        == "postgresql+asyncpg://u:p@host:5432/db"
    )


def test_explicit_driver_is_left_alone():
    url = "postgresql+asyncpg://u:p@host:5432/db"
    assert normalize_database_url(url) == url
    assert normalize_database_url("sqlite+aiosqlite:///tmp/test.db") == (
        "sqlite+aiosqlite:///tmp/test.db"
    )
