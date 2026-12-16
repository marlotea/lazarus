"""The test database: `postgres_test` on the local Supabase server, never the dev database.

    cd backend && uv run python -m tests.testdb     # or: make test-db

drops and recreates it, then applies every migration in order and the seed. conftest.py points
the app at it (TEST_DATABASE_URL overrides the default), so the tests never read or write the
database in backend/.env.
"""

import os
from pathlib import Path

import psycopg
from sqlalchemy.engine import URL, make_url

DEFAULT_URL = "postgresql+psycopg://postgres:postgres@127.0.0.1:54322/postgres_test"
SUPABASE = Path(__file__).resolve().parents[2] / "supabase"


def test_database_url() -> str:
    """TEST_DATABASE_URL, or the default. Refuses a database whose name does not end in
    `_test`, so a typo cannot point the suite at real data."""
    url = os.environ.get("TEST_DATABASE_URL", DEFAULT_URL)
    name = make_url(url).database or ""
    if not name.endswith("_test"):
        raise RuntimeError(f"The test database name must end in _test, got {name!r}")
    return url


def conninfo(url: URL) -> str:
    return url.set(drivername="postgresql").render_as_string(hide_password=False)


def create() -> None:
    url = make_url(test_database_url())
    # template1 is only connected to, never changed; the database is copied from template0.
    with psycopg.connect(conninfo(url.set(database="template1")), autocommit=True) as admin:
        admin.execute(f'drop database if exists "{url.database}" with (force)')
        admin.execute(f'create database "{url.database}" template template0')
    with psycopg.connect(conninfo(url)) as conn:
        for sql in [*sorted((SUPABASE / "migrations").glob("*.sql")), SUPABASE / "seed.sql"]:
            conn.execute(sql.read_text())
            print(f"applied {sql.name}")


if __name__ == "__main__":
    create()
