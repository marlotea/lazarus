"""Shared fixtures. The suite runs on the test database (`make test-db`), never the dev one."""

import os

from tests.testdb import test_database_url

# Before anything imports app.db, whose engine reads DATABASE_URL once.
os.environ["DATABASE_URL"] = test_database_url()

from collections.abc import Iterator  # noqa: E402

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.db import SessionLocal  # noqa: E402
from app.ibl.catalog_sync import sync_catalog  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture(scope="session")
def client() -> Iterator[TestClient]:
    with TestClient(app) as c:  # context manager runs the lifespan
        yield c


@pytest.fixture(scope="session")
def fake_catalog() -> None:
    """Upsert the fake IBL catalog (idempotent)."""
    with SessionLocal() as db:
        sync_catalog(db, fake=True)
