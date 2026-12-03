"""Shared fixtures. The suite runs on the test database (`make test-db`), never the dev one."""

import os

from tests.testdb import test_database_url

# Before anything imports app.db, whose engine reads DATABASE_URL once.
os.environ["DATABASE_URL"] = test_database_url()
# The suite runs on the fake IBL data whatever backend/.env says (an environment variable wins
# over .env); without it the API and worker tests would skip, not fail.
os.environ["IBL_FAKE"] = "1"

from collections.abc import Iterator  # noqa: E402

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import delete, select  # noqa: E402

from app.db import SessionLocal  # noqa: E402
from app.ibl.catalog_sync import sync_catalog  # noqa: E402
from app.main import app  # noqa: E402
from app.models import Experiment, Model, RunModel  # noqa: E402


@pytest.fixture(scope="session")
def client() -> Iterator[TestClient]:
    with TestClient(app) as c:  # context manager runs the lifespan
        yield c


@pytest.fixture(scope="session")
def fake_catalog() -> None:
    """Upsert the fake IBL catalog (idempotent)."""
    with SessionLocal() as db:
        sync_catalog(db, fake=True)


@pytest.fixture
def new_experiment(client) -> Iterator:
    """Makes experiments; afterwards deletes them and the models no run asks for any more
    (models are cached per workspace, so they outlive an experiment)."""
    ids: list[str] = []

    def make(title: str = "Test experiment") -> str:
        res = client.post("/api/experiments", json={"title": title})
        assert res.status_code == 201, res.text
        ids.append(res.json()["id"])
        return ids[-1]

    yield make
    with SessionLocal() as db:
        db.execute(delete(Experiment).where(Experiment.id.in_(ids)))
        db.execute(delete(Model).where(Model.id.not_in(select(RunModel.model_id))))
        db.commit()
