"""Migration 0002 turns each experiment's selection into a comparison and re-keys splits, run
snapshots and outputs to it. It is applied here to a scratch database (created and dropped on
the local server), and its effect is checked on the local database itself."""

import json
import uuid
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest
from psycopg.rows import dict_row
from sqlalchemy import text
from sqlalchemy.engine import make_url

from app.db import SessionLocal
from app.settings import get_settings

MIGRATIONS = Path(__file__).resolve().parents[2] / "supabase" / "migrations"


def conninfo(dbname: str | None = None) -> str:
    url = make_url(get_settings().database_url).set(drivername="postgresql")
    return url.set(database=dbname or url.database).render_as_string(hide_password=False)


@pytest.fixture
def scratch() -> Iterator[psycopg.Connection]:
    """An empty database with 0001 applied."""
    name = f"migration_test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(conninfo(), autocommit=True) as admin:
        admin.execute(f'create database "{name}"')
        try:
            with psycopg.connect(conninfo(name), autocommit=True, row_factory=dict_row) as conn:
                conn.execute((MIGRATIONS / "0001_init.sql").read_text())
                yield conn
        finally:
            admin.execute(f'drop database "{name}" with (force)')


def ids(n):
    return [uuid.uuid4() for _ in range(n)]


def test_0002_converts_selections_splits_runs_and_outputs(scratch):
    db = scratch
    e1, e2 = ids(2)
    ws = db.execute("insert into workspaces (name) values ('w') returning id").fetchone()["id"]
    db.execute(
        "insert into ibl_sessions (eid, subject, lab, session_date) values"
        " (%s, 'M1', 'lab', '2026-01-01'), (%s, 'M2', 'lab', '2026-01-02')",
        (e1, e2),
    )
    db.execute(
        "insert into ibl_session_regions (eid, region, n_good_units, pids) values"
        " (%s, 'CA1', 10, '{}'), (%s, 'DG', 5, '{}'), (%s, 'CA1', 7, '{}')",
        (e1, e1, e2),
    )
    # X has a selection, Y nothing, Z only a split left behind by a removed item.
    x, y, z = ids(3)
    for exp, title in ((x, "X"), (y, "Y"), (z, "Z")):
        db.execute(
            "insert into experiments (id, workspace_id, title) values (%s, %s, %s)",
            (exp, ws, title),
        )
    for eid, region in ((e1, "CA1"), (e1, "DG"), (e2, "CA1")):
        db.execute(
            "insert into experiment_items (experiment_id, eid, region) values (%s, %s, %s)",
            (x, eid, region),
        )
    x1_old, x1, x2, z2 = ids(4)
    for split, exp, eid, superseded in (
        (x1_old, x, e1, True),
        (x1, x, e1, False),
        (x2, x, e2, False),
        (z2, z, e2, False),
    ):
        db.execute(
            "insert into trial_splits (id, experiment_id, eid, seed, group_a, group_b,"
            " superseded_at) values (%s, %s, %s, 1, '{0}', '{1}',"
            " case when %s then now() end)",
            (split, exp, eid, superseded),
        )

    def add_run(exp, items, status, total):
        inputs = [{"eid": str(e), "region": r, "split_id": str(s)} for e, r, s in items]
        return db.execute(
            "insert into runs (workspace_id, experiment_id, name, mode, params, preprocess,"
            " inputs, status, progress) values (%s, %s, 'time-01', 'time', '{}', '{}',"
            " %s::jsonb, %s, %s::jsonb) returning id",
            (ws, exp, json.dumps(inputs), status, json.dumps({"done": 0, "total": total})),
        ).fetchone()["id"]

    # r1 ran before the reshuffle of e1, so it used the superseded split.
    r1 = add_run(x, [(e1, "CA1", x1_old), (e1, "DG", x1_old), (e2, "CA1", x2)], "succeeded", 6)
    r2 = add_run(z, [(e2, "CA1", z2)], "queued", 2)
    for eid, region in ((e1, "CA1"), (e1, "DG"), (e2, "CA1")):
        for group in "AB":
            db.execute(
                "insert into run_outputs (run_id, eid, region, split_group) values"
                " (%s, %s, %s, %s)",
                (r1, eid, region, group),
            )

    db.execute((MIGRATIONS / "0002_comparisons.sql").read_text())

    comps = {
        c["experiment_id"]: c
        for c in db.execute("select id, experiment_id, name, kind from comparisons").fetchall()
    }
    assert set(comps) == {x, z}
    assert {(c["name"], c["kind"]) for c in comps.values()} == {("Comparison 1", "split")}
    cx, cz = comps[x]["id"], comps[z]["id"]

    members = db.execute(
        "select comparison_id, split_group, eid, region, split_id from comparison_members"
    ).fetchall()
    current = ((e1, "CA1", x1), (e1, "DG", x1), (e2, "CA1", x2))
    assert sorted((m["eid"], m["region"], m["split_group"], m["split_id"]) for m in members) == (
        sorted((e, r, g, s) for e, r, s in current for g in "AB")
    )
    assert {m["comparison_id"] for m in members} == {cx}

    splits = db.execute("select id, comparison_id from trial_splits").fetchall()
    assert {s["id"]: s["comparison_id"] for s in splits} == {
        x1_old: cx,
        x1: cx,
        x2: cx,
        z2: cz,
    }

    runs = {r["id"]: r for r in db.execute("select id, inputs, progress from runs").fetchall()}
    used = ((e1, "CA1", x1_old), (e1, "DG", x1_old), (e2, "CA1", x2))
    assert runs[r1]["inputs"] == [
        {
            "comparison_id": str(cx),
            "comparison_name": "Comparison 1",
            "split_group": g,
            "eid": str(e),
            "region": r,
            "split_id": str(s),
        }
        for e, r, s in used
        for g in "AB"
    ]
    assert [i["comparison_id"] for i in runs[r2]["inputs"]] == [str(cz), str(cz)]
    for r in runs.values():
        assert r["progress"]["total"] == len(r["inputs"])

    outputs = db.execute("select comparison_id from run_outputs").fetchall()
    assert [o["comparison_id"] for o in outputs] == [cx] * 6

    legacy = db.execute(
        "select to_regclass('experiment_items') as items, count(*) as cols"
        " from information_schema.columns where table_name = 'trial_splits'"
        " and column_name in ('experiment_id', 'superseded_at')"
    ).fetchone()
    assert legacy == {"items": None, "cols": 0}


def test_local_database_snapshots_name_their_comparison():
    """Every run snapshot entry has the 0002 shape, and every output matches one entry."""
    with SessionLocal() as db:
        assert db.scalar(text("select to_regclass('public.experiment_items')")) is None
        bad_entries = db.scalar(
            text(
                "select count(*) from runs r, jsonb_array_elements(r.inputs) x"
                " where x->>'comparison_id' is null or x->>'comparison_name' is null"
                " or coalesce(x->>'split_group', '') not in ('A', 'B')"
            )
        )
        unmatched_outputs = db.scalar(
            text(
                "select count(*) from run_outputs o where not exists ("
                " select 1 from runs r, jsonb_array_elements(r.inputs) x"
                " where r.id = o.run_id and x->>'comparison_id' = o.comparison_id::text"
                " and x->>'eid' = o.eid::text and x->>'region' = o.region"
                " and x->>'split_group' = o.split_group)"
            )
        )
    assert (bad_entries, unmatched_outputs) == (0, 0)
