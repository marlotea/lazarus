"""Migrations that convert data, applied to scratch databases (created and dropped on the
local server). 0002 turns each experiment's selection into a comparison; 0003 turns
comparisons into datasets and runs into models keyed like app.data.spec keys them."""

import json
import uuid
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest
from psycopg.rows import dict_row
from sqlalchemy import create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from app.data.spec import ResolvedDataset, model_key
from app.data.store import resolve_experiment
from app.settings import get_settings

MIGRATIONS = Path(__file__).resolve().parents[2] / "supabase" / "migrations"


def conninfo(dbname: str | None = None) -> str:
    url = make_url(get_settings().database_url).set(drivername="postgresql")
    return url.set(database=dbname or url.database).render_as_string(hide_password=False)


@pytest.fixture
def scratch() -> Iterator[psycopg.Connection]:
    """An empty database with 0001 applied; `conn.info.dbname` names it."""
    name = f"migration_test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(conninfo(), autocommit=True) as admin:
        admin.execute(f'create database "{name}"')
        try:
            with psycopg.connect(conninfo(name), autocommit=True, row_factory=dict_row) as conn:
                conn.execute((MIGRATIONS / "0001_init.sql").read_text())
                yield conn
        finally:
            admin.execute(f'drop database "{name}" with (force)')


def migrate(conn: psycopg.Connection, name: str) -> None:
    conn.execute((MIGRATIONS / name).read_text())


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

    migrate(db, "0002_comparisons.sql")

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


TIME_PARAMS = {
    "seed": 0,
    "distance": "cosine",
    "batch_size": 512,
    "temperature": 1.0,
    "time_offsets": 10,
    "learning_rate": 0.0003,
    "max_iterations": 100,
    "output_dimension": 8,
    "model_architecture": "offset10-model",
}
PRE_20 = {
    "align_event": "stimOn_times",
    "bin_size_ms": 20,
    "window_pre_s": 0.5,
    "window_post_s": 1.0,
    "good_units_only": True,
}
PRE_50 = PRE_20 | {"bin_size_ms": 50}


def test_0003_converts_comparisons_to_datasets_and_runs_to_models(scratch):
    db = scratch
    migrate(db, "0002_comparisons.sql")
    e1, e2, p1, p2, p3 = ids(5)
    ws = db.execute("insert into workspaces (name) values ('w') returning id").fetchone()["id"]
    db.execute(
        "insert into ibl_sessions (eid, subject, lab, session_date) values"
        " (%s, 'M1', 'lab', '2026-01-01'), (%s, 'M2', 'lab', '2026-01-02')",
        (e1, e2),
    )
    db.execute(
        "insert into ibl_session_regions (eid, region, n_good_units, pids) values"
        " (%s, 'CA1', 10, %s), (%s, 'DG', 5, %s), (%s, 'CA1', 7, %s)",
        (e1, [p2, p1], e1, [p1], e2, [p3]),
    )
    x, y, z = ids(3)
    for exp, title in ((x, "X"), (y, "Y"), (z, "Z")):
        db.execute(
            "insert into experiments (id, workspace_id, title) values (%s, %s, %s)",
            (exp, ws, title),
        )
    cx, cy = ids(2)
    db.execute(
        "insert into comparisons (id, experiment_id, name, kind) values"
        " (%s, %s, 'Comparison 1', 'split'), (%s, %s, 'Pairs', 'paired')",
        (cx, x, cy, y),
    )
    # x1_old was e1's split before a reshuffle; only run r0 used it.
    x1_old, x1, x2 = ids(3)
    for split, eid, seed, a, b, age in (
        (x1_old, e1, 10, [0, 1, 2], [3, 4, 5], "2 days"),
        (x1, e1, 11, [0, 2, 4], [1, 3, 5], "1 day"),
        (x2, e2, 22, [0, 1], [2, 3], "1 day"),
    ):
        db.execute(
            "insert into trial_splits (id, comparison_id, eid, seed, group_a, group_b, created_at)"
            " values (%s, %s, %s, %s, %s, %s, now() - %s::interval)",
            (split, cx, eid, seed, a, b, age),
        )
    members = [
        (cx, g, e, r, s)
        for e, r, s in ((e1, "CA1", x1), (e1, "DG", x1), (e2, "CA1", x2))
        for g in "AB"
    ] + [(cy, "A", e1, "CA1", None), (cy, "B", e2, "CA1", None)]
    for m in members:
        db.execute(
            "insert into comparison_members (comparison_id, split_group, eid, region, split_id)"
            " values (%s, %s, %s, %s, %s)",
            m,
        )

    def add_run(exp, name, status, pre, entries, age):
        inputs = [
            {
                "comparison_id": str(c),
                "comparison_name": "n",
                "split_group": g,
                "eid": str(e),
                "region": r,
                "split_id": str(s) if s else None,
            }
            for c, g, e, r, s in entries
        ]
        return db.execute(
            "insert into runs (workspace_id, experiment_id, name, mode, params, preprocess, inputs,"
            " status, created_at) values (%s, %s, %s, 'time', %s, %s, %s, %s,"
            " now() - %s::interval) returning id",
            (
                ws,
                exp,
                name,
                json.dumps(TIME_PARAMS),
                json.dumps(pre),
                json.dumps(inputs),
                status,
                age,
            ),
        ).fetchone()["id"]

    current = members[:6]
    r0 = add_run(x, "r0", "succeeded", PRE_20, [(cx, g, e1, "CA1", x1_old) for g in "AB"], "3 h")
    r1 = add_run(x, "r1", "succeeded", PRE_50, current, "2 h")
    r2 = add_run(x, "r2", "queued", PRE_50, current, "1 h")  # same data and config as r1
    r3 = add_run(y, "r3", "queued", PRE_20, members[6:], "1 h")
    for run, entries in ((r0, [(cx, g, e1, "CA1", x1_old) for g in "AB"]), (r1, current)):
        for c, g, e, r, _ in entries:
            path = f"/data/runs/{run}/{c}_{e}_{r}_{g}"
            db.execute(
                "insert into run_outputs (run_id, comparison_id, eid, region, split_group, n_units,"
                " n_samples, final_loss, embedding_path, model_path) values"
                " (%s, %s, %s, %s, %s, 5, 75, 6.5, %s, %s)",
                (run, c, e, r, g, f"{path}/embedding.npy", f"{path}/model.pt"),
            )

    migrate(db, "0003_datasets_models.sql")

    pools = {
        p["experiment_id"]: p
        for p in db.execute(
            "select p.*, (select count(*) from pool_items i"
            " where i.experiment_id = p.experiment_id) as n from pools p"
        ).fetchall()
    }
    assert {e: (p["n"], p["bin_size_ms"]) for e, p in pools.items()} == {
        x: (3, 50),
        y: (2, 20),
        z: (0, 20),
    }
    datasets = {
        d["name"] + "@" + str(d["experiment_id"]): d
        for d in db.execute("select * from datasets").fetchall()
    }
    subset = datasets[f"Comparison 1@{x}"]
    a, b = datasets[f"Comparison 1 · A@{x}"], datasets[f"Comparison 1 · B@{x}"]
    assert subset["op"]["kind"] == "subset" and len(subset["op"]["items"]) == 3
    assert (a["parent_id"], b["parent_id"]) == (subset["id"], subset["id"])
    assert a["split_id"] == b["split_id"] and (a["split_group"], b["split_group"]) == ("A", "B")
    assert a["op"] | {"seed": 0} == {"kind": "split", "by": "trials", "seed": 0, "ratio": 0.5}
    assert a["op"]["seed"] in (11, 22)
    pa, pb = datasets[f"Pairs · A@{y}"], datasets[f"Pairs · B@{y}"]
    assert pa["op"]["items"] == [{"eid": str(e1), "region": "CA1"}] and pb["parent_id"] is None
    comps = {
        c["id"]: (c["dataset_a_id"], c["dataset_b_id"])
        for c in db.execute("select * from comparisons").fetchall()
    }
    assert comps == {cx: (a["id"], b["id"]), cy: (pa["id"], pb["id"])}

    splits = db.execute("select id, split_id from trial_splits").fetchall()
    assert {s["id"]: s["split_id"] for s in splits} == {x1: a["split_id"], x2: a["split_id"]}
    rows = db.execute("select eid, valid_trial_ids from ibl_sessions").fetchall()
    valid = {r["eid"]: r["valid_trial_ids"] for r in rows}
    assert valid == {e1: [0, 1, 2, 3, 4, 5], e2: [0, 1, 2, 3]}

    models = {m["id"]: m for m in db.execute("select * from models").fetchall()}
    assert len(models) == 2 + 6 + 2  # r2 reuses r1's six
    for m in models.values():
        snapshot = ResolvedDataset.model_validate(m["dataset_snapshot"])
        assert m["key"] == model_key(snapshot, m["mode"], m["params"])
    uses = db.execute("select * from run_models").fetchall()

    def run_models(run):
        return [(models[u["model_id"]], u) for u in uses if u["run_id"] == run]

    def trials_of(m):
        return m["dataset_snapshot"]["sources"][0]["trial_ids"]

    assert sorted(trials_of(m) for m, _ in run_models(r0)) == [[0, 1, 2], [3, 4, 5]]
    r1_models = run_models(r1)
    assert {(m["status"], u["reused"]) for m, u in r1_models} == {("succeeded", False)}
    assert {u["model_id"] for _, u in run_models(r2)} == {u["model_id"] for _, u in r1_models}
    assert {u["reused"] for _, u in run_models(r2)} == {True}
    for m, u in r1_models:
        source = m["dataset_snapshot"]["sources"][0]
        group = "A" if u["dataset_id"] == a["id"] else "B"
        assert u["dataset_id"] in (a["id"], b["id"])
        folder = f"/data/runs/{r1}/{cx}_{source['eid']}_{source['region']}_{group}"
        assert (m["output_dir"], m["model_path"]) == (folder, f"{folder}/model.pt")
        assert m["dataset_snapshot"]["bin_size_ms"] == 50
    assert sorted(trials_of(m) for m, _ in run_models(r3)) == [[0, 1, 2, 3], [0, 1, 2, 3, 4, 5]]
    assert {m["status"] for m, _ in run_models(r3)} == {"queued"}
    outputs = db.execute("select embedding_path from model_outputs").fetchall()
    assert len(outputs) == 8

    # Apply subsequent schema migrations so the current ORM can query the converted tree,
    # and check that the resolver still keys groups A and B exactly as r1's models.
    for path in sorted(MIGRATIONS.glob("*.sql")):
        if path.name > "0003_datasets_models.sql":
            migrate(db, path.name)
    url = make_url(get_settings().database_url).set(database=db.info.dbname)
    engine = create_engine(url)
    try:
        with Session(engine) as session:
            _, _, resolved = resolve_experiment(session, x)
    finally:
        engine.dispose()
    keys = {
        model_key(unit, "time", TIME_PARAMS)
        for d in (a["id"], b["id"])
        for unit in resolved[d].training_units()
    }
    assert keys == {m["key"] for m, _ in r1_models}

    legacy = db.execute(
        "select to_regclass('comparison_members') as members,"
        " to_regclass('run_outputs') as outputs,"
        " (select count(*) from information_schema.columns where table_name = 'runs') as cols"
    ).fetchone()
    assert legacy == {"members": None, "outputs": None, "cols": 4}
