"""CEBRA schema and runs API on the fake catalog. Needs the local database (and IBL_FAKE=1
in backend/.env); every experiment created here is deleted, which deletes its runs."""

import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy import delete, update

from app.db import SessionLocal
from app.ibl.fake import fake_sessions
from app.models import Experiment, Run
from app.settings import get_settings

pytestmark = [
    pytest.mark.usefixtures("fake_catalog"),
    pytest.mark.skipif(not get_settings().ibl_fake, reason="needs IBL_FAKE=1"),
]

S1, S2 = fake_sessions()[:2]  # S1: CA1 DG LP, S2: CA1 VISp


@pytest.fixture
def exp_id(client) -> Iterator[str]:
    res = client.post("/api/experiments", json={"title": "Runs test"})
    assert res.status_code == 201
    eid = res.json()["id"]
    yield eid
    with SessionLocal() as db:
        db.execute(delete(Experiment).where(Experiment.id == uuid.UUID(eid)))
        db.commit()


def refs(pairs):
    return [{"eid": str(e), "region": r} for e, r in pairs]


@pytest.fixture
def comps(client, exp_id) -> dict[str, dict]:
    """A random split on two S1 regions and two sets (S2 VISp vs S1 LP)."""
    out = {}
    for body in (
        {"kind": "split", "name": "Split", "items": refs([(S1.eid, "CA1"), (S1.eid, "DG")])},
        {
            "kind": "paired",
            "name": "Sets",
            "group_a": refs([(S2.eid, "VISp")]),
            "group_b": refs([(S1.eid, "LP")]),
        },
    ):
        res = client.post(f"/api/experiments/{exp_id}/comparisons", json=body)
        assert res.status_code == 201, res.text
        out[body["kind"]] = res.json()
    return out


@pytest.fixture
def with_comparisons(exp_id, comps) -> str:
    return exp_id


def post_run(client, exp_id, comparison_ids=None, **body):
    if comparison_ids is None:
        comparison_ids = [
            c["id"] for c in client.get(f"/api/experiments/{exp_id}/comparisons").json()
        ]
    return client.post(
        f"/api/experiments/{exp_id}/runs",
        json={"name": "time-01", "mode": "time", "comparison_ids": comparison_ids, **body},
    )


def test_cebra_schema(client):
    res = client.get("/api/cebra/schema")
    assert res.status_code == 200
    body = res.json()
    assert set(body["modes"]) == {"time", "behaviour", "hybrid"}
    time_props = list(body["modes"]["time"]["properties"])
    assert time_props[:3] == ["model_architecture", "output_dimension", "batch_size"]
    assert "continuous_labels" not in time_props
    beh = body["modes"]["behaviour"]["properties"]
    assert list(beh)[-2:] == ["continuous_labels", "discrete_label"]
    assert beh["output_dimension"] == {
        "default": 8,
        "description": "Size of the embedding.",
        "maximum": 64,
        "minimum": 2,
        "title": "Output dimension",
        "type": "integer",
    }
    for schema in body["modes"].values():
        assert "conditional" not in schema["properties"]
        assert "hybrid" not in schema["properties"]
    pre = body["preprocess"]["properties"]
    assert list(pre) == [
        "bin_size_ms",
        "align_event",
        "window_pre_s",
        "window_post_s",
        "good_units_only",
    ]
    assert pre["good_units_only"]["const"] is True


def test_queue_run_snapshots_one_entry_per_model(client, exp_id, comps):
    split, paired = comps["split"], comps["paired"]
    assert client.get(f"/api/experiments/{exp_id}/runs").json() == []
    res = post_run(
        client,
        exp_id,
        [split["id"]],
        name="  beh-01 ",
        mode="behaviour",
        params={"output_dimension": 3, "discrete_label": "choice"},
        preprocess={"bin_size_ms": 50},
    )
    assert res.status_code == 201, res.text
    run = res.json()
    assert run["name"] == "beh-01"
    assert (run["status"], run["stage"], run["mode"]) == ("queued", "cebra", "behaviour")
    assert run["params"]["output_dimension"] == 3
    assert run["params"]["continuous_labels"] == ["wheel_velocity"]  # default filled in
    assert run["params"]["discrete_label"] == "choice"
    assert "conditional" not in run["params"]
    assert run["preprocess"]["bin_size_ms"] == 50
    assert run["preprocess"]["align_event"] == "stimOn_times"
    assert run["started_at"] is None and run["finished_at"] is None and run["error"] is None

    # A random split: every item twice (A and B), on its session's split.
    s1_split = split["splits"][0]["id"]
    assert [(i["region"], i["split_group"], i["split_id"]) for i in run["inputs"]] == [
        ("CA1", "A", s1_split),
        ("CA1", "B", s1_split),
        ("DG", "A", s1_split),
        ("DG", "B", s1_split),
    ]
    assert {(i["comparison_id"], i["comparison_name"]) for i in run["inputs"]} == {
        (split["id"], "Split")
    }
    assert run["progress"] == {"done": 0, "total": 4}
    with SessionLocal() as db:
        assert db.get(Run, uuid.UUID(run["id"])).status == "queued"

    # Two comparisons: the sets add one model per member, with no split.
    both = post_run(client, exp_id, [paired["id"], split["id"], paired["id"]], name="t2").json()
    assert both["progress"]["total"] == 6
    sets = [i for i in both["inputs"] if i["comparison_id"] == paired["id"]]
    assert [(i["split_group"], i["eid"], i["region"], i["split_id"]) for i in sets] == [
        ("B", str(S1.eid), "LP", None),
        ("A", str(S2.eid), "VISp", None),
    ]

    # A reshuffle afterwards does not change the queued run's snapshot.
    reshuffle = f"/api/experiments/{exp_id}/comparisons/{split['id']}/splits/{S1.eid}/reshuffle"
    assert client.post(reshuffle).status_code == 201
    listed = client.get(f"/api/experiments/{exp_id}/runs").json()
    assert [r["id"] for r in listed] == [both["id"], run["id"]]
    assert listed[1]["inputs"] == run["inputs"]
    assert client.get(f"/api/experiments/{exp_id}").json()["run_count"] == 2


def test_comparison_ids_must_name_this_experiments_comparisons(client, exp_id, comps):
    def error(res):
        assert res.status_code == 422, res.text
        return res.json()["detail"][0]

    assert error(post_run(client, exp_id, []))["loc"] == ["body", "comparison_ids"]
    missing = client.post(
        f"/api/experiments/{exp_id}/runs", json={"name": "time-01", "mode": "time"}
    )
    assert error(missing)["loc"] == ["body", "comparison_ids"]
    assert error(post_run(client, exp_id, [str(uuid.uuid4())]))["type"] == "unknown_comparison"

    other = client.post("/api/experiments", json={"title": "Runs test (other)"}).json()["id"]
    try:
        res = post_run(client, other, [comps["split"]["id"]])
        assert error(res)["type"] == "unknown_comparison"
    finally:
        with SessionLocal() as db:
            db.execute(delete(Experiment).where(Experiment.id == uuid.UUID(other)))
            db.commit()
    assert client.get(f"/api/experiments/{exp_id}/runs").json() == []


def test_run_detail(client, exp_id, comps):
    run = post_run(client, exp_id).json()
    res = client.get(f"/api/experiments/{exp_id}/runs/{run['id']}")
    assert res.status_code == 200, res.text
    detail = res.json()
    assert {k: v for k, v in detail.items() if k not in ("inputs", "outputs")} == {
        k: v for k, v in run.items() if k != "inputs"
    }
    assert detail["outputs"] == []  # nothing trained yet
    assert len(detail["inputs"]) == len(run["inputs"]) == 6
    seed = comps["split"]["splits"][0]["seed"]
    by_key = {(i["comparison_id"], i["split_group"], i["region"]): i for i in detail["inputs"]}
    ca1 = by_key[(comps["split"]["id"], "A", "CA1")]
    assert (ca1["subject"], ca1["lab"], ca1["session_date"]) == (
        S1.subject,
        S1.lab,
        S1.session_date.isoformat(),
    )
    assert (ca1["n_good_units"], ca1["split_seed"]) == (S1.regions["CA1"], seed)
    visp = by_key[(comps["paired"]["id"], "A", "VISp")]
    assert (visp["subject"], visp["split_seed"]) == (S2.subject, None)

    assert client.get(f"/api/experiments/{exp_id}/runs/{uuid.uuid4()}").status_code == 404
    assert client.get(f"/api/experiments/{uuid.uuid4()}/runs/{run['id']}").status_code == 404


def test_active_run_blocks_deleting_its_comparison(client, exp_id, comps):
    split = comps["split"]
    run = post_run(client, exp_id, [split["id"]]).json()
    comp_url = f"/api/experiments/{exp_id}/comparisons/{split['id']}"
    assert client.delete(comp_url).status_code == 409
    assert (
        client.delete(f"/api/experiments/{exp_id}/comparisons/{comps['paired']['id']}").status_code
        == 204
    )

    with SessionLocal() as db:
        db.execute(update(Run).where(Run.id == uuid.UUID(run["id"])).values(status="succeeded"))
        db.commit()
    assert client.delete(comp_url).status_code == 204
    detail = client.get(f"/api/experiments/{exp_id}/runs/{run['id']}").json()
    assert detail["inputs"][0]["comparison_name"] == "Split"  # the snapshot outlives it
    assert detail["inputs"][0]["split_seed"] is None  # its splits went with it


def test_duplicate_name_is_409(client, with_comparisons):
    assert post_run(client, with_comparisons).status_code == 201
    res = post_run(client, with_comparisons, mode="hybrid")
    assert res.status_code == 409
    assert res.json()["detail"] == [
        {
            "type": "duplicate_name",
            "loc": ["body", "name"],
            "msg": "Name already used in this experiment",
        }
    ]
    assert post_run(client, with_comparisons, name="time-02").status_code == 201


def test_invalid_params_are_422_with_field_locs(client, with_comparisons):
    def locs(res):
        assert res.status_code == 422, res.text
        return sorted(tuple(e["loc"]) for e in res.json()["detail"])

    res = post_run(
        client,
        with_comparisons,
        mode="behaviour",
        params={"output_dimension": 100},
        preprocess={"bin_size_ms": 0, "good_units_only": False},
    )
    assert locs(res) == [
        ("body", "params", "output_dimension"),
        ("body", "preprocess", "bin_size_ms"),
        ("body", "preprocess", "good_units_only"),
    ]
    # The model-level "no labels" error is attached to the continuous labels field.
    res = post_run(
        client,
        with_comparisons,
        mode="hybrid",
        params={"continuous_labels": [], "discrete_label": None},
    )
    assert locs(res) == [("body", "params", "continuous_labels")]
    assert res.json()["detail"][0]["msg"] == "Pick at least one behaviour label"
    # Fields of another mode are rejected, not silently dropped.
    res = post_run(client, with_comparisons, params={"continuous_labels": ["wheel_velocity"]})
    assert res.status_code == 422
    assert res.json()["detail"][0]["loc"] == ["body", "params", "continuous_labels"]
    # Bad name / mode come from FastAPI's own body validation.
    assert post_run(client, with_comparisons, name="  ").status_code == 422
    assert post_run(client, with_comparisons, mode="jgw").status_code == 422
    assert client.get(f"/api/experiments/{with_comparisons}/runs").json() == []


def test_missing_experiment_is_404(client):
    assert client.get(f"/api/experiments/{uuid.uuid4()}/runs").status_code == 404
    assert post_run(client, uuid.uuid4(), [str(uuid.uuid4())]).status_code == 404
