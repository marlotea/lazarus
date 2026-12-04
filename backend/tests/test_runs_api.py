"""CEBRA schema, models and runs API on the fake catalog: planning, the workspace cache by key,
run status from models, and the model views' data."""

import uuid

import pytest
from sqlalchemy import update

from app.db import SessionLocal
from app.ibl.fake import fake_sessions
from app.models import Model
from app.routers.runs import run_status
from tests.helpers import SUBSET, add_dataset, put_pool, queue

pytestmark = [
    pytest.mark.usefixtures("fake_catalog"),
]

S0, S1 = fake_sessions()[:2]  # FAKE01 CA1/DG/LP, FAKE01 CA1/VISp
FAST = {"max_iterations": 100}
PSEUDO = {"kind": "merge", "method": "pseudo_population", "seed": 11}
MULTI = {"kind": "merge", "method": "multi_session"}


@pytest.fixture
def setup(client, new_experiment):
    """Pool S0 CA1, S0 DG, S1 CA1; datasets "All" and the trial halves of CA1."""
    exp = new_experiment()
    put_pool(client, exp, [(S0, "CA1"), (S0, "DG"), (S1, "CA1")], bin_size_ms=50)
    [all_] = add_dataset(client, exp, "All", SUBSET)
    [ca1] = add_dataset(client, exp, "CA1", SUBSET | {"regions": ["CA1"]})
    a, b = add_dataset(
        client, exp, "Halves", {"kind": "split", "by": "trials", "seed": 5}, ca1["id"]
    )
    return exp, {"all": all_["id"], "ca1": ca1["id"], "a": a["id"], "b": b["id"]}


def plan(client, exp, datasets, mode="time", **params):
    res = client.post(
        f"/api/experiments/{exp}/runs/plan",
        json={"mode": mode, "dataset_ids": datasets, "params": params},
    )
    assert res.status_code == 200, res.text
    return res.json()


def test_cebra_schema(client):
    body = client.get("/api/cebra/schema").json()
    assert set(body["modes"]) == {"time", "behaviour", "hybrid"}
    time_props = list(body["modes"]["time"]["properties"])
    assert time_props[:3] == ["model_architecture", "output_dimension", "batch_size"]
    assert "continuous_labels" not in time_props
    beh = body["modes"]["behaviour"]["properties"]
    assert list(beh)[-2:] == ["continuous_labels", "discrete_label"]
    for schema in body["modes"].values():
        assert "conditional" not in schema["properties"]
    assert list(body["binning"]["properties"]) == ["align_event", "pre_s", "post_s", "bin_size_ms"]


def test_run_status_follows_its_models():
    assert run_status(["queued", "queued"])[0] == "queued"
    assert run_status(["succeeded", "queued"])[0] == "running"
    assert run_status(["running", "failed"])[0] == "running"
    assert run_status(["succeeded", "failed"])[0] == "failed"
    status, progress = run_status(["succeeded", "succeeded", "failed"])
    assert (status, progress.done, progress.total) == ("failed", 3, 3)
    assert run_status(["succeeded"])[0] == "succeeded"


def test_queue_trains_one_model_per_source_and_reuses_them_next_time(client, setup):
    exp, d = setup
    first = plan(client, exp, [d["a"], d["b"], d["all"]], **FAST)
    assert (first["new"], first["reused"]) == (7, 0)  # 2 + 2 + 3 sources

    run = queue(client, exp, [d["a"], d["b"], d["all"]], **FAST)
    assert (run["status"], run["progress"], run["reused"]) == (
        "queued",
        {"done": 0, "total": 7},
        0,
    )
    again = plan(client, exp, [d["a"], d["b"], d["all"], d["ca1"]], **FAST)
    # CA1 is the same data as All's CA1 sources, so all of it is cached too.
    assert (again["new"], again["reused"]) == (0, 9)
    run2 = queue(client, exp, [d["a"], d["ca1"]], name="time-02", **FAST)
    assert (run2["reused"], run2["progress"]["total"]) == (4, 4)

    seeded = plan(client, exp, [d["a"]], seed=1, **FAST)
    assert (seeded["new"], seeded["reused"]) == (2, 0)

    models = client.get(f"/api/experiments/{exp}/models").json()
    assert len(models) == 7
    halves_a = [m for m in models if any(u["dataset_name"] == "Halves · A" for u in m["uses"])]
    assert len(halves_a) == 2
    uses = halves_a[0]["uses"]
    assert [(u["run_name"], u["reused"]) for u in uses] == [("time-01", False), ("time-02", True)]
    assert {m["status"] for m in models} == {"queued"}
    runs = client.get(f"/api/experiments/{exp}/runs").json()
    assert [r["name"] for r in runs] == ["time-02", "time-01"]


def test_a_merged_dataset_plans_one_model_over_all_its_sources(client, setup):
    exp, d = setup
    [merged] = add_dataset(client, exp, "One population", PSEUDO)
    planned = plan(client, exp, [merged["id"], d["all"]], **FAST)
    assert (planned["new"], planned["reused"]) == (4, 0)  # 1 merged + 3 unmerged
    [one] = [m for m in planned["models"] if m["dataset_id"] == merged["id"]]
    assert [(s["subject"], s["region"]) for s in one["sources"]] == [
        ("FAKE01", "CA1"),
        ("FAKE01", "DG"),
        ("FAKE01", "CA1"),  # S1, the second FAKE01 session
    ]
    run = queue(client, exp, [merged["id"]], **FAST)
    assert run["progress"]["total"] == 1
    model = client.get(f"/api/experiments/{exp}/runs/{run['id']}").json()["models"][0]
    detail = client.get(f"/api/experiments/{exp}/models/{model['id']}").json()
    assert detail["merge"] == {"method": "pseudo_population", "seed": 11}
    assert len(detail["sources"]) == 3


def test_a_merge_only_trains_with_a_config_that_fits_it(client, setup):
    exp, d = setup
    [pseudo] = add_dataset(client, exp, "One population", PSEUDO)
    [multi] = add_dataset(client, exp, "Multi", MULTI)
    [one_session] = add_dataset(client, exp, "One session", SUBSET | {"sessions": [str(S0.eid)]})
    [alone] = add_dataset(client, exp, "Multi alone", MULTI, one_session["id"])

    def locs(datasets, mode="time", **params):
        res = client.post(
            f"/api/experiments/{exp}/runs",
            json={"name": "x-01", "mode": mode, "dataset_ids": datasets, "params": params},
        )
        assert res.status_code == 422, res.text
        return [(tuple(e["loc"]), e["msg"]) for e in res.json()["detail"]]

    beh = {"mode": "behaviour"} | FAST

    # A join across sessions mixes the sessions' behaviour on every row.
    [(loc, msg)] = locs([pseudo["id"]], continuous_labels=["wheel_velocity"], **beh)
    assert loc == ("body", "params", "continuous_labels") and "time_in_trial" in msg
    [(loc, _)] = locs([pseudo["id"]], continuous_labels=[], discrete_label="choice", **beh)
    assert loc == ("body", "params", "discrete_label")
    assert plan(client, exp, [pseudo["id"]], continuous_labels=["time_in_trial"], **beh)["new"] == 1

    # Multi-session needs behaviour mode, one kind of label and two sessions.
    [(loc, msg)] = locs([multi["id"]], **FAST)
    assert loc == ("body", "mode") and "behaviour mode" in msg
    assert locs([multi["id"]], continuous_labels=["time_in_trial"], mode="hybrid", **FAST)[0][
        0
    ] == ("body", "mode")
    [(loc, msg)] = locs(
        [multi["id"]], continuous_labels=["time_in_trial"], discrete_label="choice", **beh
    )
    assert loc == ("body", "params", "discrete_label") and "one kind of label" in msg
    [(loc, msg)] = locs([alone["id"]], continuous_labels=["time_in_trial"], **beh)
    assert loc == ("body", "dataset_ids") and "two sessions" in msg
    assert plan(client, exp, [multi["id"]], continuous_labels=["time_in_trial"], **beh)["new"] == 1
    assert (
        plan(client, exp, [multi["id"]], continuous_labels=[], discrete_label="choice", **beh)[
            "new"
        ]
        == 1
    )
    # A dataset that cannot train blocks the whole batch, so nothing was queued.
    assert client.get(f"/api/experiments/{exp}/runs").json() == []


def test_cache_spans_experiments_of_the_workspace(client, setup, new_experiment):
    exp, d = setup
    queue(client, exp, [d["ca1"]], **FAST)
    other = new_experiment()
    put_pool(client, other, [(S0, "CA1"), (S1, "CA1")], bin_size_ms=50)
    [same] = add_dataset(client, other, "Same", SUBSET)
    assert plan(client, other, [same["id"]], **FAST)["reused"] == 2
    put_pool(client, other, [(S0, "CA1"), (S1, "CA1")], bin_size_ms=20)
    assert plan(client, other, [same["id"]], **FAST)["new"] == 2  # another bin size: new data


def test_run_and_model_detail(client, setup, new_experiment):
    exp, d = setup
    run = queue(client, exp, [d["a"]], **FAST)
    detail = client.get(f"/api/experiments/{exp}/runs/{run['id']}").json()
    assert [m["sources"][0]["subject"] for m in detail["models"]] == ["FAKE01", "FAKE01"]

    model_id = detail["models"][0]["id"]
    model = client.get(f"/api/experiments/{exp}/models/{model_id}").json()
    assert model["bin_size_ms"] == 50 and model["window"]["align_event"] == "stimOn_times"
    assert model["merge"] == "none" and model["outputs"] == []
    assert model["params"]["max_iterations"] == 100 and len(model["key"]) == 64
    assert model["sources"][0]["n_trials"] > 0

    other = new_experiment()
    assert client.get(f"/api/experiments/{other}/models/{model_id}").status_code == 404
    assert client.get(f"/api/experiments/{exp}/runs/{uuid.uuid4()}").status_code == 404


def test_a_run_queues_several_seeds(client, setup):
    """Seeds run from the config's seed up: one model each, in dataset, unit, seed order. Half A
    of CA1 has two sources (S0 and S1), so two units."""
    exp, d = setup
    body = {"mode": "time", "dataset_ids": [d["a"]], "params": FAST | {"seed": 4}, "n_seeds": 3}
    planned = client.post(f"/api/experiments/{exp}/runs/plan", json=body).json()
    assert [m["seed"] for m in planned["models"]] == [4, 5, 6, 4, 5, 6] and planned["new"] == 6
    res = client.post(f"/api/experiments/{exp}/runs", json=body | {"name": "seeds"})
    assert res.status_code == 201 and res.json()["progress"]["total"] == 6
    models = client.get(f"/api/experiments/{exp}/models").json()
    assert sorted(m["params"]["seed"] for m in models) == [4, 4, 5, 5, 6, 6]

    top = body | {"params": FAST | {"seed": 2**32 - 1}, "n_seeds": 2}
    res = client.post(f"/api/experiments/{exp}/runs/plan", json=top)
    assert res.status_code == 422 and res.json()["detail"][0]["loc"] == ["body", "n_seeds"]


def test_a_failed_model_trains_again(client, setup):
    exp, d = setup
    run = queue(client, exp, [d["a"]], **FAST)
    ids = [m["id"] for m in client.get(f"/api/experiments/{exp}/runs/{run['id']}").json()["models"]]
    with SessionLocal() as db:
        db.execute(update(Model).where(Model.id == uuid.UUID(ids[0])).values(status="failed"))
        db.commit()
    assert client.get(f"/api/experiments/{exp}/runs").json()[0]["status"] == "running"
    assert (plan(client, exp, [d["a"]], **FAST)["new"]) == 1
    run2 = queue(client, exp, [d["a"]], name="time-02", **FAST)
    assert run2["reused"] == 1
    statuses = {m["id"]: m["status"] for m in client.get(f"/api/experiments/{exp}/models").json()}
    assert statuses == dict.fromkeys(ids, "queued")


def test_validation(client, setup, new_experiment):
    exp, d = setup
    url = f"/api/experiments/{exp}/runs"

    def post(**body):
        return client.post(
            url, json={"name": "time-01", "mode": "time", "dataset_ids": [d["a"]]} | body
        )

    def locs(res):
        assert res.status_code == 422, res.text
        return sorted(tuple(e["loc"]) for e in res.json()["detail"])

    assert locs(post(mode="behaviour", params={"output_dimension": 100})) == [
        ("body", "params", "output_dimension")
    ]
    res = post(mode="hybrid", params={"continuous_labels": [], "discrete_label": None})
    assert locs(res) == [("body", "params", "continuous_labels")]
    assert locs(post(params={"continuous_labels": ["wheel_velocity"]})) == [
        ("body", "params", "continuous_labels")
    ]
    assert locs(post(dataset_ids=[str(uuid.uuid4())])) == [("body", "dataset_ids")]
    assert post(dataset_ids=[]).status_code == 422
    [empty] = add_dataset(client, exp, "Empty", SUBSET | {"regions": ["PO"]})
    assert locs(post(dataset_ids=[empty["id"]])) == [("body", "dataset_ids")]
    assert post(name="  ").status_code == 422
    assert client.get(url).json() == []

    assert post().status_code == 201
    dup = post()
    assert dup.status_code == 409 and dup.json()["detail"][0]["loc"] == ["body", "name"]
    assert client.get(f"/api/experiments/{uuid.uuid4()}/runs").status_code == 404
