"""Analyses API and worker on the fake catalog: an analysis compares trained models picked for A
and B, warns when their settings differ, the worker runs it, and a second analysis with the
same key reuses the result. Outputs go to pytest's tmp_path."""

import uuid

import numpy as np
import pytest
from sqlalchemy import update

from app import worker
from app.db import SessionLocal
from app.ibl.fake import fake_sessions
from app.models import Analysis, Model
from tests.helpers import add_dataset, items, put_pool

pytestmark = [
    pytest.mark.usefixtures("fake_catalog"),
]

S0 = fake_sessions()[0]  # FAKE00: CA1, DG, LP
S = fake_sessions()[2]  # FAKE02: CA1 37, DG 29, PO 18 units
FAST = {
    "model_architecture": "offset5-model",
    "batch_size": 64,
    "max_iterations": 100,
    "output_dimension": 3,
}
SPLIT = {"kind": "split", "by": "trials", "seed": 3}


def train(client, exp, dataset_ids, name, n_seeds=2, mode="time", **params):
    body = {
        "name": name,
        "mode": mode,
        "dataset_ids": dataset_ids,
        "params": FAST | params,
        "n_seeds": n_seeds,
    }
    res = client.post(f"/api/experiments/{exp}/runs", json=body)
    assert res.status_code == 201, res.text
    return res.json()


def models(client, exp) -> dict[tuple[str, int, int], dict]:
    """The experiment's models by (dataset name, max_iterations, seed)."""
    out = {}
    for m in client.get(f"/api/experiments/{exp}/models").json():
        for use in m["uses"]:
            out[use["dataset_name"], m["params"]["max_iterations"], m["params"]["seed"]] = m
    return out


def succeed(*found):
    """Mark models succeeded without training them: enough for the API, not the worker."""
    with SessionLocal() as db:
        db.execute(
            update(Model).where(Model.id.in_([m["id"] for m in found])).values(status="succeeded")
        )
        db.commit()


@pytest.fixture
def setup(client, new_experiment):
    """PO split by trials (one source a side) trained with seeds 0 and 1, and CA1 of two
    sessions as one multi-session model (in behaviour mode, which multi-session needs).
    200 ms bins keep the embeddings small."""
    exp = new_experiment()
    put_pool(client, exp, [(S, "PO"), (S0, "CA1"), (S, "CA1")], bin_size_ms=200)
    [po] = add_dataset(client, exp, "PO", {"kind": "subset", "items": items((S, "PO"))})
    a, b = add_dataset(client, exp, "PO halves", SPLIT, parent=po["id"])
    [ca1] = add_dataset(
        client, exp, "CA1", {"kind": "subset", "items": items((S0, "CA1"), (S, "CA1"))}
    )
    [multi] = add_dataset(
        client, exp, "CA1 multi", {"kind": "merge", "method": "multi_session"}, parent=ca1["id"]
    )
    train(client, exp, [a["id"], b["id"]], "time-01")
    train(client, exp, [multi["id"]], "multi", n_seeds=1, mode="behaviour")
    return exp


def pick(client, exp, keys):
    found = models(client, exp)
    return [found[k]["id"] for k in keys]


A2 = [("PO halves · A", 100, 0), ("PO halves · A", 100, 1)]
B2 = [("PO halves · B", 100, 0), ("PO halves · B", 100, 1)]


def create(client, exp, a, b, name="sgw-01", analysis=None, **body):
    body = {"name": name, "model_ids_a": a, "model_ids_b": b, "analysis": analysis or {}} | body
    return client.post(f"/api/experiments/{exp}/analyses", json=body)


def drain(tmp_path) -> int:
    n = 0
    while worker.process_next_model(tmp_path) is not None:
        n += 1
    return n


def test_schema(client):
    schema = client.get("/api/analyses/schema").json()
    assert list(schema["properties"])[:3] == ["metric", "normalize", "n_quantile"]
    assert schema["properties"]["metric"]["enum"] == ["auto", "geodesic", "euclidean"]


def test_models_say_which_are_seeds_of_one_config_on_the_same_data(client, setup):
    found = models(client, setup)
    a0, a1 = (found[k] for k in A2)
    b0 = found[B2[0]]
    assert a0["config_key"] == a1["config_key"] == b0["config_key"]
    assert a0["data_key"] == a1["data_key"] != b0["data_key"]
    assert a0["n_embeddings"] == 1
    assert found["CA1 multi", 100, 0]["n_embeddings"] == 2


def test_create_compares_the_picked_models(client, setup):
    exp = setup
    a_ids, b_ids = pick(client, exp, A2), pick(client, exp, B2)
    succeed(*models(client, exp).values())
    res = create(client, exp, a_ids, b_ids)
    assert res.status_code == 201, res.text
    a = res.json()
    assert (a["name"], a["status"], a["headline"], a["warnings"]) == ("sgw-01", "queued", None, [])
    assert (a["label_a"], a["label_b"]) == ("PO halves · A", "PO halves · B")
    assert a["params"]["metric"] == "auto" and a["metric"] == "Geodesic"  # cosine models
    assert [(m["side"], m["seed"], m["label"], m["status"]) for m in a["models"]] == [
        ("A", 0, "PO halves · A", "succeeded"),
        ("A", 1, "PO halves · A", "succeeded"),
        ("B", 0, "PO halves · B", "succeeded"),
        ("B", 1, "PO halves · B", "succeeded"),
    ]
    assert client.get(f"/api/experiments/{exp}/analyses").json() == [a]
    # Nothing is trained for it.
    assert [r["name"] for r in client.get(f"/api/experiments/{exp}/runs").json()] == [
        "multi",
        "time-01",
    ]


def test_validation(client, setup, new_experiment):
    exp = setup
    found = models(client, exp)
    a_ids, b_ids = pick(client, exp, A2), pick(client, exp, B2)

    def error(res, status=422):
        assert res.status_code == status, res.text
        [d] = res.json()["detail"]
        return d["loc"], d["msg"]

    loc, msg = error(create(client, exp, a_ids, b_ids))
    assert loc == ["body", "model_ids_a"] and "is queued" in msg
    succeed(*found.values())
    multi = found["CA1 multi", 100, 0]["id"]
    loc, msg = error(create(client, exp, a_ids, [multi]))
    assert loc == ["body", "model_ids_b"] and "2 embeddings" in msg
    loc, msg = error(create(client, exp, a_ids, [str(uuid.uuid4())]))
    assert loc == ["body", "model_ids_b"] and "Not a model" in msg
    loc, _ = error(create(client, exp, a_ids, [a_ids[0], *b_ids]))
    assert loc == ["body", "model_ids_b"]
    loc, _ = error(create(client, exp, [], b_ids))
    assert loc == ["body", "model_ids_a"]
    loc, _ = error(create(client, exp, a_ids, b_ids, analysis={"n_quantile": 1}))
    assert loc == ["body", "analysis", "n_quantile"]
    loc, _ = error(create(client, exp, a_ids, b_ids, analysis={"bogus": 1}))
    assert loc == ["body", "analysis", "bogus"]
    loc, _ = error(create(client, exp, a_ids, b_ids, reference_analysis_id=str(uuid.uuid4())))
    assert loc == ["body", "reference_analysis_id"]
    other = new_experiment("Other")
    assert error(create(client, other, a_ids, b_ids))[0] == ["body", "model_ids_a"]

    assert create(client, exp, a_ids, b_ids).status_code == 201
    assert error(create(client, exp, a_ids, b_ids), 409)[0] == ["body", "name"]
    # A name a run has is fine: analyses no longer make runs.
    assert create(client, exp, a_ids, b_ids, name="time-01").status_code == 201


def test_different_settings_are_warned_about_and_kept(client, setup):
    exp = setup
    data = client.get(f"/api/experiments/{exp}/data").json()["datasets"]
    [b] = [d["id"] for d in data if d["name"] == "PO halves · B"]
    train(client, exp, [b], "longer", max_iterations=200, distance="euclidean")
    succeed(*models(client, exp).values())
    longer = [("PO halves · B", 200, 0), ("PO halves · B", 200, 1)]

    a = create(client, exp, pick(client, exp, A2), pick(client, exp, longer)).json()
    [warning] = a["warnings"]
    assert warning.startswith("A and B were trained with different settings")
    assert "max_iterations 100 vs 200" in warning and "distance cosine vs euclidean" in warning
    assert a["metric"] == "Euclidean"  # not every model is cosine
    detail = client.get(f"/api/experiments/{exp}/analyses/{a['id']}").json()
    assert detail["warnings"] == a["warnings"]

    mixed = pick(client, exp, [A2[0], longer[0]])
    w = create(client, exp, mixed, pick(client, exp, B2), name="sgw-02").json()["warnings"]
    assert w[0].startswith("The A models differ in more than their seed (distance, max_iter")


def test_delete_keeps_the_models(client, setup):
    exp = setup
    succeed(*models(client, exp).values())
    a = create(client, exp, pick(client, exp, A2), pick(client, exp, B2)).json()
    url = f"/api/experiments/{exp}/analyses/{a['id']}"
    assert client.delete(url).status_code == 204
    assert client.get(url).status_code == 404
    assert client.delete(url).status_code == 404
    assert len(models(client, exp)) == 5


def test_worker_runs_an_analysis(client, setup, tmp_path):
    exp = setup
    assert drain(tmp_path) == 5
    a_ids, b_ids = pick(client, exp, A2), pick(client, exp, B2)
    a = create(client, exp, a_ids, b_ids, analysis={"n_quantile": 20}).json()
    assert worker.process_next_analysis(tmp_path) == uuid.UUID(a["id"])

    detail = client.get(f"/api/experiments/{exp}/analyses/{a['id']}").json()
    assert detail["status"] == "succeeded", detail["error"]
    r = detail["result"]
    assert r["metric"] == "Geodesic"
    assert (r["sides"], r["seeds"]) == (["A", "A", "B", "B"], [0, 1, 0, 1])
    assert len(r["distances"]) == 4 and len(r["mean_profiles"][0]) == 21
    assert r["exact"] and r["n_labellings"] == 6 and r["ratio"] is not None
    assert detail["headline"]["between"] == r["between"]
    folder = tmp_path / "analyses" / a["id"]
    assert detail["output_dir"] == str(folder)
    assert "succeeded" in (folder / "analysis.log").read_text()
    with np.load(folder / "result.npz") as saved:
        assert np.allclose(saved["distances"], r["distances"])
        assert list(saved["seeds"]) == [0, 1, 0, 1]

    # Same params and models again: the result is reused, nothing runs.
    again = create(client, exp, a_ids, b_ids, name="sgw-02", analysis={"n_quantile": 20}).json()
    assert again["status"] == "succeeded" and again["headline"] == detail["headline"]
    assert worker.process_next_analysis(tmp_path) is None

    # One model a side: distances, but no noise floor or test.
    one = create(client, exp, a_ids[:1], b_ids[:1], name="sgw-03").json()
    assert worker.process_next_analysis(tmp_path) == uuid.UUID(one["id"])
    h = client.get(f"/api/experiments/{exp}/analyses/{one['id']}").json()["headline"]
    assert h["between"] > 0
    assert h["within"] is None and h["ratio"] is None and h["p_value"] is None


def test_an_analysis_over_the_memory_budget_fails_with_a_message(
    client, setup, tmp_path, monkeypatch
):
    exp = setup
    drain(tmp_path)
    a = create(client, exp, pick(client, exp, A2), pick(client, exp, B2)).json()
    monkeypatch.setattr(worker.get_settings(), "analysis_memory_gb", 1e-6)
    assert worker.process_next_analysis(tmp_path) == uuid.UUID(a["id"])
    detail = client.get(f"/api/experiments/{exp}/analyses/{a['id']}").json()
    assert detail["status"] == "failed" and "budget (ANALYSIS_MEMORY_GB)" in detail["error"]


def test_running_analyses_fail_on_restart(client, setup):
    exp = setup
    succeed(*models(client, exp).values())
    a = create(client, exp, pick(client, exp, A2), pick(client, exp, B2)).json()
    with SessionLocal() as db:
        db.execute(update(Analysis).where(Analysis.id == a["id"]).values(status="running"))
        db.commit()
    assert uuid.UUID(a["id"]) in worker.fail_interrupted_analyses()
    with SessionLocal() as db:
        row = db.get(Analysis, uuid.UUID(a["id"]))
        assert (row.status, row.error) == ("failed", worker.RESTARTED)
