"""Pool and dataset API on the fake catalog."""

import uuid

import pytest
from sqlalchemy import select

from app.db import SessionLocal
from app.ibl.fake import fake_sessions, fake_valid_trials
from app.models import Split, TrialSplit
from tests.helpers import SUBSET, add_dataset, put_pool

pytestmark = [
    pytest.mark.usefixtures("fake_catalog"),
]

S0, S1, S2 = fake_sessions()[:3]  # FAKE01 CA1/DG/LP, FAKE01 CA1/VISp, FAKE02 CA1/DG/PO
TRIALS = "split", "trials"
PSEUDO = {"kind": "merge", "method": "pseudo_population", "seed": 11}
MULTI = {"kind": "merge", "method": "multi_session"}


def by_trials(seed=81723, ratio=0.5):
    return {"kind": "split", "by": "trials", "seed": seed, "ratio": ratio}


def n_valid(s) -> int:
    return len(fake_valid_trials(s.eid))


def session_trials(dataset) -> dict[str, int]:
    return {src["eid"]: src["n_trials"] for src in dataset["sources"]}


@pytest.fixture
def exp(new_experiment) -> str:
    return new_experiment()


def test_a_new_pool_is_empty_with_default_binning(client, exp):
    data = client.get(f"/api/experiments/{exp}/data").json()
    assert data["pool"]["binning"] == {
        "align_event": "stimOn_times",
        "pre_s": 0.5,
        "post_s": 1.0,
        "bin_size_ms": 20,
    }
    assert data["pool"]["sources"] == [] and data["datasets"] == []


def test_pool_loads_valid_trials_and_saves_binning(client, exp):
    data = put_pool(client, exp, [(S0, "CA1"), (S0, "DG"), (S2, "CA1")], bin_size_ms=50)
    pool = data["pool"]
    assert pool["binning"]["bin_size_ms"] == 50
    assert [(s["subject"], s["region"]) for s in pool["sources"]] == [
        ("FAKE01", "CA1"),
        ("FAKE01", "DG"),
        ("FAKE02", "CA1"),
    ]
    assert session_trials(pool) == {str(S0.eid): n_valid(S0), str(S2.eid): n_valid(S2)}
    assert pool["summary"] == {
        "sessions": 2,
        "regions": 2,
        "units": S0.regions["CA1"] + S0.regions["DG"] + S2.regions["CA1"],
        "trials": n_valid(S0) + n_valid(S2),
        "trials_dropped": 0,
        "models": 3,
    }

    unknown = client.put(
        f"/api/experiments/{exp}/pool",
        json={"items": [{"eid": str(uuid.uuid4()), "region": "CA1"}], "binning": {}},
    )
    assert unknown.status_code == 422
    short = client.put(
        f"/api/experiments/{exp}/pool",
        json={"items": [], "binning": {"bin_size_ms": 500, "pre_s": 0, "post_s": 0.1}},
    )
    assert short.status_code == 422


def test_subset_then_split_by_trials_makes_both_groups(client, exp):
    put_pool(client, exp, [(S0, "CA1"), (S0, "DG"), (S1, "CA1"), (S2, "PO")])
    [ca1] = add_dataset(client, exp, "CA1", SUBSET | {"regions": ["CA1"]})
    assert ca1["summary"]["sessions"] == 2 and ca1["summary"]["models"] == 2

    preview = client.post(
        f"/api/experiments/{exp}/datasets/preview",
        json={"parent_id": ca1["id"], "op": by_trials()},
    ).json()["parts"]
    a, b = add_dataset(client, exp, "CA1 halves", by_trials(), parent=ca1["id"])
    assert (a["name"], a["split_group"], b["name"], b["split_group"]) == (
        "CA1 halves · A",
        "A",
        "CA1 halves · B",
        "B",
    )
    assert a["split_id"] == b["split_id"] and a["parent_id"] == ca1["id"]
    assert [p["sources"] for p in preview] == [a["sources"], b["sources"]]
    for s in (S0, S1):
        assert session_trials(a)[str(s.eid)] + session_trials(b)[str(s.eid)] == n_valid(s)
        assert session_trials(a)[str(s.eid)] == round(n_valid(s) / 2)

    with SessionLocal() as db:
        stored = db.scalars(
            select(TrialSplit).where(TrialSplit.split_id == uuid.UUID(a["split_id"]))
        ).all()
    assert sorted(str(t.eid) for t in stored) == sorted([str(S0.eid), str(S1.eid)])
    assert {t.seed for t in stored} == {81723}

    tree = [d["name"] for d in client.get(f"/api/experiments/{exp}/data").json()["datasets"]]
    assert tree == ["CA1", "CA1 halves · A", "CA1 halves · B"]


def test_split_by_attribute(client, exp):
    put_pool(client, exp, [(S0, "CA1"), (S1, "CA1"), (S2, "CA1")])
    op = {"kind": "split", "by": "attribute", "field": "subject", "a": ["FAKE01"], "b": ["FAKE02"]}
    a, b = add_dataset(client, exp, "By subject", op)
    assert {s["subject"] for s in a["sources"]} == {"FAKE01"} and len(a["sources"]) == 2
    assert [s["subject"] for s in b["sources"]] == ["FAKE02"]
    assert session_trials(b) == {str(S2.eid): n_valid(S2)}  # all valid trials


def test_phase_datasets_share_trials_and_differ_in_window(client, exp):
    put_pool(client, exp, [(S0, "CA1"), (S2, "CA1")])
    [stim] = add_dataset(client, exp, "stim", {"kind": "phase", "phase": "stim"})
    [move] = add_dataset(client, exp, "move", {"kind": "phase", "phase": "move"})
    assert stim["binning"] == {
        "align_event": "stimOn_times",
        "pre_s": 0.0,
        "post_s": 0.3,
        "bin_size_ms": 20,
    }
    assert move["binning"]["align_event"] == "firstMovement_times"
    assert stim["sources"] == move["sources"]
    # a split below a phase keeps the phase's window
    a, _ = add_dataset(
        client,
        exp,
        "stim by subject",
        {"kind": "split", "by": "attribute", "field": "subject", "a": ["FAKE01"], "b": ["FAKE02"]},
        parent=stim["id"],
    )
    assert a["binning"] == stim["binning"]

    # a coarser pool bin than a phase window is refused
    pool = client.put(
        f"/api/experiments/{exp}/pool",
        json={"items": [{"eid": str(S0.eid), "region": "CA1"}], "binning": {"bin_size_ms": 500}},
    )
    assert pool.status_code == 422
    assert "shorter than one 500 ms bin" in pool.text


def test_merge_trains_one_model_and_cannot_sit_under_another_merge(client, exp):
    put_pool(client, exp, [(S0, "CA1"), (S0, "DG"), (S2, "CA1")], bin_size_ms=50)
    url = f"/api/experiments/{exp}/datasets"
    [merged] = add_dataset(client, exp, "One population", PSEUDO)
    assert merged["summary"]["models"] == 1
    assert merged["summary"]["sessions"] == 2 and len(merged["sources"]) == 3
    joined = min(n_valid(S0), n_valid(S2))
    assert merged["summary"]["trials"] == joined
    assert merged["summary"]["trials_dropped"] == n_valid(S0) + n_valid(S2) - 2 * joined
    assert session_trials(merged) == {str(S0.eid): n_valid(S0), str(S2.eid): n_valid(S2)}

    def op_error(res):
        assert res.status_code == 422, res.text
        assert [e["loc"] for e in res.json()["detail"]] == [["body", "op"]]
        return res.json()["detail"][0]["msg"]

    for again in (PSEUDO, MULTI):
        assert "already merged" in op_error(
            client.post(url, json={"name": "Again", "op": again, "parent_id": merged["id"]})
        )
    op_error(
        client.post(
            f"{url}/preview", json={"parent_id": merged["id"], "op": MULTI, "dataset_id": None}
        )
    )

    # A subset or split below a merge keeps it: each half is its own merged dataset.
    [ca1] = add_dataset(client, exp, "CA1 only", SUBSET | {"regions": ["CA1"]}, merged["id"])
    assert ca1["summary"]["models"] == 1 and len(ca1["sources"]) == 2
    a, b = add_dataset(client, exp, "Halves", by_trials(), merged["id"])
    assert a["summary"]["models"] == b["summary"]["models"] == 1
    assert a["summary"]["trials"] == min(round(n_valid(S0) / 2), round(n_valid(S2) / 2))
    assert session_trials(a)[str(S0.eid)] == round(n_valid(S0) / 2)

    # Moving a merge under a merge is rejected on edit too.
    [other] = add_dataset(client, exp, "Multi", MULTI)
    moved = client.put(
        f"{url}/{other['id']}",
        json={"name": "Multi", "op": MULTI, "parent_id": merged["id"]},
    )
    assert "already merged" in op_error(moved)

    # Nor can an edit put a merge that is already there below a new merge: turning a subset
    # with a merge under it into a merge, or moving it under one.
    [sub] = add_dataset(client, exp, "Plain", SUBSET)
    add_dataset(client, exp, "Merged below", MULTI, sub["id"])
    sub_url = f"{url}/{sub['id']}"
    for body in (
        {"name": "Plain", "op": PSEUDO},
        {"name": "Plain", "op": SUBSET, "parent_id": merged["id"]},
    ):
        assert "Merged below" in op_error(client.put(sub_url, json=body))
    data = client.get(f"/api/experiments/{exp}/data").json()
    [plain] = [d for d in data["datasets"] if d["id"] == sub["id"]]
    assert plain["op"]["kind"] == "subset" and plain["parent_id"] is None  # nothing was saved


def test_edit_keeps_assignments_until_the_operation_changes(client, exp):
    put_pool(client, exp, [(S0, "CA1"), (S2, "CA1")])
    a, _ = add_dataset(client, exp, "Halves", by_trials(seed=1))

    def stored():
        with SessionLocal() as db:
            return {
                (t.eid, t.seed, tuple(t.group_a))
                for t in db.scalars(
                    select(TrialSplit).where(TrialSplit.split_id == uuid.UUID(a["split_id"]))
                )
            }

    before = stored()
    url = f"/api/experiments/{exp}/datasets/{a['id']}"
    renamed = client.put(url, json={"name": "Renamed", "op": by_trials(seed=1)})
    assert [d["name"] for d in renamed.json()] == ["Renamed · A", "Renamed · B"]
    assert stored() == before
    assert client.put(url, json={"name": "Renamed", "op": by_trials(seed=2)}).status_code == 200
    after = stored()
    assert {seed for _, seed, _ in after} == {2}
    assert {a for _, _, a in after} != {a for _, _, a in before}

    single = client.put(url, json={"name": "X", "op": SUBSET})
    assert single.status_code == 422
    below = client.put(url, json={"name": "X", "op": by_trials(), "parent_id": a["id"]})
    assert below.status_code == 422


def test_names_parents_and_delete_rules(client, exp, new_experiment):
    put_pool(client, exp, [(S0, "CA1"), (S2, "CA1")])
    [base] = add_dataset(client, exp, "Base", SUBSET)
    a, b = add_dataset(client, exp, "Halves", by_trials(), parent=base["id"])
    url = f"/api/experiments/{exp}/datasets"

    taken = client.post(url, json={"name": "Base", "op": SUBSET})
    assert taken.status_code == 409 and taken.json()["detail"][0]["loc"] == ["body", "name"]
    clash = client.post(url, json={"name": "Halves", "op": by_trials()})
    assert clash.status_code == 409
    other = new_experiment()
    foreign = client.post(
        f"/api/experiments/{other}/datasets",
        json={"name": "X", "op": SUBSET, "parent_id": base["id"]},
    )
    assert foreign.status_code == 422

    comp = client.post(
        f"/api/experiments/{exp}/comparisons",
        json={"name": "C1", "dataset_a_id": a["id"], "dataset_b_id": b["id"]},
    ).json()
    blocked = client.delete(f"{url}/{base['id']}")
    assert blocked.status_code == 409 and "C1" in blocked.json()["detail"]
    assert client.delete(f"/api/experiments/{exp}/comparisons/{comp['id']}").status_code == 204
    assert client.delete(f"{url}/{base['id']}").status_code == 204
    assert client.get(f"/api/experiments/{exp}/data").json()["datasets"] == []
    with SessionLocal() as db:
        assert db.get(Split, uuid.UUID(a["split_id"])) is None
    assert client.delete(f"{url}/{base['id']}").status_code == 404
