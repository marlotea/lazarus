"""Comparison and split endpoints on the fake catalog. Needs the local database (and
IBL_FAKE=1 in backend/.env); every experiment created here is deleted."""

import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy import delete, select

from app.db import SessionLocal
from app.ibl.fake import fake_sessions, fake_valid_trials
from app.models import Experiment, IblSession, TrialSplit
from app.settings import get_settings

pytestmark = [
    pytest.mark.usefixtures("fake_catalog"),
    pytest.mark.skipif(not get_settings().ibl_fake, reason="needs IBL_FAKE=1"),
]

S1, S2, S3 = fake_sessions()[:3]  # S1: CA1 DG LP, S2: CA1 VISp, S3: CA1 DG PO


@pytest.fixture
def exp_id(client) -> Iterator[str]:
    res = client.post("/api/experiments", json={"title": "Comparisons test"})
    assert res.status_code == 201
    eid = res.json()["id"]
    yield eid
    with SessionLocal() as db:
        db.execute(delete(Experiment).where(Experiment.id == uuid.UUID(eid)))
        db.commit()


def refs(pairs):
    return [{"eid": str(e), "region": r} for e, r in pairs]


def split_body(pairs, name="Comparison 1"):
    return {"kind": "split", "name": name, "items": refs(pairs)}


def paired_body(a, b, name="Comparison 1"):
    return {"kind": "paired", "name": name, "group_a": refs(a), "group_b": refs(b)}


def url(exp_id, cid=""):
    return f"/api/experiments/{exp_id}/comparisons" + (f"/{cid}" if cid else "")


def create(client, exp_id, body):
    res = client.post(url(exp_id), json=body)
    assert res.status_code == 201, res.text
    return res.json()


def keys(members):
    return [(m["eid"], m["region"]) for m in members]


def splits_of(cid, eid):
    with SessionLocal() as db:
        return db.scalars(
            select(TrialSplit)
            .where(TrialSplit.comparison_id == uuid.UUID(cid), TrialSplit.eid == eid)
            .order_by(TrialSplit.created_at)
        ).all()


def test_empty_list_and_missing_experiment(client, exp_id):
    assert client.get(url(exp_id)).json() == []
    missing = uuid.uuid4()
    assert client.get(url(missing)).status_code == 404
    assert client.post(url(missing), json=split_body([(S1.eid, "CA1")])).status_code == 404


def test_create_split_comparison(client, exp_id):
    pairs = [(S2.eid, "VISp"), (S1.eid, "CA1"), (S1.eid, "DG"), (S1.eid, "DG")]
    comp = create(client, exp_id, split_body(pairs, name="  Test control "))
    assert (comp["name"], comp["kind"]) == ("Test control", "split")
    assert client.get(url(exp_id)).json() == [comp]

    # Both groups hold every item once, ordered by subject, date, session, region.
    expected = [(str(S1.eid), "CA1"), (str(S1.eid), "DG"), (str(S2.eid), "VISp")]
    assert keys(comp["groups"]["A"]) == keys(comp["groups"]["B"]) == expected
    first = comp["groups"]["A"][0]
    assert set(first) == {
        "eid", "region", "subject", "lab", "session_date", "n_good_units", "split_id"
    }  # fmt: skip
    assert (first["subject"], first["lab"], first["session_date"]) == (
        S1.subject,
        S1.lab,
        S1.session_date.isoformat(),
    )
    assert first["n_good_units"] == S1.regions["CA1"]

    # One split per session, shared by its regions and by both groups.
    splits = {s["eid"]: s for s in comp["splits"]}
    assert list(splits) == [str(S1.eid), str(S2.eid)]
    for group in ("A", "B"):
        assert [m["split_id"] for m in comp["groups"][group]] == [
            splits[str(S1.eid)]["id"],
            splits[str(S1.eid)]["id"],
            splits[str(S2.eid)]["id"],
        ]
    for session in (S1, S2):
        split = splits[str(session.eid)]
        n_valid = len(fake_valid_trials(session.eid))
        assert split["n_a"] + split["n_b"] == n_valid and split["n_a"] == round(n_valid * 0.5)
        assert 0 <= split["seed"] < 2**31
    row = splits_of(comp["id"], S1.eid)[0]
    assert set(row.group_a).isdisjoint(row.group_b)
    with SessionLocal() as db:
        assert db.get(IblSession, S1.eid).n_trials == S1.n_trials  # stored when split made

    assert client.get(f"/api/experiments/{exp_id}").json()["comparison_count"] == 1


def test_create_paired_comparison(client, exp_id):
    comp = create(
        client, exp_id, paired_body([(S1.eid, "CA1")], [(S3.eid, "CA1"), (S2.eid, "CA1")])
    )
    assert comp["kind"] == "paired"
    assert keys(comp["groups"]["A"]) == [(str(S1.eid), "CA1")]
    assert keys(comp["groups"]["B"]) == [(str(S2.eid), "CA1"), (str(S3.eid), "CA1")]
    members = comp["groups"]["A"] + comp["groups"]["B"]
    assert all(m["split_id"] is None for m in members)  # all valid trials, no split
    assert comp["splits"] == [] and splits_of(comp["id"], S1.eid) == []


def test_validation(client, exp_id):
    create(client, exp_id, split_body([(S1.eid, "CA1")]))
    dup = client.post(url(exp_id), json=paired_body([(S1.eid, "CA1")], [(S2.eid, "CA1")]))
    assert dup.status_code == 409
    assert dup.json()["detail"][0]["loc"] == ["body", "name"]

    def status(body):
        return client.post(url(exp_id), json=body).status_code

    assert status(split_body([], name="x")) == 422
    assert status(paired_body([(S1.eid, "CA1")], [], name="x")) == 422
    assert status(split_body([(S1.eid, "CA1")], name=" ")) == 422
    assert status({"kind": "trial", "name": "x", "items": refs([(S1.eid, "CA1")])}) == 422
    unknown = client.post(
        url(exp_id), json=split_body([(S1.eid, "VISp"), (uuid.uuid4(), "CA1")], name="x")
    )
    assert unknown.status_code == 422 and len(unknown.json()["detail"]["items"]) == 2
    assert len(client.get(url(exp_id)).json()) == 1  # nothing else was created


def test_put_replaces_members_and_keeps_splits(client, exp_id):
    comp = create(client, exp_id, split_body([(S1.eid, "CA1"), (S2.eid, "CA1")]))
    cid = comp["id"]
    split_s1 = comp["splits"][0]

    def put(body):
        res = client.put(url(exp_id, cid), json=body)
        assert res.status_code == 200, res.text
        return res.json()

    comp = put(split_body([(S1.eid, "DG"), (S1.eid, "LP"), (S3.eid, "PO")], name="Renamed"))
    assert comp["name"] == "Renamed"
    assert keys(comp["groups"]["B"]) == [
        (str(S1.eid), "DG"),
        (str(S1.eid), "LP"),
        (str(S3.eid), "PO"),
    ]
    assert comp["splits"][0] == split_s1  # S1 stayed, so its split is unchanged
    assert [s["eid"] for s in comp["splits"]] == [str(S1.eid), str(S3.eid)]
    assert len(splits_of(cid, S2.eid)) == 1  # S2 left; its split row is kept for old runs
    # Adding S2 back reuses that split instead of making another.
    comp = put(split_body([(S2.eid, "VISp")]))
    assert comp["splits"][0]["id"] == str(splits_of(cid, S2.eid)[0].id)
    assert len(splits_of(cid, S2.eid)) == 1

    # Two sets drop the splits from the members; back to a random split brings them back.
    comp = put(paired_body([(S2.eid, "VISp")], [(S1.eid, "CA1")]))
    assert comp["kind"] == "paired" and comp["splits"] == []
    comp = put(split_body([(S2.eid, "VISp")]))
    assert comp["splits"][0]["id"] == str(splits_of(cid, S2.eid)[0].id)

    other = create(client, exp_id, split_body([(S3.eid, "CA1")], name="Other"))
    assert (
        client.put(url(exp_id, other["id"]), json=split_body([(S3.eid, "CA1")])).status_code == 409
    )
    assert (
        client.put(url(exp_id, uuid.uuid4()), json=split_body([(S1.eid, "CA1")])).status_code == 404
    )


def test_reshuffle_moves_members_to_a_new_split(client, exp_id):
    comp = create(client, exp_id, split_body([(S1.eid, "CA1"), (S1.eid, "DG"), (S2.eid, "CA1")]))
    cid = comp["id"]
    old, other = comp["splits"]

    res = client.post(f"{url(exp_id, cid)}/splits/{S1.eid}/reshuffle")
    assert res.status_code == 201, res.text
    new = res.json()
    assert new["eid"] == str(S1.eid)
    assert new["id"] != old["id"] and new["seed"] != old["seed"]
    assert new["n_a"] + new["n_b"] == old["n_a"] + old["n_b"]

    comp = client.get(url(exp_id)).json()[0]
    assert comp["splits"] == [new, other]
    for group in ("A", "B"):
        assert [m["split_id"] for m in comp["groups"][group]] == [new["id"], new["id"], other["id"]]
    rows = splits_of(cid, S1.eid)
    assert [str(r.id) for r in rows] == [old["id"], new["id"]]  # the old row stays
    assert rows[0].group_a != rows[1].group_a


def test_reshuffle_404s(client, exp_id):
    split = create(client, exp_id, split_body([(S1.eid, "CA1")]))
    paired = create(client, exp_id, paired_body([(S1.eid, "CA1")], [(S2.eid, "CA1")], name="P"))

    def status(cid, eid, exp=exp_id):
        return client.post(f"{url(exp, cid)}/splits/{eid}/reshuffle").status_code

    assert status(split["id"], S2.eid) == 404  # session not in the comparison
    assert status(paired["id"], S1.eid) == 404  # two sets have no splits
    assert status(uuid.uuid4(), S1.eid) == 404
    assert status(split["id"], S1.eid, exp=uuid.uuid4()) == 404


def test_delete_comparison(client, exp_id):
    comp = create(client, exp_id, split_body([(S1.eid, "CA1")]))
    keep = create(client, exp_id, paired_body([(S1.eid, "CA1")], [(S2.eid, "CA1")], name="P"))
    assert client.delete(url(exp_id, comp["id"])).status_code == 204
    assert [c["id"] for c in client.get(url(exp_id)).json()] == [keep["id"]]
    assert splits_of(comp["id"], S1.eid) == []  # its splits go with it
    assert client.delete(url(exp_id, comp["id"])).status_code == 404
    assert client.get(f"/api/experiments/{exp_id}").json()["comparison_count"] == 1
