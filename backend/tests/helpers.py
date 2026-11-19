"""API calls the data, runs and worker tests share."""

from app.ibl.fake import FakeSession

SUBSET = {"kind": "subset"}


def items(*pairs: tuple[FakeSession, str]) -> list[dict]:
    return [{"eid": str(s.eid), "region": r} for s, r in pairs]


def put_pool(client, exp: str, pairs, **binning) -> dict:
    res = client.put(
        f"/api/experiments/{exp}/pool", json={"items": items(*pairs), "binning": binning}
    )
    assert res.status_code == 200, res.text
    return res.json()


def add_dataset(client, exp: str, name: str, op: dict, parent: str | None = None) -> list[dict]:
    body = {"name": name, "op": op, "parent_id": parent}
    res = client.post(f"/api/experiments/{exp}/datasets", json=body)
    assert res.status_code == 201, res.text
    return res.json()


def queue(client, exp: str, datasets: list[str], name="time-01", mode="time", **params) -> dict:
    body = {"name": name, "mode": mode, "dataset_ids": datasets, "params": params}
    res = client.post(f"/api/experiments/{exp}/runs", json=body)
    assert res.status_code == 201, res.text
    return res.json()
