"""Comparisons API: dataset A vs dataset B."""

import pytest

from app.ibl.fake import fake_sessions
from app.settings import get_settings
from tests.helpers import SUBSET, add_dataset, put_pool

pytestmark = [
    pytest.mark.usefixtures("fake_catalog"),
    pytest.mark.skipif(not get_settings().ibl_fake, reason="needs IBL_FAKE=1"),
]

S0, S1 = fake_sessions()[:2]


@pytest.fixture
def setup(client, new_experiment):
    exp = new_experiment()
    put_pool(client, exp, [(S0, "CA1"), (S1, "CA1")])
    split = {
        "kind": "split",
        "by": "attribute",
        "field": "session",
        "a": [str(S0.eid)],
        "b": [str(S1.eid)],
    }
    a, b = add_dataset(client, exp, "Sessions", split)
    [c] = add_dataset(client, exp, "All", SUBSET)
    return exp, a["id"], b["id"], c["id"]


def test_create_list_update_delete(client, setup):
    exp, a, b, c = setup
    url = f"/api/experiments/{exp}/comparisons"
    res = client.post(url, json={"name": " C1 ", "dataset_a_id": a, "dataset_b_id": b})
    assert res.status_code == 201, res.text
    comp = res.json()
    assert (comp["name"], comp["dataset_a_id"], comp["dataset_b_id"]) == ("C1", a, b)
    assert client.get(url).json() == [comp]

    moved = client.put(
        f"{url}/{comp['id']}", json={"name": "C1", "dataset_a_id": c, "dataset_b_id": b}
    )
    assert moved.status_code == 200 and moved.json()["dataset_a_id"] == c
    assert client.delete(f"{url}/{comp['id']}").status_code == 204
    assert client.get(url).json() == []
    assert client.delete(f"{url}/{comp['id']}").status_code == 404


def test_rejects_same_dataset_foreign_dataset_and_taken_name(client, setup, new_experiment):
    exp, a, b, c = setup
    url = f"/api/experiments/{exp}/comparisons"
    assert (
        client.post(url, json={"name": "X", "dataset_a_id": a, "dataset_b_id": a}).status_code
        == 422
    )
    other = new_experiment()
    foreign = client.post(
        f"/api/experiments/{other}/comparisons",
        json={"name": "X", "dataset_a_id": a, "dataset_b_id": b},
    )
    assert foreign.status_code == 422 and foreign.json()["detail"][0]["loc"] == [
        "body",
        "dataset_a_id",
    ]
    assert (
        client.post(url, json={"name": "X", "dataset_a_id": a, "dataset_b_id": b}).status_code
        == 201
    )
    taken = client.post(url, json={"name": "X", "dataset_a_id": b, "dataset_b_id": c})
    assert taken.status_code == 409
