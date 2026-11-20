"""Worker: claim, a whole fake run, failure handling. Needs the test database and IBL_FAKE=1.
Outputs go to pytest's tmp_path, not DATA_DIR."""

import threading
import uuid

import numpy as np
import pytest
from sqlalchemy import func, select, update

from app import worker
from app.db import SessionLocal
from app.ibl.fake import fake_sessions, fake_valid_trials
from app.models import Model, ModelOutput
from app.settings import get_settings
from tests.helpers import add_dataset, put_pool, queue

pytestmark = [
    pytest.mark.usefixtures("fake_catalog"),
    pytest.mark.skipif(not get_settings().ibl_fake, reason="needs IBL_FAKE=1"),
]

S = fake_sessions()[2]  # FAKE02: CA1 37, DG 29, PO 18 units
S0 = fake_sessions()[0]  # FAKE01: CA1 64, DG 41, LP 23 units
FAST = {"model_architecture": "offset5-model", "batch_size": 64, "max_iterations": 100}
PSEUDO = {"kind": "merge", "method": "pseudo_population", "seed": 3}
MULTI = {"kind": "merge", "method": "multi_session"}
MERGE_BINS = 7  # 200 ms bins over the default 1.5 s window


@pytest.fixture
def halves(client, new_experiment):
    """An experiment with S's PO and DG in the pool (50 ms bins) split by trials."""
    exp = new_experiment()
    put_pool(client, exp, [(S, "PO"), (S, "DG")], bin_size_ms=50)
    a, b = add_dataset(client, exp, "Halves", {"kind": "split", "by": "trials", "seed": 3})
    return exp, [a["id"], b["id"]]


def models_of(client, exp, run_id) -> list[Model]:
    detail = client.get(f"/api/experiments/{exp}/runs/{run_id}").json()
    with SessionLocal() as db:
        return [db.get(Model, uuid.UUID(m["id"])) for m in detail["models"]]


def drain(tmp_path) -> int:
    n = 0
    while worker.process_next_model(tmp_path) is not None:
        n += 1
    return n


def test_claim_never_hands_one_model_to_two_callers(client, halves):
    exp, datasets = halves
    run = queue(client, exp, datasets[:1], **FAST)  # PO and DG of group A: two models
    barrier = threading.Barrier(3)
    claimed: list[dict | None] = []
    lock = threading.Lock()

    def claim():
        barrier.wait()
        row = worker.claim_model()
        with lock:
            claimed.append(row)

    threads = [threading.Thread(target=claim) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    rows = [r for r in claimed if r is not None]
    assert len(claimed) == 3 and len(rows) == 2
    assert len({r["id"] for r in rows}) == 2 and {r["status"] for r in rows} == {"running"}
    assert {m.id for m in models_of(client, exp, run["id"])} == {r["id"] for r in rows}
    assert worker.claim_model() is None
    assert client.get(f"/api/experiments/{exp}/runs").json()[0]["status"] == "running"


def test_fake_models_train_and_a_second_queue_reuses_them(client, halves, tmp_path):
    exp, datasets = halves
    params = FAST | {"output_dimension": 3, "discrete_label": "choice"}
    run = queue(client, exp, datasets, "beh-01", "behaviour", **params)
    assert drain(tmp_path) == 4

    runs = client.get(f"/api/experiments/{exp}/runs").json()
    assert (runs[0]["status"], runs[0]["progress"]) == ("succeeded", {"done": 4, "total": 4})
    n_valid = len(fake_valid_trials(S.eid))
    n_a = round(n_valid * 0.5)
    models = models_of(client, exp, run["id"])
    for m in models:
        assert m.status == "succeeded", m.error
        assert m.final_loss is not None and np.isfinite(m.final_loss)
        folder = tmp_path / "models" / str(m.id)
        assert m.output_dir == str(folder) and m.model_path == str(folder / "model.pt")
        assert "succeeded" in (folder / "train.log").read_text()
        with SessionLocal() as db:
            [out] = db.scalars(select(ModelOutput).where(ModelOutput.model_id == m.id)).all()
        n_trials = len(m.dataset_snapshot["sources"][0]["trial_ids"])
        assert n_trials in (n_a, n_valid - n_a)
        assert (out.n_units, out.n_samples) == (S.regions[out.region], 30 * n_trials)  # 50 ms
        assert np.load(out.embedding_path).shape == (out.n_samples, 3)
        labels = np.load(folder / "labels.npz")
        assert set(np.unique(labels["discrete"])) <= {0, 1}

    cached = sorted(p.name for p in (tmp_path / "preprocess").iterdir())
    assert len(cached) == 4
    again = queue(client, exp, datasets, "beh-02", "behaviour", **params)
    assert again["reused"] == 4 and again["status"] == "succeeded"
    assert drain(tmp_path) == 0

    # Another config trains new models from the same preprocessed files.
    queue(client, exp, datasets, "time-01", **FAST)
    assert drain(tmp_path) == 4
    assert sorted(p.name for p in (tmp_path / "preprocess").iterdir()) == cached


def outputs_of(client, exp, model_id) -> list[dict]:
    """The model's output rows as the detail panel lists them: in source order."""
    res = client.get(f"/api/experiments/{exp}/models/{model_id}")
    assert res.status_code == 200, res.text
    return res.json()["outputs"]


def test_merged_datasets_train_one_model_with_a_row_per_source(client, new_experiment, tmp_path):
    """Both merge methods on FAKE01 (CA1 + DG) and FAKE02 (CA1): one model each, one
    `model_outputs` row per source, and the per-source npz cache shared by both."""
    exp = new_experiment()
    put_pool(client, exp, [(S0, "CA1"), (S0, "DG"), (S, "CA1")], bin_size_ms=200)
    n0, n2 = (len(fake_valid_trials(s.eid)) for s in (S0, S))
    joined = min(n0, n2)

    [pseudo] = add_dataset(client, exp, "One population", PSEUDO)
    assert pseudo["summary"]["trials"] == joined
    run = queue(client, exp, [pseudo["id"]], "pseudo-01", **(FAST | {"output_dimension": 3}))
    assert drain(tmp_path) == 1
    [m] = models_of(client, exp, run["id"])
    assert m.status == "succeeded", m.error
    assert m.model_path == str(tmp_path / "models" / str(m.id) / "model.pt")

    rows = outputs_of(client, exp, m.id)
    assert [(o["eid"], o["region"]) for o in rows] == [
        (str(S0.eid), "CA1"),
        (str(S0.eid), "DG"),
        (str(S.eid), "CA1"),
    ]
    # Every source is part of the one embedding, with its own units in it.
    assert [o["n_units"] for o in rows] == [
        S0.regions["CA1"],
        S0.regions["DG"],
        S.regions["CA1"],
    ]
    assert {o["n_samples"] for o in rows} == {joined * MERGE_BINS}
    assert len({o["embedding_path"] for o in rows}) == 1
    assert np.load(rows[0]["embedding_path"]).shape == (joined * MERGE_BINS, 3)
    [merged_file] = list((tmp_path / "merged").iterdir())
    with np.load(merged_file, allow_pickle=False) as d:
        assert d["X"].shape == (joined * MERGE_BINS, sum(o["n_units"] for o in rows))
        assert d["joined_trials"].shape == (joined, 2)
    cached = sorted(p.name for p in (tmp_path / "preprocess").iterdir())
    assert len(cached) == 3

    [multi] = add_dataset(client, exp, "Multi", MULTI)
    beh = FAST | {"output_dimension": 3, "continuous_labels": ["time_in_trial"]}
    run2 = queue(client, exp, [multi["id"]], "multi-01", "behaviour", **beh)
    assert drain(tmp_path) == 1
    [m2] = models_of(client, exp, run2["id"])
    assert m2.status == "succeeded", m2.error
    folder = tmp_path / "models" / str(m2.id)
    assert m2.final_loss is not None and np.isfinite(m2.final_loss)

    rows2 = outputs_of(client, exp, m2.id)
    # One embedding per session; FAKE01's two regions share it and keep their own units.
    assert [o["n_units"] for o in rows2] == [
        S0.regions["CA1"],
        S0.regions["DG"],
        S.regions["CA1"],
    ]
    assert [o["n_samples"] for o in rows2] == [n0 * MERGE_BINS, n0 * MERGE_BINS, n2 * MERGE_BINS]
    assert [o["embedding_path"] for o in rows2] == [
        str(folder / "embedding_0.npy"),
        str(folder / "embedding_0.npy"),
        str(folder / "embedding_1.npy"),
    ]
    assert np.load(rows2[0]["embedding_path"]).shape == (n0 * MERGE_BINS, 3)
    assert np.load(rows2[2]["embedding_path"]).shape == (n2 * MERGE_BINS, 3)
    assert sorted(p.name for p in (tmp_path / "preprocess").iterdir()) == cached

    # Both merged models are cached by their key like any other.
    pseudo_params = FAST | {"output_dimension": 3}
    assert queue(client, exp, [pseudo["id"]], "pseudo-02", **pseudo_params)["reused"] == 1
    assert queue(client, exp, [multi["id"]], "multi-02", "behaviour", **beh)["reused"] == 1
    assert drain(tmp_path) == 0


def test_too_few_rows_fails_with_message(client, new_experiment, tmp_path):
    exp = new_experiment()
    # 1 s bins over a 1.5 s window: one row per trial, ~340 rows < 4096.
    put_pool(client, exp, [(S, "PO")], bin_size_ms=1000)
    [all_] = add_dataset(client, exp, "PO", {"kind": "subset"})
    run = queue(client, exp, [all_["id"]], **(FAST | {"batch_size": 4096}))
    assert drain(tmp_path) == 1
    [m] = models_of(client, exp, run["id"])
    assert m.status == "failed" and m.finished_at is not None
    assert "fewer than batch_size 4096" in m.error
    assert "Traceback" in m.error and len(m.error) <= worker.ERROR_CHARS
    assert client.get(f"/api/experiments/{exp}/runs").json()[0]["status"] == "failed"


def test_running_models_fail_on_restart(client, halves):
    exp, datasets = halves
    run = queue(client, exp, datasets[:1], **FAST)
    [first, _] = models_of(client, exp, run["id"])
    with SessionLocal() as db:
        db.execute(update(Model).where(Model.id == first.id).values(status="running"))
        db.commit()
    assert worker.fail_interrupted_models() == [first.id]
    with SessionLocal() as db:
        m = db.get(Model, first.id)
        assert (m.status, m.error) == ("failed", worker.RESTARTED)


def test_heartbeat_upserts():
    wid = f"test-{uuid.uuid4()}"
    try:
        worker.heartbeat(wid)
        worker.heartbeat(wid)
        with SessionLocal() as db:
            n = db.scalar(
                select(func.count())
                .select_from(worker.WorkerHeartbeat)
                .where(worker.WorkerHeartbeat.worker_id == wid)
            )
        assert n == 1
    finally:
        worker.remove_heartbeat(wid)


def test_stop_signal_interrupts_once_then_is_ignored():
    """A second SIGTERM/SIGINT during shutdown must not interrupt the cleanup."""
    import signal

    saved = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        with pytest.raises(KeyboardInterrupt):
            worker._raise_interrupt(signal.SIGTERM, None)
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_IGN
        assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN
    finally:
        for s, handler in saved.items():
            signal.signal(s, handler)
