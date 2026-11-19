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
FAST = {"model_architecture": "offset5-model", "batch_size": 64, "max_iterations": 100}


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
