"""CEBRA worker: polls Postgres for queued models and trains them, one at a time.

    cd backend && uv run python -m app.worker      # or: make worker

On start, models left `running` by a previous worker are marked failed ("worker restarted
mid-run"). A background thread upserts a heartbeat every 3 s (also while training, so the UI
keeps showing "Worker online"); the main loop claims the oldest queued model every 3 s, with
SKIP LOCKED so two workers never train the same one. A model trains on its frozen dataset
snapshot: preprocess (cached), train, record a `model_outputs` row and its final loss. Any
exception fails the model with the last 2000 characters of the traceback. Ctrl-C / SIGTERM
fails the current model with "worker stopped". Each model logs to
`DATA_DIR/models/<model_id>/train.log`; a run's status follows from its models.
"""

from __future__ import annotations

import logging
import os
import signal
import socket
import threading
import time
import traceback
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from sqlalchemy import delete, func, text, update
from sqlalchemy.dialects.postgresql import insert

from app.data.spec import ResolvedDataset
from app.db import SessionLocal
from app.models import Model, ModelOutput, WorkerHeartbeat
from app.pipeline.cebra_train import TrainResult, train_group
from app.pipeline.preprocess import preprocess_item
from app.schemas.cebra import PARAMS_BY_MODE
from app.settings import get_settings

log = logging.getLogger("app.worker")

POLL_S = 3.0
ERROR_CHARS = 2000
RESTARTED = "worker restarted mid-run"
STOPPED = "worker stopped"

# Claim the oldest queued model. SKIP LOCKED means two workers never get the same one.
CLAIM_SQL = text(
    """
update models set status = 'running', started_at = now(), finished_at = null, error = null
where id = (select id from models where status = 'queued'
            order by created_at, id limit 1 for update skip locked)
returning *;
"""
)


# --- database steps ---------------------------------------------------------------------


def fail_interrupted_models() -> list[uuid.UUID]:
    """Mark every `running` model failed: its worker died without finishing it."""
    with SessionLocal() as db:
        ids = db.scalars(
            update(Model)
            .where(Model.status == "running")
            .values(status="failed", error=RESTARTED, finished_at=func.now())
            .returning(Model.id)
        ).all()
        db.commit()
    return list(ids)


def heartbeat(worker_id: str) -> None:
    stmt = insert(WorkerHeartbeat).values(worker_id=worker_id, last_seen=func.now())
    stmt = stmt.on_conflict_do_update(
        index_elements=[WorkerHeartbeat.worker_id], set_={"last_seen": func.now()}
    )
    with SessionLocal() as db:
        db.execute(stmt)
        db.commit()


def remove_heartbeat(worker_id: str) -> None:
    with SessionLocal() as db:
        db.execute(delete(WorkerHeartbeat).where(WorkerHeartbeat.worker_id == worker_id))
        db.commit()


def claim_model() -> dict[str, Any] | None:
    """Atomically move the oldest queued model to `running` and return its row."""
    with SessionLocal() as db:
        row = db.execute(CLAIM_SQL).mappings().first()
        db.commit()
    return dict(row) if row is not None else None


def finish_model(model_id: uuid.UUID, status: str, error: str | None = None) -> None:
    """Final status. Only a model still `running` changes, so this is safe to call twice."""
    with SessionLocal() as db:
        db.execute(
            update(Model)
            .where(Model.id == model_id, Model.status == "running")
            .values(status=status, error=error, finished_at=func.now())
        )
        db.commit()


def record_output(model_id: uuid.UUID, dataset: ResolvedDataset, result: TrainResult) -> None:
    """The `model_outputs` row and the model's success, in one transaction."""
    source = dataset.sources[0]
    with SessionLocal() as db:
        db.add(
            ModelOutput(
                model_id=model_id,
                eid=source.eid,
                region=source.region,
                n_units=result.n_units,
                n_samples=result.n_samples,
                embedding_path=str(result.embedding_path),
            )
        )
        db.execute(
            update(Model)
            .where(Model.id == model_id, Model.status == "running")
            .values(
                status="succeeded",
                final_loss=result.final_loss,
                model_path=str(result.model_path),
                finished_at=func.now(),
            )
        )
        db.commit()


# --- one model --------------------------------------------------------------------------


def _train(model: Mapping[str, Any], data_dir: Path, out_dir: Path) -> None:
    dataset = ResolvedDataset.model_validate(model["dataset_snapshot"])
    [source] = dataset.sources  # one per model until a merge joins sources
    params = PARAMS_BY_MODE[model["mode"]].model_validate(model["params"])
    what = f"{source.subject} {source.session_date} {source.region}"
    log.info(
        "model %s (%s): %s, %d trials", model["id"], model["mode"], what, len(source.trial_ids)
    )
    npz = preprocess_item(
        source.eid, source.region, source.pids, source.trial_ids, dataset.binning, data_dir
    )
    result = train_group(npz, model["mode"], params, out_dir, label=what)
    record_output(model["id"], dataset, result)


def execute_model(model: Mapping[str, Any], data_dir: Path | None = None) -> str:
    """Train a claimed model and set its final status; returns that status.
    KeyboardInterrupt fails the model with "worker stopped" and is re-raised."""
    data_dir = data_dir or get_settings().data_dir
    model_id = model["id"]
    out_dir = data_dir / "models" / str(model_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    with SessionLocal() as db:
        db.execute(update(Model).where(Model.id == model_id).values(output_dir=str(out_dir)))
        db.commit()

    handler = logging.FileHandler(out_dir / "train.log")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    handler.setLevel(logging.INFO)
    app_logger = logging.getLogger("app")
    if app_logger.getEffectiveLevel() > logging.INFO:  # e.g. imported from a script
        app_logger.setLevel(logging.INFO)
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        _train(model, data_dir, out_dir)
    except KeyboardInterrupt:
        log.warning("model %s: %s", model_id, STOPPED)
        finish_model(model_id, "failed", STOPPED)
        raise
    except Exception:
        tb = traceback.format_exc()
        log.error("model %s failed:\n%s", model_id, tb)
        finish_model(model_id, "failed", tb[-ERROR_CHARS:])
        return "failed"
    else:
        log.info("model %s succeeded", model_id)
        return "succeeded"
    finally:
        root.removeHandler(handler)
        handler.close()


def process_next_model(data_dir: Path | None = None) -> uuid.UUID | None:
    """Claim and train one queued model; None if nothing was queued."""
    model = claim_model()
    if model is None:
        return None
    execute_model(model, data_dir)
    return model["id"]


# --- loop -------------------------------------------------------------------------------


class HeartbeatThread(threading.Thread):
    """Upserts the heartbeat every POLL_S seconds until stopped."""

    def __init__(self, worker_id: str) -> None:
        super().__init__(name="heartbeat", daemon=True)
        self.worker_id = worker_id
        self.stopped = threading.Event()

    def run(self) -> None:
        while True:
            try:
                heartbeat(self.worker_id)
            except Exception as exc:  # DB hiccup: keep beating
                log.warning("heartbeat failed: %s", exc)
            if self.stopped.wait(POLL_S):
                return


def _raise_interrupt(signum: int, frame: object) -> None:
    """Ctrl-C / SIGTERM: stop once. Later signals are ignored so they cannot cut the cleanup
    short (`make worker` stopped with a signal to its process group delivers it twice: once
    directly and once forwarded by `uv run`), which would leave the model or heartbeat behind."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise KeyboardInterrupt


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    signal.signal(signal.SIGINT, _raise_interrupt)
    signal.signal(signal.SIGTERM, _raise_interrupt)
    settings = get_settings()
    worker_id = f"{socket.gethostname()}:{os.getpid()}"
    log.info(
        "worker %s starting (IBL_FAKE=%s, DATA_DIR=%s)",
        worker_id,
        settings.ibl_fake,
        settings.data_dir,
    )
    for model_id in fail_interrupted_models():
        log.warning("model %s was left running: marked failed (%s)", model_id, RESTARTED)

    beat = HeartbeatThread(worker_id)
    beat.start()
    current: uuid.UUID | None = None
    try:
        while True:
            model = claim_model()
            if model is None:
                time.sleep(POLL_S)
                continue
            current = model["id"]
            execute_model(model)
            current = None
    except KeyboardInterrupt:
        log.info("worker stopping")
        if current is not None:  # interrupted between claim and execute_model's handler
            finish_model(current, "failed", STOPPED)
    finally:
        beat.stopped.set()
        beat.join(timeout=5)
        try:
            remove_heartbeat(worker_id)
        except Exception as exc:
            log.warning("could not remove heartbeat: %s", exc)


if __name__ == "__main__":
    main()
