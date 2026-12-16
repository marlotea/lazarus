"""CEBRA worker: polls Postgres for queued models and trains them, one at a time, and runs the
queued analyses when no model is waiting.

    cd backend && uv run python -m app.worker      # or: make worker

On start, models and analyses left `running` by a previous worker are marked failed ("worker
restarted mid-run"). A background thread upserts a heartbeat every 3 s (also while training, so
the UI keeps showing "Worker online"); the main loop claims the oldest queued model every 3 s,
with SKIP LOCKED so two workers never train the same one. A model trains on its frozen dataset
snapshot: preprocess each source (cached), join them if the dataset is merged, train, then
record one `model_outputs` row per source and the final loss. With no model queued, the loop
claims the oldest queued analysis and compares its models' embeddings (app.analysis.compare);
an analysis only lists models that had succeeded when it was queued. Any exception
fails the model or analysis with the last 2000 characters of the traceback. Ctrl-C / SIGTERM
fails the current one with "worker stopped". Each model logs to
`DATA_DIR/models/<model_id>/train.log` and each analysis to
`DATA_DIR/analyses/<analysis_id>/analysis.log`, next to its `result.npz`; a run's status
follows from its models.
"""

from __future__ import annotations

import logging
import os
import signal
import socket
import tempfile
import threading
import time
import traceback
import uuid
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from sqlalchemy import delete, func, select, text, update
from sqlalchemy.dialects.postgresql import insert

from app.analysis.phases import save_events
from app.analysis.run import CloudInput, PhaseCut, run_analysis
from app.data.spec import ResolvedDataset
from app.db import SessionLocal
from app.ibl.loaders import load_session_behaviour
from app.models import Analysis, AnalysisModel, Model, ModelOutput, WorkerHeartbeat
from app.pipeline.fit import Output, dataset_label, fit, preprocess_dataset
from app.schemas.analyses import AnalysisParams
from app.schemas.cebra import PARAMS_BY_MODE
from app.settings import get_settings

log = logging.getLogger("app.worker")

POLL_S = 3.0
ERROR_CHARS = 2000
RESTARTED = "worker restarted mid-run"
STOPPED = "worker stopped"

# Claim the oldest queued model that trains here (`app.arc` dispatches the `arc` ones). SKIP
# LOCKED means two workers never get the same one.
CLAIM_SQL = text(
    """
update models set status = 'running', started_at = now(), finished_at = null, error = null
where id = (select id from models where status = 'queued' and target = 'local'
            order by created_at, id limit 1 for update skip locked)
returning *;
"""
)

# Claim the oldest queued local analysis (`app.arc` dispatches the `arc` ones), as for models.
CLAIM_ANALYSIS_SQL = text(
    """
update analyses set status = 'running', started_at = now(), finished_at = null, error = null
where id = (select id from analyses where status = 'queued' and target = 'local'
            order by created_at, id limit 1 for update skip locked)
returning *;
"""
)


# --- database steps ---------------------------------------------------------------------


def fail_interrupted_models() -> list[uuid.UUID]:
    """Mark every `running` local model failed: its worker died without finishing it. ARC
    models keep running; their Slurm jobs do not depend on this process."""
    with SessionLocal() as db:
        ids = db.scalars(
            update(Model)
            .where(Model.status == "running", Model.target == "local")
            .values(status="failed", error=RESTARTED, finished_at=func.now())
            .returning(Model.id)
        ).all()
        db.commit()
    return list(ids)


def fail_interrupted_analyses() -> list[uuid.UUID]:
    """Mark every `running` local analysis failed, as for models. ARC analyses keep running;
    their Slurm jobs do not depend on this process."""
    with SessionLocal() as db:
        ids = db.scalars(
            update(Analysis)
            .where(Analysis.status == "running", Analysis.target == "local")
            .values(status="failed", error=RESTARTED, finished_at=func.now())
            .returning(Analysis.id)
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


def claim_analysis() -> dict[str, Any] | None:
    """Atomically move the oldest queued analysis to `running` and return its row."""
    with SessionLocal() as db:
        row = db.execute(CLAIM_ANALYSIS_SQL).mappings().first()
        db.commit()
    return dict(row) if row is not None else None


def finish_analysis(
    analysis_id: uuid.UUID,
    status: str,
    error: str | None = None,
    result: dict[str, Any] | None = None,
) -> None:
    """Final status, as `finish_model`."""
    with SessionLocal() as db:
        db.execute(
            update(Analysis)
            .where(Analysis.id == analysis_id, Analysis.status == "running")
            .values(status=status, error=error, result=result, finished_at=func.now())
        )
        db.commit()


def finish_model(model_id: uuid.UUID, status: str, error: str | None = None) -> None:
    """Final status. Only a model still `running` changes, so this is safe to call twice."""
    with SessionLocal() as db:
        db.execute(
            update(Model)
            .where(Model.id == model_id, Model.status == "running")
            .values(status=status, error=error, finished_at=func.now())
        )
        db.commit()


def record_output(
    model_id: uuid.UUID, outputs: Sequence[Output], final_loss: float, model_path: Path
) -> None:
    """The `model_outputs` rows and the model's success, in one transaction."""
    with SessionLocal() as db:
        db.add_all(
            ModelOutput(
                model_id=model_id,
                eid=o.eid,
                region=o.region,
                n_units=o.n_units,
                n_samples=o.n_samples,
                embedding_path=str(o.embedding_path),
            )
            for o in outputs
        )
        db.execute(
            update(Model)
            .where(Model.id == model_id, Model.status == "running")
            .values(
                status="succeeded",
                final_loss=final_loss,
                model_path=str(model_path),
                finished_at=func.now(),
            )
        )
        db.commit()


# --- one model --------------------------------------------------------------------------


def _train(model: Mapping[str, Any], data_dir: Path, out_dir: Path) -> None:
    dataset = ResolvedDataset.model_validate(model["dataset_snapshot"])
    mode = model["mode"]
    params = PARAMS_BY_MODE[mode].model_validate(model["params"])
    log.info(
        "model %s (%s): %s, merge %s",
        model["id"],
        mode,
        dataset_label(dataset),
        dataset.merge_method,
    )
    paths = preprocess_dataset(dataset, data_dir)
    record_output(model["id"], *fit(dataset, mode, params, paths, out_dir, data_dir))


@contextmanager
def _log_to(path: Path) -> Iterator[None]:
    """Copy the app's INFO logs to `path` while the block runs."""
    handler = logging.FileHandler(path)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    handler.setLevel(logging.INFO)
    app_logger = logging.getLogger("app")
    if app_logger.getEffectiveLevel() > logging.INFO:  # e.g. imported from a script
        app_logger.setLevel(logging.INFO)
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        yield
    finally:
        root.removeHandler(handler)
        handler.close()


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

    with _log_to(out_dir / "train.log"):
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
        log.info("model %s succeeded", model_id)
        return "succeeded"


def process_next_model(data_dir: Path | None = None) -> uuid.UUID | None:
    """Claim and train one queued model; None if nothing was queued."""
    model = claim_model()
    if model is None:
        return None
    execute_model(model, data_dir)
    return model["id"]


# --- one analysis -----------------------------------------------------------------------


def analysis_clouds(analysis_id: uuid.UUID) -> dict[str, list[tuple[int, Path]]]:
    """Per side, (seed, embedding path) of each model, in the order the analysis lists them
    (by seed). Raises when a model has no embedding or more than one."""
    with SessionLocal() as db:
        rows = db.execute(
            select(
                AnalysisModel.side,
                AnalysisModel.seed,
                AnalysisModel.model_id,
                ModelOutput.embedding_path,
            )
            .outerjoin(ModelOutput, ModelOutput.model_id == AnalysisModel.model_id)
            .where(AnalysisModel.analysis_id == analysis_id)
            .order_by(AnalysisModel.side, AnalysisModel.seed, AnalysisModel.model_id)
        ).all()
    paths: dict[tuple[str, int, uuid.UUID], set[str]] = defaultdict(set)
    for side, seed, model_id, path in rows:
        paths[side, seed, model_id].update([path] if path else [])
    out: dict[str, list[tuple[int, Path]]] = {"A": [], "B": []}
    for (side, seed, model_id), found in paths.items():
        if len(found) != 1:
            raise ValueError(
                f"Model {model_id} ({side}, seed {seed}) has {len(found)} embeddings; an "
                "analysis needs exactly one per model."
            )
        out[side].append((seed, Path(found.pop())))
    return out


def analysis_inputs(
    analysis_id: uuid.UUID,
    params: AnalysisParams,
    events_dir: Path | None = None,
) -> dict[str, list[CloudInput]]:
    """Per side, `CloudInput`s for `run_analysis`, including model ids and (when `phase_a` or
    `phase_b` is set) the labels/events files and window parameters for post-training phase
    cutting. Event arrays are written once per session into `events_dir`."""
    with SessionLocal() as db:
        rows = db.execute(
            select(
                AnalysisModel.side,
                AnalysisModel.seed,
                AnalysisModel.model_id,
                ModelOutput.embedding_path,
                Model.dataset_snapshot,
            )
            .join(Model, Model.id == AnalysisModel.model_id)
            .outerjoin(ModelOutput, ModelOutput.model_id == AnalysisModel.model_id)
            .where(AnalysisModel.analysis_id == analysis_id)
            .order_by(AnalysisModel.side, AnalysisModel.seed, AnalysisModel.model_id)
        ).all()
    paths: dict[tuple[str, int, uuid.UUID], set[str]] = defaultdict(set)
    snapshots: dict[uuid.UUID, dict[str, Any]] = {}
    for side, seed, model_id, path, snapshot in rows:
        paths[side, seed, model_id].update([path] if path else [])
        snapshots[model_id] = snapshot

    written_events: dict[uuid.UUID, Path] = {}
    out: dict[str, list[CloudInput]] = {"A": [], "B": []}
    for (side, seed, model_id), found in paths.items():
        if len(found) != 1:
            raise ValueError(
                f"Model {model_id} ({side}, seed {seed}) has {len(found)} embeddings; an "
                "analysis needs exactly one per model."
            )
        emb_path = Path(found.pop())
        phase = params.phase_a if side == "A" else params.phase_b
        phase_cut: PhaseCut | None = None
        if phase is not None:
            if events_dir is None:
                raise ValueError("events_dir is required for post-training phase cutting")
            dataset = ResolvedDataset.model_validate(snapshots[model_id])
            if len(dataset.sources) != 1:
                raise ValueError(
                    f"Model {model_id} merges {len(dataset.sources)} sources; "
                    "post-training phase cutting requires a single-source model."
                )
            if dataset.window.align_event != "stimOn_times":
                raise ValueError(
                    f"Model {model_id} is aligned to {dataset.window.align_event}; "
                    "post-training phase cutting requires stimOn_times."
                )
            eid = dataset.sources[0].eid
            events_path = written_events.get(eid)
            if events_path is None:
                events_path = events_dir / f"events_{eid}.npz"
                behaviour = load_session_behaviour(eid)
                save_events(events_path, behaviour.trials)
                written_events[eid] = events_path
            labels_path = emb_path.parent / "labels.npz"
            if not labels_path.is_file():
                raise FileNotFoundError(
                    f"Missing labels.npz next to {emb_path} (required for phase cutting)"
                )
            phase_cut = PhaseCut(
                phase=phase,
                labels_path=labels_path,
                events_path=events_path,
                pre_s=dataset.window.pre_s,
                post_s=dataset.window.post_s,
                bin_size_s=dataset.bin_size_ms / 1000,
            )
        out[side].append(
            CloudInput(seed=seed, path=emb_path, model_id=str(model_id), phase_cut=phase_cut)
        )
    return out


def _analyse(analysis: Mapping[str, Any], out_dir: Path) -> dict[str, Any]:
    params = AnalysisParams.model_validate(analysis["params"])
    metric = analysis["metric"]
    settings = get_settings()
    with tempfile.TemporaryDirectory() as tmp:
        sides = analysis_inputs(analysis["id"], params, events_dir=Path(tmp))
        log.info(
            "analysis %s: %s (%d models) vs %s (%d models), %s metric",
            analysis["id"],
            analysis["label_a"],
            len(sides["A"]),
            analysis["label_b"],
            len(sides["B"]),
            metric,
        )
        return run_analysis(
            sides,
            params,
            metric,
            out_dir,
            memory_bytes=int(settings.analysis_memory_gb * 2**30),
            max_workers=settings.analysis_threads or os.cpu_count() or 1,
        )


def execute_analysis(analysis: Mapping[str, Any], data_dir: Path | None = None) -> str:
    """Run a claimed analysis and set its final status; returns that status.
    KeyboardInterrupt fails it with "worker stopped" and is re-raised."""
    data_dir = data_dir or get_settings().data_dir
    analysis_id = analysis["id"]
    out_dir = data_dir / "analyses" / str(analysis_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    with SessionLocal() as db:
        db.execute(
            update(Analysis).where(Analysis.id == analysis_id).values(output_dir=str(out_dir))
        )
        db.commit()

    with _log_to(out_dir / "analysis.log"):
        try:
            result = _analyse(analysis, out_dir)
        except KeyboardInterrupt:
            log.warning("analysis %s: %s", analysis_id, STOPPED)
            finish_analysis(analysis_id, "failed", STOPPED)
            raise
        except Exception:
            tb = traceback.format_exc()
            log.error("analysis %s failed:\n%s", analysis_id, tb)
            finish_analysis(analysis_id, "failed", tb[-ERROR_CHARS:])
            return "failed"
        finish_analysis(analysis_id, "succeeded", result=result)
        log.info("analysis %s succeeded", analysis_id)
        return "succeeded"


def process_next_analysis(data_dir: Path | None = None) -> uuid.UUID | None:
    """Claim and run the oldest queued analysis; None if there was none."""
    analysis = claim_analysis()
    if analysis is None:
        return None
    execute_analysis(analysis, data_dir)
    return analysis["id"]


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
    for analysis_id in fail_interrupted_analyses():
        log.warning("analysis %s was left running: marked failed (%s)", analysis_id, RESTARTED)

    beat = HeartbeatThread(worker_id)
    beat.start()
    # What was claimed and is not yet handed to its execute_* function, with how to fail it.
    current: tuple[Any, uuid.UUID] | None = None
    try:
        while True:
            model = claim_model()
            if model is not None:
                current = (finish_model, model["id"])
                execute_model(model)
                current = None
                continue
            analysis = claim_analysis()
            if analysis is not None:
                current = (finish_analysis, analysis["id"])
                execute_analysis(analysis)
                current = None
                continue
            time.sleep(POLL_S)
    except KeyboardInterrupt:
        log.info("worker stopping")
        if current is not None:  # interrupted between claim and execute's handler
            finish, current_id = current
            finish(current_id, "failed", STOPPED)
    finally:
        beat.stopped.set()
        beat.join(timeout=5)
        try:
            remove_heartbeat(worker_id)
        except Exception as exc:
            log.warning("could not remove heartbeat: %s", exc)


if __name__ == "__main__":
    main()
