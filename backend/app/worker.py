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
import threading
import time
import traceback
import uuid
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import delete, func, select, text, update
from sqlalchemy.dialects.postgresql import insert

from app.analysis import compare
from app.data.spec import MultiSession, PseudoPopulation, ResolvedDataset, Source
from app.db import SessionLocal
from app.models import Analysis, AnalysisModel, Model, ModelOutput, WorkerHeartbeat
from app.pipeline.cebra_train import train_group, train_multi_session
from app.pipeline.merge import SourceData, by_session, merged_npz, stack_regions
from app.pipeline.preprocess import load_preprocessed, preprocess_item
from app.schemas.analyses import AnalysisParams
from app.schemas.cebra import PARAMS_BY_MODE, CebraParams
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

# Claim the oldest queued analysis, as for models.
CLAIM_ANALYSIS_SQL = text(
    """
update analyses set status = 'running', started_at = now(), finished_at = null, error = null
where id = (select id from analyses where status = 'queued'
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


def fail_interrupted_analyses() -> list[uuid.UUID]:
    """Mark every `running` analysis failed, as for models."""
    with SessionLocal() as db:
        ids = db.scalars(
            update(Analysis)
            .where(Analysis.status == "running")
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


@dataclass(frozen=True)
class Output:
    """One `model_outputs` row: what one source of the model contributed, and the embedding it
    is part of. Merged sources of one population share an embedding; the sessions of a
    multi-session model each have their own."""

    eid: uuid.UUID
    region: str
    n_units: int
    n_samples: int
    embedding_path: Path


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


def source_label(s: Source) -> str:
    return f"{s.subject} {s.session_date} {s.region}"


def dataset_label(dataset: ResolvedDataset) -> str:
    """What a model is called in its log and in a training error."""
    return " + ".join(source_label(s) for s in dataset.sources)


def _one_source(
    dataset: ResolvedDataset, mode: str, params: CebraParams, paths: list[Path], out_dir: Path
) -> tuple[list[Output], float, Path]:
    """Today's model: one source, one embedding."""
    [source] = dataset.sources
    [npz] = paths
    r = train_group(npz, mode, params, out_dir, label=source_label(source))
    outputs = [Output(source.eid, source.region, r.n_units, r.n_samples, r.embedding_path)]
    return outputs, r.final_loss, r.model_path


def _pseudo_population(
    dataset: ResolvedDataset,
    mode: str,
    params: CebraParams,
    paths: list[Path],
    out_dir: Path,
    data_dir: Path,
    seed: int,
) -> tuple[list[Output], float, Path]:
    """One population: one embedding over the joined matrix. Every source gets a row with its
    own units, all pointing at that embedding."""
    parts = [(s.eid, s.region, p) for s, p in zip(dataset.sources, paths, strict=True)]
    joined = merged_npz(parts, seed, data_dir)
    r = train_group(joined, mode, params, out_dir, label=dataset_label(dataset))
    with np.load(joined, allow_pickle=False) as d:
        unit_eid, unit_region = d["unit_eid"], d["unit_region"]
    outputs = [
        Output(
            s.eid,
            s.region,
            int(np.count_nonzero((unit_eid == str(s.eid)) & (unit_region == s.region))),
            r.n_samples,
            r.embedding_path,
        )
        for s in dataset.sources
    ]
    return outputs, r.final_loss, r.model_path


def _multi_session(
    dataset: ResolvedDataset, mode: str, params: CebraParams, paths: list[Path], out_dir: Path
) -> tuple[list[Output], float, Path]:
    """One model over every session; each session keeps its own units and embedding."""
    parts = [
        SourceData(s.eid, s.region, load_preprocessed(p))
        for s, p in zip(dataset.sources, paths, strict=True)
    ]
    groups = by_session(parts)
    sessions = [stack_regions(group) for group in groups]
    r = train_multi_session(sessions, mode, params, out_dir, label=dataset_label(dataset))
    outputs = [
        Output(
            part.eid,
            part.region,
            part.arrays["X"].shape[1],
            session.n_samples,
            session.embedding_path,
        )
        for group, session in zip(groups, r.sessions, strict=True)
        for part in group
    ]
    return outputs, r.final_loss, r.model_path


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
    paths = [
        preprocess_item(s.eid, s.region, s.pids, s.trial_ids, dataset.binning, data_dir)
        for s in dataset.sources
    ]
    if isinstance(dataset.merge, PseudoPopulation):
        result = _pseudo_population(
            dataset, mode, params, paths, out_dir, data_dir, dataset.merge.seed
        )
    elif isinstance(dataset.merge, MultiSession):
        result = _multi_session(dataset, mode, params, paths, out_dir)
    else:
        result = _one_source(dataset, mode, params, paths, out_dir)
    record_output(model["id"], *result)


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


def _analyse(analysis: Mapping[str, Any], out_dir: Path) -> dict[str, Any]:
    params = AnalysisParams.model_validate(analysis["params"])
    metric = analysis["metric"]
    sides = analysis_clouds(analysis["id"])
    settings = get_settings()
    log.info(
        "analysis %s: %s (%d models) vs %s (%d models), %s metric",
        analysis["id"],
        analysis["label_a"],
        len(sides["A"]),
        analysis["label_b"],
        len(sides["B"]),
        metric,
    )
    clouds = {
        side: [compare.load_cloud(p, params.max_points or None, params.seed) for _, p in found]
        for side, found in sides.items()
    }
    result = compare.compare(
        clouds["A"],
        clouds["B"],
        compare.Settings(
            metric=metric,
            normalize=params.normalize,
            n_quantile=params.n_quantile,
            n_permutations=params.n_permutations,
            min_cluster_size=params.min_cluster_size,
            min_samples=params.min_samples,
            seed=params.seed,
            memory_bytes=int(settings.analysis_memory_gb * 2**30),
            max_workers=settings.analysis_threads or os.cpu_count() or 1,
        ),
    )
    seeds = [seed for side in ("A", "B") for seed, _ in sides[side]]
    np.savez(out_dir / "result.npz", **result.arrays(), seeds=np.asarray(seeds))
    log.info(
        "between %.6g, within %s, ratio %s, p %s",
        result.between,
        _fmt(result.within, ".6g"),
        _fmt(result.ratio, ".3f"),
        _fmt(result.p_value, ".4g"),
    )
    return result.summary() | {"metric": metric, "seeds": seeds}


def _fmt(value: float | None, spec: str) -> str:
    return "n/a" if value is None else format(value, spec)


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
