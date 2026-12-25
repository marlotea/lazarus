"""The ARC dispatcher: submits queued `arc` models and analyses as Slurm jobs and records them
when done. See `app.arc` for the steps.

    cd backend && uv run python -m app.arc      # or: make arc
"""

from __future__ import annotations

import json
import logging
import shlex
import shutil
import signal
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

from sqlalchemy import func, select, text, update

from app.arc import job, slurm
from app.arc.slurm import JobPaths, Remote, SshRemote, submit_command
from app.data.spec import ResolvedDataset
from app.db import SessionLocal
from app.models import Analysis, Model
from app.pipeline.fit import Output, preprocess_dataset
from app.schemas.analyses import AnalysisParams
from app.settings import Settings, get_settings
from app.worker import (
    ERROR_CHARS,
    RESTARTED,
    analysis_inputs,
    finish_analysis,
    finish_model,
    record_output,
)

log = logging.getLogger("app.arc")

CLAIM_ARC_SQL = text(
    """
update models set status = 'running', started_at = now(), finished_at = null, error = null,
                  slurm_job_id = null
where id = (select id from models where status = 'queued' and target = 'arc'
            order by created_at, id limit 1 for update skip locked)
returning *;
"""
)

CLAIM_ARC_ANALYSIS_SQL = text(
    """
update analyses set status = 'running', started_at = now(), finished_at = null, error = null,
                    slurm_job_id = null
where id = (select id from analyses where status = 'queued' and target = 'arc'
            order by created_at, id limit 1 for update skip locked)
returning *;
"""
)

DRY_RUN = (
    "ARC dry run: nothing was submitted. The job files and the commands that would run are in "
    "{bundle}. Set ARC_DRY_RUN=0 to submit, then queue the run again."
)

DRY_RUN_ANALYSIS = (
    "ARC dry run: nothing was submitted. The job files and the commands that would run are in "
    "{bundle}. Set ARC_DRY_RUN=0 to submit."
)


class Dispatcher:
    def __init__(self, settings: Settings, remote: Remote | None = None) -> None:
        self.settings = settings
        self.remote = remote or SshRemote(settings.arc_host)

    # --- submit models -----------------------------------------------------------------

    def claim(self) -> dict[str, Any] | None:
        with SessionLocal() as db:
            row = db.execute(CLAIM_ARC_SQL).mappings().first()
            db.commit()
        return dict(row) if row is not None else None

    def bundle(self, model: dict[str, Any]) -> tuple[Path, JobPaths]:
        """Preprocess here and write `DATA_DIR/arc/<id>/`: job.json, inputs, submit.sh."""
        s = self.settings
        model_id = str(model["id"])
        local = s.data_dir / "arc" / model_id
        shutil.rmtree(local, ignore_errors=True)
        (local / "inputs").mkdir(parents=True)
        dataset = ResolvedDataset.model_validate(model["dataset_snapshot"])
        names = []
        for i, path in enumerate(preprocess_dataset(dataset, s.data_dir)):
            names.append(f"{i:03d}_{path.name}")
            shutil.copy2(path, local / "inputs" / names[-1])
        job.write_job(local, model, names)
        paths = JobPaths(s.arc_dir, model_id, "models")
        script = slurm.batch_script(
            paths, s.arc_job_account, s.arc_job_args, s.arc_setup, s.arc_python_cmd
        )
        (local / "submit.sh").write_text(script)
        return local, paths

    def submit(self, model: dict[str, Any]) -> None:
        """Bundle a claimed model and submit it (or, in a dry run, write the commands)."""
        model_id = model["id"]
        if not self.settings.arc_account:
            raise RuntimeError("ARC_ACCOUNT is not set (e.g. st-<pi>-1); see docs/arc.md")
        local, paths = self.bundle(model)
        code = slurm.BACKEND_DIR / "app"
        out_dir = self._out_dir(model_id)
        if self.settings.arc_dry_run:
            self._write_commands(local, paths, code, out_dir)
            log.info("model %s: dry run, job files in %s", model_id, local)
            finish_model(model_id, "failed", DRY_RUN.format(bundle=local))
            return
        self.remote.push(code, f"{paths.code}/app")
        self.remote.push(local, paths.bundle)
        jid = slurm.job_id(self.remote.run(submit_command(paths)))
        with SessionLocal() as db:
            db.execute(
                update(Model)
                .where(Model.id == model_id)
                .values(slurm_job_id=jid, output_dir=str(out_dir))
            )
            db.commit()
        log.info("model %s: submitted Slurm job %s", model_id, jid)

    # --- submit analyses ---------------------------------------------------------------

    def claim_analysis(self) -> dict[str, Any] | None:
        with SessionLocal() as db:
            row = db.execute(CLAIM_ARC_ANALYSIS_SQL).mappings().first()
            db.commit()
        return dict(row) if row is not None else None

    def bundle_analysis(self, analysis: dict[str, Any]) -> tuple[Path, JobPaths]:
        """Gather embeddings (plus labels and event times when cutting phases) and write
        `DATA_DIR/arc/analyses/<id>/`: job.json, inputs, submit.sh (CPU job under
        `ARC_ACCOUNT`)."""
        s = self.settings
        analysis_id = str(analysis["id"])
        local = s.data_dir / "arc" / "analyses" / analysis_id
        shutil.rmtree(local, ignore_errors=True)
        inputs_dir = local / "inputs"
        inputs_dir.mkdir(parents=True)
        params = AnalysisParams.model_validate(analysis["params"])
        sides = analysis_inputs(analysis["id"], params, events_dir=inputs_dir)
        bundled: dict[str, list[dict[str, Any]]] = {}
        for side, entries in sides.items():
            bundled[side] = []
            for i, item in enumerate(entries):
                name = f"{side}_{i:03d}_{item.path.name}"
                shutil.copy2(item.path, inputs_dir / name)
                entry: dict[str, Any] = {
                    "seed": item.seed,
                    "file": name,
                    "model_id": item.model_id,
                }
                if item.phase_cut is not None:
                    pc = item.phase_cut
                    labels_name = f"{side}_{i:03d}_{pc.labels_path.name}"
                    shutil.copy2(pc.labels_path, inputs_dir / labels_name)
                    entry["phase_cut"] = {
                        "phase": pc.phase,
                        "labels_file": labels_name,
                        "events_file": pc.events_path.name,
                        "pre_s": pc.pre_s,
                        "post_s": pc.post_s,
                        "bin_size_s": pc.bin_size_s,
                    }
                bundled[side].append(entry)
        job.write_analysis_job(local, analysis, bundled)
        paths = JobPaths(s.arc_dir, analysis_id, "analyses")
        script = slurm.batch_script(
            paths,
            s.arc_account,
            s.arc_analysis_sbatch_args,
            s.arc_setup,
            s.arc_python_cmd,
            single_threaded_blas=True,
        )
        (local / "submit.sh").write_text(script)
        return local, paths

    def submit_analysis(self, analysis: dict[str, Any]) -> None:
        """Bundle a claimed analysis and submit it (or, in a dry run, write the commands)."""
        analysis_id = analysis["id"]
        if not self.settings.arc_account:
            raise RuntimeError("ARC_ACCOUNT is not set (e.g. st-<pi>-1); see docs/arc.md")
        local, paths = self.bundle_analysis(analysis)
        code = slurm.BACKEND_DIR / "app"
        out_dir = self._analysis_out_dir(analysis_id)
        if self.settings.arc_dry_run:
            self._write_commands(local, paths, code, out_dir)
            log.info("analysis %s: dry run, job files in %s", analysis_id, local)
            finish_analysis(analysis_id, "failed", DRY_RUN_ANALYSIS.format(bundle=local))
            return
        self.remote.push(code, f"{paths.code}/app")
        self.remote.push(local, paths.bundle)
        jid = slurm.job_id(self.remote.run(submit_command(paths)))
        with SessionLocal() as db:
            db.execute(
                update(Analysis)
                .where(Analysis.id == analysis_id)
                .values(slurm_job_id=jid, output_dir=str(out_dir))
            )
            db.commit()
        log.info("analysis %s: submitted Slurm job %s", analysis_id, jid)

    def _write_commands(self, local: Path, paths: JobPaths, code: Path, out_dir: Path) -> None:
        remote = self.remote if isinstance(self.remote, SshRemote) else SshRemote("<host>")
        cmds = [
            *remote.commands_push(code, f"{paths.code}/app"),
            *remote.commands_push(local, paths.bundle),
            remote.command_run(submit_command(paths)),
            remote.command_run("sacct -n -X -P -o State -j <job id>"),
            *remote.commands_pull(paths.out, out_dir),
        ]
        (local / "commands.sh").write_text("\n".join(shlex.join(c) for c in cmds) + "\n")

    # --- poll --------------------------------------------------------------------------

    def _out_dir(self, model_id: Any) -> Path:
        return self.settings.data_dir / "models" / str(model_id)

    def _analysis_out_dir(self, analysis_id: Any) -> Path:
        return self.settings.data_dir / "analyses" / str(analysis_id)

    def _log_tail(self, paths: JobPaths) -> str:
        try:
            return self.remote.run(f"tail -c {ERROR_CHARS} {shlex.quote(paths.log)}")
        except Exception as exc:
            return f"(could not read {paths.log}: {exc})"

    def submitted(self) -> list[tuple[uuid.UUID, str]]:
        with SessionLocal() as db:
            rows = db.execute(
                select(Model.id, Model.slurm_job_id).where(
                    Model.target == "arc",
                    Model.status == "running",
                    Model.slurm_job_id.is_not(None),
                )
            ).all()
        return [(r[0], r[1]) for r in rows]

    def submitted_analyses(self) -> list[tuple[uuid.UUID, str]]:
        with SessionLocal() as db:
            rows = db.execute(
                select(Analysis.id, Analysis.slurm_job_id).where(
                    Analysis.target == "arc",
                    Analysis.status == "running",
                    Analysis.slurm_job_id.is_not(None),
                )
            ).all()
        return [(r[0], r[1]) for r in rows]

    def poll(self, model_id: uuid.UUID, jid: str) -> str:
        """Check one model job; record it if it finished. Returns its Slurm state."""
        state = slurm.job_state(self.remote.run(f"sacct -n -X -P -o State -j {jid}"))
        if state in slurm.SUCCEEDED:
            self.collect(model_id)
        elif state in slurm.FAILED:
            paths = JobPaths(self.settings.arc_dir, str(model_id), "models")
            tail = self._log_tail(paths)
            finish_model(model_id, "failed", f"Slurm job {jid} {state}\n{tail}"[-ERROR_CHARS:])
        return state

    def collect(self, model_id: uuid.UUID) -> None:
        """Copy `out/` back and record it as the local worker would."""
        out = self._out_dir(model_id)
        self.remote.pull(JobPaths(self.settings.arc_dir, str(model_id), "models").out, out)
        result = json.loads((out / job.RESULT).read_text())
        outputs = [
            Output(
                uuid.UUID(o["eid"]),
                o["region"],
                o["n_units"],
                o["n_samples"],
                out / o["embedding_path"],
            )
            for o in result["outputs"]
        ]
        record_output(model_id, outputs, result["final_loss"], out / result["model_path"])
        log.info("model %s: collected", model_id)

    def poll_analysis(self, analysis_id: uuid.UUID, jid: str) -> str:
        """Check one analysis job; record it if it finished. Returns its Slurm state."""
        state = slurm.job_state(self.remote.run(f"sacct -n -X -P -o State -j {jid}"))
        if state in slurm.SUCCEEDED:
            self.collect_analysis(analysis_id)
        elif state in slurm.FAILED:
            paths = JobPaths(self.settings.arc_dir, str(analysis_id), "analyses")
            tail = self._log_tail(paths)
            finish_analysis(
                analysis_id, "failed", f"Slurm job {jid} {state}\n{tail}"[-ERROR_CHARS:]
            )
        return state

    def collect_analysis(self, analysis_id: uuid.UUID) -> None:
        """Copy `out/` (result.npz, result.json, analysis.log) back and record it."""
        out = self._analysis_out_dir(analysis_id)
        self.remote.pull(JobPaths(self.settings.arc_dir, str(analysis_id), "analyses").out, out)
        result = json.loads((out / job.RESULT).read_text())
        finish_analysis(analysis_id, "succeeded", result=result)
        log.info("analysis %s: collected", analysis_id)

    # --- loop --------------------------------------------------------------------------

    def tick(self) -> None:
        """Submit every queued arc model and analysis, then poll every submitted one."""
        while (model := self.claim()) is not None:
            try:
                self.submit(model)
            except Exception:
                tb = traceback.format_exc()
                log.error("model %s: could not submit:\n%s", model["id"], tb)
                finish_model(model["id"], "failed", tb[-ERROR_CHARS:])
        while (analysis := self.claim_analysis()) is not None:
            try:
                self.submit_analysis(analysis)
            except Exception:
                tb = traceback.format_exc()
                log.error("analysis %s: could not submit:\n%s", analysis["id"], tb)
                finish_analysis(analysis["id"], "failed", tb[-ERROR_CHARS:])
        for model_id, jid in self.submitted():
            try:
                self.poll(model_id, jid)
            except Exception as exc:  # ssh hiccup: try again next tick
                log.warning("model %s (job %s): poll failed: %s", model_id, jid, exc)
        for analysis_id, jid in self.submitted_analyses():
            try:
                self.poll_analysis(analysis_id, jid)
            except Exception as exc:  # ssh hiccup: try again next tick
                log.warning("analysis %s (job %s): poll failed: %s", analysis_id, jid, exc)


def fail_unsubmitted() -> list[uuid.UUID]:
    """Arc models claimed but never submitted (the dispatcher died in between)."""
    with SessionLocal() as db:
        ids = db.scalars(
            update(Model)
            .where(Model.target == "arc", Model.status == "running")
            .where(Model.slurm_job_id.is_(None))
            .values(status="failed", error=RESTARTED, finished_at=func.now())
            .returning(Model.id)
        ).all()
        db.commit()
    return list(ids)


def fail_unsubmitted_analyses() -> list[uuid.UUID]:
    """Arc analyses claimed but never submitted (the dispatcher died in between)."""
    with SessionLocal() as db:
        ids = db.scalars(
            update(Analysis)
            .where(Analysis.target == "arc", Analysis.status == "running")
            .where(Analysis.slurm_job_id.is_(None))
            .values(status="failed", error=RESTARTED, finished_at=func.now())
            .returning(Analysis.id)
        ).all()
        db.commit()
    return list(ids)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    settings = get_settings()
    log.info(
        "ARC dispatcher starting (host %s, account %s, %s, dry run %s)",
        settings.arc_host,
        settings.arc_account or "unset",
        settings.arc_dir,
        settings.arc_dry_run,
    )
    for model_id in fail_unsubmitted():
        log.warning("model %s was claimed but never submitted: marked failed", model_id)
    for analysis_id in fail_unsubmitted_analyses():
        log.warning("analysis %s was claimed but never submitted: marked failed", analysis_id)
    stop = False

    def _stop(signum: int, frame: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    dispatcher = Dispatcher(settings)
    while not stop:
        dispatcher.tick()
        for _ in range(int(settings.arc_poll_s * 10)):
            if stop:
                break
            time.sleep(0.1)
    log.info("ARC dispatcher stopped; submitted jobs keep running and are polled on restart")
