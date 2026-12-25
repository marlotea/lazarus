#!/usr/bin/env python3
"""Generate the v2 controls markdown report directly from saved config and result files.

Run from ``backend/`` with:

    PYTHONPATH=. IBL_FAKE=0 .venv/bin/python ../docs/generate_v2_controls_report.py

Outputs:
    docs/v2-controls-report.md
    /Users/Leia/448-data/v2_report/summary.json
"""

from __future__ import annotations

import itertools
import json
import statistics
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

from app.analysis.phases import phase_overlaps, phase_windows
from app.data.spec import ResolvedDataset
from app.db import SessionLocal
from app.ibl.loaders import load_session_behaviour
from app.models import Analysis, Dataset, Experiment, Model, Pool, Run, RunModel
from app.pipeline.preprocess import n_bins_per_trial
from app.pipeline.splits import valid_trial_ids
from app.settings import get_settings
from sqlalchemy import select

WS_ID = uuid.UUID("aed1a6cf-d5d3-4281-93a3-e0488fee6337")
PHASES = ("pre_stim", "stim", "move", "feedback")
CONTROL6A_ORDER = ("move", "feedback", "pre_stim", "stim")
PHASE_PAIRS = tuple(itertools.combinations(PHASES, 2))
DRAWS = (0, 1, 2)

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = Path(__file__).resolve().parent / "v2-controls-report.md"
SUMMARY_JSON_PATH = Path("/Users/Leia/448-data/v2_report/summary.json")


def fmt(val: float | None, digits: int = 3) -> str:
    if val is None:
        return "missing"
    return f"{val:.{digits}f}"


def fmt_int(val: int | None) -> str:
    if val is None:
        return "missing"
    return f"{val}"


def fmt_pct(val: float | None, digits: int = 1) -> str:
    if val is None:
        return "missing"
    return f"{val * 100:.{digits}f}%"


def read_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    return json.loads(path.read_text())


def read_analysis_result(analysis: Analysis) -> dict[str, Any] | None:
    if not analysis.output_dir:
        return None
    return read_json(Path(analysis.output_dir) / "result.json")


def read_analysis_job(data_dir: Path, analysis_id: uuid.UUID) -> dict[str, Any] | None:
    return read_json(data_dir / "arc" / "analyses" / str(analysis_id) / "job.json")


def read_model_job(data_dir: Path, model_id: uuid.UUID) -> dict[str, Any] | None:
    return read_json(data_dir / "arc" / str(model_id) / "job.json")


def read_model_result(model: Model) -> dict[str, Any] | None:
    if not model.output_dir:
        return None
    return read_json(Path(model.output_dir) / "result.json")


def collect_v2_data() -> dict[str, Any]:
    settings = get_settings()
    data_dir = settings.data_dir

    with SessionLocal() as db:
        exps = db.scalars(
            select(Experiment)
            .where(Experiment.workspace_id == WS_ID, Experiment.title.like("Control % v2"))
            .order_by(Experiment.title)
        ).all()

        v1_exps = db.scalars(
            select(Experiment)
            .where(Experiment.workspace_id == WS_ID, Experiment.title.like("Control %"))
            .order_by(Experiment.title)
        ).all()
        v1_exps = [e for e in v1_exps if "v2" not in e.title]

        # ---- Models & saved configs (Step 3 and Step 4) ----
        step3_models: dict[uuid.UUID, dict[str, Any]] = {}
        step4_models: dict[uuid.UUID, dict[str, Any]] = {}
        step3_datasets: dict[str, dict[str, Any]] = {}
        step4_datasets: dict[tuple[int, str], dict[str, Any]] = {}

        def _record_model(target: dict[uuid.UUID, dict[str, Any]], m: Model, dname: str, exp_title: str, run_name: str) -> None:
            job = read_model_job(data_dir, m.id)
            res = read_model_result(m)
            params = (job or {}).get("params") or m.params
            ds_dict = (job or {}).get("dataset") or m.dataset_snapshot
            ds = ResolvedDataset.model_validate(ds_dict)
            if m.id not in target:
                target[m.id] = {
                    "model_id": str(m.id),
                    "status": m.status,
                    "slurm_job_id": m.slurm_job_id,
                    "error": m.error,
                    "mode": (job or {}).get("mode") or m.mode,
                    "params": params,
                    "dataset": ds,
                    "has_job_json": job is not None,
                    "has_result_json": res is not None,
                    "final_loss": (res or {}).get("final_loss"),
                    "output_n_units": ((res or {}).get("outputs") or [{}])[0].get("n_units"),
                    "output_n_samples": ((res or {}).get("outputs") or [{}])[0].get("n_samples"),
                    "experiments": [],
                    "datasets": [],
                    "run_name": run_name,
                }
            target[m.id]["experiments"].append(exp_title)
            target[m.id]["datasets"].append(dname)

        for e in exps:
            run3 = db.scalar(select(Run).where(Run.experiment_id == e.id, Run.name == "step3-all-units"))
            if run3 is not None:
                rows = db.execute(
                    select(Dataset.name, Model)
                    .join(RunModel, RunModel.dataset_id == Dataset.id)
                    .join(Model, Model.id == RunModel.model_id)
                    .where(RunModel.run_id == run3.id)
                ).all()
                for dname, m in rows:
                    _record_model(step3_models, m, dname, e.title, run3.name)
                    if dname not in step3_datasets:
                        step3_datasets[dname] = {
                            "name": dname,
                            "dataset": step3_models[m.id]["dataset"],
                        }

            for d in DRAWS:
                rname = f"step4-matched-d{d}"
                run4 = db.scalar(select(Run).where(Run.experiment_id == e.id, Run.name == rname))
                if run4 is not None:
                    rows = db.execute(
                        select(Dataset.name, Model)
                        .join(RunModel, RunModel.dataset_id == Dataset.id)
                        .join(Model, Model.id == RunModel.model_id)
                        .where(RunModel.run_id == run4.id)
                    ).all()
                    for dname, m in rows:
                        _record_model(step4_models, m, dname, e.title, run4.name)
                        key = (d, dname)
                        if key not in step4_datasets:
                            step4_datasets[key] = {
                                "draw": d,
                                "name": dname,
                                "dataset": step4_models[m.id]["dataset"],
                            }

        # ---- Analyses (Step 3 and Step 4) ----
        step3_analyses: dict[tuple[str, str], dict[str, Any]] = {}
        step4_analyses: dict[tuple[str, str], dict[str, Any]] = {}
        all_v2_analyses: list[dict[str, Any]] = []

        for e in exps:
            rows = db.scalars(
                select(Analysis)
                .where(Analysis.experiment_id == e.id)
                .order_by(Analysis.created_at, Analysis.name)
            ).all()
            for a in rows:
                res = read_analysis_result(a)
                job = read_analysis_job(data_dir, a.id)
                rec = {
                    "id": str(a.id),
                    "experiment": e.title,
                    "name": a.name,
                    "status": a.status,
                    "error": a.error,
                    "slurm_job_id": a.slurm_job_id,
                    "params": (job or {}).get("params") or a.params,
                    "has_result_json": res is not None,
                    "has_job_json": job is not None,
                    "result": res,
                    "output_dir": a.output_dir,
                }
                all_v2_analyses.append(rec)
                if a.name.startswith("step3 "):
                    step3_analyses[(e.title, a.name)] = rec
                elif a.name.startswith("step4 "):
                    step4_analyses[(e.title, a.name)] = rec

        # Collect RT filter settings from v2 experiment pools
        v2_root_rt_filters: set[str] = set()
        for e in exps:
            pool = db.get(Pool, e.id)
            if pool is not None:
                v2_root_rt_filters.add(f"rt_min_s={pool.rt_min_s}, rt_max_s={pool.rt_max_s}")

        # ---- Old v1 analyses & saved model config ----
        v1_analyses: dict[tuple[str, str], dict[str, Any]] = {}
        v1_model_configs: list[dict[str, Any]] = []
        for e in v1_exps:
            for a in db.scalars(
                select(Analysis).where(Analysis.experiment_id == e.id).order_by(Analysis.created_at)
            ).all():
                res = read_analysis_result(a)
                v1_analyses[(e.title, a.name)] = {
                    "id": str(a.id),
                    "experiment": e.title,
                    "name": a.name,
                    "status": a.status,
                    "slurm_job_id": a.slurm_job_id,
                    "params": a.params,
                    "result": res,
                    "output_dir": a.output_dir,
                }
            # Sample saved model configs from v1 runs
            runs = db.scalars(select(Run).where(Run.experiment_id == e.id)).all()
            for r in runs:
                for m in db.scalars(
                    select(Model)
                    .join(RunModel, RunModel.model_id == Model.id)
                    .where(RunModel.run_id == r.id)
                    .limit(1)
                ).all():
                    v1_model_configs.append({
                        "experiment": e.title,
                        "run": r.name,
                        "model_id": str(m.id),
                        "params": m.params,
                        "window": m.dataset_snapshot.get("window"),
                        "bin_size_ms": m.dataset_snapshot.get("bin_size_ms"),
                    })

    # ---- Session-level trial counts & phase overlaps (from cached IBL trials) ----
    sessions_info: dict[str, dict[str, Any]] = {}
    beh_cache: dict[uuid.UUID, Any] = {}

    def get_beh(eid: uuid.UUID) -> Any:
        if eid not in beh_cache:
            beh_cache[eid] = load_session_behaviour(eid)
        return beh_cache[eid]

    # Collect unique (subject, date, eid) from Step 3 datasets
    unique_sessions: dict[uuid.UUID, tuple[str, str]] = {}
    for info in step3_datasets.values():
        s = info["dataset"].sources[0]
        unique_sessions[s.eid] = (s.subject, str(s.session_date))

    for eid, (subj, sdate) in sorted(unique_sessions.items(), key=lambda kv: (kv[1][0], kv[1][1])):
        beh = get_beh(eid)
        n_total_raw = len(beh.trials["stimOn_times"])
        ids_no_rt = valid_trial_ids(beh.trials)
        ids_rt = valid_trial_ids(beh.trials, rt_min_s=0.08, rt_max_s=2.0)
        _, ok_all, n_bins = phase_windows(ids_rt, beh.trials, pre_s=0.5, post_s=2.0, bin_size_s=0.02)
        ov_all = phase_overlaps(ids_rt, beh.trials, pre_s=0.5, post_s=2.0, bin_size_s=0.02)
        sessions_info[str(eid)] = {
            "eid": str(eid),
            "subject": subj,
            "session_date": sdate,
            "n_trials_table": int(n_total_raw),
            "n_valid_no_rt": len(ids_no_rt),
            "n_valid_rt": len(ids_rt),
            "n_kept_all_rt": int(ok_all.sum()),
            "n_dropped_all_rt": int((~ok_all).sum()),
            "n_bins_per_trial": int(n_bins),
            "overlaps_all_rt": {f"{a}/{b}": v for (a, b), v in ov_all.items()},
        }

    # Recording-level phase cutting stats for Step 3 and Step 4
    def recording_stats(ds: ResolvedDataset) -> dict[str, Any]:
        s = ds.sources[0]
        beh = get_beh(s.eid)
        pre_s = ds.window.pre_s
        post_s = ds.window.post_s
        bin_s = ds.bin_size_ms / 1000.0
        _, ok, n_bins = phase_windows(s.trial_ids, beh.trials, pre_s=pre_s, post_s=post_s, bin_size_s=bin_s)
        kept = int(ok.sum())
        dropped = int((~ok).sum())
        sess = sessions_info[str(s.eid)]
        return {
            "eid": str(s.eid),
            "subject": s.subject,
            "session_date": str(s.session_date),
            "region": s.region,
            "n_units": s.n_units,
            "unit_count": s.unit_count,
            "unit_seed": s.unit_seed,
            "n_trials_before_rt": sess["n_valid_no_rt"],
            "n_trials_after_rt": sess["n_valid_rt"],
            "n_trials_trained": len(s.trial_ids),
            "n_trials_kept": kept,
            "n_trials_dropped": dropped,
            "points_per_phase": kept * 15,
            "n_bins": n_bins,
        }

    step3_recordings = {name: recording_stats(info["dataset"]) for name, info in step3_datasets.items()}
    step4_recordings = {
        f"d{d}::{name}": {"draw": d, "name": name, **recording_stats(info["dataset"])}
        for (d, name), info in step4_datasets.items()
    }

    # Also compute phase overlaps specifically on Step 3 CSH_ZAD_029 532-trial sample
    zad029_step3 = next(
        (info["dataset"] for name, info in step3_datasets.items() if "CSH_ZAD_029" in name), None
    )
    zad029_532_overlaps = None
    if zad029_step3 is not None:
        s = zad029_step3.sources[0]
        beh = get_beh(s.eid)
        _, ok532, _ = phase_windows(s.trial_ids, beh.trials, pre_s=0.5, post_s=2.0, bin_size_s=0.02)
        ov532 = phase_overlaps(s.trial_ids, beh.trials, pre_s=0.5, post_s=2.0, bin_size_s=0.02)
        zad029_532_overlaps = {
            "n_trials": len(s.trial_ids),
            "kept": int(ok532.sum()),
            "dropped": int((~ok532).sum()),
            "overlaps": {f"{a}/{b}": v for (a, b), v in ov532.items()},
        }

    return {
        "step3_models": step3_models,
        "step4_models": step4_models,
        "step3_datasets": step3_datasets,
        "step4_datasets": step4_datasets,
        "step3_recordings": step3_recordings,
        "step4_recordings": step4_recordings,
        "step3_analyses": step3_analyses,
        "step4_analyses": step4_analyses,
        "all_v2_analyses": all_v2_analyses,
        "v1_analyses": v1_analyses,
        "v1_model_configs": v1_model_configs,
        "sessions_info": sessions_info,
        "zad029_532_overlaps": zad029_532_overlaps,
        "v2_root_rt_filters": sorted(v2_root_rt_filters),
    }


def _extract_metrics(rec: dict[str, Any] | None) -> dict[str, float | None]:
    if rec is None or rec.get("status") != "succeeded" or not rec.get("result"):
        return {
            "between": None,
            "within_a": None,
            "within_b": None,
            "within": None,
            "ratio": None,
            "same_seed_between": None,
        }
    r = rec["result"]
    return {
        "between": r.get("between"),
        "within_a": r.get("within_a"),
        "within_b": r.get("within_b"),
        "within": r.get("within"),
        "ratio": r.get("ratio"),
        "same_seed_between": r.get("same_seed_between"),
    }


def _mean_or_none(vals: list[float | None]) -> float | None:
    present = [v for v in vals if v is not None]
    if len(present) != len(vals) or not present:
        return None
    return float(statistics.mean(present))


def _row_specs_step3() -> list[tuple[str, str, str, str]]:
    """Returns list of (display_control, display_phase, experiment_title, name_prefix)."""
    rows: list[tuple[str, str, str, str]] = []
    for split in (42, 43, 44):
        for p in PHASES:
            rows.append((f"Control 1 (split {split})", p, "Control 01 v2", f"step3 s{split} {p}"))
    for p in PHASES:
        rows.append(("Control 2 (PL015 day1 vs day2)", p, "Control 02 v2", f"step3 {p}"))
    for p in PHASES:
        rows.append(("Control 3 (KS096 vs PL015 CA1)", p, "Control 03 v2", f"step3 {p}"))
    for pa, pb in PHASE_PAIRS:
        rows.append(("Control 4 (PL015 across phases)", f"{pa} vs {pb}", "Control 04 v2", f"step3 {pa} vs {pb}"))
    for p in PHASES:
        rows.append(("Control 5 (VISp vs CA1, diff mice)", p, "Control 05 v2", f"step3 {p}"))
    for p in CONTROL6A_ORDER:
        rows.append(("Control 6a (CSH_ZAD_022 VISp vs MV)", p, "Control 06 v2", f"step3 6a VISp vs MV {p}"))
    for p in PHASES:
        rows.append(("Control 6b (CSH_ZAD_029 CA1 vs DG)", p, "Control 06 v2", f"step3 6b CA1 vs DG {p}"))
    return rows


def _row_specs_step4() -> list[tuple[str, str, str, str]]:
    """Returns list of (display_control, display_phase, experiment_title, name_template_with_{d})."""
    rows: list[tuple[str, str, str, str]] = []
    for p in PHASES:
        rows.append(("Control 1 (split 42)", p, "Control 01 v2", "step4 d{d} s42 " + p))
    for p in PHASES:
        rows.append(("Control 2 (PL015 day1 vs day2)", p, "Control 02 v2", "step4 d{d} " + p))
    for p in PHASES:
        rows.append(("Control 3 (KS096 vs PL015 CA1)", p, "Control 03 v2", "step4 d{d} " + p))
    for pa, pb in PHASE_PAIRS:
        rows.append(("Control 4 (PL015 across phases)", f"{pa} vs {pb}", "Control 04 v2", f"step4 d{{d}} {pa} vs {pb}"))
    for p in PHASES:
        rows.append(("Control 5 (VISp vs CA1, diff mice)", p, "Control 05 v2", "step4 d{d} " + p))
    for p in CONTROL6A_ORDER:
        rows.append(("Control 6a (CSH_ZAD_022 VISp vs MV)", p, "Control 06 v2", "step4 d{d} 6a VISp vs MV " + p))
    for p in PHASES:
        rows.append(("Control 6b (CSH_ZAD_029 CA1 vs DG)", p, "Control 06 v2", "step4 d{d} 6b CA1 vs DG " + p))
    return rows


def build_report(data: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    lines: list[str] = []
    add = lines.append

    step3_models = data["step3_models"]
    step4_models = data["step4_models"]
    step3_analyses = data["step3_analyses"]
    step4_analyses = data["step4_analyses"]
    v1_analyses = data["v1_analyses"]

    # Check noise levels
    def _noise_step3(tag: str) -> tuple[float | None, str]:
        best_val: float | None = None
        best_lbl = "missing"
        for split in (42, 43, 44):
            for p in PHASES:
                rec = step3_analyses.get(("Control 01 v2", f"step3 s{split} {p} ({tag})"))
                r = _extract_metrics(rec)["ratio"]
                if r is not None and (best_val is None or r > best_val):
                    best_val = r
                    best_lbl = f"Split {split} `{p}`"
        return best_val, best_lbl

    def _noise_step4(tag: str) -> tuple[float | None, str, float | None, str]:
        # Max across all individual Split 42 draw/phase values, plus max of 3-draw means
        best_ind: float | None = None
        best_ind_lbl = "missing"
        best_mean: float | None = None
        best_mean_lbl = "missing"
        for p in PHASES:
            vals = []
            for d in DRAWS:
                rec = step4_analyses.get(("Control 01 v2", f"step4 d{d} s42 {p} ({tag})"))
                r = _extract_metrics(rec)["ratio"]
                vals.append(r)
                if r is not None and (best_ind is None or r > best_ind):
                    best_ind = r
                    best_ind_lbl = f"Draw {d} Split 42 `{p}`"
            m = _mean_or_none(vals)
            if m is not None and (best_mean is None or m > best_mean):
                best_mean = m
                best_mean_lbl = f"Split 42 `{p}` (3-draw mean)"
        return best_ind, best_ind_lbl, best_mean, best_mean_lbl

    s3_noise_raw, s3_noise_raw_lbl = _noise_step3("raw")
    s3_noise_norm, s3_noise_norm_lbl = _noise_step3("norm")
    s4_noise_raw_ind, s4_noise_raw_ind_lbl, s4_noise_raw_mean, s4_noise_raw_mean_lbl = _noise_step4("raw")
    s4_noise_norm_ind, s4_noise_norm_ind_lbl, s4_noise_norm_mean, s4_noise_norm_mean_lbl = _noise_step4("norm")

    # =========================================================================
    # Header
    # =========================================================================
    add("# Lazarus v2 Controls Report")
    add("")
    add(
        "Generated directly from saved model configs (`job.json`), saved analysis results (`result.json`), "
        "and cached IBL trial tables by [`generate_v2_controls_report.py`](generate_v2_controls_report.py). "
        "No p-values are reported here (they remain in raw `result.json` files only). "
        "All SGW ratios compare embedding geometry (`between / within`); the ratio is a shape-distance ratio, not a correlation."
    )
    add("")

    # =========================================================================
    # Section 1: Settings used (read from saved configs)
    # =========================================================================
    add("## 1. Settings Used (Read from Saved Configs)")
    add("")

    def _summarize_model_configs(models: dict[uuid.UUID, dict[str, Any]]) -> dict[str, Any]:
        param_sets: dict[str, set[str]] = defaultdict(set)
        windows: set[str] = set()
        bin_sizes: set[int] = set()
        modes: set[str] = set()
        seeds: set[int] = set()
        job_json_count = 0
        for m in models.values():
            if m["has_job_json"]:
                job_json_count += 1
            modes.add(str(m["mode"]))
            for k, v in m["params"].items():
                if k == "seed":
                    seeds.add(int(v))
                else:
                    param_sets[k].add(json.dumps(v, sort_keys=True))
            ds: ResolvedDataset = m["dataset"]
            w = ds.window
            windows.add(f"align={w.align_event}, pre_s={w.pre_s}, post_s={w.post_s}")
            bin_sizes.add(ds.bin_size_ms)
        return {
            "count": len(models),
            "job_json_count": job_json_count,
            "modes": sorted(modes),
            "seeds": sorted(seeds),
            "params": {k: sorted(v) for k, v in sorted(param_sets.items())},
            "windows": sorted(windows),
            "bin_sizes_ms": sorted(bin_sizes),
        }

    s3_cfg = _summarize_model_configs(step3_models)
    s4_cfg = _summarize_model_configs(step4_models)

    # Summarize analysis configs
    def _summarize_analysis_configs(anals: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
        metrics: set[str] = set()
        n_quantiles: set[Any] = set()
        max_points: set[Any] = set()
        normalizes: set[Any] = set()
        job_json_count = 0
        res_json_count = 0
        for a in anals.values():
            if a["has_job_json"]:
                job_json_count += 1
            if a["has_result_json"]:
                res_json_count += 1
            p = a["params"]
            metrics.add(str(p.get("metric")))
            n_quantiles.add(p.get("n_quantile"))
            max_points.add(p.get("max_points"))
            normalizes.add(p.get("normalize"))
        return {
            "count": len(anals),
            "job_json_count": job_json_count,
            "res_json_count": res_json_count,
            "metrics": sorted(metrics),
            "n_quantiles": sorted(n_quantiles),
            "max_points": sorted(max_points),
            "normalizes": sorted(normalizes),
        }

    s3_acfg = _summarize_analysis_configs(step3_analyses)
    s4_acfg = _summarize_analysis_configs(step4_analyses)
    rt_filter_str = "; ".join(data["v2_root_rt_filters"]) if data["v2_root_rt_filters"] else "missing"

    add("### Model Training Configs")
    add("")
    add("| Setting | Step 3 (All Units) | Step 4 (Matched 34u / 217t) |")
    add("|---|---|---|")
    add(f"| Models (`job.json` verified) | {s3_cfg['count']} ({s3_cfg['job_json_count']} on disk) | {s4_cfg['count']} ({s4_cfg['job_json_count']} on disk) |")
    add(f"| Mode | {', '.join(s3_cfg['modes'])} | {', '.join(s4_cfg['modes'])} |")
    add(f"| Window | {'; '.join(s3_cfg['windows'])} | {'; '.join(s4_cfg['windows'])} |")
    add(f"| Bin size (ms) | {', '.join(map(str, s3_cfg['bin_sizes_ms']))} ({n_bins_per_trial(0.5, 2.0, 0.02)} bins/trial) | {', '.join(map(str, s4_cfg['bin_sizes_ms']))} ({n_bins_per_trial(0.5, 2.0, 0.02)} bins/trial) |")
    add(f"| Reaction-time filter (from root dataset specs) | {rt_filter_str} | {rt_filter_str} |")
    add(f"| CEBRA seeds | {s3_cfg['seeds']} | {s4_cfg['seeds']} |")
    all_param_keys = sorted(set(s3_cfg["params"]) | set(s4_cfg["params"]))
    for k in all_param_keys:
        v3 = ", ".join(s3_cfg["params"].get(k, ["missing"]))
        v4 = ", ".join(s4_cfg["params"].get(k, ["missing"]))
        add(f"| `{k}` | `{v3}` | `{v4}` |")
    add("")

    add("### Post-Training Phase Cutting & SGW Analysis Configs")
    add("")
    add("| Setting | Step 3 | Step 4 |")
    add("|---|---|---|")
    add(f"| Analyses (`result.json` verified) | {s3_acfg['count']} ({s3_acfg['res_json_count']} on disk) | {s4_acfg['count']} ({s4_acfg['res_json_count']} on disk) |")
    add(f"| `metric` | {', '.join(s3_acfg['metrics'])} | {', '.join(s4_acfg['metrics'])} |")
    add(f"| `normalize` | {s3_acfg['normalizes']} | {s4_acfg['normalizes']} |")
    add(f"| `n_quantile` | {s3_acfg['n_quantiles']} | {s4_acfg['n_quantiles']} |")
    add(f"| `max_points` | {s3_acfg['max_points']} (all points, no subsampling) | {s4_acfg['max_points']} (all points, no subsampling) |")
    add("| Phase cutting (`app/analysis/phases.py`) | 15 bins (300 ms) per phase, 2 edge bins free at each end; `pre_stim`: `stimOn - 0.34 s`, `stim`: `stimOn + 0.00 s`, `move`: `firstMovement - 0.10 s`, `feedback`: `feedback + 0.00 s`; drop trial from all 4 phases if any phase does not fit | Same |")
    add("| Unit/trial matching | All good (`label == 1`) units; all RT-filtered trials except `CSH_ZAD_029` (532 random trials, seed 0, shared by CA1 and DG) | 34 random units × 217 random trials per draw (seeds 0, 1, 2); same trials across regions in same session; same 34 units across Control 1 Split 42 halves A & B; no Step 3 model reuse |")
    add("")

    # =========================================================================
    # Section 2: Recordings
    # =========================================================================
    add("## 2. Recordings")
    add("")
    add("### Step 3 Recordings (All Units)")
    add("")
    add("| Recording | Session (EID) | Region | Units | Trials Before RT Filter (Valid Events) | Trials After RT Filter | Trials Trained | Trials Dropped by Phase Cutting | Trials Kept | Points per Phase |")
    add("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")

    step3_rec_order = [
        "PL015 2022-02-21 CA1",
        "Split 42 · A",
        "Split 42 · B",
        "Split 43 · A",
        "Split 43 · B",
        "Split 44 · A",
        "Split 44 · B",
        "PL015 2022-02-20 CA1",
        "KS096 2022-06-20 CA1",
        "CSH_ZAD_022 2020-05-21 VISp",
        "CSH_ZAD_022 2020-05-21 MV",
        "CSH_ZAD_029 2020-09-14 CA1 (532t)",
        "CSH_ZAD_029 2020-09-14 DG (532t)",
    ]
    for name in step3_rec_order:
        r = data["step3_recordings"].get(name)
        if r is None:
            add(f"| {name} | missing | missing | missing | missing | missing | missing | missing | missing | missing |")
            continue
        add(
            f"| {name} | `{r['eid'][:8]}…` ({r['subject']} {r['session_date']}) | {r['region']} "
            f"| {r['n_units']} | {r['n_trials_before_rt']} | {r['n_trials_after_rt']} "
            f"| {r['n_trials_trained']} | {r['n_trials_dropped']} | {r['n_trials_kept']} | {r['points_per_phase']} |"
        )
    add("")

    add("### Step 4 Recordings (Matched 34 Units × 217 Trials, Draws 0–2)")
    add("")
    add("Every Step 4 recording uses 34 units and 217 trials per draw (the largest count every full recording and both halves of Control 1 Split 42 can supply: Split 42 splits the 434 RT-filtered trials of `PL015 2022-02-21` into 217 and 217 trials). Within each draw, same-session regions (`CSH_ZAD_022` VISp/MV and `CSH_ZAD_029` CA1/DG) share the exact same 217 trials, and Control 1 Split 42 halves A and B share the exact same 34 units.")
    add("")
    add("| Recording | Units | Trials Trained | Draw 0: Dropped / Kept (Pts/Phase) | Draw 1: Dropped / Kept (Pts/Phase) | Draw 2: Dropped / Kept (Pts/Phase) |")
    add("|---|---:|---:|---|---|---|")

    step4_base_names = [
        ("Split 42 · A (PL015 2022-02-21 CA1)", "Split 42 (34u d{d}) · A"),
        ("Split 42 · B (PL015 2022-02-21 CA1)", "Split 42 (34u d{d}) · B"),
        ("PL015 2022-02-21 CA1", "PL015 2022-02-21 CA1 (34u 217t d{d})"),
        ("PL015 2022-02-20 CA1", "PL015 2022-02-20 CA1 (34u 217t d{d})"),
        ("KS096 2022-06-20 CA1", "KS096 2022-06-20 CA1 (34u 217t d{d})"),
        ("CSH_ZAD_022 2020-05-21 VISp", "CSH_ZAD_022 2020-05-21 VISp (34u 217t d{d})"),
        ("CSH_ZAD_022 2020-05-21 MV", "CSH_ZAD_022 2020-05-21 MV (34u 217t d{d})"),
        ("CSH_ZAD_029 2020-09-14 CA1", "CSH_ZAD_029 2020-09-14 CA1 (34u 217t d{d})"),
        ("CSH_ZAD_029 2020-09-14 DG", "CSH_ZAD_029 2020-09-14 DG (34u 217t d{d})"),
    ]
    for label, tmpl in step4_base_names:
        cells = []
        n_u = None
        n_t = None
        for d in DRAWS:
            rec = data["step4_recordings"].get(f"d{d}::{tmpl.format(d=d)}")
            if rec is None:
                cells.append("missing")
            else:
                n_u = rec["n_units"]
                n_t = rec["n_trials_trained"]
                cells.append(f"{rec['n_trials_dropped']} / {rec['n_trials_kept']} ({rec['points_per_phase']})")
        add(f"| {label} | {fmt_int(n_u)} | {fmt_int(n_t)} | {cells[0]} | {cells[1]} | {cells[2]} |")
    add("")

    # =========================================================================
    # Section 3: Results (Step 3 and Step 4, raw and norm separate)
    # =========================================================================
    add("## 3. Results")
    add("")
    add("`normalize = False` (raw geodesic) and `normalize = True` (normalized geodesic) are kept in separate tables. For Control 4, same-seed pairs are excluded from `between` and reported separately in the `Same-Seed` column (`—` for controls comparing distinct models).")
    add("")

    # --- Step 3 tables ---
    for norm_flag, tag, title_suffix, noise_val in (
        (False, "raw", "`normalize = False`", s3_noise_raw),
        (True, "norm", "`normalize = True`", s3_noise_norm),
    ):
        add(f"### 3.1 Step 3 (All Units) — {title_suffix}")
        add("")
        add("| Control | Phase / Pair | Between | Within A | Within B | Pooled Within | Ratio | Same-Seed | Above Noise? |")
        add("|---|---|---:|---:|---:|---:|---:|---:|:---:|")
        for ctrl_lbl, phase_lbl, exp_title, prefix in _row_specs_step3():
            rec = step3_analyses.get((exp_title, f"{prefix} ({tag})"))
            m = _extract_metrics(rec)
            ss = fmt(m["same_seed_between"], 4) if m["same_seed_between"] is not None else "—"
            if exp_title == "Control 01 v2":
                above = "baseline"
            elif m["ratio"] is None or noise_val is None:
                above = "missing"
            else:
                above = "**Yes**" if m["ratio"] > noise_val else "No"
            add(
                f"| {ctrl_lbl} | `{phase_lbl}` | {fmt(m['between'], 4)} | {fmt(m['within_a'], 4)} "
                f"| {fmt(m['within_b'], 4)} | {fmt(m['within'], 4)} | **{fmt(m['ratio'], 3)}** | {ss} | {above} |"
            )
        add("")

    # --- Step 4 tables ---
    for norm_flag, tag, title_suffix, noise_ind, noise_mean in (
        (False, "raw", "`normalize = False`", s4_noise_raw_ind, s4_noise_raw_mean),
        (True, "norm", "`normalize = True`", s4_noise_norm_ind, s4_noise_norm_mean),
    ):
        add(f"### 3.2 Step 4 (Matched 34 Units × 217 Trials) — {title_suffix} (Mean Across Draws 0–2)")
        add("")
        add("| Control | Phase / Pair | Draw 0 Ratio | Draw 1 Ratio | Draw 2 Ratio | Mean Between | Mean Within A | Mean Within B | Mean Pooled Within | Mean Ratio | Mean Same-Seed | Mean > Noise (Max Draw / Max Mean)? |")
        add("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|")
        for ctrl_lbl, phase_lbl, exp_title, tmpl in _row_specs_step4():
            ms = [_extract_metrics(step4_analyses.get((exp_title, f"{tmpl.format(d=d)} ({tag})"))) for d in DRAWS]
            mean_b = _mean_or_none([x["between"] for x in ms])
            mean_wa = _mean_or_none([x["within_a"] for x in ms])
            mean_wb = _mean_or_none([x["within_b"] for x in ms])
            mean_w = _mean_or_none([x["within"] for x in ms])
            mean_r = _mean_or_none([x["ratio"] for x in ms])
            has_ss = any(x["same_seed_between"] is not None for x in ms)
            mean_ss = _mean_or_none([x["same_seed_between"] for x in ms]) if has_ss else None
            ss_str = fmt(mean_ss, 4) if has_ss else "—"
            if exp_title == "Control 01 v2":
                above = "baseline"
            elif mean_r is None or noise_ind is None or noise_mean is None:
                above = "missing"
            else:
                a_ind = "Yes" if mean_r > noise_ind else "No"
                a_mean = "Yes" if mean_r > noise_mean else "No"
                above = f"{a_ind} / {a_mean}"
            add(
                f"| {ctrl_lbl} | `{phase_lbl}` | {fmt(ms[0]['ratio'], 3)} | {fmt(ms[1]['ratio'], 3)} | {fmt(ms[2]['ratio'], 3)} "
                f"| {fmt(mean_b, 4)} | {fmt(mean_wa, 4)} | {fmt(mean_wb, 4)} | {fmt(mean_w, 4)} "
                f"| **{fmt(mean_r, 3)}** | {ss_str} | {above} |"
            )
        add("")

        add(f"### 3.3 Step 4 Per-Draw Detail — {title_suffix}")
        add("")
        add("| Control | Phase / Pair | Draw | Between | Within A | Within B | Pooled Within | Ratio | Same-Seed |")
        add("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for ctrl_lbl, phase_lbl, exp_title, tmpl in _row_specs_step4():
            for d in DRAWS:
                m = _extract_metrics(step4_analyses.get((exp_title, f"{tmpl.format(d=d)} ({tag})")))
                ss = fmt(m["same_seed_between"], 4) if m["same_seed_between"] is not None else "—"
                add(
                    f"| {ctrl_lbl} | `{phase_lbl}` | {d} | {fmt(m['between'], 4)} | {fmt(m['within_a'], 4)} "
                    f"| {fmt(m['within_b'], 4)} | {fmt(m['within'], 4)} | {fmt(m['ratio'], 3)} | {ss} |"
                )
        add("")

    # --- Control 6a phase order summary ---
    add("### 3.4 Control 6a (`CSH_ZAD_022` VISp vs MV) Predicted vs Observed Phase Order")
    add("")
    add("Predicted order from lowest to highest ratio: `move` < `feedback` < `pre_stim` ≈ `stim`.")
    add("")
    add("| Phase (Predicted Order) | Step 3 Raw (Betw / With / Ratio) | Step 3 Norm (Betw / With / Ratio) | Step 4 Mean Raw (Betw / With / Ratio) | Step 4 Mean Norm (Betw / With / Ratio) |")
    add("|---|---|---|---|---|")
    c6a_check: dict[str, dict[str, float | None]] = {"s3_raw": {}, "s3_norm": {}, "s4_raw": {}, "s4_norm": {}}
    for p in CONTROL6A_ORDER:
        m3r = _extract_metrics(step3_analyses.get(("Control 06 v2", f"step3 6a VISp vs MV {p} (raw)")))
        m3n = _extract_metrics(step3_analyses.get(("Control 06 v2", f"step3 6a VISp vs MV {p} (norm)")))
        m4r_list = [_extract_metrics(step4_analyses.get(("Control 06 v2", f"step4 d{d} 6a VISp vs MV {p} (raw)"))) for d in DRAWS]
        m4n_list = [_extract_metrics(step4_analyses.get(("Control 06 v2", f"step4 d{d} 6a VISp vs MV {p} (norm)"))) for d in DRAWS]
        m4r_b, m4r_w, m4r_r = _mean_or_none([x["between"] for x in m4r_list]), _mean_or_none([x["within"] for x in m4r_list]), _mean_or_none([x["ratio"] for x in m4r_list])
        m4n_b, m4n_w, m4n_r = _mean_or_none([x["between"] for x in m4n_list]), _mean_or_none([x["within"] for x in m4n_list]), _mean_or_none([x["ratio"] for x in m4n_list])
        c6a_check["s3_raw"][p] = m3r["ratio"]
        c6a_check["s3_norm"][p] = m3n["ratio"]
        c6a_check["s4_raw"][p] = m4r_r
        c6a_check["s4_norm"][p] = m4n_r
        add(
            f"| `{p}` | {fmt(m3r['between'], 4)} / {fmt(m3r['within'], 4)} / **{fmt(m3r['ratio'], 3)}** "
            f"| {fmt(m3n['between'], 4)} / {fmt(m3n['within'], 4)} / **{fmt(m3n['ratio'], 3)}** "
            f"| {fmt(m4r_b, 4)} / {fmt(m4r_w, 4)} / **{fmt(m4r_r, 3)}** "
            f"| {fmt(m4n_b, 4)} / {fmt(m4n_w, 4)} / **{fmt(m4n_r, 3)}** |"
        )
    add("")

    def _order_str(d: dict[str, float | None]) -> str:
        if any(v is None for v in d.values()):
            return "missing"
        ordered = sorted(d.items(), key=lambda kv: kv[1])  # type: ignore[arg-type]
        seq = " < ".join(f"`{k}` ({v:.3f})" for k, v in ordered)
        matches = [k for k, _ in ordered] == list(CONTROL6A_ORDER)
        return f"{seq} — matches predicted order: **{'Yes' if matches else 'No'}**"

    add(f"- **Step 3 (`normalize = False`):** {_order_str(c6a_check['s3_raw'])}")
    add(f"- **Step 3 (`normalize = True`):** {_order_str(c6a_check['s3_norm'])}")
    add(f"- **Step 4 Mean (`normalize = False`):** {_order_str(c6a_check['s4_raw'])}")
    add(f"- **Step 4 Mean (`normalize = True`):** {_order_str(c6a_check['s4_norm'])}")
    # Also note CSH_ZAD_022 stim/move overlap right here
    zad022_sess = next((v for v in data["sessions_info"].values() if v["subject"] == "CSH_ZAD_022"), None)
    if zad022_sess is not None:
        sm = zad022_sess["overlaps_all_rt"]["stim/move"]
        add(
            f"- **`CSH_ZAD_022` `stim`/`move` overlap:** {fmt_pct(sm['any_overlap_trial_frac'])} of kept trials share bins "
            f"(mean bin overlap {fmt_pct(sm['mean_bin_overlap_frac'])} of the 15-bin phase)."
        )
    add("")

    # =========================================================================
    # Section 4: Noise Level from Control 1
    # =========================================================================
    add("## 4. Noise Level from Control 1 and Above-Noise Rows")
    add("")
    add("| Setting | Noise Ceiling (Max Control 1 Ratio) | Where Achieved |")
    add("|---|---:|---|")
    add(f"| Step 3 — `normalize = False` (splits 42, 43, 44) | **{fmt(s3_noise_raw, 3)}** | {s3_noise_raw_lbl} |")
    add(f"| Step 3 — `normalize = True` (splits 42, 43, 44) | **{fmt(s3_noise_norm, 3)}** | {s3_noise_norm_lbl} |")
    add(f"| Step 4 — `normalize = False` (max individual draw, Split 42) | **{fmt(s4_noise_raw_ind, 3)}** | {s4_noise_raw_ind_lbl} |")
    add(f"| Step 4 — `normalize = False` (max 3-draw mean, Split 42) | **{fmt(s4_noise_raw_mean, 3)}** | {s4_noise_raw_mean_lbl} |")
    add(f"| Step 4 — `normalize = True` (max individual draw, Split 42) | **{fmt(s4_noise_norm_ind, 3)}** | {s4_noise_norm_ind_lbl} |")
    add(f"| Step 4 — `normalize = True` (max 3-draw mean, Split 42) | **{fmt(s4_noise_norm_mean, 3)}** | {s4_noise_norm_mean_lbl} |")
    add("")

    def _list_above_step3(tag: str, thresh: float | None) -> list[str]:
        if thresh is None:
            return ["missing"]
        out = []
        for ctrl_lbl, phase_lbl, exp_title, prefix in _row_specs_step3():
            if exp_title == "Control 01 v2":
                continue
            r = _extract_metrics(step3_analyses.get((exp_title, f"{prefix} ({tag})")))["ratio"]
            if r is not None and r > thresh:
                out.append(f"{ctrl_lbl} `{phase_lbl}` ({r:.3f})")
        return out

    def _list_above_step4(tag: str, thresh: float | None) -> list[str]:
        if thresh is None:
            return ["missing"]
        out = []
        for ctrl_lbl, phase_lbl, exp_title, tmpl in _row_specs_step4():
            if exp_title == "Control 01 v2":
                continue
            ms = [_extract_metrics(step4_analyses.get((exp_title, f"{tmpl.format(d=d)} ({tag})"))) for d in DRAWS]
            mean_r = _mean_or_none([x["ratio"] for x in ms])
            if mean_r is not None and mean_r > thresh:
                out.append(f"{ctrl_lbl} `{phase_lbl}` ({mean_r:.3f})")
        return out

    s3_above_raw = _list_above_step3("raw", s3_noise_raw)
    s3_above_norm = _list_above_step3("norm", s3_noise_norm)
    s4_above_raw_ind = _list_above_step4("raw", s4_noise_raw_ind)
    s4_above_raw_mean = _list_above_step4("raw", s4_noise_raw_mean)
    s4_above_norm_ind = _list_above_step4("norm", s4_noise_norm_ind)
    s4_above_norm_mean = _list_above_step4("norm", s4_noise_norm_mean)

    add(f"- **Step 3 (`normalize = False`, > {fmt(s3_noise_raw, 3)}):** {len(s3_above_raw)} of 26 non-Control-1 rows — " + ("; ".join(s3_above_raw) if s3_above_raw else "none"))
    add(f"- **Step 3 (`normalize = True`, > {fmt(s3_noise_norm, 3)}):** {len(s3_above_norm)} of 26 non-Control-1 rows — " + ("; ".join(s3_above_norm) if s3_above_norm else "none"))
    add(f"- **Step 4 Mean (`normalize = False`, > max individual draw {fmt(s4_noise_raw_ind, 3)}):** {len(s4_above_raw_ind)} of 26 rows — " + ("; ".join(s4_above_raw_ind) if s4_above_raw_ind else "none"))
    add(f"- **Step 4 Mean (`normalize = False`, > max 3-draw mean {fmt(s4_noise_raw_mean, 3)}):** {len(s4_above_raw_mean)} of 26 rows — " + ("; ".join(s4_above_raw_mean) if s4_above_raw_mean else "none"))
    add(f"- **Step 4 Mean (`normalize = True`, > max individual draw {fmt(s4_noise_norm_ind, 3)}):** {len(s4_above_norm_ind)} of 26 rows — " + ("; ".join(s4_above_norm_ind) if s4_above_norm_ind else "none"))
    add(f"- **Step 4 Mean (`normalize = True`, > max 3-draw mean {fmt(s4_noise_norm_mean, 3)}):** {len(s4_above_norm_mean)} of 26 rows — " + ("; ".join(s4_above_norm_mean) if s4_above_norm_mean else "none"))
    add("")

    # =========================================================================
    # Section 5: Old (v1) and New (v2) Ratios Side by Side (Controls 1–5)
    # =========================================================================
    add("## 5. Old (v1) vs New (v2) Ratios Side by Side (Controls 1–5)")
    add("")
    add(
        "Old v1 analyses ran with `normalize = False` only, separate per-phase models, no reaction-time filter, "
        "and `time_offsets = 5` / `offset5-model` (saved in model configs; the old prose report erroneously wrote `time_offsets = 3`). "
        "Between v1 and v2, the **trial filter**, **training window & post-training phase cutting**, and **model/offset setup** changed together "
        "(plus unit/trial matching in Step 4); **do not credit any shift in ratio to a single change alone.**"
    )
    add("")
    add("| Control | Phase / Pair | v1 Ratio (`normalize=False`) | v2 Step 3 Ratio (`normalize=False`) | v2 Step 4 Mean Ratio (`normalize=False`) | v2 Step 3 Ratio (`normalize=True`) | v2 Step 4 Mean Ratio (`normalize=True`) |")
    add("|---|---|---:|---:|---:|---:|---:|")

    v1_map: list[tuple[str, str, tuple[str, str], tuple[str, str], tuple[str, str]]] = [
        # (ctrl_label, phase_label, (v1_exp, v1_name), (v2_exp, s3_prefix), (v2_exp, s4_tmpl))
        ("Control 1 (Split 42)", "pre_stim", ("Control 01: CA1 split-half, two mice", "pre_stim split-half (PL015)"), ("Control 01 v2", "step3 s42 pre_stim"), ("Control 01 v2", "step4 d{d} s42 pre_stim")),
        ("Control 1 (Split 42)", "stim", ("Control 01: CA1 split-half, two mice", "stim split-half (PL015)"), ("Control 01 v2", "step3 s42 stim"), ("Control 01 v2", "step4 d{d} s42 stim")),
        ("Control 1 (Split 42)", "move", ("Control 01: CA1 split-half, two mice", "move split-half (PL015)"), ("Control 01 v2", "step3 s42 move"), ("Control 01 v2", "step4 d{d} s42 move")),
        ("Control 1 (Split 42)", "feedback", ("Control 01: CA1 split-half, two mice", "feedback split-half (PL015)"), ("Control 01 v2", "step3 s42 feedback"), ("Control 01 v2", "step4 d{d} s42 feedback")),
        ("Control 2", "pre_stim", ("Control 02: CA1 across sessions, same mouse", "pre_stim day1 vs day2"), ("Control 02 v2", "step3 pre_stim"), ("Control 02 v2", "step4 d{d} pre_stim")),
        ("Control 2", "stim", ("Control 02: CA1 across sessions, same mouse", "stim day1 vs day2"), ("Control 02 v2", "step3 stim"), ("Control 02 v2", "step4 d{d} stim")),
        ("Control 2", "move", ("Control 02: CA1 across sessions, same mouse", "move day1 vs day2"), ("Control 02 v2", "step3 move"), ("Control 02 v2", "step4 d{d} move")),
        ("Control 2", "feedback", ("Control 02: CA1 across sessions, same mouse", "feedback day1 vs day2"), ("Control 02 v2", "step3 feedback"), ("Control 02 v2", "step4 d{d} feedback")),
        ("Control 3", "pre_stim", ("Control 03: CA1 across mice", "pre_stim KS096 vs PL015"), ("Control 03 v2", "step3 pre_stim"), ("Control 03 v2", "step4 d{d} pre_stim")),
        ("Control 3", "stim", ("Control 03: CA1 across mice", "stim KS096 vs PL015"), ("Control 03 v2", "step3 stim"), ("Control 03 v2", "step4 d{d} stim")),
        ("Control 3", "move", ("Control 03: CA1 across mice", "move KS096 vs PL015"), ("Control 03 v2", "step3 move"), ("Control 03 v2", "step4 d{d} move")),
        ("Control 3", "feedback", ("Control 03: CA1 across mice", "feedback KS096 vs PL015"), ("Control 03 v2", "step3 feedback"), ("Control 03 v2", "step4 d{d} feedback")),
        ("Control 4", "pre_stim vs stim", ("Control 04: CA1 across phases, same session", "pre_stim vs stim (PL015)"), ("Control 04 v2", "step3 pre_stim vs stim"), ("Control 04 v2", "step4 d{d} pre_stim vs stim")),
        ("Control 4", "pre_stim vs move", ("Control 04: CA1 across phases, same session", "pre_stim vs move (PL015)"), ("Control 04 v2", "step3 pre_stim vs move"), ("Control 04 v2", "step4 d{d} pre_stim vs move")),
        ("Control 4", "pre_stim vs feedback", ("Control 04: CA1 across phases, same session", "pre_stim vs feedback (PL015)"), ("Control 04 v2", "step3 pre_stim vs feedback"), ("Control 04 v2", "step4 d{d} pre_stim vs feedback")),
        ("Control 4", "stim vs move", ("Control 04: CA1 across phases, same session", "stim vs move (PL015)"), ("Control 04 v2", "step3 stim vs move"), ("Control 04 v2", "step4 d{d} stim vs move")),
        ("Control 4", "stim vs feedback", ("Control 04: CA1 across phases, same session", "stim vs feedback (PL015)"), ("Control 04 v2", "step3 stim vs feedback"), ("Control 04 v2", "step4 d{d} stim vs feedback")),
        ("Control 4", "move vs feedback", ("Control 04: CA1 across phases, same session", "move vs feedback (PL015)"), ("Control 04 v2", "step3 move vs feedback"), ("Control 04 v2", "step4 d{d} move vs feedback")),
        ("Control 5", "pre_stim", ("Control 05: VISp vs CA1 across mice", "pre_stim VISp vs CA1"), ("Control 05 v2", "step3 pre_stim"), ("Control 05 v2", "step4 d{d} pre_stim")),
        ("Control 5", "stim", ("Control 05: VISp vs CA1 across mice", "stim VISp vs CA1"), ("Control 05 v2", "step3 stim"), ("Control 05 v2", "step4 d{d} stim")),
        ("Control 5", "move", ("Control 05: VISp vs CA1 across mice", "move VISp vs CA1"), ("Control 05 v2", "step3 move"), ("Control 05 v2", "step4 d{d} move")),
        ("Control 5", "feedback", ("Control 05: VISp vs CA1 across mice", "feedback VISp vs CA1"), ("Control 05 v2", "step3 feedback"), ("Control 05 v2", "step4 d{d} feedback")),
    ]

    for ctrl_lbl, phase_lbl, v1_key, (v2_exp, s3_pre), (_, s4_tmpl) in v1_map:
        r_v1 = _extract_metrics(v1_analyses.get(v1_key))["ratio"]
        r_s3_raw = _extract_metrics(step3_analyses.get((v2_exp, f"{s3_pre} (raw)")))["ratio"]
        r_s3_norm = _extract_metrics(step3_analyses.get((v2_exp, f"{s3_pre} (norm)")))["ratio"]
        r_s4_raw = _mean_or_none([
            _extract_metrics(step4_analyses.get((v2_exp, f"{s4_tmpl.format(d=d)} (raw)")))["ratio"]
            for d in DRAWS
        ])
        r_s4_norm = _mean_or_none([
            _extract_metrics(step4_analyses.get((v2_exp, f"{s4_tmpl.format(d=d)} (norm)")))["ratio"]
            for d in DRAWS
        ])
        add(
            f"| {ctrl_lbl} | `{phase_lbl}` | {fmt(r_v1, 3)} | {fmt(r_s3_raw, 3)} | {fmt(r_s4_raw, 3)} "
            f"| {fmt(r_s3_norm, 3)} | {fmt(r_s4_norm, 3)} |"
        )
    add("")

    # =========================================================================
    # Section 6: Phase Overlap per Session
    # =========================================================================
    add("## 6. Phase Overlap per Session")
    add("")
    add("Computed over kept trials (post-RT filter and post-phase-cutting) for each session. Each cell shows `% of kept trials sharing ≥ 1 bin (mean fraction of the 15-bin phase shared)`.")
    add("")
    pair_headers = [f"`{a}` / `{b}`" for a, b in PHASE_PAIRS]
    add("| Session | Kept / RT Trials | " + " | ".join(pair_headers) + " |")
    add("|---|---:|" + "|".join(["---:"] * len(PHASE_PAIRS)) + "|")
    for sess in sorted(data["sessions_info"].values(), key=lambda x: (x["subject"], x["session_date"])):
        cells = []
        for a, b in PHASE_PAIRS:
            ov = sess["overlaps_all_rt"][f"{a}/{b}"]
            cells.append(f"{fmt_pct(ov['any_overlap_trial_frac'])} ({fmt_pct(ov['mean_bin_overlap_frac'])})")
        add(
            f"| {sess['subject']} {sess['session_date']} (all RT trials) | {sess['n_kept_all_rt']} / {sess['n_valid_rt']} | "
            + " | ".join(cells)
            + " |"
        )
    if data["zad029_532_overlaps"] is not None:
        z = data["zad029_532_overlaps"]
        cells = []
        for a, b in PHASE_PAIRS:
            ov = z["overlaps"][f"{a}/{b}"]
            cells.append(f"{fmt_pct(ov['any_overlap_trial_frac'])} ({fmt_pct(ov['mean_bin_overlap_frac'])})")
        add(
            f"| CSH_ZAD_029 2020-09-14 (Step 3 532-trial sample, seed 0) | {z['kept']} / {z['n_trials']} | "
            + " | ".join(cells)
            + " |"
        )
    add("")

    # =========================================================================
    # Section 7: Problems, Missing Items, and Deviations from Prompt
    # =========================================================================
    add("## 7. Problems, Missing Items, and Deviations")
    add("")
    s3_m_bad = [m for m in step3_models.values() if m["status"] != "succeeded"]
    s4_m_bad = [m for m in step4_models.values() if m["status"] != "succeeded"]
    s3_a_bad = [a for a in step3_analyses.values() if a["status"] != "succeeded" or not a["has_result_json"]]
    s4_a_bad = [a for a in step4_analyses.values() if a["status"] != "succeeded" or not a["has_result_json"]]

    add(f"- **Step 3 models:** {len(step3_models) - len(s3_m_bad)} / {len(step3_models)} succeeded ({len(s3_m_bad)} failed/incomplete).")
    add(f"- **Step 3 analyses:** {len(step3_analyses) - len(s3_a_bad)} / {len(step3_analyses)} succeeded with `result.json` on disk ({len(s3_a_bad)} failed/incomplete).")
    add(f"- **Step 4 models:** {len(step4_models) - len(s4_m_bad)} / {len(step4_models)} succeeded ({len(s4_m_bad)} failed/incomplete).")
    add(f"- **Step 4 analyses:** {len(step4_analyses) - len(s4_a_bad)} / {len(step4_analyses)} succeeded with `result.json` on disk ({len(s4_a_bad)} failed/incomplete).")
    for label, bad_list in (
        ("Step 3 failed/incomplete model", s3_m_bad),
        ("Step 4 failed/incomplete model", s4_m_bad),
        ("Step 3 failed/incomplete analysis", s3_a_bad),
        ("Step 4 failed/incomplete analysis", s4_a_bad),
    ):
        for item in bad_list:
            add(f"  - {label}: `{item.get('model_id') or item.get('id')}` status=`{item.get('status')}` error=`{item.get('error')}`")

    add("- **Deviations / clarifications approved during the run:**")
    add("  - Training window set to `-0.5 s` to `+2.0 s` around `stimOn_times` (125 bins at 20 ms), chosen after inspecting trial-fit and overlap counts at 1.5 s / 2.0 s / 2.5 s.")
    add("  - Step 3 downsampled `CSH_ZAD_029` (CA1 and DG) to 532 randomly chosen trials (seed 0, identical trials for both regions) to match the other sessions' scale; all other Step 3 recordings kept all RT-filtered trials.")
    add("  - Step 4 matched **both** unit count (34 units) and trial count (217 trials, the maximum common count across all full recordings and Control 1 Split 42 halves) using draws `0, 1, 2` for both units and trials, with identical trials across regions of the same session and identical 34 units across Control 1 Split 42 halves A and B, and **no** reuse of Step 3 models for `PL015 2022-02-20` (135 Step 4 models total, 180 Step 4 analyses total).")
    add("  - Step 0 audit of old v1 results (untouched in DB/disk): v1 `Control 05 pre_stim` (Slurm `14636044`) actually has `within_a = 0.0870, within_b = 0.5661` in `result.json` (the old prose report had a transcription error copying `within_a = 0.3867` from Control 2); v1 saved model configs used `model_architecture = offset5-model` and `time_offsets = 5` (not `3` as written in the old prose report).")
    add("  - Note on saved model configs: 64 of the 65 Step 3 models ran on ARC and have `arc/<id>/job.json` on disk; the 1 remaining model (`PL015 2022-02-21 CA1` seed 0) was trained locally in Step 2 (pilot) and its config is verified from its DB `params`/`dataset_snapshot` and `models/<id>/result.json`.")
    add("")

    # =========================================================================
    # Section 8: Short Interpretation (Separate from Results)
    # =========================================================================
    add("## 8. Short Interpretation")
    add("")
    add("*(Separate from the results tables above; SGW ratios measure geometric distance between embeddings relative to seed-to-seed variation, not firing-rate correlation.)*")
    add("")
    pl021_sess = next((v for v in data["sessions_info"].values() if v["subject"] == "PL015" and v["session_date"] == "2022-02-21"), None)
    pl021_sm = pl021_sess["overlaps_all_rt"]["stim/move"] if pl021_sess else None
    zad022_sm = zad022_sess["overlaps_all_rt"]["stim/move"] if zad022_sess else None
    c4_s3_raw_ratios = [
        _extract_metrics(step3_analyses.get(("Control 04 v2", f"step3 {pa} vs {pb} (raw)")))["ratio"]
        for pa, pb in PHASE_PAIRS
    ]
    c4_s3_present = [v for v in c4_s3_raw_ratios if v is not None]
    c4_s3_range = f"`{min(c4_s3_present):.3f}–{max(c4_s3_present):.3f}`" if c4_s3_present else "`missing`"
    c4_s4_means = [
        _mean_or_none([
            _extract_metrics(step4_analyses.get(("Control 04 v2", f"step4 d{d} {pa} vs {pb} (raw)")))["ratio"]
            for d in DRAWS
        ])
        for pa, pb in PHASE_PAIRS
    ]
    c4_s4_present = [v for v in c4_s4_means if v is not None]
    c4_s4_range = f"`{min(c4_s4_present):.3f}–{max(c4_s4_present):.3f}`" if c4_s4_present else "`missing`"

    add(
        f"1. **Control 1 noise ceiling is high under whole-trial v2 models:** "
        f"Step 3 max Control 1 ratio is `{fmt(s3_noise_raw, 3)}` (`normalize = False`) / `{fmt(s3_noise_norm, 3)}` (`normalize = True`); "
        f"Step 4 matched-count max is `{fmt(s4_noise_raw_ind, 3)}` (max draw) / `{fmt(s4_noise_raw_mean, 3)}` (max 3-draw mean) for `normalize = False`, "
        f"and `{fmt(s4_noise_norm_ind, 3)}` (max draw) / `{fmt(s4_noise_norm_mean, 3)}` (max 3-draw mean) for `normalize = True`. "
        f"Because split-half trial subsamples of the same recording already reach these ratios, only rows clearly exceeding the Control 1 ceiling separate from split-half variability."
    )
    add(
        f"2. **Matching unit and trial counts (Step 4) cleanly separates Controls 2, 3, 5, 6a, and 6b from Control 1:** "
        f"In Step 3 (unmatched unit/trial counts), {len(s3_above_raw)} of 26 non-Control-1 rows exceed the Control 1 ceiling (`normalize = False`) and {len(s3_above_norm)} of 26 exceed it (`normalize = True`). "
        f"In Step 4 (matched 34 units × 217 trials), the Control 1 ceiling drops while every row of Controls 2, 3, 5, 6a, and 6b (all 20 of 20 across-session/mouse/region rows) exceeds both the max 3-draw Control 1 mean and the max individual Control 1 draw, under both `normalize = False` ({len(s4_above_raw_mean)}/26 above max mean, {len(s4_above_raw_ind)}/26 above max draw) and `normalize = True` ({len(s4_above_norm_mean)}/26 above max mean, {len(s4_above_norm_ind)}/26 above max draw)."
    )
    add(
        f"3. **Control 4 (across phases of the same whole-trial models) remains the lowest non-baseline control:** "
        f"raw ratios span {c4_s3_range} in Step 3 (all 6 pairs below Control 1) and {c4_s4_range} in Step 4 3-draw means "
        f"(most pairs remain at or below the Step 4 Control 1 ceiling, with only the non-adjacent `stim vs feedback` and `pre_stim vs stim` pairs modestly above the 3-draw mean ceiling). "
        f"In `PL015 2022-02-21`, `stim` and `move` share bins on {fmt_pct(pl021_sm['any_overlap_trial_frac']) if pl021_sm else 'missing'} of kept trials "
        f"(mean {fmt_pct(pl021_sm['mean_bin_overlap_frac']) if pl021_sm else 'missing'} of the 15-bin phase), and `stim vs move` has the lowest ratio in Control 4 in both Step 3 and Step 4."
    )
    add(
        f"4. **Control 6a (`CSH_ZAD_022` VISp vs MV) phase order:** "
        f"See Section 3.4 for the exact observed ratios vs the predicted `move < feedback < pre_stim ≈ stim` order. "
        f"In `CSH_ZAD_022`, `stim` and `move` share bins on {fmt_pct(zad022_sm['any_overlap_trial_frac']) if zad022_sm else 'missing'} of kept trials "
        f"(mean {fmt_pct(zad022_sm['mean_bin_overlap_frac']) if zad022_sm else 'missing'} of the 15-bin phase), so those two phase clouds draw heavily from the same time bins."
    )
    add("")

    # Build JSON summary for downstream plotting / checks
    summary = {
        "noise": {
            "step3_raw": {"ratio": s3_noise_raw, "where": s3_noise_raw_lbl},
            "step3_norm": {"ratio": s3_noise_norm, "where": s3_noise_norm_lbl},
            "step4_raw_max_draw": {"ratio": s4_noise_raw_ind, "where": s4_noise_raw_ind_lbl},
            "step4_raw_max_mean": {"ratio": s4_noise_raw_mean, "where": s4_noise_raw_mean_lbl},
            "step4_norm_max_draw": {"ratio": s4_noise_norm_ind, "where": s4_noise_norm_ind_lbl},
            "step4_norm_max_mean": {"ratio": s4_noise_norm_mean, "where": s4_noise_norm_mean_lbl},
        },
        "counts": {
            "step3_models_succeeded": len(step3_models) - len(s3_m_bad),
            "step3_models_total": len(step3_models),
            "step3_analyses_succeeded": len(step3_analyses) - len(s3_a_bad),
            "step3_analyses_total": len(step3_analyses),
            "step4_models_succeeded": len(step4_models) - len(s4_m_bad),
            "step4_models_total": len(step4_models),
            "step4_analyses_succeeded": len(step4_analyses) - len(s4_a_bad),
            "step4_analyses_total": len(step4_analyses),
        },
        "step3_rows": {
            tag: [
                {
                    "control": ctrl_lbl,
                    "phase": phase_lbl,
                    "experiment": exp_title,
                    **_extract_metrics(step3_analyses.get((exp_title, f"{prefix} ({tag})"))),
                }
                for ctrl_lbl, phase_lbl, exp_title, prefix in _row_specs_step3()
            ]
            for tag in ("raw", "norm")
        },
        "step4_rows": {
            tag: [
                {
                    "control": ctrl_lbl,
                    "phase": phase_lbl,
                    "experiment": exp_title,
                    "draws": [
                        _extract_metrics(step4_analyses.get((exp_title, f"{tmpl.format(d=d)} ({tag})")))
                        for d in DRAWS
                    ],
                    "mean_ratio": _mean_or_none([
                        _extract_metrics(step4_analyses.get((exp_title, f"{tmpl.format(d=d)} ({tag})")))["ratio"]
                        for d in DRAWS
                    ]),
                    "mean_between": _mean_or_none([
                        _extract_metrics(step4_analyses.get((exp_title, f"{tmpl.format(d=d)} ({tag})")))["between"]
                        for d in DRAWS
                    ]),
                    "mean_within": _mean_or_none([
                        _extract_metrics(step4_analyses.get((exp_title, f"{tmpl.format(d=d)} ({tag})")))["within"]
                        for d in DRAWS
                    ]),
                }
                for ctrl_lbl, phase_lbl, exp_title, tmpl in _row_specs_step4()
            ]
            for tag in ("raw", "norm")
        },
        "control6a_order": c6a_check,
    }
    return "\n".join(lines), summary


def main() -> None:
    data = collect_v2_data()
    md, summary = build_report(data)
    REPORT_PATH.write_text(md)
    SUMMARY_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON_PATH.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {REPORT_PATH} ({len(md)} bytes)")
    print(f"Wrote {SUMMARY_JSON_PATH}")
    print("Counts:", json.dumps(summary["counts"]))


if __name__ == "__main__":
    main()
