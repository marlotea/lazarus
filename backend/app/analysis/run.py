"""Run one stratified Wasserstein analysis on embedding files, with no database: the step the
local worker (`app.worker`) and an ARC Slurm job (`app.arc.job`) share."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.analysis import compare
from app.analysis.phases import cut_phases, load_events
from app.analysis.sgw import Metric
from app.pipeline.preprocess import n_bins_per_trial
from app.schemas.analyses import AnalysisParams

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class PhaseCut:
    """Parameters and sidecar files needed to cut one task phase from a whole-trial embedding."""

    phase: str
    labels_path: Path
    events_path: Path
    pre_s: float
    post_s: float
    bin_size_s: float


@dataclass(frozen=True)
class CloudInput:
    """One model's embedding input to `run_analysis`."""

    seed: int
    path: Path
    model_id: str | None = None
    phase_cut: PhaseCut | None = None


SideEntry = CloudInput | tuple[int, Path]


def _as_input(entry: SideEntry) -> CloudInput:
    if isinstance(entry, CloudInput):
        return entry
    seed, path = entry
    return CloudInput(seed=seed, path=path)


def _load_input(
    item: CloudInput, max_points: int | None, seed: int
) -> tuple[np.ndarray, int | None, int | None]:
    if item.phase_cut is None:
        return compare.load_cloud(item.path, max_points, seed), None, None

    pc = item.phase_cut
    embedding = np.load(item.path, allow_pickle=False)
    with np.load(pc.labels_path, allow_pickle=False) as labels:
        trial_index = labels["trial_index"]
    events = load_events(pc.events_path)
    n_bins = n_bins_per_trial(pc.pre_s, pc.post_s, pc.bin_size_s)
    total_trials = len(trial_index) // n_bins
    clouds_by_phase, kept_ids = cut_phases(
        embedding,
        trial_index,
        events,
        pre_s=pc.pre_s,
        post_s=pc.post_s,
        bin_size_s=pc.bin_size_s,
    )
    points = clouds_by_phase[pc.phase]
    if len(points) == 0:
        raise ValueError(f"{item.path}: no trials fit all four phases")
    if max_points is not None and len(points) > max_points:
        rows = np.random.default_rng(seed).choice(len(points), max_points, replace=False)
        points = points[np.sort(rows)]
    kept = int(len(kept_ids))
    return points, kept, int(total_trials - kept)


def _fmt(value: float | None, spec: str) -> str:
    return "n/a" if value is None else format(value, spec)


def run_analysis(
    sides: Mapping[str, Sequence[SideEntry]],
    params: AnalysisParams,
    metric: Metric,
    out_dir: Path,
    *,
    memory_bytes: int,
    max_workers: int,
) -> dict[str, Any]:
    """Load the embeddings in `sides` (`"A"` and `"B"` lists of `CloudInput` or `(seed, path)`),
    optionally cut phases after training, compare them, write `out_dir / "result.npz"`, and
    return the JSON-serialisable result summary."""
    inputs = {side: [_as_input(e) for e in found] for side, found in sides.items()}
    max_points = params.max_points or None
    clouds: dict[str, list[np.ndarray]] = {"A": [], "B": []}
    trials_kept: list[int | None] = []
    trials_dropped: list[int | None] = []
    for side in ("A", "B"):
        for item in inputs[side]:
            pts, kept, dropped = _load_input(item, max_points, params.seed)
            clouds[side].append(pts)
            trials_kept.append(kept)
            trials_dropped.append(dropped)

    ids_a = (
        [e.model_id for e in inputs["A"]]
        if all(e.model_id is not None for e in inputs["A"])
        else None
    )
    ids_b = (
        [e.model_id for e in inputs["B"]]
        if all(e.model_id is not None for e in inputs["B"])
        else None
    )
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
            memory_bytes=memory_bytes,
            max_workers=max_workers,
        ),
        ids_a=ids_a,
        ids_b=ids_b,
    )
    seeds = [item.seed for side in ("A", "B") for item in inputs[side]]
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "result.npz", **result.arrays(), seeds=np.asarray(seeds))
    log.info(
        "between %.6g, same_seed %s, within %s, ratio %s, p %s",
        result.between,
        _fmt(result.same_seed_between, ".6g"),
        _fmt(result.within, ".6g"),
        _fmt(result.ratio, ".3f"),
        _fmt(result.p_value, ".4g"),
    )
    summary = result.summary() | {"metric": metric, "seeds": seeds}
    if any(k is not None for k in trials_kept):
        summary["n_trials_kept"] = trials_kept
        summary["n_trials_dropped"] = trials_dropped
    return summary
