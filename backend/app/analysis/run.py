"""Run one stratified Wasserstein analysis on embedding files, with no database: the step the
local worker (`app.worker`) and an ARC Slurm job (`app.arc.job`) share."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from app.analysis import compare
from app.analysis.sgw import Metric
from app.schemas.analyses import AnalysisParams

log = logging.getLogger(__name__)


def _fmt(value: float | None, spec: str) -> str:
    return "n/a" if value is None else format(value, spec)


def run_analysis(
    sides: Mapping[str, Sequence[tuple[int, Path]]],
    params: AnalysisParams,
    metric: Metric,
    out_dir: Path,
    *,
    memory_bytes: int,
    max_workers: int,
) -> dict[str, Any]:
    """Load the embeddings in `sides` (`"A"` and `"B"` lists of `(seed, path)`), compare them,
    write `out_dir / "result.npz"`, and return the JSON-serialisable result summary."""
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
            memory_bytes=memory_bytes,
            max_workers=max_workers,
        ),
    )
    seeds = [seed for side in ("A", "B") for seed, _ in sides[side]]
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "result.npz", **result.arrays(), seeds=np.asarray(seeds))
    log.info(
        "between %.6g, within %s, ratio %s, p %s",
        result.between,
        _fmt(result.within, ".6g"),
        _fmt(result.ratio, ".3f"),
        _fmt(result.p_value, ".4g"),
    )
    return result.summary() | {"metric": metric, "seeds": seeds}
