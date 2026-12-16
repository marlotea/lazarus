"""Compare the embeddings of two sides (A and B), one or more trained models each, with the
stratified Wasserstein distance of `app.analysis.sgw`. No database code: the worker loads the
clouds and stores what `compare` returns.

Every embedding is one point cloud, used whole (`max_points` caps it for a quick preview).
The distance profiles are computed once per cloud, then D for every pair of clouds, the pairs
running in parallel threads (POT's solver releases the GIL) as far as the memory budget allows.

From D:
- between: the mean D over A × B pairs; within: the mean D over pairs on the same side. Two
  seeds of the same data still land apart, so within is the noise floor and between / within
  the effect size (about 1: A and B differ no more than seeds do).
- MMD² on the RBF kernel of D, with a permutation p-value over every relabelling of the
  clouds into two groups of the same sizes (exact when there are few).
- HDBSCAN on D without the labels, and how well its clusters match the sides (adjusted Rand).
- 2-D classical MDS coordinates of the clouds, and each cloud's mean distance profile.

The noise floor, ratio, test and Rand index need at least two clouds on each side; with fewer
they are None and only D, the map and the profiles remain.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import adjusted_rand_score

from app.analysis import sgw
from app.analysis.sgw import Metric

log = logging.getLogger(__name__)

# Peak memory of one exact transport between clouds of n_a and n_b points is about
# BYTES_PER_ENTRY · n_a · n_b: the float64 cost matrix plus ~3.6 times that inside the solver
# (measured with POT 0.9.7 at 2k and 4k points).
BYTES_PER_ENTRY = 40
# One block of distances while profiling a cloud, with np.quantile's working copies.
PROFILE_BYTES = 4 * 8 * sgw.BLOCK_ENTRIES


class TooLarge(ValueError):
    """A pair of clouds needs more memory than the budget allows."""


def pair_bytes(n_a: int, n_b: int) -> int:
    return BYTES_PER_ENTRY * n_a * n_b


def load_cloud(path: str | Path, max_points: int | None = None, seed: int = 0) -> np.ndarray:
    """One embedding as a cloud: every row, or `max_points` rows drawn without replacement
    (kept in their original order)."""
    points = np.load(path, allow_pickle=False)
    if points.ndim != 2:
        raise ValueError(f"{path}: expected a 2-D embedding, got shape {points.shape}")
    if max_points is not None and len(points) > max_points:
        rows = np.random.default_rng(seed).choice(len(points), max_points, replace=False)
        points = points[np.sort(rows)]
    return points


def classical_mds(D: np.ndarray, dims: int = 2) -> np.ndarray:
    """Coordinates whose Euclidean distances approximate D (Torgerson). Dimensions with no
    positive eigenvalue are 0."""
    n = len(D)
    J = np.eye(n) - 1.0 / n
    B = -0.5 * J @ (np.asarray(D, dtype=float) ** 2) @ J
    values, vectors = np.linalg.eigh(B)
    order = np.argsort(values)[::-1][:dims]
    coords = np.zeros((n, dims))
    for i, k in enumerate(order):
        if values[k] > 0:
            coords[:, i] = vectors[:, k] * math.sqrt(values[k])
    return coords


@dataclass(frozen=True)
class Settings:
    metric: Metric = "Geodesic"
    normalize: bool = False
    n_quantile: int = 100
    n_permutations: int = 1000
    min_cluster_size: int = 2
    min_samples: int = 1
    seed: int = 0
    memory_bytes: int = 8 * 2**30
    max_workers: int = 1


@dataclass(frozen=True)
class Result:
    sides: list[str]  # "A" | "B", one per cloud: A's clouds first
    n_points: list[int]
    D: np.ndarray
    K: np.ndarray
    sigma: float
    between: float
    # The rest of the statistics are None unless both sides have two clouds or more.
    within_a: float | None
    within_b: float | None
    within: float | None
    ratio: float | None  # between / within; also None when within is 0
    mmd2: float | None
    p_value: float | None
    exact: bool | None
    n_labellings: int | None  # relabellings the p-value counts over
    clusters: list[int]  # HDBSCAN label per cloud, -1 for noise
    rand_index: float | None  # adjusted Rand index of the clusters against the sides
    mds: np.ndarray  # (n_clouds, 2)
    mean_profiles: np.ndarray  # (n_clouds, n_quantile + 1)
    same_seed_between: float | None = None

    def summary(self) -> dict[str, Any]:
        """Everything but the arrays' bulk, as JSON values (the matrices are small)."""
        return {
            "sides": self.sides,
            "n_points": self.n_points,
            "distances": self.D.tolist(),
            "sigma": self.sigma,
            "between": self.between,
            "same_seed_between": self.same_seed_between,
            "within_a": self.within_a,
            "within_b": self.within_b,
            "within": self.within,
            "ratio": self.ratio,
            "mmd2": self.mmd2,
            "p_value": self.p_value,
            "exact": self.exact,
            "n_labellings": self.n_labellings,
            "clusters": self.clusters,
            "rand_index": self.rand_index,
            "mds": self.mds.tolist(),
            "mean_profiles": self.mean_profiles.tolist(),
        }

    def arrays(self) -> dict[str, np.ndarray]:
        return {
            "distances": self.D,
            "kernel": self.K,
            "mds": self.mds,
            "mean_profiles": self.mean_profiles,
            "sides": np.asarray(self.sides),
            "n_points": np.asarray(self.n_points),
        }


def _mean_pairs(D: np.ndarray, rows: np.ndarray, cols: np.ndarray | None = None) -> float:
    """Mean D over rows × cols, or over the distinct pairs within rows."""
    if cols is not None:
        return float(D[np.ix_(rows, cols)].mean())
    upper = np.triu_indices(len(rows), k=1)
    return float(D[np.ix_(rows, rows)][upper].mean())


def _between_stats(
    D: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    ids_a: Sequence[Any] | None,
    ids_b: Sequence[Any] | None,
) -> tuple[float, float | None]:
    """Mean A × B distance, leaving out same-model pairs when `ids_a` and `ids_b` share any
    id (e.g. comparing two phases of the same models); returns `(between, same_seed_between)`."""
    block = D[np.ix_(a, b)]
    if ids_a is None or ids_b is None:
        return float(block.mean()), None
    same = np.array([[ia == ib for ib in ids_b] for ia in ids_a], dtype=bool)
    if not same.any():
        return float(block.mean()), None
    same_mean = float(block[same].mean())
    diff = ~same
    between = float(block[diff].mean()) if diff.any() else same_mean
    return between, same_mean


def _workers(settings: Settings, bytes_each: int) -> int:
    return max(1, min(settings.max_workers, settings.memory_bytes // max(bytes_each, 1)))


def compare(
    clouds_a: Sequence[np.ndarray],
    clouds_b: Sequence[np.ndarray],
    settings: Settings,
    progress: Callable[[str], None] = log.info,
    *,
    ids_a: Sequence[Any] | None = None,
    ids_b: Sequence[Any] | None = None,
) -> Result:
    """Compare the A clouds with the B clouds, at least one of each. Raises TooLarge before any
    work when one pair of clouds would need more than `settings.memory_bytes`.

    When `ids_a` and `ids_b` are given and share any id (comparing two phases of the same
    models), pairs with the same id are excluded from `between` and `ratio` and their mean is
    returned separately in `same_seed_between`."""
    if not clouds_a or not clouds_b:
        raise ValueError("Each side needs at least one cloud.")
    if ids_a is not None and len(ids_a) != len(clouds_a):
        raise ValueError("ids_a must have the same length as clouds_a")
    if ids_b is not None and len(ids_b) != len(clouds_b):
        raise ValueError("ids_b must have the same length as clouds_b")
    clouds = [*clouds_a, *clouds_b]
    sides = ["A"] * len(clouds_a) + ["B"] * len(clouds_b)
    sizes = [len(c) for c in clouds]
    largest = max(pair_bytes(sizes[i], sizes[j]) for i in range(len(clouds)) for j in range(i))
    if largest > settings.memory_bytes:
        raise TooLarge(
            f"The largest pair of clouds needs about {largest / 2**30:.1f} GiB, over the "
            f"{settings.memory_bytes / 2**30:.1f} GiB budget. Set max_points, or raise the "
            "budget (ANALYSIS_MEMORY_GB)."
        )

    n = len(clouds)
    progress(f"distance profiles of {n} clouds ({', '.join(map(str, sizes))} points)")
    with ThreadPoolExecutor(_workers(settings, PROFILE_BYTES)) as pool:
        profiles = list(
            pool.map(
                lambda c: sgw.distance_profiles(
                    c, settings.n_quantile, settings.metric, settings.normalize
                ),
                clouds,
            )
        )

    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    # Largest first, so the long transports start early and the budget check is per pair.
    pairs.sort(key=lambda p: -sizes[p[0]] * sizes[p[1]])
    workers = _workers(settings, largest)
    progress(f"{len(pairs)} transports, {workers} at a time")
    D = np.zeros((n, n))
    with ThreadPoolExecutor(workers) as pool:
        futures = {
            pool.submit(sgw.sgw_distance, profiles[i], profiles[j]): (i, j) for i, j in pairs
        }
        for done, (future, (i, j)) in enumerate(futures.items(), 1):
            D[i, j] = D[j, i] = future.result()
            progress(f"transport {done}/{len(pairs)}: clouds {i} and {j}, D = {D[i, j]:.6g}")

    a = np.arange(len(clouds_a))
    b = np.arange(len(clouds_a), n)
    between, same_seed_between = _between_stats(D, a, b, ids_a, ids_b)
    K, sigma = sgw.distance_to_rbf_median(D)
    labels = _clusters(D, settings)
    stats: dict[str, Any] = dict.fromkeys(
        ("within_a", "within_b", "within", "ratio", "mmd2", "p_value", "exact", "n_labellings")
    )
    stats["rand_index"] = None
    if len(a) >= 2 and len(b) >= 2:
        stats.update(_stats(D, K, a, b, settings, between))
        stats["rand_index"] = float(adjusted_rand_score(sides, labels))
    return Result(
        sides=sides,
        n_points=sizes,
        D=D,
        K=K,
        sigma=float(sigma),
        between=between,
        same_seed_between=same_seed_between,
        clusters=labels,
        mds=classical_mds(D),
        mean_profiles=np.stack([p.mean(axis=0) for p in profiles]),
        **stats,
    )


def _stats(
    D: np.ndarray,
    K: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    settings: Settings,
    between: float,
) -> dict[str, Any]:
    """The noise floor, ratio and permutation test, for two or more clouds per side."""
    within_a, within_b = _mean_pairs(D, a), _mean_pairs(D, b)
    pairs_a, pairs_b = len(a) * (len(a) - 1) / 2, len(b) * (len(b) - 1) / 2
    within = (within_a * pairs_a + within_b * pairs_b) / (pairs_a + pairs_b)
    n_labellings = math.comb(len(a) + len(b), len(a))
    exact = n_labellings <= settings.n_permutations
    mmd2, p_value = sgw.precomputed_kernel_permutation_test(
        K, a, b, settings.n_permutations, random_state=settings.seed, exact=exact
    )
    return {
        "within_a": within_a,
        "within_b": within_b,
        "within": within,
        "ratio": between / within if within > 0 else None,
        "mmd2": mmd2,
        "p_value": p_value,
        "exact": exact,
        "n_labellings": n_labellings if exact else settings.n_permutations,
    }


def _clusters(D: np.ndarray, settings: Settings) -> list[int]:
    """HDBSCAN labels per cloud; all noise when there are fewer clouds than one cluster needs."""
    if len(D) < settings.min_cluster_size:
        return [-1] * len(D)
    _, members = sgw.cluster(D, settings.min_cluster_size, settings.min_samples)
    labels = np.full(len(D), -1)
    for label, idx in members.items():
        labels[idx] = label
    return labels.tolist()
