"""Stratified Wasserstein distance between point clouds, and the kernel two-sample tests built on
it. A cloud here is one CEBRA embedding, shape (n_points, n_dims).

Adapted from Cebra_GW, `src/swirl/stratified_gw.py` at commit 7993620, by Henri Klinteback,
Deven Shidfar, Khanh Dao Duc, Manu Madhav and Lior Silberman:
https://github.com/HBXK/Cebra_GW

The distance profile of a cloud gives each point the quantiles of its distances to every point of
the cloud (itself included). The stratified Wasserstein distance between two clouds is the exact
optimal transport cost between their profiles, every point weighing 1 / n_points, with Euclidean
ground cost. It only uses distances inside each cloud, so it ignores the order of the points and,
with the Euclidean metric, rotations, translations and reflections; two clouds need not have the
same number of points or dimensions.

Changes from the original, which give the same results:
- Profiles are computed a block of rows at a time, so a cloud never holds its n x n distance
  matrix; `normalize` finds the exact median distance in passes over the blocks.
- The optimal transport raises if it stops before the optimum. POT's default iteration cap is
  hit by clouds of a few thousand points, and POT then returns a non-optimal cost with a warning.
- The permutation test tries every relabelling when there are no more than `n_permutations`.
- Plotting, UMAP and the CEBRA training helpers are left out.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator, Mapping, Sequence
from itertools import combinations
from math import comb
from typing import Any, Literal

import hdbscan
import numpy as np
import ot
from numpy.typing import ArrayLike
from scipy.spatial.distance import cdist

Metric = Literal["Euclidean", "Geodesic"]
METRICS = ("Euclidean", "Geodesic")

# Distances held in memory at once while profiling a cloud: 2**24 float64 = 128 MiB.
BLOCK_ENTRIES = 2**24
# Bins of the histogram that locates the median distance for `normalize`.
MEDIAN_BINS = 2**16
# Network simplex iterations before giving up. POT's default (100 000) is too few for clouds of
# a few thousand points; this cap is never the limit in practice, time is.
MAX_ITERATIONS = 10**12
# Two MMD² values closer than this are a tie. Relabellings that only reorder the same groups give
# the same statistic up to rounding, and must count as reaching the observed one.
TIE = 1e-12


# --- distance profiles --------------------------------------------------------------------


def _check_metric(metric: str) -> None:
    if metric not in METRICS:
        raise ValueError("metric must be either 'Euclidean' or 'Geodesic'.")


def _as_cloud(points: ArrayLike, index: int | None = None) -> np.ndarray:
    cloud = np.asarray(points, dtype=float)
    name = "Point cloud" if index is None else f"Point cloud {index}"
    if cloud.ndim != 2 or len(cloud) == 0:
        raise ValueError(f"{name} must have shape (n_points, n_features) with n_points >= 1.")
    if not np.isfinite(cloud).all():
        raise ValueError(f"{name} contains NaN or infinite values.")
    return cloud


def geodesic_distance_matrix(points: ArrayLike, eps: float = 1e-12) -> np.ndarray:
    """Project the points onto the unit sphere and return their pairwise angles, in radians."""
    return np.vstack([block for _, block in _distance_blocks(points, "Geodesic", eps=eps)])


def _distance_blocks(
    points: ArrayLike, metric: Metric, eps: float = 1e-12
) -> Iterator[tuple[int, np.ndarray]]:
    """(first row, rows x n distances) for consecutive blocks of rows of the n x n matrix."""
    points = np.asarray(points, dtype=float)
    n = len(points)
    rows = max(1, BLOCK_ENTRIES // max(n, 1))
    if metric == "Geodesic":
        norms = np.linalg.norm(points, axis=1, keepdims=True)
        points = points / np.clip(norms, eps, None)
    for start in range(0, n, rows):
        block = points[start : start + rows]
        if metric == "Euclidean":
            yield start, cdist(block, points)
        else:
            yield start, np.arccos(np.clip(block @ points.T, -1.0, 1.0))


def pairwise_median(points: ArrayLike, metric: Metric = "Euclidean") -> float:
    """`np.median` of the cloud's full n x n distance matrix, diagonal included, without holding
    the matrix: one pass finds the largest distance, one counts distances per histogram bin, and
    one collects the bins that hold the middle values."""
    _check_metric(metric)
    cloud = _as_cloud(points)
    total = len(cloud) ** 2
    ranks = ((total - 1) // 2, total // 2)  # equal when total is odd

    top = max(float(block.max()) for _, block in _distance_blocks(cloud, metric))
    if top <= 0:
        return 0.0
    scale = MEDIAN_BINS / top

    def bins(block: np.ndarray) -> np.ndarray:
        return np.minimum((block * scale).astype(np.int64), MEDIAN_BINS - 1)

    counts = np.zeros(MEDIAN_BINS, dtype=np.int64)
    for _, block in _distance_blocks(cloud, metric):
        counts += np.bincount(bins(block).ravel(), minlength=MEDIAN_BINS)
    cumulative = np.cumsum(counts)
    bin_of = {r: int(np.searchsorted(cumulative, r, side="right")) for r in ranks}

    found: dict[int, list[np.ndarray]] = {b: [] for b in set(bin_of.values())}
    for _, block in _distance_blocks(cloud, metric):
        in_bin = bins(block)
        for b in found:
            found[b].append(block[in_bin == b])
    values = []
    for r in ranks:
        b = bin_of[r]
        below = int(cumulative[b - 1]) if b else 0
        values.append(np.sort(np.concatenate(found[b]))[r - below])
    return float(np.mean(values))


def distance_profiles(
    points: ArrayLike,
    n_quantile: int = 100,
    metric: Metric = "Euclidean",
    normalize: bool = False,
) -> np.ndarray:
    """(n_points, n_quantile + 1): row i holds the quantiles of point i's distances to every point
    of the cloud, at n_quantile + 1 evenly spaced levels from 0 to 1. With `normalize`, distances
    are divided by the cloud's median distance first, which removes its overall scale.

    Time O(n² · dims), memory O(n · n_quantile) plus one block of BLOCK_ENTRIES distances."""
    _check_metric(metric)
    if isinstance(n_quantile, bool) or not isinstance(n_quantile, int | np.integer):
        raise ValueError("n_quantile must be a positive integer.")
    if n_quantile < 1:
        raise ValueError("n_quantile must be a positive integer.")
    cloud = _as_cloud(points)
    levels = np.linspace(0, 1, n_quantile + 1)
    profiles = np.empty((len(cloud), n_quantile + 1))
    for start, block in _distance_blocks(cloud, metric):
        profiles[start : start + len(block)] = np.quantile(block, levels, axis=1).T
    if normalize:
        median = pairwise_median(cloud, metric)
        if median <= 0:
            raise ValueError(
                f"The point cloud has a median distance of {median}. Normalization requires a "
                "strictly positive median distance."
            )
        profiles /= median
    return profiles


# --- distances between clouds -------------------------------------------------------------


def sgw_distance(profiles_a: np.ndarray, profiles_b: np.ndarray) -> float:
    """Stratified Wasserstein distance between two clouds, from their `distance_profiles`: the
    exact optimal transport cost between the two sets of profiles. Memory: one n_a x n_b float64
    cost matrix. Raises if the solver stops before the optimum."""
    a = np.full(len(profiles_a), 1.0 / len(profiles_a))
    b = np.full(len(profiles_b), 1.0 / len(profiles_b))
    cost = cdist(profiles_a, profiles_b)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # reported below, as an error
        value, log = ot.emd2(a, b, cost, numItermax=MAX_ITERATIONS, log=True)
    if log["result_code"] != 1:
        raise RuntimeError(f"Optimal transport did not reach the optimum: {log['warning']}")
    return float(value)


def sgw_distance_matrix(profiles: Sequence[np.ndarray]) -> np.ndarray:
    """Symmetric matrix of `sgw_distance` between every pair of clouds; zero diagonal."""
    n = len(profiles)
    distances = np.zeros((n, n))
    for i, j in combinations(range(n), 2):
        distances[i, j] = distances[j, i] = sgw_distance(profiles[i], profiles[j])
    return distances


def compute_stratified_wasserstein_distances(
    data: Sequence[ArrayLike],
    n_quantile: int = 100,
    metric: Metric = "Euclidean",
    normalize: bool = False,
) -> np.ndarray:
    """Pairwise stratified Wasserstein distances between point clouds, as in the original."""
    _check_metric(metric)
    profiles = [
        distance_profiles(_as_cloud(cloud, i), n_quantile, metric, normalize)
        for i, cloud in enumerate(data)
    ]
    return sgw_distance_matrix(profiles)


def split_point_clouds(
    point_clouds: Sequence[ArrayLike],
    validation_fraction: float = 0.5,
    random_state: int | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Randomly divide every cloud into non-overlapping discovery and validation parts, neither
    empty; `discovery[i]` and `validation[i]` partition `point_clouds[i]`."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be strictly between 0 and 1.")
    rng = np.random.default_rng(random_state)
    discovery, validation = [], []
    for index, cloud in enumerate(point_clouds):
        cloud = np.asarray(cloud)
        if cloud.ndim != 2:
            raise ValueError(f"Point cloud {index} must have shape (n_points, n_features).")
        n_points = len(cloud)
        if n_points < 2:
            raise ValueError(f"Point cloud {index} must contain at least two points.")
        n_validation = min(max(int(np.floor(n_points * validation_fraction)), 1), n_points - 1)
        shuffled = rng.permutation(n_points)
        validation.append(cloud[shuffled[:n_validation]])
        discovery.append(cloud[shuffled[n_validation:]])
    return discovery, validation


# --- kernel, clusters and MMD -------------------------------------------------------------


def distance_to_rbf_median(D: ArrayLike) -> tuple[np.ndarray, float]:
    """RBF kernel exp(-D² / 2σ²) with σ the median positive off-diagonal distance; returns
    (kernel, σ)."""
    D = np.asarray(D, dtype=float)
    distances = D[np.triu_indices_from(D, k=1)]
    distances = distances[distances > 0]
    if distances.size == 0:
        raise ValueError("Cannot estimate sigma because all distances are zero.")
    sigma = float(np.median(distances))
    K = np.exp(-(D**2) / (2.0 * sigma**2))
    np.fill_diagonal(K, 1.0)
    return K, sigma


def cluster(
    D: ArrayLike, min_cluster_size: int, min_samples: int
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """HDBSCAN on a precomputed distance matrix, leaf selection. Returns the distinct labels
    (-1 is noise) and the indices of the clouds under each. This is the `hdbscan` package, as in
    the original: scikit-learn's HDBSCAN counts a point as its own neighbour in `min_samples`
    and, even with that shifted by one, picks other leaves in about 1% of cases."""
    clusters = hdbscan.HDBSCAN(
        metric="precomputed",
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        cluster_selection_method="leaf",
    ).fit_predict(np.asarray(D, dtype=float))
    labels = np.unique(clusters)
    return labels, {int(c): np.flatnonzero(clusters == c) for c in labels}


def mmd2_from_kernel(K: np.ndarray, indices_x: ArrayLike, indices_y: ArrayLike) -> float:
    """Biased MMD² between two groups of clouds, from a kernel between whole clouds."""
    indices_x = np.asarray(indices_x)
    indices_y = np.asarray(indices_y)
    K_xx = K[np.ix_(indices_x, indices_x)]
    K_yy = K[np.ix_(indices_y, indices_y)]
    K_xy = K[np.ix_(indices_x, indices_y)]
    return float(K_xx.mean() + K_yy.mean() - 2.0 * K_xy.mean())


def precomputed_kernel_permutation_test(
    K: np.ndarray,
    indices_x: ArrayLike,
    indices_y: ArrayLike,
    n_permutations: int = 1000,
    random_state: Any = None,
    exact: bool | Literal["auto"] = "auto",
) -> tuple[float, float]:
    """MMD² between two groups of clouds and its permutation p-value; returns (MMD², p).

    Exact: every way of relabelling the clouds into groups of the same sizes, C(n_x + n_y, n_x)
    of them, the observed one included; p = count(MMD² >= observed) / count. With equal group
    sizes the swapped labelling ties with the observed one, so the smallest p is
    2 / C(2n, n): 0.1 for 3 vs 3, 0.008 for 5 vs 5.
    Random (the original): `n_permutations` random relabellings and
    p = (count(MMD² >= observed) + 1) / (n_permutations + 1).
    "auto" is exact when there are no more relabellings than `n_permutations`."""
    indices_x = np.asarray(indices_x, dtype=int)
    indices_y = np.asarray(indices_y, dtype=int)
    n_x = len(indices_x)
    combined = np.concatenate([indices_x, indices_y])
    observed = mmd2_from_kernel(K, indices_x, indices_y)

    if exact == "auto":
        exact = comb(len(combined), n_x) <= n_permutations
    if exact:
        positions = np.arange(len(combined))
        stats = []
        for chosen in combinations(positions, n_x):
            in_x = np.zeros(len(combined), dtype=bool)
            in_x[list(chosen)] = True
            stats.append(mmd2_from_kernel(K, combined[in_x], combined[~in_x]))
        stats_arr = np.asarray(stats)
        return observed, float(np.count_nonzero(stats_arr >= observed - TIE) / len(stats_arr))

    rng = np.random.default_rng(random_state)
    permuted = np.empty(n_permutations)
    for i in range(n_permutations):
        shuffled = rng.permutation(combined)
        permuted[i] = mmd2_from_kernel(K, shuffled[:n_x], shuffled[n_x:])
    p_value = (np.count_nonzero(permuted >= observed - TIE) + 1) / (n_permutations + 1)
    return observed, float(p_value)


def pairwise_cluster_mmd_precomputed(
    kernel_matrix: ArrayLike,
    cluster_indices: Mapping[Any, ArrayLike],
    n_permutations: int = 1000,
    random_state: Any = None,
) -> dict[tuple[Any, Any], dict[str, Any]]:
    """`precomputed_kernel_permutation_test` between every pair of clusters (or labelled groups)
    of clouds: {(label_1, label_2): {mmd2, p_value, n_clouds_cluster_1, n_clouds_cluster_2}}."""
    K = np.asarray(kernel_matrix, dtype=float)
    if K.ndim != 2 or K.shape[0] != K.shape[1]:
        raise ValueError("kernel_matrix must be a square matrix with shape (n_clouds, n_clouds).")
    if not np.allclose(K, K.T, rtol=1e-7, atol=1e-10):
        raise ValueError("kernel_matrix must be symmetric.")

    validated: dict[Any, np.ndarray] = {}
    for label, indices in cluster_indices.items():
        indices = np.asarray(indices, dtype=int)
        if indices.ndim != 1:
            raise ValueError(f"Indices for cluster {label} must be one-dimensional.")
        if len(indices) == 0:
            raise ValueError(f"Cluster {label} is empty.")
        if np.any(indices < 0) or np.any(indices >= K.shape[0]):
            raise IndexError(
                f"Cluster {label} contains indices outside the kernel matrix range "
                f"0 to {K.shape[0] - 1}."
            )
        validated[label] = indices

    rng = np.random.default_rng(random_state)
    results = {}
    for label_1, label_2 in combinations(validated, 2):
        mmd2, p_value = precomputed_kernel_permutation_test(
            K,
            validated[label_1],
            validated[label_2],
            n_permutations=n_permutations,
            random_state=rng.integers(0, 2**32 - 1),
        )
        results[(label_1, label_2)] = {
            "mmd2": mmd2,
            "p_value": p_value,
            "n_clouds_cluster_1": len(validated[label_1]),
            "n_clouds_cluster_2": len(validated[label_2]),
        }
    return results


def mmd_results_to_matrix(
    results: Mapping[tuple[Any, Any], Mapping[str, Any]],
    cluster_labels: Sequence[Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric matrix of the pairwise MMD² in `results`, and the label of each row."""
    if cluster_labels is None:
        cluster_labels = sorted({label for pair in results for label in pair})
    labels = np.asarray(cluster_labels)
    position = {label: i for i, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)))
    for (label_1, label_2), result in results.items():
        i, j = position[label_1], position[label_2]
        matrix[i, j] = matrix[j, i] = result["mmd2"]
    return matrix, labels


def run_analysis(
    point_clouds: Sequence[ArrayLike],
    *,
    validation_fraction: float = 0.5,
    n_quantile: int = 100,
    metric: Metric = "Euclidean",
    normalize: bool = False,
    min_cluster_size: int = 5,
    min_samples: int = 5,
    n_permutations: int = 1000,
    random_state: int | None = 42,
    exclude_noise: bool = True,
) -> dict[tuple[Any, Any], dict[str, Any]]:
    """The original unsupervised pipeline: split every cloud into discovery and validation points,
    cluster the discovery clouds with HDBSCAN, then test every pair of clusters with MMD on the
    validation clouds (labels move across by index; validation is never re-clustered). Returns
    `pairwise_cluster_mmd_precomputed`'s results; raises if fewer than two clusters are found."""
    discovery_clouds, validation_clouds = split_point_clouds(
        point_clouds, validation_fraction=validation_fraction, random_state=random_state
    )
    discovery_distances = compute_stratified_wasserstein_distances(
        discovery_clouds, n_quantile=n_quantile, metric=metric, normalize=normalize
    )
    _, cluster_indices = cluster(
        discovery_distances, min_cluster_size=min_cluster_size, min_samples=min_samples
    )
    if exclude_noise:
        cluster_indices = {label: idx for label, idx in cluster_indices.items() if label != -1}
    if len(cluster_indices) < 2:
        raise RuntimeError(
            "HDBSCAN found fewer than two non-noise clusters. "
            "The pairwise MMD test cannot be performed."
        )
    validation_distances = compute_stratified_wasserstein_distances(
        validation_clouds, n_quantile=n_quantile, metric=metric, normalize=normalize
    )
    validation_kernel, _ = distance_to_rbf_median(validation_distances)
    return pairwise_cluster_mmd_precomputed(
        validation_kernel,
        cluster_indices,
        n_permutations=n_permutations,
        random_state=random_state,
    )
