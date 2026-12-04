"""Stratified Wasserstein distance and its tests (app.analysis.sgw); no database needed.

The `run_analysis` tests are ported from Cebra_GW's tests/test_pipeline.py (HBXK/Cebra_GW at
7993620); `_reference_distances` is that repository's distance function, kept verbatim apart
from formatting, so the blocked version here can be checked against it."""

from unittest.mock import Mock

import numpy as np
import ot
import pytest
import scipy as sp
from scipy.spatial.transform import Rotation

from app.analysis import sgw

RNG = np.random.default_rng(7)


def _reference_distances(data, n_quantile=100, metric="Euclidean", normalize=False):
    """compute_stratified_wasserstein_distances from Cebra_GW, unchanged."""
    n = len(data)
    quantiles = [0] * n
    for i in range(n):
        if metric == "Euclidean":
            C1 = sp.spatial.distance.cdist(data[i], data[i])
        elif metric == "Geodesic":
            points = np.asarray(data[i], dtype=float)
            norms = np.linalg.norm(points, axis=1, keepdims=True)
            unit_points = points / np.clip(norms, 1e-12, None)
            C1 = np.arccos(np.clip(unit_points @ unit_points.T, -1.0, 1.0))
        if normalize:
            C1 = C1 / float(np.median(C1))
        quantiles[i] = np.zeros((C1.shape[0], n_quantile + 1))
        for j in range(C1.shape[0]):
            quantiles[i][j, :] = np.quantile(C1[j, :], np.linspace(0, 1, n_quantile + 1))
    distances = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            M = sp.spatial.distance.cdist(quantiles[i], quantiles[j])
            a = np.ones((quantiles[i].shape[0],))
            a = a / a.sum()
            b = np.ones((quantiles[j].shape[0],))
            b = b / b.sum()
            distances[i, j] = ot.emd2(a, b, M)
            distances[j, i] = distances[i, j]
    return distances


def clouds(*sizes: tuple[int, int]) -> list[np.ndarray]:
    return [RNG.normal(size=size) + RNG.uniform(-1, 1) for size in sizes]


@pytest.fixture
def small_blocks(monkeypatch):
    """Two or three rows per block, so every cloud is profiled in many blocks."""
    monkeypatch.setattr(sgw, "BLOCK_ENTRIES", 64)


# --- agreement with the original ----------------------------------------------------------


@pytest.mark.parametrize("metric", ["Euclidean", "Geodesic"])
@pytest.mark.parametrize("normalize", [False, True])
def test_distances_match_the_original(small_blocks, metric, normalize):
    data = clouds((30, 3), (41, 3), (25, 8))  # different sizes and dimensions
    ours = sgw.compute_stratified_wasserstein_distances(
        data, n_quantile=20, metric=metric, normalize=normalize
    )
    reference = _reference_distances(data, n_quantile=20, metric=metric, normalize=normalize)
    np.testing.assert_allclose(ours, reference, rtol=1e-9, atol=1e-7)


def test_blocking_does_not_change_profiles(monkeypatch):
    cloud = RNG.normal(size=(57, 4))
    whole = sgw.distance_profiles(cloud, n_quantile=10)
    monkeypatch.setattr(sgw, "BLOCK_ENTRIES", 57 * 5)  # 5 rows per block, the last one short
    np.testing.assert_array_equal(sgw.distance_profiles(cloud, n_quantile=10), whole)


@pytest.mark.parametrize("n", [1, 2, 9, 10, 33])
@pytest.mark.parametrize("metric", ["Euclidean", "Geodesic"])
def test_pairwise_median_is_numpys_median(monkeypatch, small_blocks, n, metric):
    monkeypatch.setattr(sgw, "MEDIAN_BINS", 4)  # crowded bins
    cloud = RNG.normal(size=(n, 3))
    cloud[n // 2 :] = cloud[0]  # ties
    full = np.vstack([b for _, b in sgw._distance_blocks(cloud, metric)])
    assert sgw.pairwise_median(cloud, metric) == pytest.approx(float(np.median(full)), abs=1e-12)


def test_normalize_needs_a_positive_median():
    with pytest.raises(ValueError, match="strictly positive median"):
        sgw.distance_profiles(np.ones((5, 2)), normalize=True)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"metric": "cosine"}, "metric must be"),
        ({"n_quantile": 0}, "positive integer"),
        ({"n_quantile": 2.5}, "positive integer"),
    ],
)
def test_bad_arguments(kwargs, match):
    with pytest.raises(ValueError, match=match):
        sgw.compute_stratified_wasserstein_distances(clouds((5, 2), (5, 2)), **kwargs)


def test_rejects_non_finite_points():
    cloud = np.zeros((4, 2))
    cloud[1, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        sgw.distance_profiles(cloud)


# --- what the distance ignores and what it sees -------------------------------------------


def test_ignores_order_rotation_translation_reflection_and_padding():
    cloud = RNG.normal(size=(60, 3))
    moved = cloud @ Rotation.random(random_state=1).as_matrix().T + [5.0, -2.0, 1.0]
    moved[:, 0] *= -1
    moved = moved[RNG.permutation(60)]
    padded = np.hstack([cloud, np.zeros((60, 2))])  # same cloud in 5 dimensions
    d = sgw.compute_stratified_wasserstein_distances([cloud, moved, padded])
    np.testing.assert_allclose(d, 0, atol=1e-9)


def test_normalize_ignores_scale():
    cloud = RNG.normal(size=(40, 3))
    d = sgw.compute_stratified_wasserstein_distances([cloud, 3.0 * cloud], normalize=True)
    assert d[0, 1] == pytest.approx(0, abs=1e-9)
    assert sgw.compute_stratified_wasserstein_distances([cloud, 3.0 * cloud])[0, 1] > 0.1


def _sphere(n, rng):
    x = rng.normal(size=(n, 3))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _torus(n, rng, big=2.0, small=1.0):
    u, v = rng.uniform(0, 2 * np.pi, size=(2, n))
    return np.stack(
        [
            (big + small * np.cos(v)) * np.cos(u),
            (big + small * np.cos(v)) * np.sin(u),
            small * np.sin(v),
        ],
        axis=1,
    )


def test_tells_shapes_apart():
    rng = np.random.default_rng(3)
    sphere_1, sphere_2 = _sphere(300, rng), _sphere(300, rng)
    torus = _torus(300, rng)
    d = sgw.compute_stratified_wasserstein_distances([sphere_1, sphere_2, torus], normalize=True)
    assert d[0, 2] > 5 * d[0, 1]
    assert d[1, 2] > 5 * d[0, 1]


def test_raises_when_transport_stops_early(monkeypatch):
    monkeypatch.setattr(sgw, "MAX_ITERATIONS", 2)
    a, b = (sgw.distance_profiles(c) for c in clouds((50, 2), (50, 2)))
    with pytest.raises(RuntimeError, match="did not reach the optimum"):
        sgw.sgw_distance(a, b)


# --- permutation test ---------------------------------------------------------------------


def _two_blocks(n_x, n_y, within=0.9, between=0.1):
    n = n_x + n_y
    K = np.full((n, n), between)
    K[:n_x, :n_x] = within
    K[n_x:, n_x:] = within
    np.fill_diagonal(K, 1.0)
    return K, np.arange(n_x), np.arange(n_x, n)


@pytest.mark.parametrize(("n", "p"), [(3, 2 / 20), (5, 2 / 252)])
def test_exact_test_reaches_its_smallest_p(n, p):
    K, x, y = _two_blocks(n, n)
    mmd2, p_value = sgw.precomputed_kernel_permutation_test(K, x, y, n_permutations=1000)
    assert mmd2 > 0
    assert p_value == pytest.approx(p)


def test_exact_test_with_unequal_groups_has_one_extreme_labelling():
    K, x, y = _two_blocks(2, 4)
    _, p_value = sgw.precomputed_kernel_permutation_test(K, x, y, n_permutations=1000)
    assert p_value == pytest.approx(1 / 15)


def test_no_difference_gives_p_one():
    K = np.ones((6, 6))
    _, p_value = sgw.precomputed_kernel_permutation_test(K, [0, 1, 2], [3, 4, 5])
    assert p_value == 1.0


def test_random_test_when_relabellings_outnumber_permutations():
    K, x, y = _two_blocks(5, 5)
    _, p_value = sgw.precomputed_kernel_permutation_test(K, x, y, n_permutations=99, random_state=0)
    # 252 relabellings > 99: random, so p = (hits + 1) / 100 with ~2/252 of draws hitting.
    assert p_value * 100 == pytest.approx(round(p_value * 100))
    assert p_value <= 0.05
    same = sgw.precomputed_kernel_permutation_test(K, x, y, n_permutations=99, random_state=0)
    assert same[1] == p_value


def test_pairwise_cluster_mmd_checks_its_input():
    K, x, y = _two_blocks(3, 3)
    with pytest.raises(ValueError, match="symmetric"):
        sgw.pairwise_cluster_mmd_precomputed(K + np.triu(np.ones_like(K)), {0: x, 1: y})
    with pytest.raises(ValueError, match="empty"):
        sgw.pairwise_cluster_mmd_precomputed(K, {0: x, 1: []})
    with pytest.raises(IndexError, match="outside"):
        sgw.pairwise_cluster_mmd_precomputed(K, {0: x, 1: [9]})


def test_pairwise_cluster_mmd_and_matrix():
    K, x, y = _two_blocks(3, 3)
    results = sgw.pairwise_cluster_mmd_precomputed(K, {"A": x, "B": y})
    assert set(results) == {("A", "B")}
    assert results[("A", "B")]["n_clouds_cluster_1"] == 3
    matrix, labels = sgw.mmd_results_to_matrix(results)
    assert list(labels) == ["A", "B"]
    assert matrix[0, 1] == matrix[1, 0] == results[("A", "B")]["mmd2"]
    assert matrix[0, 0] == 0


def test_rbf_kernel_uses_the_median_distance():
    D = np.array([[0, 1, 2], [1, 0, 3], [2, 3, 0]], dtype=float)
    K, sigma = sgw.distance_to_rbf_median(D)
    assert sigma == 2.0
    assert K[0, 1] == pytest.approx(np.exp(-1 / 8))
    np.testing.assert_array_equal(np.diag(K), 1.0)
    with pytest.raises(ValueError, match="all distances are zero"):
        sgw.distance_to_rbf_median(np.zeros((3, 3)))


# --- clustering and the original pipeline -------------------------------------------------


def test_cluster_finds_separated_groups():
    centres = np.repeat([0.0, 10.0, 20.0], 6)
    D = np.abs(centres[:, None] - centres[None, :]) + RNG.uniform(0, 0.5, (18, 18))
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    labels, indices = sgw.cluster(D, min_cluster_size=3, min_samples=2)
    assert len([label for label in labels if label != -1]) == 3
    groups = sorted(tuple(idx) for label, idx in indices.items() if label != -1)
    assert groups == [tuple(range(0, 6)), tuple(range(6, 12)), tuple(range(12, 18))]


def test_split_point_clouds_partitions_each_cloud():
    data = clouds((10, 2), (3, 2), (2, 2))
    discovery, validation = sgw.split_point_clouds(data, validation_fraction=0.3, random_state=1)
    for cloud, d, v in zip(data, discovery, validation, strict=True):
        assert len(d) >= 1 and len(v) >= 1 and len(d) + len(v) == len(cloud)
        rows = {tuple(r) for r in np.vstack([d, v])}
        assert rows == {tuple(r) for r in cloud}
    with pytest.raises(ValueError, match="at least two points"):
        sgw.split_point_clouds([np.zeros((1, 2))])
    with pytest.raises(ValueError, match="strictly between"):
        sgw.split_point_clouds(data, validation_fraction=1)


def test_run_analysis_uses_discovery_and_validation_correctly(monkeypatch):
    discovery_clouds = ["discovery"]
    validation_clouds = ["validation"]
    discovery_distances = np.array(
        [
            [0.0, 0.1, 2.0, 2.1, 3.0],
            [0.1, 0.0, 2.1, 2.0, 3.0],
            [2.0, 2.1, 0.0, 0.1, 3.0],
            [2.1, 2.0, 0.1, 0.0, 3.0],
            [3.0, 3.0, 3.0, 3.0, 0.0],
        ]
    )
    validation_distances = discovery_distances.copy()
    validation_kernel = np.eye(5)
    validation_kernel[0, 1] = validation_kernel[1, 0] = 0.9
    validation_kernel[2, 3] = validation_kernel[3, 2] = 0.9
    captured = {}

    def fake_split(point_clouds, validation_fraction, random_state):
        captured["split_input"] = point_clouds
        captured["validation_fraction"] = validation_fraction
        captured["split_random_state"] = random_state
        return discovery_clouds, validation_clouds

    def fake_distances(clouds, n_quantile, metric, normalize):
        captured.setdefault("distance_inputs", []).append(clouds)
        captured.setdefault("distance_arguments", []).append(
            {"n_quantile": n_quantile, "metric": metric, "normalize": normalize}
        )
        if clouds is discovery_clouds:
            return discovery_distances
        if clouds is validation_clouds:
            return validation_distances
        raise AssertionError("Unexpected point-cloud collection.")

    def fake_cluster(distance_matrix, min_cluster_size, min_samples):
        assert distance_matrix is discovery_distances  # clustering sees discovery only
        assert min_cluster_size == 2
        assert min_samples == 1
        return np.array([-1, 0, 1]), {
            -1: np.array([4]),
            0: np.array([0, 1]),
            1: np.array([2, 3]),
        }

    def fake_rbf(distance_matrix):
        assert distance_matrix is validation_distances  # the kernel sees validation only
        return validation_kernel, 1.5

    expected = {
        (0, 1): {"mmd2": 0.25, "p_value": 0.1, "n_clouds_cluster_1": 2, "n_clouds_cluster_2": 2}
    }

    def fake_mmd(kernel_matrix, cluster_indices, n_permutations, random_state):
        assert kernel_matrix is validation_kernel
        assert set(cluster_indices) == {0, 1}  # noise removed
        np.testing.assert_array_equal(cluster_indices[0], [0, 1])
        np.testing.assert_array_equal(cluster_indices[1], [2, 3])
        assert n_permutations == 19
        assert random_state == 123
        return expected

    monkeypatch.setattr(sgw, "split_point_clouds", fake_split)
    monkeypatch.setattr(sgw, "compute_stratified_wasserstein_distances", fake_distances)
    monkeypatch.setattr(sgw, "cluster", fake_cluster)
    monkeypatch.setattr(sgw, "distance_to_rbf_median", fake_rbf)
    monkeypatch.setattr(sgw, "pairwise_cluster_mmd_precomputed", fake_mmd)

    original_clouds = ["original point clouds"]
    results = sgw.run_analysis(
        original_clouds,
        validation_fraction=0.4,
        n_quantile=25,
        metric="Euclidean",
        normalize=True,
        min_cluster_size=2,
        min_samples=1,
        n_permutations=19,
        random_state=123,
        exclude_noise=True,
    )

    assert results == expected
    assert captured["split_input"] is original_clouds
    assert captured["validation_fraction"] == 0.4
    assert captured["split_random_state"] == 123
    assert captured["distance_inputs"] == [discovery_clouds, validation_clouds]
    assert (
        captured["distance_arguments"]
        == [{"n_quantile": 25, "metric": "Euclidean", "normalize": True}] * 2
    )


def test_run_analysis_raises_when_fewer_than_two_clusters(monkeypatch):
    monkeypatch.setattr(
        sgw, "split_point_clouds", lambda *args, **kwargs: (["discovery"], ["validation"])
    )
    distance_mock = Mock(return_value=np.zeros((3, 3)))
    monkeypatch.setattr(sgw, "compute_stratified_wasserstein_distances", distance_mock)
    monkeypatch.setattr(
        sgw, "cluster", lambda *args, **kwargs: (np.array([0]), {0: np.array([0, 1, 2])})
    )
    with pytest.raises(RuntimeError, match="fewer than two non-noise clusters"):
        sgw.run_analysis(["original"], min_cluster_size=2, min_samples=1)
    assert distance_mock.call_count == 1  # stopped before the validation distances


def test_run_analysis_can_include_noise_cluster(monkeypatch):
    monkeypatch.setattr(
        sgw, "split_point_clouds", lambda *args, **kwargs: (["discovery"], ["validation"])
    )
    matrices = iter([np.zeros((4, 4)), np.ones((4, 4)) - np.eye(4)])
    monkeypatch.setattr(
        sgw, "compute_stratified_wasserstein_distances", lambda *a, **k: next(matrices)
    )
    monkeypatch.setattr(
        sgw,
        "cluster",
        lambda *a, **k: (np.array([-1, 0]), {-1: np.array([0, 1]), 0: np.array([2, 3])}),
    )
    monkeypatch.setattr(sgw, "distance_to_rbf_median", lambda distances: (np.eye(4), 1.0))

    def fake_mmd(kernel_matrix, cluster_indices, n_permutations, random_state):
        assert set(cluster_indices) == {-1, 0}
        return {
            (-1, 0): {"mmd2": 0.5, "p_value": 0.2, "n_clouds_cluster_1": 2, "n_clouds_cluster_2": 2}
        }

    monkeypatch.setattr(sgw, "pairwise_cluster_mmd_precomputed", fake_mmd)
    assert (-1, 0) in sgw.run_analysis(["original"], exclude_noise=False)


def test_run_analysis_end_to_end():
    rng = np.random.default_rng(11)
    data = [_sphere(80, rng) for _ in range(6)] + [_torus(80, rng) for _ in range(6)]
    results = sgw.run_analysis(
        data,
        n_quantile=20,
        normalize=True,
        min_cluster_size=3,
        min_samples=2,
        n_permutations=200,
        random_state=0,
    )
    [(pair, result)] = results.items()
    assert result["p_value"] < 0.05
