"""Comparing two sides of one or more clouds (app.analysis.compare), on synthetic shapes standing in
for CEBRA seeds: each seed is the same shape, freshly sampled and randomly rotated."""

import numpy as np
import pytest
from scipy.spatial.distance import pdist, squareform
from scipy.stats import special_ortho_group

from app.analysis import compare
from app.analysis.compare import Settings, TooLarge

POINTS = 120


def sphere(rng, n=POINTS, dims=3):
    x = rng.normal(size=(n, dims))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def torus(rng, n=POINTS):
    u, v = rng.uniform(0, 2 * np.pi, (2, n))
    return np.column_stack([(2 + np.cos(v)) * np.cos(u), (2 + np.cos(v)) * np.sin(u), np.sin(v)])


def seeds(shape, k, seed):
    """k "models" of one shape: new points and a random rotation each, as CEBRA seeds give."""
    rng = np.random.default_rng(seed)
    return [shape(rng) @ special_ortho_group.rvs(3, random_state=rng) for _ in range(k)]


EUCLIDEAN = Settings(metric="Euclidean", normalize=True)


def test_different_shapes_are_far_apart_and_significant():
    r = compare.compare(seeds(sphere, 4, 1), seeds(torus, 4, 2), EUCLIDEAN)
    assert r.sides == ["A"] * 4 + ["B"] * 4 and r.n_points == [POINTS] * 8
    assert r.ratio is not None and r.ratio > 3
    assert r.between > r.within_a and r.between > r.within_b
    # Exact over C(8, 4) = 70 relabellings; the observed one and its swap tie at the top.
    assert r.exact and r.n_labellings == 70 and r.p_value == pytest.approx(2 / 70)
    assert r.clusters[:4] != r.clusters[4:] and r.rand_index == pytest.approx(1.0)
    assert r.mds.shape == (8, 2) and r.mean_profiles.shape == (8, 101)
    assert np.allclose(r.D, r.D.T) and np.all(np.diag(r.D) == 0)


def test_the_same_shape_on_both_sides_is_not_significant():
    """Under the null p is about uniform, so look at ten draws rather than one."""
    results = [
        compare.compare(seeds(sphere, 4, 100 + k), seeds(sphere, 4, 200 + k), EUCLIDEAN)
        for k in range(10)
    ]
    assert all(r.ratio is not None and 0.7 < r.ratio < 1.3 for r in results)
    assert np.median([r.p_value for r in results]) > 0.2
    assert sum(r.p_value <= 2 / 70 for r in results) <= 2


def test_rotation_alone_changes_nothing():
    """Every seed is the same points rotated: all distances are 0 up to rounding."""
    base = sphere(np.random.default_rng(5))
    rng = np.random.default_rng(6)
    rotated = [base @ special_ortho_group.rvs(3, random_state=rng) for _ in range(4)]
    r = compare.compare(rotated[:2], rotated[2:], EUCLIDEAN)
    assert np.allclose(r.D, 0, atol=1e-9)


def test_threads_give_the_same_distances():
    a, b = seeds(sphere, 3, 7), seeds(torus, 3, 8)
    one = compare.compare(a, b, EUCLIDEAN)
    four = compare.compare(a, b, Settings(metric="Euclidean", normalize=True, max_workers=4))
    assert np.array_equal(one.D, four.D)


def test_random_permutations_when_there_are_many_relabellings():
    r = compare.compare(
        seeds(sphere, 3, 9),
        seeds(torus, 3, 10),
        Settings(metric="Euclidean", normalize=True, n_permutations=10),
    )
    assert not r.exact and r.n_labellings == 10
    assert 1 / 11 <= r.p_value <= 1


def test_a_pair_over_the_memory_budget_fails_before_any_work():
    budget = compare.pair_bytes(POINTS, POINTS) - 1
    with pytest.raises(TooLarge, match="max_points"):
        compare.compare(seeds(sphere, 2, 11), seeds(torus, 2, 12), Settings(memory_bytes=budget))


def test_each_side_needs_a_cloud():
    with pytest.raises(ValueError, match="at least one"):
        compare.compare([], seeds(torus, 3, 14), EUCLIDEAN)


@pytest.mark.parametrize("n_a", [1, 2])
def test_one_cloud_on_a_side_gives_distances_but_no_noise_floor(n_a):
    r = compare.compare(seeds(sphere, n_a, 13), seeds(torus, 3 - n_a, 14), EUCLIDEAN)
    assert r.D.shape == (3, 3) and r.between > 0
    assert r.mds.shape == (3, 2) and r.mean_profiles.shape == (3, 101)
    assert r.within is None and r.ratio is None and r.p_value is None
    assert r.exact is None and r.n_labellings is None and r.rand_index is None
    assert r.within_a is None and r.within_b is None


def test_one_cloud_against_one():
    r = compare.compare(seeds(sphere, 1, 19), seeds(torus, 1, 20), EUCLIDEAN)
    assert r.between == r.D[0, 1] > 0 and r.clusters == [-1, -1]


def test_too_few_clouds_for_a_cluster_are_all_noise():
    r = compare.compare(
        seeds(sphere, 2, 15), seeds(torus, 2, 16), Settings(metric="Euclidean", min_cluster_size=5)
    )
    assert r.clusters == [-1] * 4


def test_summary_is_json():
    import json

    r = compare.compare(seeds(sphere, 2, 17), seeds(torus, 2, 18), EUCLIDEAN)
    s = json.loads(json.dumps(r.summary()))
    assert s["sides"] == ["A", "A", "B", "B"] and len(s["distances"]) == 4
    assert set(r.arrays()) == {"distances", "kernel", "mds", "mean_profiles", "sides", "n_points"}


def test_classical_mds_recovers_planar_distances():
    points = np.random.default_rng(19).normal(size=(10, 2))
    D = squareform(pdist(points))
    assert np.allclose(squareform(pdist(compare.classical_mds(D))), D)


def test_load_cloud_caps_rows_and_keeps_their_order(tmp_path):
    points = np.arange(200, dtype=float).reshape(100, 2)
    path = tmp_path / "embedding.npy"
    np.save(path, points)
    assert np.array_equal(compare.load_cloud(path), points)
    capped = compare.load_cloud(path, max_points=30, seed=1)
    assert capped.shape == (30, 2) and np.all(np.diff(capped[:, 0]) > 0)
    assert np.array_equal(capped, compare.load_cloud(path, max_points=30, seed=1))
    assert np.array_equal(compare.load_cloud(path, max_points=500), points)


def test_load_cloud_rejects_a_flat_array(tmp_path):
    path = tmp_path / "flat.npy"
    np.save(path, np.zeros(5))
    with pytest.raises(ValueError, match="2-D"):
        compare.load_cloud(path)
