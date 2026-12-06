"""Building a merged dataset's training matrix. Pure: synthetic npz arrays, no IBL, no DB."""

import uuid

import numpy as np
import pytest

from app.pipeline.merge import (
    MergeError,
    SourceData,
    by_session,
    join_pseudo_population,
    merged_hash,
    merged_npz,
    n_bins_of,
    stack_regions,
    trials_of,
)
from app.pipeline.preprocess import save_npz

E1, E2, E3 = (uuid.UUID(int=i) for i in (1, 2, 3))
BINS = 3


def source(eid, region, trials, n_units, bins=BINS) -> SourceData:
    """Arrays shaped like a preprocessed npz. Every value says where it came from:
    `X[row, col] = col + 100 * trial + eid.int / 10`, so a join that mixes up rows or
    columns cannot pass."""
    trials = np.asarray(trials, dtype=np.int64)
    rows = len(trials) * bins
    trial_index = np.repeat(trials, bins)
    within = np.tile(np.arange(bins), len(trials))
    X = (np.arange(n_units)[None, :] + 100 * trial_index[:, None] + eid.int / 10).astype(
        np.float32
    )
    return SourceData(
        eid,
        region,
        {
            "X": X,
            "trial_index": trial_index,
            "time_in_trial": (within * 0.05).astype(np.float32),
            "wheel_velocity": (trial_index + eid.int).astype(np.float32),
            "signed_contrast": (trial_index * 0.01).astype(np.float32),
            "choice": np.where(trial_index % 2 == 0, -1, 1),
            "feedback": np.full(rows, eid.int, dtype=np.int64),
            "unit_pid": np.full(n_units, f"{eid}-{region}"),
            "unit_cluster_id": np.arange(n_units, dtype=np.int64),
        },
    )


def test_reads_the_trial_layout_of_a_preprocessed_matrix():
    s = source(E1, "CA1", [2, 5, 9], 4)
    assert n_bins_of(s.arrays) == BINS
    assert trials_of(s.arrays).tolist() == [2, 5, 9]
    parts = [s, source(E2, "CA1", [1], 2), source(E1, "DG", [2, 5, 9], 1)]
    assert [[(p.eid, p.region) for p in g] for g in by_session(parts)] == [
        [(E1, "CA1"), (E1, "DG")],
        [(E2, "CA1")],
    ]


def test_regions_of_one_session_become_one_matrix():
    ca1 = source(E1, "CA1", [2, 5], 3)
    dg = source(E1, "DG", [2, 5], 2)
    out = stack_regions([ca1, dg])
    assert out["X"].shape == (2 * BINS, 5)
    assert np.array_equal(out["X"], np.hstack([ca1.arrays["X"], dg.arrays["X"]]))
    assert out["unit_region"].tolist() == ["CA1"] * 3 + ["DG"] * 2
    assert out["unit_eid"].tolist() == [str(E1)] * 5
    assert out["unit_cluster_id"].tolist() == [0, 1, 2, 0, 1]
    for key in ("trial_index", "time_in_trial", "wheel_velocity", "choice"):
        assert np.array_equal(out[key], ca1.arrays[key])

    with pytest.raises(MergeError, match="different trials"):
        stack_regions([ca1, source(E1, "DG", [2, 7], 2)])


def test_one_session_is_concatenated_without_dropping_or_reordering():
    ca1 = source(E1, "CA1", [2, 5, 9], 3)
    dg = source(E1, "DG", [2, 5, 9], 2)
    out = join_pseudo_population([ca1, dg], seed=7)
    assert np.array_equal(out["X"], np.hstack([ca1.arrays["X"], dg.arrays["X"]]))
    assert out["joined_trials"].tolist() == [[2], [5], [9]]
    assert out["session_eids"].tolist() == [str(E1)]
    # A single session keeps its own row labels, under the shared names.
    assert out["trial_index"].tolist() == np.repeat([2, 5, 9], BINS).tolist()
    assert np.array_equal(out["wheel_velocity"], ca1.arrays["wheel_velocity"])
    assert "s0_trial_index" not in out
    assert np.array_equal(
        join_pseudo_population([ca1, dg], seed=99)["X"], out["X"]
    )  # nothing to join, so the seed changes nothing


def test_sessions_are_joined_at_random_dropping_the_extra_trials():
    a = source(E1, "CA1", [0, 1, 2, 3, 4, 5], 3)
    b = source(E2, "CA1", [10, 11, 12, 13], 2)
    c = source(E2, "DG", [10, 11, 12, 13], 1)
    out = join_pseudo_population([a, b, c], seed=5)

    # 4 trials each (the smallest session), 6 + 4 + 4 - 3 * 4 = 2 of E1's dropped.
    assert out["X"].shape == (4 * BINS, 6)
    assert out["joined_trials"].shape == (4, 2)
    assert out["session_eids"].tolist() == [str(E1), str(E2)]
    kept_a, kept_b = out["joined_trials"].T
    assert len(set(kept_a.tolist())) == 4 and set(kept_a.tolist()) < set(range(6))
    assert sorted(kept_b.tolist()) == [10, 11, 12, 13]

    # Row block i holds the chosen trial of every session, columns in source order.
    for i, (ta, tb) in enumerate(out["joined_trials"]):
        block = out["X"][i * BINS : (i + 1) * BINS]
        want = np.hstack(
            [
                a.arrays["X"][np.repeat(trials_of(a.arrays) == ta, BINS)],
                b.arrays["X"][np.repeat(trials_of(b.arrays) == tb, BINS)],
                c.arrays["X"][np.repeat(trials_of(c.arrays) == tb, BINS)],
            ]
        )
        assert np.array_equal(block, want)
    assert out["unit_eid"].tolist() == [str(E1)] * 3 + [str(E2)] * 3
    assert out["unit_region"].tolist() == ["CA1"] * 3 + ["CA1"] * 2 + ["DG"]

    # time_in_trial is shared; behaviour is kept per session and not under a shared name.
    assert out["time_in_trial"].tolist() == np.tile(np.arange(BINS) * 0.05, 4).astype(
        np.float32
    ).tolist()
    for key in ("trial_index", "wheel_velocity", "choice"):
        assert key not in out
        assert len(out[f"s0_{key}"]) == len(out[f"s1_{key}"]) == 4 * BINS
    assert out["s1_feedback"].tolist() == [E2.int] * 4 * BINS
    assert out["s0_trial_index"].tolist() == np.repeat(kept_a, BINS).tolist()


def test_the_join_is_the_same_for_the_same_seed_and_different_for_another():
    a = source(E1, "CA1", range(8), 2)
    b = source(E2, "CA1", range(20, 26), 2)
    same = [join_pseudo_population([a, b], seed=5)["joined_trials"] for _ in range(2)]
    assert np.array_equal(*same)
    other = join_pseudo_population([a, b], seed=6)["joined_trials"]
    assert not np.array_equal(same[0], other)
    assert sorted(same[0][:, 1].tolist()) == sorted(other[:, 1].tolist()) == list(range(20, 26))


def test_a_join_needs_one_binning_and_at_least_one_source():
    a = source(E1, "CA1", [1, 2], 2)
    with pytest.raises(MergeError, match="different numbers of bins"):
        join_pseudo_population([a, source(E2, "CA1", [1, 2], 2, bins=5)], seed=1)
    with pytest.raises(MergeError, match="at least one source"):
        join_pseudo_population([], seed=1)


def test_multi_session_keeps_one_matrix_per_session():
    parts = [
        source(E1, "CA1", [0, 1, 2], 3),
        source(E1, "DG", [0, 1, 2], 1),
        source(E2, "CA1", [7, 8], 2),
    ]
    sessions = [stack_regions(group) for group in by_session(parts)]
    assert [s["X"].shape for s in sessions] == [(3 * BINS, 4), (2 * BINS, 2)]
    assert [s["trial_index"][0] for s in sessions] == [0, 7]
    assert sessions[0]["unit_region"].tolist() == ["CA1"] * 3 + ["DG"]
    # Each session keeps every row label: a multi-session model trains on its own labels.
    assert sessions[1]["wheel_velocity"].tolist() == [7 + E2.int] * BINS + [8 + E2.int] * BINS


def test_the_joined_npz_is_cached_by_its_sources_and_seed(tmp_path):
    assert merged_hash(["a", "b"], 1) != merged_hash(["b", "a"], 1)  # column order matters
    assert merged_hash(["a", "b"], 1) != merged_hash(["a", "b"], 2)
    assert len(merged_hash(["a"], 1)) == 64

    parts = []
    for i, part in enumerate([source(E1, "CA1", [0, 1, 2], 3), source(E3, "CA1", [5, 6], 2)]):
        path = tmp_path / "preprocess" / f"{'ab'[i] * 8}.npz"
        save_npz(path, part.arrays)
        parts.append((part.eid, part.region, path))

    out = merged_npz(parts, 5, tmp_path)
    assert out.parent == tmp_path / "merged" and out.suffix == ".npz"
    assert [p.name for p in out.parent.iterdir()] == [out.name]  # no .tmp left behind
    with np.load(out, allow_pickle=False) as d:
        assert d["X"].shape == (2 * BINS, 5)
        assert d["unit_eid"].tolist() == [str(E1)] * 3 + [str(E3)] * 2

    stamp = out.stat().st_mtime_ns
    assert merged_npz(parts, 5, tmp_path) == out and out.stat().st_mtime_ns == stamp
    assert merged_npz(parts, 6, tmp_path) != out
