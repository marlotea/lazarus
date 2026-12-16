"""Tests for v2 controls infrastructure: reaction-time filtering with isolated caching,
post-training phase cutting with configurable window length, Control 4 same-model/different-phase
comparison (excluding same-seed pairs), local vs ARC equivalence, and random unit/trial
subsampling."""

from __future__ import annotations

import uuid

import numpy as np
import pytest
from scipy.stats import special_ortho_group
from sqlalchemy import select

from app import worker
from app.analysis import compare, phases
from app.analysis.compare import Settings as CompareSettings
from app.analysis.phases import cut_phases
from app.arc.dispatcher import Dispatcher
from app.data.store import resolve_experiment
from app.db import SessionLocal
from app.ibl.fake import fake_sessions
from app.models import IblSession, IblSessionTrialFilter, Model, ModelOutput
from app.pipeline import preprocess
from app.pipeline.preprocess import (
    load_preprocessed,
    n_bins_per_trial,
    preprocess_hash,
    preprocess_item,
    subsample_units,
)
from app.pipeline.splits import sample_ids, valid_trial_ids
from app.schemas.binning import Binning
from app.settings import Settings
from tests.helpers import add_dataset, items, put_pool
from tests.test_arc import FakeRemote

S0 = fake_sessions()[0]  # FAKE00: CA1, DG, LP
S2 = fake_sessions()[2]  # FAKE02: CA1 (37), DG (29), PO (18)

FAST = {
    "model_architecture": "offset5-model",
    "time_offsets": 5,
    "batch_size": 64,
    "max_iterations": 100,
    "output_dimension": 3,
}


# --- 1. Reaction time filter ------------------------------------------------------------


def test_valid_trial_ids_rt_filter_bounds_and_nans():
    nan = np.nan
    # RTs: 0.079 (too fast), 0.08 exact (ok), 0.50 (ok), 2.0 exact (ok), 2.001 (too slow),
    # -0.1 (negative), NaN feedback, NaN move, NaN stim
    stim = np.array([10.0, 0.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, nan])
    move = np.array([10.079, 0.08, 30.50, 42.0, 52.001, 59.9, 70.3, nan, 90.3])
    fb = np.array([10.5, 0.5, 31.0, 42.5, 52.5, 60.5, nan, 80.8, 90.8])
    trials = {
        "stimOn_times": stim,
        "firstMovement_times": move,
        "feedback_times": fb,
    }
    # Without RT bounds: keeps all finite trials (old behaviour unchanged).
    assert valid_trial_ids(trials).tolist() == [0, 1, 2, 3, 4, 5]
    # With RT bounds [0.08, 2.0]: inclusive bounds, drops < 0.08, > 2.0, negative, and NaNs.
    assert valid_trial_ids(trials, rt_min_s=0.08, rt_max_s=2.0).tolist() == [1, 2, 3]
    assert valid_trial_ids(trials, rt_min_s=0.08).tolist() == [1, 2, 3, 4]
    assert valid_trial_ids(trials, rt_max_s=2.0).tolist() == [0, 1, 2, 3, 5]


@pytest.mark.usefixtures("fake_catalog")
def test_rt_filter_pool_uses_isolated_cache_and_does_not_change_old_experiments(
    client, new_experiment
):
    # Existing experiment without RT filter caches valid_trial_ids on ibl_sessions.
    old_exp = new_experiment("Old Experiment")
    old_data = put_pool(client, old_exp, [(S2, "CA1")], pre_s=0.5, post_s=1.0, bin_size_ms=20)
    old_root_trials = old_data["pool"]["summary"]["trials"]

    with SessionLocal() as db:
        cached_unfiltered = list(db.get(IblSession, S2.eid).valid_trial_ids)
        assert len(cached_unfiltered) == old_root_trials
        old_root_key = resolve_experiment(db, uuid.UUID(old_exp))[0].key

    # New experiment WITH an RT filter that removes a subset of fake trials.
    new_exp = new_experiment("Filtered Experiment")
    res = client.put(
        f"/api/experiments/{new_exp}/pool",
        json={
            "items": items((S2, "CA1")),
            "binning": {"pre_s": 0.5, "post_s": 2.0, "bin_size_ms": 20},
            "rt_min_s": 0.30,
            "rt_max_s": 0.60,
        },
    )
    assert res.status_code == 200, res.text
    new_data = res.json()
    assert new_data["pool"]["rt_min_s"] == pytest.approx(0.30)
    assert new_data["pool"]["rt_max_s"] == pytest.approx(0.60)
    filtered_trials = new_data["pool"]["summary"]["trials"]
    assert 0 < filtered_trials < old_root_trials

    # Filtered ids are stored separately; ibl_sessions.valid_trial_ids and old_exp are untouched.
    with SessionLocal() as db:
        assert list(db.get(IblSession, S2.eid).valid_trial_ids) == cached_unfiltered
        [row] = db.scalars(
            select(IblSessionTrialFilter).where(IblSessionTrialFilter.eid == S2.eid)
        ).all()
        assert (row.rt_min_s, row.rt_max_s) == (pytest.approx(0.30), pytest.approx(0.60))
        assert len(row.trial_ids) == filtered_trials
        assert resolve_experiment(db, uuid.UUID(old_exp))[0].key == old_root_key

    old_after = client.get(f"/api/experiments/{old_exp}/data").json()
    assert old_after["pool"]["rt_min_s"] is None and old_after["pool"]["rt_max_s"] is None
    assert old_after["pool"]["summary"]["trials"] == old_root_trials

    # Invalid RT filter combinations return 422.
    bad = client.put(
        f"/api/experiments/{new_exp}/pool",
        json={"items": items((S2, "CA1")), "rt_min_s": 0.08},
    )
    assert bad.status_code == 422
    bad_order = client.put(
        f"/api/experiments/{new_exp}/pool",
        json={"items": items((S2, "CA1")), "rt_min_s": 2.0, "rt_max_s": 0.08},
    )
    assert bad_order.status_code == 422


# --- 2. Post-training phase cutting -----------------------------------------------------


def _synthetic_trial_embedding(
    trial_ids: list[int],
    stim_on: np.ndarray,
    *,
    pre_s: float = 0.5,
    post_s: float = 2.0,
    bin_size_s: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode `(trial_id, bin_idx, bin_left_edge_s)` directly into each embedding row so tests
    can verify exact bin indices and exact timestamps recovered by `cut_phases`."""
    n_bins = n_bins_per_trial(pre_s, post_s, bin_size_s)
    rows = []
    for tid in trial_ids:
        b = np.arange(n_bins, dtype=np.float64)
        left_edges = stim_on[tid] - pre_s + b * bin_size_s
        rows.append(np.column_stack([np.full(n_bins, tid, dtype=np.float64), b, left_edges]))
    embedding = np.vstack(rows)
    trial_index = np.repeat(np.asarray(trial_ids, dtype=np.int64), n_bins)
    return embedding, trial_index


def test_cut_phases_starts_within_10ms_of_requested_time():
    # Use sub-bin offsets (e.g. +0.007 s, +0.013 s, +0.009 s) so move/feedback do not fall on
    # 20 ms bin edges; rounding must still keep every phase start within 10 ms of target.
    stim = np.array([10.0, 20.0, 30.0, 40.0])
    move = stim + np.array([0.127, 0.253, 0.419, 0.805])
    fb = move + np.array([0.213, 0.308, 0.491, 0.504])
    trials = {"stimOn_times": stim, "firstMovement_times": move, "feedback_times": fb}
    emb, trial_index = _synthetic_trial_embedding([0, 1, 2, 3], stim, pre_s=0.5, post_s=2.0)

    clouds, kept = cut_phases(emb, trial_index, trials, pre_s=0.5, post_s=2.0, bin_size_s=0.02)
    assert kept.tolist() == [0, 1, 2, 3]
    for name, (event, t0) in phases.POST_TRAIN_PHASES.items():
        cloud = clouds[name]
        assert cloud.shape == (4 * 15, 3)
        per_trial = cloud.reshape(4, 15, 3)
        # Contiguous 15 bins per trial, matching the trial id.
        assert np.all(per_trial[:, :, 0] == kept[:, None])
        assert np.all(np.diff(per_trial[:, :, 1], axis=1) == 1)
        # First bin left edge within 10 ms of requested start time `event + t0`.
        requested = trials[event][kept] + t0
        actual_start = per_trial[:, 0, 2]
        assert np.all(np.abs(actual_start - requested) <= 0.010 + 1e-9)


def test_cut_phases_drops_late_feedback_trial_from_all_four_phases():
    # Window [-0.5, +2.0] -> 125 bins; edge=2 leaves bins [2, 123), so last allowed start for a
    # 15-bin phase is bin 108 (t = -0.5 + 108*0.02 = 1.66 s).
    # Trial 0: feedback at +1.00 s -> fits.
    # Trial 1: feedback at +1.70 s -> feedback ends at +2.00 s (touches last 2 bins) -> DROP.
    # Trial 2: feedback at +2.20 s -> feedback runs past window -> DROP.
    # Trial 3: feedback at +1.66 s -> starts at bin 108, ends at bin 123 (2 edge bins) -> fits.
    stim = np.array([10.0, 20.0, 30.0, 40.0])
    move = stim + np.array([0.20, 0.30, 0.40, 0.50])
    fb = stim + np.array([1.00, 1.70, 2.20, 1.66])
    trials = {"stimOn_times": stim, "firstMovement_times": move, "feedback_times": fb}
    emb, trial_index = _synthetic_trial_embedding([0, 1, 2, 3], stim, pre_s=0.5, post_s=2.0)

    clouds, kept = cut_phases(emb, trial_index, trials, pre_s=0.5, post_s=2.0, bin_size_s=0.02)
    assert kept.tolist() == [0, 3]
    for name, cloud in clouds.items():
        assert cloud.shape == (2 * 15, 3), name
        trial_ids_in_phase = set(cloud[:, 0].astype(int).tolist())
        assert trial_ids_in_phase == {0, 3}, name


def test_cut_phases_never_uses_first_two_or_last_two_bins():
    # n_bins = 125 (bins 0..124). Edge = 2 means only bins 2..122 may ever appear.
    # Trial 0: valid interior trial.
    # Trial 1: move at -0.38 s -> move starts at -0.48 s -> bin 1 (< 2) -> must be dropped!
    # Trial 2: move at -0.36 s -> move starts at -0.46 s -> bin 2 (== 2) -> kept!
    # Trial 3: feedback at +1.68 s -> bin 109, ends at 124 (> 123, uses bin 123) -> dropped!
    # Trial 4: feedback at +1.66 s -> bin 108, uses bins 108..122 (last is 122) -> kept!
    stim = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    move = stim + np.array([0.20, -0.38, -0.36, 0.20, 0.20])
    fb = stim + np.array([0.80, 0.80, 0.80, 1.68, 1.66])
    trials = {"stimOn_times": stim, "firstMovement_times": move, "feedback_times": fb}
    emb, trial_index = _synthetic_trial_embedding([0, 1, 2, 3, 4], stim, pre_s=0.5, post_s=2.0)

    clouds, kept = cut_phases(emb, trial_index, trials, pre_s=0.5, post_s=2.0, bin_size_s=0.02)
    assert kept.tolist() == [0, 2, 4]
    for name, cloud in clouds.items():
        bins_used = cloud[:, 1].astype(int)
        assert bins_used.min() >= 2, (name, bins_used.min())
        assert bins_used.max() <= 122, (name, bins_used.max())


@pytest.mark.parametrize(
    ("post_s", "expected_n_bins", "expected_kept"),
    [
        (1.5, 100, [0]),  # trial 1 fb=+1.50 runs past 1.5 - 0.04 - 0.30 = 1.16 s
        (2.0, 125, [0, 1]),  # trial 1 fits, trial 2 fb=+1.90 runs past 1.66 s
        (2.5, 150, [0, 1, 2]),  # all 3 fit (limit 2.16 s)
    ],
)
def test_cut_phases_respects_configurable_window_length(post_s, expected_n_bins, expected_kept):
    stim = np.array([10.0, 20.0, 30.0])
    move = stim + np.array([0.20, 0.30, 0.40])
    fb = stim + np.array([0.80, 1.50, 1.90])
    trials = {"stimOn_times": stim, "firstMovement_times": move, "feedback_times": fb}
    assert n_bins_per_trial(0.5, post_s, 0.02) == expected_n_bins
    emb, trial_index = _synthetic_trial_embedding([0, 1, 2], stim, pre_s=0.5, post_s=post_s)

    clouds, kept = cut_phases(emb, trial_index, trials, pre_s=0.5, post_s=post_s, bin_size_s=0.02)
    assert kept.tolist() == expected_kept
    for cloud in clouds.values():
        assert len(cloud) == len(expected_kept) * 15


# --- 3. Control 4: leave out same-seed pairs --------------------------------------------


def _rotated_clouds(k: int, base_seed: int, scale: float = 1.0) -> list[np.ndarray]:
    rng = np.random.default_rng(base_seed)
    out = []
    for _ in range(k):
        x = rng.normal(size=(80, 3))
        x = (x / np.linalg.norm(x, axis=1, keepdims=True)) * scale
        out.append(x @ special_ortho_group.rvs(3, random_state=rng))
    return out


def test_control4_leaves_out_same_seed_pairs_from_between_and_ratio():
    # 5 "models" on side A and the same 5 models on side B.
    # Make side B equal to a small perturbation of each matching A cloud so same-seed distances
    # are near 0 while cross-seed distances are much larger — making the 20-pair vs 25-pair
    # difference unmistakable.
    rng = np.random.default_rng(42)
    clouds_a = [_rotated_clouds(1, 10 + s, scale=1.0 + 0.4 * s)[0] for s in range(5)]
    clouds_b = [c + rng.normal(scale=0.01, size=c.shape) for c in clouds_a]
    ids = [f"model-{s}" for s in range(5)]

    res = compare.compare(
        clouds_a,
        clouds_b,
        CompareSettings(metric="Euclidean", normalize=False, n_quantile=20),
        ids_a=ids,
        ids_b=ids,
    )
    block = res.D[:5, 5:]
    diag = np.diag(block)
    off_diag = block[~np.eye(5, dtype=bool)]
    assert len(diag) == 5 and len(off_diag) == 20
    assert res.same_seed_between == pytest.approx(float(diag.mean()))
    assert res.between == pytest.approx(float(off_diag.mean()))
    assert res.between != pytest.approx(float(block.mean()))
    assert res.within is not None and res.ratio == pytest.approx(res.between / res.within)

    # Without shared ids, all 25 pairs are included and same_seed_between is None.
    plain = compare.compare(
        clouds_a,
        clouds_b,
        CompareSettings(metric="Euclidean", normalize=False, n_quantile=20),
        ids_a=[f"a-{s}" for s in range(5)],
        ids_b=[f"b-{s}" for s in range(5)],
    )
    assert plain.same_seed_between is None
    assert plain.between == pytest.approx(float(block.mean()))


# --- 4. Unit and trial subsampling ------------------------------------------------------


def test_sample_ids_and_subsample_units_pure():
    ids = np.arange(10, 60, dtype=np.int64)
    s1 = sample_ids(ids, 15, seed=0)
    s2 = sample_ids(ids, 15, seed=0)
    s3 = sample_ids(ids, 15, seed=1)
    assert np.array_equal(s1, s2)
    assert not np.array_equal(s1, s3)
    assert len(s1) == 15 and np.all(np.diff(s1) > 0) and set(s1).issubset(set(ids))
    with pytest.raises(ValueError, match="count must be between"):
        sample_ids(ids, len(ids) + 1, seed=0)

    n_rows, n_units = 40, 20
    arrays = {
        "X": np.arange(n_rows * n_units, dtype=np.float32).reshape(n_rows, n_units),
        "trial_index": np.zeros(n_rows, dtype=np.int64),
        "unit_pid": np.array([f"p{i // 10}" for i in range(n_units)]),
        "unit_cluster_id": np.arange(n_units, dtype=np.int64),
    }
    sub1 = subsample_units(arrays, 7, seed=2)
    sub2 = subsample_units(arrays, 7, seed=2)
    sub3 = subsample_units(arrays, 7, seed=3)
    assert np.array_equal(sub1["X"], sub2["X"])
    assert np.array_equal(sub1["unit_cluster_id"], sub2["unit_cluster_id"])
    assert not np.array_equal(sub1["unit_cluster_id"], sub3["unit_cluster_id"])
    assert sub1["X"].shape == (n_rows, 7)
    assert np.all(np.diff(sub1["unit_cluster_id"]) > 0)  # original unit order preserved
    assert np.array_equal(sub1["X"], arrays["X"][:, sub1["unit_cluster_id"]])
    with pytest.raises(ValueError, match="Cannot subsample"):
        subsample_units(arrays, n_units + 1, seed=0)


def test_preprocess_item_unit_subsample_and_hash(tmp_path):
    binning = Binning(pre_s=0.5, post_s=1.0, bin_size_ms=50)
    pids = S2.region_pids["CA1"]
    trials = [0, 1, 2, 3, 4]

    h_full = preprocess_hash(S2.eid, "CA1", pids, binning, trials)
    h_sub0 = preprocess_hash(S2.eid, "CA1", pids, binning, trials, unit_count=10, unit_seed=0)
    h_sub1 = preprocess_hash(S2.eid, "CA1", pids, binning, trials, unit_count=10, unit_seed=1)
    assert h_full != h_sub0 != h_sub1

    full_path = preprocess_item(S2.eid, "CA1", pids, trials, binning, tmp_path)
    sub_path = preprocess_item(
        S2.eid, "CA1", pids, trials, binning, tmp_path, unit_count=10, unit_seed=0
    )
    full = load_preprocessed(full_path)
    sub = load_preprocessed(sub_path)
    assert full["X"].shape[1] == 37 and sub["X"].shape == (full["X"].shape[0], 10)
    assert len(sub["unit_pid"]) == 10 and len(sub["unit_cluster_id"]) == 10

    # Verify subsampled npz matches direct subsample_units on the full npz.
    expected = subsample_units(full, 10, 0)
    assert np.array_equal(sub["X"], expected["X"])
    assert np.array_equal(sub["unit_cluster_id"], expected["unit_cluster_id"])

    # If full npz is cached, a second unit seed slices from cache without reloading IBL.
    called = []
    orig_load = preprocess.load_item_units
    try:
        preprocess.load_item_units = lambda *a, **kw: (called.append(a), orig_load(*a, **kw))[1]
        sub1_path = preprocess_item(
            S2.eid, "CA1", pids, trials, binning, tmp_path, unit_count=10, unit_seed=1
        )
        assert called == []
        assert load_preprocessed(sub1_path)["X"].shape[1] == 10
    finally:
        preprocess.load_item_units = orig_load


@pytest.mark.usefixtures("fake_catalog")
def test_sample_trials_and_sample_units_ops_and_training(client, new_experiment, tmp_path):
    exp = new_experiment("Subsample Experiment")
    put_pool(client, exp, [(S2, "CA1"), (S2, "DG")], pre_s=0.5, post_s=1.0, bin_size_ms=50)

    # SampleTrialsOp: both regions of S2 must receive the exact same random trials.
    [t_sub] = add_dataset(
        client, exp, "30 trials", {"kind": "sample_trials", "count": 30, "seed": 0}
    )
    assert t_sub["summary"]["trials"] == 30
    by_region = {s["region"]: s for s in t_sub["sources"]}
    assert by_region["CA1"]["n_trials"] == 30 and by_region["DG"]["n_trials"] == 30

    # Too many trials -> 422.
    bad_t = client.post(
        f"/api/experiments/{exp}/datasets",
        json={"name": "too many", "op": {"kind": "sample_trials", "count": 9999, "seed": 0}},
    )
    assert bad_t.status_code == 422

    # SampleUnitsOp above TrialSplitOp: both halves share the same unit_count/unit_seed.
    [ca1] = add_dataset(
        client, exp, "CA1", {"kind": "subset", "items": items((S2, "CA1"))}, parent=t_sub["id"]
    )
    [u12] = add_dataset(
        client,
        exp,
        "CA1 12u",
        {"kind": "sample_units", "count": 12, "seed": 1},
        parent=ca1["id"],
    )
    assert u12["summary"]["units"] == 12
    with SessionLocal() as db:
        _, _, resolved = resolve_experiment(db, uuid.UUID(exp))
        assert resolved[uuid.UUID(u12["id"])].key != resolved[uuid.UUID(ca1["id"])].key

    # Too many units or double unit subsampling -> 422.
    bad_u = client.post(
        f"/api/experiments/{exp}/datasets",
        json={
            "name": "too many u",
            "parent_id": ca1["id"],
            "op": {"kind": "sample_units", "count": 100, "seed": 0},
        },
    )
    assert bad_u.status_code == 422
    double_u = client.post(
        f"/api/experiments/{exp}/datasets",
        json={
            "name": "double u",
            "parent_id": u12["id"],
            "op": {"kind": "sample_units", "count": 8, "seed": 0},
        },
    )
    assert double_u.status_code == 422

    half_a, half_b = add_dataset(
        client,
        exp,
        "halves",
        {"kind": "split", "by": "trials", "seed": 42},
        parent=u12["id"],
    )
    assert half_a["summary"]["units"] == 12 and half_b["summary"]["units"] == 12

    # Train models on t_sub (both CA1 and DG) and half_a (12 units) to verify snapshots & outputs.
    res = client.post(
        f"/api/experiments/{exp}/runs",
        json={
            "name": "sub-run",
            "mode": "time",
            "dataset_ids": [t_sub["id"], half_a["id"]],
            "params": FAST,
            "n_seeds": 1,
        },
    )
    assert res.status_code == 201, res.text
    while worker.process_next_model(tmp_path) is not None:
        pass

    with SessionLocal() as db:
        trained = db.scalars(select(Model)).all()
        assert len(trained) == 3
        trial_lists = {}
        for m in trained:
            assert m.status == "succeeded", m.error
            src = m.dataset_snapshot["sources"][0]
            if src.get("unit_count") == 12:
                [out] = db.scalars(select(ModelOutput).where(ModelOutput.model_id == m.id)).all()
                assert out.n_units == 12
                assert src["unit_seed"] == 1
            else:
                trial_lists[src["region"]] = src["trial_ids"]
        # Both regions of S2 trained on the exact same 30 trials.
        assert set(trial_lists) == {"CA1", "DG"}
        assert len(trial_lists["CA1"]) == 30
        assert trial_lists["CA1"] == trial_lists["DG"]


# --- 5. End-to-end phase cutting & Control 4: local worker == ARC dispatcher ------------


@pytest.mark.usefixtures("fake_catalog")
def test_phase_cut_control4_local_and_arc_give_identical_results(client, new_experiment, tmp_path):
    exp = new_experiment("Control 4 v2")
    put_pool(client, exp, [(S2, "PO")], pre_s=0.5, post_s=2.0, bin_size_ms=20)
    [ds] = add_dataset(client, exp, "PO 40t", {"kind": "sample_trials", "count": 40, "seed": 0})

    # Also train a pre-cut move-phase dataset to verify API rejects phase cutting on non-stimOn.
    [precut_move] = add_dataset(
        client, exp, "PO move precut", {"kind": "phase", "phase": "move"}, parent=ds["id"]
    )

    run = client.post(
        f"/api/experiments/{exp}/runs",
        json={
            "name": "whole-trial",
            "mode": "time",
            "dataset_ids": [ds["id"], precut_move["id"]],
            "params": FAST,
            "n_seeds": 2,
        },
    )
    assert run.status_code == 201, run.text
    data_dir = tmp_path / "data"
    while worker.process_next_model(data_dir) is not None:
        pass

    by_ds: dict[str, list[str]] = {}
    for m in client.get(f"/api/experiments/{exp}/models").json():
        assert m["status"] == "succeeded"
        by_ds.setdefault(m["uses"][0]["dataset_name"], []).append(m["id"])
    whole_ids = by_ds["PO 40t"]
    precut_ids = by_ds["PO move precut"]
    assert len(whole_ids) == 2

    # Same models with same phase or no phase -> rejected (422).
    same_phase = client.post(
        f"/api/experiments/{exp}/analyses",
        json={
            "name": "bad-same-phase",
            "model_ids_a": whole_ids,
            "model_ids_b": whole_ids,
            "analysis": {"phase_a": "stim", "phase_b": "stim"},
        },
    )
    assert same_phase.status_code == 422

    # Phase cutting a model aligned to firstMovement_times -> rejected (422).
    bad_align = client.post(
        f"/api/experiments/{exp}/analyses",
        json={
            "name": "bad-align",
            "model_ids_a": precut_ids,
            "model_ids_b": whole_ids,
            "analysis": {"phase_a": "stim", "phase_b": "move"},
        },
    )
    assert bad_align.status_code == 422

    # Queue Control 4 (same 2 models, pre_stim vs move) for local worker AND for ARC.
    # Use a different seed for ARC or check direct comparison without cache reuse by running
    # ARC before local finishes (both queued while neither has succeeded yet).
    local_res = client.post(
        f"/api/experiments/{exp}/analyses",
        json={
            "name": "c4-local",
            "model_ids_a": whole_ids,
            "model_ids_b": whole_ids,
            "analysis": {"phase_a": "pre_stim", "phase_b": "move", "n_quantile": 20},
            "target": "local",
        },
    )
    assert local_res.status_code == 201, local_res.text
    local_id = local_res.json()["id"]
    assert local_res.json()["label_a"] == "PO 40t (pre_stim)"
    assert local_res.json()["label_b"] == "PO 40t (move)"

    arc_res = client.post(
        f"/api/experiments/{exp}/analyses",
        json={
            "name": "c4-arc",
            "model_ids_a": whole_ids,
            "model_ids_b": whole_ids,
            "analysis": {"phase_a": "pre_stim", "phase_b": "move", "n_quantile": 20},
            "target": "arc",
        },
    )
    assert arc_res.status_code == 201, arc_res.text
    arc_id = arc_res.json()["id"]

    # Run local analysis.
    assert worker.process_next_analysis(data_dir) == uuid.UUID(local_id)

    # Run ARC analysis via FakeRemote (no DB/network inside app.arc.job).
    remote = FakeRemote(tmp_path / "sockeye")
    arc_settings = Settings(
        data_dir=data_dir,
        arc_dry_run=False,
        arc_account="st-test-1",
        arc_remote_dir="/scratch/st-test-1/lazarus",
        arc_gpus=0,
    )
    Dispatcher(arc_settings, remote).tick()

    local_detail = client.get(f"/api/experiments/{exp}/analyses/{local_id}").json()
    arc_detail = client.get(f"/api/experiments/{exp}/analyses/{arc_id}").json()
    assert local_detail["status"] == "succeeded", local_detail["error"]
    assert arc_detail["status"] == "succeeded", arc_detail["error"]

    lr, ar = local_detail["result"], arc_detail["result"]
    # Local and ARC results must match identically.
    assert np.allclose(lr["distances"], ar["distances"])
    assert lr["between"] == pytest.approx(ar["between"])
    assert lr["same_seed_between"] == pytest.approx(ar["same_seed_between"])
    assert lr["within_a"] == pytest.approx(ar["within_a"])
    assert lr["within_b"] == pytest.approx(ar["within_b"])
    assert lr["within"] == pytest.approx(ar["within"])
    assert lr["ratio"] == pytest.approx(ar["ratio"])
    assert lr["n_points"] == ar["n_points"]
    assert lr["n_trials_kept"] == ar["n_trials_kept"]
    assert lr["n_trials_dropped"] == ar["n_trials_dropped"]

    # Verify Control 4 excluded same-seed pairs (D[0, 2] and D[1, 3]) from `between`.
    D = np.asarray(lr["distances"])
    assert lr["between"] == pytest.approx(float((D[0, 3] + D[1, 2]) / 2))
    assert lr["same_seed_between"] == pytest.approx(float((D[0, 2] + D[1, 3]) / 2))
    assert lr["ratio"] == pytest.approx(lr["between"] / lr["within"])
    # Each kept trial contributes exactly 15 bins.
    assert lr["n_points"] == [k * 15 for k in lr["n_trials_kept"]]
    assert all(
        k + d == 40 for k, d in zip(lr["n_trials_kept"], lr["n_trials_dropped"], strict=True)
    )

    # ARC bundle includes the events npz and labels.npz sidecars.
    inputs = {p.name for p in (data_dir / "arc" / "analyses" / arc_id / "inputs").iterdir()}
    assert f"events_{S2.eid}.npz" in inputs
    assert "A_000_labels.npz" in inputs and "B_000_labels.npz" in inputs

    # A different phase pair gets a different cache key (not reused from pre_stim vs move).
    diff_pair = client.post(
        f"/api/experiments/{exp}/analyses",
        json={
            "name": "c4-stim-feedback",
            "model_ids_a": whole_ids,
            "model_ids_b": whole_ids,
            "analysis": {"phase_a": "stim", "phase_b": "feedback", "n_quantile": 20},
        },
    )
    assert diff_pair.status_code == 201, diff_pair.text
    assert diff_pair.json()["status"] == "queued"
