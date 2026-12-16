"""Post-training phase cutting: slice a whole-trial embedding into fixed-length task phases
around each trial's events, dropping trials where any phase would touch the edge context bins
or fall outside the training window."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from app.pipeline.preprocess import n_bins_per_trial, save_npz

DEFAULT_PRE_S = 0.5
DEFAULT_POST_S = 2.0
DEFAULT_BIN_SIZE_S = 0.02
DEFAULT_EDGE_BINS = 2
DEFAULT_PHASE_BINS = 15

# phase -> (trial event column, start relative to that event in seconds)
POST_TRAIN_PHASES: dict[str, tuple[str, float]] = {
    "pre_stim": ("stimOn_times", -0.34),
    "stim": ("stimOn_times", 0.0),
    "move": ("firstMovement_times", -0.10),
    "feedback": ("feedback_times", 0.0),
}

PHASE_EVENT_COLUMNS: tuple[str, ...] = (
    "stimOn_times",
    "firstMovement_times",
    "feedback_times",
)


def phase_windows(
    trial_ids: Sequence[int] | np.ndarray,
    trials: Mapping[str, np.ndarray],
    *,
    pre_s: float = DEFAULT_PRE_S,
    post_s: float = DEFAULT_POST_S,
    bin_size_s: float = DEFAULT_BIN_SIZE_S,
    edge: int = DEFAULT_EDGE_BINS,
    phase_bins: int = DEFAULT_PHASE_BINS,
) -> tuple[dict[str, np.ndarray], np.ndarray, int]:
    """Starting bin index of each phase in `[0, n_bins)` per trial, plus the mask of trials
    where every phase fits while leaving `edge` bins free at both ends of the trial."""
    ids = np.asarray(trial_ids, dtype=np.int64)
    n_bins = n_bins_per_trial(pre_s, post_s, bin_size_s)
    stim = np.asarray(trials["stimOn_times"], dtype=np.float64)[ids]
    first: dict[str, np.ndarray] = {}
    ok = np.isfinite(stim)
    for name, (event, t0) in POST_TRAIN_PHASES.items():
        ev = np.asarray(trials[event], dtype=np.float64)[ids]
        raw = (ev - stim + t0 + pre_s) / bin_size_s
        finite = np.isfinite(raw)
        idx = np.where(finite, np.rint(np.where(finite, raw, 0.0)), -1).astype(np.int64)
        first[name] = idx
        ok &= finite & (idx >= edge) & (idx + phase_bins <= n_bins - edge)
    return first, ok, n_bins


def cut_phases(
    embedding: np.ndarray,
    trial_index: np.ndarray,
    trials: Mapping[str, np.ndarray],
    *,
    pre_s: float = DEFAULT_PRE_S,
    post_s: float = DEFAULT_POST_S,
    bin_size_s: float = DEFAULT_BIN_SIZE_S,
    edge: int = DEFAULT_EDGE_BINS,
    phase_bins: int = DEFAULT_PHASE_BINS,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Slice a whole-trial embedding `(n_trials * n_bins, d)` into the four task phases.

    `trial_index` holds the IBL trial number of each row (stacked in trial order, `n_bins` rows
    per trial). `trials` maps each event column name to the session's full trial array, indexed
    by IBL trial number. Any trial where any of the four phases fails to fit inside
    `[edge, n_bins - edge]` is dropped from all four phases.

    Returns `({phase: cloud}, kept_trial_ids)`.
    """
    embedding = np.asarray(embedding)
    trial_index = np.asarray(trial_index, dtype=np.int64)
    if embedding.ndim != 2:
        raise ValueError(f"Expected a 2-D embedding, got shape {embedding.shape}")
    if len(trial_index) != len(embedding):
        raise ValueError(
            f"embedding ({len(embedding)} rows) and trial_index ({len(trial_index)}) differ"
        )
    n_bins = n_bins_per_trial(pre_s, post_s, bin_size_s)
    if n_bins < 1 or len(embedding) % n_bins != 0:
        raise ValueError(
            f"Embedding length {len(embedding)} is not a multiple of {n_bins} bins/trial"
        )
    grouped = trial_index.reshape(-1, n_bins)
    ids = grouped[:, 0]
    if not (grouped == ids[:, None]).all():
        raise ValueError("trial_index is not contiguous blocks of n_bins rows per trial")

    first, ok, _ = phase_windows(
        ids,
        trials,
        pre_s=pre_s,
        post_s=post_s,
        bin_size_s=bin_size_s,
        edge=edge,
        phase_bins=phase_bins,
    )
    emb = embedding.reshape(len(ids), n_bins, -1)
    rows = np.flatnonzero(ok)[:, None]
    offsets = np.arange(phase_bins, dtype=np.int64)
    clouds = {
        name: emb[rows, f[ok][:, None] + offsets].reshape(-1, emb.shape[-1])
        for name, f in first.items()
    }
    return clouds, ids[ok]


def phase_overlaps(
    trial_ids: Sequence[int] | np.ndarray,
    trials: Mapping[str, np.ndarray],
    *,
    pre_s: float = DEFAULT_PRE_S,
    post_s: float = DEFAULT_POST_S,
    bin_size_s: float = DEFAULT_BIN_SIZE_S,
    edge: int = DEFAULT_EDGE_BINS,
    phase_bins: int = DEFAULT_PHASE_BINS,
) -> dict[tuple[str, str], dict[str, float]]:
    """Over trials kept by `cut_phases`, pairwise bin overlap between phases."""
    first, ok, _ = phase_windows(
        trial_ids,
        trials,
        pre_s=pre_s,
        post_s=post_s,
        bin_size_s=bin_size_s,
        edge=edge,
        phase_bins=phase_bins,
    )
    names = list(POST_TRAIN_PHASES)
    out: dict[tuple[str, str], dict[str, float]] = {}
    for i, a in enumerate(names):
        fa = first[a][ok]
        for b in names[i + 1 :]:
            fb = first[b][ok]
            if len(fa) == 0:
                out[(a, b)] = {"mean_bin_overlap_frac": 0.0, "any_overlap_trial_frac": 0.0}
                continue
            overlap = np.maximum(0, np.minimum(fa, fb) + phase_bins - np.maximum(fa, fb))
            out[(a, b)] = {
                "mean_bin_overlap_frac": float(np.mean(overlap / phase_bins)),
                "any_overlap_trial_frac": float(np.mean(overlap > 0)),
            }
    return out


def save_events(path: Path, trials: Mapping[str, np.ndarray]) -> None:
    """Persist only the trial event columns needed by `cut_phases` to an npz file."""
    arrays = {col: np.asarray(trials[col], dtype=np.float64) for col in PHASE_EVENT_COLUMNS}
    save_npz(path, arrays)


def load_events(path: Path) -> dict[str, np.ndarray]:
    """Load trial event columns written by `save_events`."""
    with np.load(path, allow_pickle=False) as data:
        return {col: data[col] for col in PHASE_EVENT_COLUMNS}
