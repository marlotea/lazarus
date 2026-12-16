"""Build the training matrix of a merged dataset out of the cached per-source npz files.

Merging never re-bins anything: `app.pipeline.preprocess` still writes one npz per source
(session x region) and this module joins those columns.

    within one session   the regions' unit columns are hstacked (same trials, same rows), so
                         merging the probes of one session drops nothing
    across sessions      a pseudo-population joins trials at random: `n` = the smallest
                         session's trial count, each session keeps a random `n` of its trials
                         (seeded), and row block `i` holds trial `perm_s[i]` of every session
    multi-session        no join at all: one X (and one label array) per session, which CEBRA
                         trains into one shared embedding

Runnable without FastAPI or the database:

    from app.pipeline.merge import SourceData, join_pseudo_population
    joined = join_pseudo_population([SourceData(eid, "CA1", arrays), ...], seed=5)
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.pipeline.preprocess import ROW_KEYS, load_preprocessed, save_npz, sha256_of

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SourceData:
    """One source of a merged dataset: which session x region it is, and its npz arrays."""

    eid: uuid.UUID
    region: str
    arrays: dict[str, np.ndarray]


class MergeError(ValueError):
    """The sources cannot be merged; the message is shown in the UI."""


def n_bins_of(arrays: dict[str, np.ndarray]) -> int:
    """Rows per trial: every trial is one contiguous block of bins."""
    trial_index = arrays["trial_index"]
    return int(np.count_nonzero(trial_index == trial_index[0]))


def trials_of(arrays: dict[str, np.ndarray]) -> np.ndarray:
    """The trial numbers, one per block, in row order."""
    return arrays["trial_index"][:: n_bins_of(arrays)]


def by_session(parts: Sequence[SourceData]) -> list[list[SourceData]]:
    """The sources grouped by session, sessions and sources each in the order given."""
    groups: dict[uuid.UUID, list[SourceData]] = {}
    for p in parts:
        groups.setdefault(p.eid, []).append(p)
    return list(groups.values())


def stack_regions(parts: Sequence[SourceData]) -> dict[str, np.ndarray]:
    """One session's sources as one matrix: unit columns hstacked in source order. Every
    source of a session holds the same trials in the same rows, so the row arrays are
    shared."""
    first = parts[0].arrays
    for p in parts[1:]:
        if not np.array_equal(p.arrays["trial_index"], first["trial_index"]):
            raise MergeError(
                f"{p.eid} {p.region} was binned on different trials than {parts[0].region}"
            )
    out = {k: first[k] for k in ROW_KEYS}
    out["X"] = np.hstack([p.arrays["X"] for p in parts]).astype(np.float32)
    out["unit_pid"] = np.concatenate([p.arrays["unit_pid"] for p in parts])
    out["unit_cluster_id"] = np.concatenate([p.arrays["unit_cluster_id"] for p in parts])
    out["unit_eid"] = np.concatenate(
        [np.full(p.arrays["X"].shape[1], str(p.eid)) for p in parts]
    )
    out["unit_region"] = np.concatenate(
        [np.full(p.arrays["X"].shape[1], p.region) for p in parts]
    )
    return out


def _row_indices(trial_slots: np.ndarray, n_bins: int) -> np.ndarray:
    """The rows of the trial blocks at `trial_slots`, in that order."""
    return (trial_slots[:, None] * n_bins + np.arange(n_bins)).ravel()


def join_pseudo_population(parts: Sequence[SourceData], seed: int) -> dict[str, np.ndarray]:
    """One population out of every source. Columns run in source order; row block `i` holds
    one trial of each session, drawn with `seed`. With a single session nothing is joined, so
    the rows keep their trial order and no trial is dropped."""
    if not parts:
        raise MergeError("A merged dataset needs at least one source")
    groups = by_session(parts)
    sessions = [stack_regions(group) for group in groups]
    n_bins = {n_bins_of(s) for s in sessions}
    if len(n_bins) > 1:
        raise MergeError(f"The sessions were binned into different numbers of bins: {n_bins}")
    bins = n_bins.pop()

    counts = [len(trials_of(s)) for s in sessions]
    n = min(counts)
    if len(sessions) == 1:
        slots = [np.arange(n)]
    else:
        rng = np.random.default_rng(seed)
        slots = [rng.permutation(count)[:n] for count in counts]
    log.info(
        "joining %d sessions (%s trials each) into %d trials, dropping %d",
        len(sessions),
        ", ".join(map(str, counts)),
        n,
        sum(counts) - n * len(sessions),
    )

    rows = [_row_indices(s, bins) for s in slots]
    out: dict[str, np.ndarray] = {
        "X": np.hstack([s["X"][r] for s, r in zip(sessions, rows, strict=True)]).astype(
            np.float32
        ),
        "time_in_trial": sessions[0]["time_in_trial"][rows[0]],
        "joined_trials": np.column_stack(
            [trials_of(s)[i] for s, i in zip(sessions, slots, strict=True)]
        ).astype(np.int64),
        "session_eids": np.asarray([str(group[0].eid) for group in groups]),
    }
    for key in ("unit_pid", "unit_cluster_id", "unit_eid", "unit_region"):
        out[key] = np.concatenate([s[key] for s in sessions])
    if len(sessions) == 1:
        out |= {k: sessions[0][k][rows[0]] for k in ROW_KEYS}
    else:
        # Behaviour differs per session on a joined row, so it is kept per session and no
        # behaviour label trains on it (see `app.data.spec.training_problem`).
        for i, (s, r) in enumerate(zip(sessions, rows, strict=True)):
            out |= {f"s{i}_{k}": s[k][r] for k in ROW_KEYS}
    return out


# --- cache ------------------------------------------------------------------------------


def merged_hash(source_hashes: Iterable[str], seed: int) -> str:
    """SHA-256 of the sources that go in (their preprocess hashes, in column order) and the
    join seed."""
    return sha256_of({"sources": list(source_hashes), "seed": seed})


def merged_npz(
    parts: Sequence[tuple[uuid.UUID, str, Path]], seed: int, data_dir: Path
) -> Path:
    """Write the joined npz of a pseudo-population (see `join_pseudo_population`) and return
    its path, reusing it if it already exists. `parts` are (eid, region, preprocessed npz) in
    column order."""
    root = data_dir / "merged"
    path = root / f"{merged_hash((p.stem for _, _, p in parts), seed)}.npz"
    if path.is_file():
        log.info("merge cache hit %s", path)
        return path
    log.info("joining %d sources with seed %d", len(parts), seed)
    arrays = join_pseudo_population(
        [SourceData(eid, region, load_preprocessed(p)) for eid, region, p in parts], seed
    )
    save_npz(path, arrays)
    log.info("%d rows x %d units -> %s", *arrays["X"].shape, path)
    return path
