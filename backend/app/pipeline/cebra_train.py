"""Train one CEBRA model: on one matrix (`train_group`), or on one matrix per session with a
shared embedding (`train_multi_session`).

Runnable without FastAPI or the database:

    from app.pipeline.cebra_train import train_group
    result = train_group(folder / "A.npz", "time", {"max_iterations": 100}, out_dir)

The worker records the result in `model_outputs`.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.pipeline.preprocess import ROW_KEYS
from app.schemas.cebra import PARAMS_BY_MODE, CebraParams, LabelledParams

log = logging.getLogger(__name__)


class TrainingError(RuntimeError):
    """A model cannot be trained on this data; the message is shown in the UI."""


@dataclass(frozen=True)
class TrainResult:
    n_units: int
    n_samples: int
    final_loss: float
    embedding_path: Path
    model_path: Path
    labels_path: Path


@dataclass(frozen=True)
class SessionResult:
    """What one session of a multi-session model contributed and where its embedding is."""

    n_units: int
    n_samples: int
    embedding_path: Path


@dataclass(frozen=True)
class MultiResult:
    final_loss: float
    model_path: Path
    sessions: list[SessionResult]


def discrete_codes(values: np.ndarray, levels: np.ndarray | None = None) -> np.ndarray:
    """Map label values (e.g. choice -1/1) to 0..K-1; CEBRA rejects negative labels. Pass
    `levels` (the sorted distinct values) to code several sessions the same way."""
    values = np.asarray(values)
    if levels is None:
        _, codes = np.unique(values, return_inverse=True)
        return codes.astype(np.int64)
    return np.searchsorted(levels, values).astype(np.int64)


def label_arrays_of(
    arrays: dict[str, np.ndarray], p: CebraParams, levels: np.ndarray | None = None
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """The labels to fit with: continuous as (T, k) float32, discrete as 0..K-1 int64."""
    if not isinstance(p, LabelledParams):
        return None, None
    y_cont = y_disc = None
    if p.continuous_labels:
        cols = [arrays[name] for name in p.continuous_labels]
        y_cont = np.stack(cols, axis=1).astype(np.float32)
    if p.discrete_label is not None:
        y_disc = discrete_codes(arrays[p.discrete_label], levels)
    if p.hybrid and y_disc is not None:
        raise TrainingError("Hybrid mode cannot use a discrete label (CEBRA does not support it)")
    return y_cont, y_disc


def _trained_label_arrays(
    arrays: dict[str, np.ndarray],
    p: CebraParams,
    y_cont: np.ndarray | None,
    y_disc: np.ndarray | None,
) -> dict[str, np.ndarray]:
    """What goes in `labels.npz`: every row label this matrix has, so later views can colour
    the embedding by any of them, plus the exact arrays the model was trained on. A joined
    matrix of several sessions keeps its row labels per session, so some keys are missing."""
    out = {k: arrays[k] for k in ROW_KEYS if k in arrays}
    if y_cont is not None:
        out["continuous"] = y_cont
        out["continuous_names"] = np.asarray(p.continuous_labels)  # type: ignore[union-attr]
    if y_disc is not None:
        out["discrete"] = y_disc
        out["discrete_name"] = np.asarray(p.discrete_label)  # type: ignore[union-attr]
    return out


def train_group(
    npz_path: Path,
    mode: str,
    params: CebraParams | dict[str, Any],
    out_dir: Path,
    *,
    label: str | None = None,
) -> TrainResult:
    """Fit CEBRA on one group's npz and save `embedding.npy`, `model.pt` and `labels.npz`
    in `out_dir`. `label` names the model in error messages (e.g. "eid CA1 group A")."""
    import cebra
    import torch

    model_cls = PARAMS_BY_MODE[mode]
    p = params if isinstance(params, CebraParams) else model_cls.model_validate(params)
    what = label or str(npz_path)

    with np.load(npz_path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    X = arrays["X"].astype(np.float32)
    n_samples, n_units = X.shape
    if n_samples < p.batch_size:
        raise TrainingError(
            f"{what}: {n_samples} rows (time bins) is fewer than batch_size {p.batch_size}. "
            "Lower the batch size, use smaller bins or a wider window."
        )
    if n_units == 0:
        raise TrainingError(f"{what}: no units to train on")

    y_cont, y_disc = label_arrays_of(arrays, p)

    kwargs = p.cebra_kwargs() | {"device": "cuda_if_available", "verbose": False}
    torch.manual_seed(p.seed)
    np.random.seed(p.seed)
    model = cebra.CEBRA(**kwargs)
    labels = [y for y in (y_cont, y_disc) if y is not None]
    log.info(
        "fit %s: %d x %d, mode=%s, labels=%s, max_iterations=%d",
        what,
        n_samples,
        n_units,
        mode,
        [y.shape for y in labels],
        p.max_iterations,
    )
    model.fit(X, *labels)

    emb = np.asarray(model.transform(X), dtype=np.float32)
    out_dir.mkdir(parents=True, exist_ok=True)
    embedding_path = out_dir / "embedding.npy"
    model_path = out_dir / "model.pt"
    labels_path = out_dir / "labels.npz"
    np.save(embedding_path, emb)
    model.save(str(model_path))
    np.savez(labels_path, **_trained_label_arrays(arrays, p, y_cont, y_disc))

    final_loss = _final_loss(model)
    log.info("done %s: final loss %.4f, embedding %s", what, final_loss, emb.shape)
    return TrainResult(n_units, n_samples, final_loss, embedding_path, model_path, labels_path)


def _final_loss(model: Any) -> float:
    """cebra 0.6.1 keeps the per-iteration loss in `state_dict_["loss"]`."""
    loss = model.state_dict_["loss"]
    return float(loss[-1]) if len(loss) else float("nan")


def train_multi_session(
    sessions: Sequence[dict[str, np.ndarray]],
    mode: str,
    params: CebraParams | dict[str, Any],
    out_dir: Path,
    *,
    label: str | None = None,
) -> MultiResult:
    """Fit one CEBRA model on several sessions at once and save `model.pt`, one
    `embedding_<i>.npy` and one `labels_<i>.npz` per session, in `sessions` order.

    cebra 0.6.1 trains multi-session only from labels, and from one kind of them: continuous
    or discrete, never both, never hybrid and never time only. `app.data.spec.training_problem`
    rejects the other configurations before a model is queued.
    """
    import cebra
    import torch

    model_cls = PARAMS_BY_MODE[mode]
    p = params if isinstance(params, CebraParams) else model_cls.model_validate(params)
    what = label or f"{len(sessions)} sessions"
    if not isinstance(p, LabelledParams) or p.hybrid:
        raise TrainingError(f"{what}: a multi-session model trains in behaviour mode")
    if len(sessions) < 2:
        raise TrainingError(f"{what}: a multi-session model needs at least two sessions")

    # One discrete coding across sessions, so a code means the same thing in each.
    levels = None
    if p.discrete_label is not None:
        levels = np.unique(np.concatenate([s[p.discrete_label] for s in sessions]))
    xs, ys, labels = [], [], []
    for i, arrays in enumerate(sessions):
        X = arrays["X"].astype(np.float32)
        if X.shape[0] < p.batch_size:
            raise TrainingError(
                f"{what}: session {i + 1} has {X.shape[0]} rows (time bins), fewer than "
                f"batch_size {p.batch_size}. Lower the batch size, use smaller bins or a "
                "wider window."
            )
        if X.shape[1] == 0:
            raise TrainingError(f"{what}: session {i + 1} has no units to train on")
        y_cont, y_disc = label_arrays_of(arrays, p, levels)
        if (y_cont is None) == (y_disc is None):
            raise TrainingError(
                f"{what}: a multi-session model takes either continuous labels or a discrete "
                "one, not both and not neither"
            )
        xs.append(X)
        ys.append(y_cont if y_cont is not None else y_disc)
        labels.append(_trained_label_arrays(arrays, p, y_cont, y_disc))

    kwargs = p.cebra_kwargs() | {"device": "cuda_if_available", "verbose": False}
    torch.manual_seed(p.seed)
    np.random.seed(p.seed)
    model = cebra.CEBRA(**kwargs)
    log.info(
        "fit %s: %s, mode=%s, labels=%s, max_iterations=%d",
        what,
        [x.shape for x in xs],
        mode,
        [y.shape for y in ys],
        p.max_iterations,
    )
    model.fit(xs, ys)

    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "model.pt"
    model.save(str(model_path))
    results = []
    for i, (X, row_labels) in enumerate(zip(xs, labels, strict=True)):
        emb = np.asarray(model.transform(X, session_id=i), dtype=np.float32)
        embedding_path = out_dir / f"embedding_{i}.npy"
        np.save(embedding_path, emb)
        np.savez(out_dir / f"labels_{i}.npz", **row_labels)
        results.append(SessionResult(X.shape[1], X.shape[0], embedding_path))

    final_loss = _final_loss(model)
    log.info("done %s: final loss %.4f, %d embeddings", what, final_loss, len(results))
    return MultiResult(final_loss, model_path, results)
