"""Train one model on preprocessed inputs, with no database: the step the local worker
(`app.worker`) and an ARC Slurm job (`app.arc.job`) share. `preprocess_dataset` makes the
inputs (it may download from IBL, so it runs where the data is); `fit` trains and returns what
to record."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.data.spec import MultiSession, PseudoPopulation, ResolvedDataset, Source
from app.pipeline.cebra_train import train_group, train_multi_session
from app.pipeline.merge import SourceData, by_session, merged_npz, stack_regions
from app.pipeline.preprocess import load_preprocessed, preprocess_item
from app.schemas.cebra import CebraParams

Fitted = tuple[list["Output"], float, Path]  # outputs, final loss, model path


@dataclass(frozen=True)
class Output:
    """One `model_outputs` row: what one source of the model contributed, and the embedding it
    is part of. Merged sources of one population share an embedding; the sessions of a
    multi-session model each have their own."""

    eid: uuid.UUID
    region: str
    n_units: int
    n_samples: int
    embedding_path: Path


def source_label(s: Source) -> str:
    return f"{s.subject} {s.session_date} {s.region}"


def dataset_label(dataset: ResolvedDataset) -> str:
    """What a model is called in its log and in a training error."""
    return " + ".join(source_label(s) for s in dataset.sources)


def _one_source(
    dataset: ResolvedDataset, mode: str, params: CebraParams, paths: list[Path], out_dir: Path
) -> tuple[list[Output], float, Path]:
    """Today's model: one source, one embedding."""
    [source] = dataset.sources
    [npz] = paths
    r = train_group(npz, mode, params, out_dir, label=source_label(source))
    outputs = [Output(source.eid, source.region, r.n_units, r.n_samples, r.embedding_path)]
    return outputs, r.final_loss, r.model_path


def _pseudo_population(
    dataset: ResolvedDataset,
    mode: str,
    params: CebraParams,
    paths: list[Path],
    out_dir: Path,
    data_dir: Path,
    seed: int,
) -> tuple[list[Output], float, Path]:
    """One population: one embedding over the joined matrix. Every source gets a row with its
    own units, all pointing at that embedding."""
    parts = [(s.eid, s.region, p) for s, p in zip(dataset.sources, paths, strict=True)]
    joined = merged_npz(parts, seed, data_dir)
    r = train_group(joined, mode, params, out_dir, label=dataset_label(dataset))
    with np.load(joined, allow_pickle=False) as d:
        unit_eid, unit_region = d["unit_eid"], d["unit_region"]
    outputs = [
        Output(
            s.eid,
            s.region,
            int(np.count_nonzero((unit_eid == str(s.eid)) & (unit_region == s.region))),
            r.n_samples,
            r.embedding_path,
        )
        for s in dataset.sources
    ]
    return outputs, r.final_loss, r.model_path


def _multi_session(
    dataset: ResolvedDataset, mode: str, params: CebraParams, paths: list[Path], out_dir: Path
) -> tuple[list[Output], float, Path]:
    """One model over every session; each session keeps its own units and embedding."""
    parts = [
        SourceData(s.eid, s.region, load_preprocessed(p))
        for s, p in zip(dataset.sources, paths, strict=True)
    ]
    groups = by_session(parts)
    sessions = [stack_regions(group) for group in groups]
    r = train_multi_session(sessions, mode, params, out_dir, label=dataset_label(dataset))
    outputs = [
        Output(
            part.eid,
            part.region,
            part.arrays["X"].shape[1],
            session.n_samples,
            session.embedding_path,
        )
        for group, session in zip(groups, r.sessions, strict=True)
        for part in group
    ]
    return outputs, r.final_loss, r.model_path


def preprocess_dataset(dataset: ResolvedDataset, data_dir: Path) -> list[Path]:
    """One preprocessed npz per source, in source order (cached under `data_dir`)."""
    return [
        preprocess_item(
            s.eid,
            s.region,
            s.pids,
            s.trial_ids,
            dataset.binning,
            data_dir,
            unit_count=s.unit_count,
            unit_seed=s.unit_seed,
        )
        for s in dataset.sources
    ]


def fit(
    dataset: ResolvedDataset,
    mode: str,
    params: CebraParams,
    paths: list[Path],
    out_dir: Path,
    data_dir: Path,
) -> Fitted:
    """Train on `paths` (from `preprocess_dataset`) as the dataset's merge says."""
    if isinstance(dataset.merge, PseudoPopulation):
        return _pseudo_population(
            dataset, mode, params, paths, out_dir, data_dir, dataset.merge.seed
        )
    if isinstance(dataset.merge, MultiSession):
        return _multi_session(dataset, mode, params, paths, out_dir)
    return _one_source(dataset, mode, params, paths, out_dir)
