"""Load an experiment's pool and dataset tree from the database and resolve them."""

from __future__ import annotations

import uuid
from collections import defaultdict
from collections.abc import Iterable

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.data.ops import OPERATION, Assignment
from app.data.resolve import Node, pool_root, resolve_tree
from app.data.spec import ResolvedDataset, Source
from app.models import Dataset, IblSession, IblSessionRegion, Pool, PoolItem, TrialSplit
from app.pipeline.splits import load_session_trials
from app.schemas.binning import Binning


class TrialsNotLoaded(Exception):
    """Pool sessions whose valid trials were never loaded (saving the pool loads them)."""

    def __init__(self, eids: list[uuid.UUID]) -> None:
        super().__init__(f"Trials not loaded for sessions {', '.join(map(str, eids))}")
        self.eids = eids


def binning_of(pool: Pool) -> Binning:
    return Binning(
        bin_size_ms=pool.bin_size_ms,
        align_event=pool.align_event,  # type: ignore[arg-type]
        pre_s=pool.pre_s,
        post_s=pool.post_s,
    )


def load_root(db: Session, experiment_id: uuid.UUID) -> ResolvedDataset:
    pool = db.get(Pool, experiment_id)
    assert pool is not None, "every experiment has a pool"
    rows = db.execute(
        select(
            PoolItem.eid,
            PoolItem.region,
            IblSessionRegion.pids,
            IblSessionRegion.n_good_units,
            IblSession.subject,
            IblSession.lab,
            IblSession.session_date,
            IblSession.valid_trial_ids,
        )
        .join(
            IblSessionRegion,
            (IblSessionRegion.eid == PoolItem.eid) & (IblSessionRegion.region == PoolItem.region),
        )
        .join(IblSession, IblSession.eid == PoolItem.eid)
        .where(PoolItem.experiment_id == experiment_id)
    ).all()
    missing = sorted({r.eid for r in rows if r.valid_trial_ids is None})
    if missing:
        raise TrialsNotLoaded(missing)
    sources = [
        Source(
            eid=r.eid,
            region=r.region,
            pids=r.pids,
            trial_ids=r.valid_trial_ids,
            subject=r.subject,
            lab=r.lab,
            session_date=r.session_date,
            n_units=r.n_good_units,
        )
        for r in rows
    ]
    return pool_root(binning_of(pool), sources)


def stored_assignments(
    db: Session, split_ids: Iterable[uuid.UUID]
) -> dict[uuid.UUID, dict[uuid.UUID, Assignment]]:
    out: dict[uuid.UUID, dict[uuid.UUID, Assignment]] = defaultdict(dict)
    for t in db.scalars(select(TrialSplit).where(TrialSplit.split_id.in_(list(split_ids)))):
        out[t.split_id][t.eid] = Assignment(
            seed=t.seed, ratio=t.ratio, group_a=t.group_a, group_b=t.group_b
        )
    return out


def node_of(d: Dataset, stored: dict[uuid.UUID, dict[uuid.UUID, Assignment]]) -> Node:
    return Node(
        parent_id=d.parent_id,
        op=OPERATION.validate_python(d.op),
        part=d.split_group,  # type: ignore[arg-type]
        stored=stored.get(d.split_id, {}) if d.split_id else {},
    )


def load_tree(db: Session, experiment_id: uuid.UUID) -> tuple[list[Dataset], dict[uuid.UUID, Node]]:
    """The experiment's datasets (oldest first) and their nodes."""
    datasets = list(
        db.scalars(
            select(Dataset)
            .where(Dataset.experiment_id == experiment_id)
            .order_by(Dataset.created_at, Dataset.split_group, Dataset.id)
        )
    )
    stored = stored_assignments(db, {d.split_id for d in datasets if d.split_id})
    return datasets, {d.id: node_of(d, stored) for d in datasets}


def resolve_experiment(
    db: Session, experiment_id: uuid.UUID
) -> tuple[ResolvedDataset, list[Dataset], dict[uuid.UUID, ResolvedDataset]]:
    root = load_root(db, experiment_id)
    datasets, nodes = load_tree(db, experiment_id)
    return root, datasets, resolve_tree(root, nodes)


def sessions_without_trials(db: Session, eids: Iterable[uuid.UUID]) -> list[uuid.UUID]:
    return list(
        db.scalars(
            select(IblSession.eid).where(
                IblSession.eid.in_(list(eids)), IblSession.valid_trial_ids.is_(None)
            )
        )
    )


def load_trials(eids: Iterable[uuid.UUID]) -> dict[uuid.UUID, tuple[int, list[int]]]:
    """(trial count, valid trial ids) per session, from IBL (or the fake sessions). Slow for
    real data, so call it outside any lock. Raises on a session that cannot load."""
    out = {}
    for eid in eids:
        trials = load_session_trials(eid)
        out[eid] = (trials.n_trials, trials.valid_ids.tolist())
    return out


def save_trials(db: Session, loaded: dict[uuid.UUID, tuple[int, list[int]]]) -> None:
    for eid, (n_trials, valid) in loaded.items():
        db.execute(
            update(IblSession)
            .where(IblSession.eid == eid)
            .values(n_trials=n_trials, valid_trial_ids=valid)
        )
