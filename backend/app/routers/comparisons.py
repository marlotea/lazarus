"""Comparisons of an experiment: group A and group B members (session x region), and the
per-session trial splits of random-split comparisons.

The kind only decides who is in which group (`wanted_members`) and whether sessions get a
split. Everything downstream (run snapshots, the worker, outputs) reads members uniformly.
"""

import uuid
from collections import defaultdict
from dataclasses import dataclass
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import delete, exists, func, select, tuple_, update
from sqlalchemy.orm import Session

from app.db import get_db
from app.deps import get_workspace_id
from app.models import (
    Comparison,
    ComparisonMember,
    IblSession,
    IblSessionRegion,
    Run,
    TrialSplit,
)
from app.pipeline.splits import load_session_trials, make_split, new_seed
from app.routers.experiments import _require_experiment
from app.schemas.comparisons import Comparison as ComparisonOut
from app.schemas.comparisons import (
    ComparisonGroups,
    ComparisonWrite,
    Member,
    Split,
    SplitComparisonWrite,
)

router = APIRouter(prefix="/api/experiments/{experiment_id}/comparisons", tags=["comparisons"])

DbDep = Annotated[Session, Depends(get_db)]
WorkspaceDep = Annotated[uuid.UUID, Depends(get_workspace_id)]

DUPLICATE_NAME = "Name already used in this experiment"
GROUPS = ("A", "B")

MemberKey = tuple[str, uuid.UUID, str]  # (split_group, eid, region)


def wanted_members(body: ComparisonWrite) -> list[MemberKey]:
    """Every member the body asks for, in order, duplicates dropped. A random split puts each
    item in both groups; two sets put each list in its own group."""
    if isinstance(body, SplitComparisonWrite):
        pairs = [(g, i) for i in body.items for g in GROUPS]
    else:
        pairs = [("A", i) for i in body.group_a] + [("B", i) for i in body.group_b]
    return list(dict.fromkeys((g, i.eid, i.region) for g, i in pairs))


def _require_comparison(
    db: Session, experiment_id: uuid.UUID, comparison_id: uuid.UUID
) -> Comparison:
    comp = db.scalar(
        select(Comparison).where(
            Comparison.id == comparison_id, Comparison.experiment_id == experiment_id
        )
    )
    if comp is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Comparison not found")
    return comp


def _require_free_name(
    db: Session, experiment_id: uuid.UUID, name: str, own_id: uuid.UUID | None
) -> None:
    same_name = [Comparison.experiment_id == experiment_id, Comparison.name == name]
    if own_id is not None:
        same_name.append(Comparison.id != own_id)
    taken = db.scalar(select(exists().where(*same_name)))
    if taken:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            [{"type": "duplicate_name", "loc": ["body", "name"], "msg": DUPLICATE_NAME}],
        )


def _require_in_catalog(db: Session, items: list[tuple[uuid.UUID, str]]) -> None:
    rows = db.execute(
        select(IblSessionRegion.eid, IblSessionRegion.region).where(
            tuple_(IblSessionRegion.eid, IblSessionRegion.region).in_(items)
        )
    )
    known = {(e, r) for e, r in rows}
    unknown = [{"eid": str(e), "region": r} for e, r in items if (e, r) not in known]
    if unknown:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            {"message": "Items not in the catalog", "items": unknown},
        )


@dataclass(frozen=True)
class _NewSplit:
    seed: int
    n_trials: int
    group_a: list[int]
    group_b: list[int]


def _build_split(eid: uuid.UUID, avoid_seed: int | None = None) -> _NewSplit:
    """Load the session's trials (the one IBL call a request may make) and split them."""
    try:
        trials = load_session_trials(eid)
    except Exception as exc:  # network, missing dataset, unknown fake eid
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY, f"Could not load the trials of session {eid}: {exc}"
        ) from exc
    seed = new_seed()
    while seed == avoid_seed:
        seed = new_seed()
    a, b = make_split(trials.valid_ids, seed)
    return _NewSplit(seed, trials.n_trials, a.tolist(), b.tolist())


def _add_split(db: Session, comparison_id: uuid.UUID, eid: uuid.UUID, new: _NewSplit) -> TrialSplit:
    split = TrialSplit(
        comparison_id=comparison_id,
        eid=eid,
        seed=new.seed,
        ratio=0.5,
        group_a=new.group_a,
        group_b=new.group_b,
    )
    db.add(split)
    db.execute(update(IblSession).where(IblSession.eid == eid).values(n_trials=new.n_trials))
    db.flush()
    return split


def _newest_splits(
    db: Session, comparison_id: uuid.UUID, eids: list[uuid.UUID]
) -> dict[uuid.UUID, uuid.UUID]:
    """Session -> id of its newest split in the comparison. Members always point at it, and a
    session removed and added back gets it again."""
    rows = db.execute(
        select(TrialSplit.eid, TrialSplit.id)
        .where(TrialSplit.comparison_id == comparison_id, TrialSplit.eid.in_(eids))
        .order_by(TrialSplit.created_at)
    )
    return dict(rows.all())  # later (newer) rows win


def _list(
    db: Session, experiment_id: uuid.UUID, only: uuid.UUID | None = None
) -> list[ComparisonOut]:
    stmt = select(Comparison).where(Comparison.experiment_id == experiment_id)
    if only is not None:
        stmt = stmt.where(Comparison.id == only)
    comps = db.scalars(stmt.order_by(Comparison.created_at, Comparison.id)).all()
    ids = [c.id for c in comps]

    groups: dict[uuid.UUID, dict[str, list[Member]]] = defaultdict(lambda: {"A": [], "B": []})
    members = db.execute(
        select(
            ComparisonMember.comparison_id,
            ComparisonMember.split_group,
            ComparisonMember.eid,
            ComparisonMember.region,
            IblSession.subject,
            IblSession.lab,
            IblSession.session_date,
            IblSessionRegion.n_good_units,
            ComparisonMember.split_id,
        )
        .join(
            IblSessionRegion,
            (IblSessionRegion.eid == ComparisonMember.eid)
            & (IblSessionRegion.region == ComparisonMember.region),
        )
        .join(IblSession, IblSession.eid == ComparisonMember.eid)
        .where(ComparisonMember.comparison_id.in_(ids))
        .order_by(
            IblSession.subject,
            IblSession.session_date,
            ComparisonMember.eid,
            ComparisonMember.region,
        )
    )
    for m in members:
        groups[m.comparison_id][m.split_group].append(
            Member.model_validate(m, from_attributes=True)
        )

    splits: dict[uuid.UUID, list[Split]] = defaultdict(list)
    used = select(ComparisonMember.split_id).where(ComparisonMember.comparison_id.in_(ids))
    for s in db.execute(
        select(
            TrialSplit.comparison_id,
            TrialSplit.id,
            TrialSplit.eid,
            TrialSplit.seed,
            func.cardinality(TrialSplit.group_a).label("n_a"),
            func.cardinality(TrialSplit.group_b).label("n_b"),
        )
        .join(IblSession, IblSession.eid == TrialSplit.eid)
        .where(TrialSplit.id.in_(used))
        .order_by(IblSession.subject, IblSession.session_date, TrialSplit.eid)
    ):
        splits[s.comparison_id].append(Split.model_validate(s, from_attributes=True))

    return [
        ComparisonOut(
            id=c.id,
            name=c.name,
            kind=c.kind,
            created_at=c.created_at,
            groups=ComparisonGroups(**groups[c.id]),
            splits=splits[c.id],
        )
        for c in comps
    ]


def _save(
    db: Session,
    workspace_id: uuid.UUID,
    experiment_id: uuid.UUID,
    comparison_id: uuid.UUID | None,
    body: ComparisonWrite,
) -> ComparisonOut:
    """Create (`comparison_id=None`) or replace a comparison. Sessions of a random split that
    have no split in this comparison get one; their trials load before the experiment is
    locked, because that can be slow."""
    _require_experiment(db, workspace_id, experiment_id)
    if comparison_id is not None:
        _require_comparison(db, experiment_id, comparison_id)
    members = wanted_members(body)
    _require_in_catalog(db, list(dict.fromkeys((e, r) for _, e, r in members)))
    _require_free_name(db, experiment_id, body.name, comparison_id)

    split_eids = sorted({e for _, e, _ in members}) if body.kind == "split" else []
    have = _newest_splits(db, comparison_id, split_eids) if comparison_id else {}
    db.rollback()  # end the read transaction before the (possibly slow) trial loading
    built = {eid: _build_split(eid) for eid in split_eids if eid not in have}

    exp = _require_experiment(db, workspace_id, experiment_id, lock=True)
    # Re-checked under the lock, which every comparison write takes.
    _require_free_name(db, experiment_id, body.name, comparison_id)
    if comparison_id is None:
        comp = Comparison(experiment_id=experiment_id, name=body.name, kind=body.kind)
        db.add(comp)
        db.flush()
    else:
        comp = _require_comparison(db, experiment_id, comparison_id)
        comp.name, comp.kind, comp.updated_at = body.name, body.kind, func.now()
        db.execute(delete(ComparisonMember).where(ComparisonMember.comparison_id == comp.id))

    # A concurrent request may have made a split meanwhile; keep the first one.
    split_of = _newest_splits(db, comp.id, split_eids)
    for eid, new in built.items():
        if eid not in split_of:
            split_of[eid] = _add_split(db, comp.id, eid, new).id
    db.add_all(
        ComparisonMember(
            comparison_id=comp.id, split_group=g, eid=e, region=r, split_id=split_of.get(e)
        )
        for g, e, r in members
    )
    exp.updated_at = func.now()
    db.commit()
    return _list(db, experiment_id, only=comp.id)[0]


_CONFLICT = {status.HTTP_409_CONFLICT: {"description": DUPLICATE_NAME}}


@router.get("", response_model=list[ComparisonOut])
def list_comparisons(
    experiment_id: uuid.UUID, db: DbDep, workspace_id: WorkspaceDep
) -> list[ComparisonOut]:
    """The experiment's comparisons, oldest first. Members are ordered by subject, session
    date, session and region."""
    _require_experiment(db, workspace_id, experiment_id)
    return _list(db, experiment_id)


@router.post(
    "", response_model=ComparisonOut, status_code=status.HTTP_201_CREATED, responses=_CONFLICT
)
def create_comparison(
    experiment_id: uuid.UUID, body: ComparisonWrite, db: DbDep, workspace_id: WorkspaceDep
) -> ComparisonOut:
    """New comparison. 409 if the name is used in the experiment, 422 for items not in the
    catalog. A random split makes a split for each of its sessions."""
    return _save(db, workspace_id, experiment_id, None, body)


@router.put("/{comparison_id}", response_model=ComparisonOut, responses=_CONFLICT)
def replace_comparison(
    experiment_id: uuid.UUID,
    comparison_id: uuid.UUID,
    body: ComparisonWrite,
    db: DbDep,
    workspace_id: WorkspaceDep,
) -> ComparisonOut:
    """Replace name, kind and members. A session kept in a random split keeps its split."""
    return _save(db, workspace_id, experiment_id, comparison_id, body)


@router.delete(
    "/{comparison_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={status.HTTP_409_CONFLICT: {"description": "A queued or running run uses it"}},
)
def delete_comparison(
    experiment_id: uuid.UUID, comparison_id: uuid.UUID, db: DbDep, workspace_id: WorkspaceDep
) -> Response:
    """Delete a comparison and its splits. Finished runs keep their snapshot; a queued or
    running run still needs the splits, so it blocks the delete (409)."""
    _require_experiment(db, workspace_id, experiment_id, lock=True)
    comp = _require_comparison(db, experiment_id, comparison_id)
    in_use = db.scalar(
        select(
            exists().where(
                Run.experiment_id == experiment_id,
                Run.status.in_(["queued", "running"]),
                Run.inputs.contains([{"comparison_id": str(comparison_id)}]),
            )
        )
    )
    if in_use:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "A queued or running run uses this comparison. Delete it once the run finishes.",
        )
    db.delete(comp)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def _session_split(db: Session, comparison_id: uuid.UUID, eid: uuid.UUID) -> TrialSplit:
    split = db.scalar(
        select(TrialSplit)
        .join(ComparisonMember, ComparisonMember.split_id == TrialSplit.id)
        .where(ComparisonMember.comparison_id == comparison_id, ComparisonMember.eid == eid)
        .limit(1)
    )
    if split is None:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND, "This comparison has no split for that session"
        )
    return split


@router.post(
    "/{comparison_id}/splits/{eid}/reshuffle",
    response_model=Split,
    status_code=status.HTTP_201_CREATED,
)
def reshuffle_split(
    experiment_id: uuid.UUID,
    comparison_id: uuid.UUID,
    eid: uuid.UUID,
    db: DbDep,
    workspace_id: WorkspaceDep,
) -> Split:
    """New split with a new seed for one session of a random split; the session's members
    move to it. The old split row stays, so runs that used it keep pointing at it."""
    _require_experiment(db, workspace_id, experiment_id)
    _require_comparison(db, experiment_id, comparison_id)
    old_seed = _session_split(db, comparison_id, eid).seed
    db.rollback()
    new = _build_split(eid, avoid_seed=old_seed)

    _require_experiment(db, workspace_id, experiment_id, lock=True)
    _require_comparison(db, experiment_id, comparison_id)
    _session_split(db, comparison_id, eid)  # still a random split with this session
    split = _add_split(db, comparison_id, eid, new)
    db.execute(
        update(ComparisonMember)
        .where(ComparisonMember.comparison_id == comparison_id, ComparisonMember.eid == eid)
        .values(split_id=split.id)
    )
    out = Split(id=split.id, eid=eid, seed=split.seed, n_a=len(new.group_a), n_b=len(new.group_b))
    db.commit()
    return out
