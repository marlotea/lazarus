"""An experiment's data: its pool (items and binning defaults) and the tree of datasets under
it. Every dataset is resolved by `app.data`; this module only loads, validates and stores."""

import uuid
from collections.abc import Iterable
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import delete, func, or_, select, tuple_
from sqlalchemy.orm import Session

from app.data.ops import OPERATION, Assignments, Operation, OpNotApplicable
from app.data.spec import ResolvedDataset
from app.data.store import (
    TrialsNotLoaded,
    binning_of,
    load_trials,
    resolve_experiment,
    save_trials,
    sessions_without_trials,
    stored_assignments,
)
from app.db import get_db
from app.deps import get_workspace_id
from app.models import Comparison, IblSessionRegion, Pool, PoolItem, Split, TrialSplit
from app.models import Dataset as DatasetRow
from app.routers.experiments import _require_experiment
from app.schemas.datasets import (
    Dataset,
    DatasetDraft,
    DatasetPreview,
    DatasetWrite,
    ExperimentData,
    PoolWrite,
    PreviewPart,
    sources_of,
)
from app.schemas.datasets import Pool as PoolOut

router = APIRouter(prefix="/api/experiments/{experiment_id}", tags=["data"])

DbDep = Annotated[Session, Depends(get_db)]
WorkspaceDep = Annotated[uuid.UUID, Depends(get_workspace_id)]

DUPLICATE_NAME = "Name already used by a dataset of this experiment"


def resolve_or_409(
    db: Session, experiment_id: uuid.UUID
) -> tuple[ResolvedDataset, list[DatasetRow], dict[uuid.UUID, ResolvedDataset]]:
    try:
        return resolve_experiment(db, experiment_id)
    except TrialsNotLoaded as exc:
        raise HTTPException(
            status.HTTP_409_CONFLICT, f"{exc}. Open Edit pool and save it to load them."
        ) from exc


def _tree_order(datasets: list[DatasetRow]) -> list[DatasetRow]:
    """Parents before children; siblings oldest first."""
    children: dict[uuid.UUID | None, list[DatasetRow]] = {}
    for d in datasets:
        children.setdefault(d.parent_id, []).append(d)
    out: list[DatasetRow] = []
    stack = list(reversed(children.get(None, [])))
    while stack:
        d = stack.pop()
        out.append(d)
        stack.extend(reversed(children.get(d.id, [])))
    return out


def _dataset_out(d: DatasetRow, r: ResolvedDataset) -> Dataset:
    return Dataset(
        id=d.id,
        name=d.name,
        parent_id=d.parent_id,
        op=d.op,
        split_id=d.split_id,
        split_group=d.split_group,
        created_at=d.created_at,
        binning=r.binning,
        summary=r.summary(),
        sources=sources_of(r),
    )


def experiment_data(db: Session, experiment_id: uuid.UUID) -> ExperimentData:
    root, datasets, resolved = resolve_or_409(db, experiment_id)
    pool = db.get(Pool, experiment_id)
    assert pool is not None
    return ExperimentData(
        pool=PoolOut(
            binning=binning_of(pool),
            rt_min_s=pool.rt_min_s,
            rt_max_s=pool.rt_max_s,
            sources=sources_of(root),
            summary=root.summary(),
        ),
        datasets=[_dataset_out(d, resolved[d.id]) for d in _tree_order(datasets)],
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


def _body_error(code: int, type_: str, field: str, msg: str) -> HTTPException:
    return HTTPException(code, [{"type": type_, "loc": ["body", field], "msg": msg}])


def _require_dataset(db: Session, experiment_id: uuid.UUID, dataset_id: uuid.UUID) -> DatasetRow:
    d = db.scalar(
        select(DatasetRow).where(
            DatasetRow.id == dataset_id, DatasetRow.experiment_id == experiment_id
        )
    )
    if d is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Dataset not found")
    return d


def _parent(
    root: ResolvedDataset, resolved: dict[uuid.UUID, ResolvedDataset], parent_id: uuid.UUID | None
) -> ResolvedDataset:
    if parent_id is None:
        return root
    if parent_id not in resolved:
        raise _body_error(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "unknown_parent",
            "parent_id",
            "The parent is not a dataset of this experiment",
        )
    return resolved[parent_id]


def _check_op(op: Operation, parent: ResolvedDataset) -> None:
    """422 when the operation cannot sit under this parent (e.g. a merge under a merge)."""
    try:
        op.check(parent)
    except OpNotApplicable as exc:
        raise _body_error(
            status.HTTP_422_UNPROCESSABLE_CONTENT, "op_not_applicable", "op", str(exc)
        ) from exc


def _check_descendants(
    db: Session, experiment_id: uuid.UUID, edited: set[uuid.UUID] | None
) -> None:
    """422 when an edit leaves a dataset below `edited` (None: the pool, so every dataset)
    with an operation its new parent rejects (e.g. a merge that would now sit under a merge,
    or a phase window shorter than the pool's new bin). Reads the unsaved edit."""
    db.flush()
    root, datasets, resolved = resolve_or_409(db, experiment_id)
    if edited is None:
        below = {d.id for d in datasets}
    else:
        below = _descendants(datasets, edited) - edited
    for d in _tree_order(datasets):
        if d.id not in below:
            continue
        try:
            OPERATION.validate_python(d.op).check(_parent(root, resolved, d.parent_id))
        except OpNotApplicable as exc:
            raise _body_error(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "op_not_applicable",
                "op",
                f"{d.name}, below this dataset, would break: {exc}",
            ) from exc


def _names(name: str, parts: tuple) -> list[str]:
    return [name if p is None else f"{name} · {p}" for p in parts]


def _require_free_names(
    db: Session, experiment_id: uuid.UUID, names: list[str], own: Iterable[uuid.UUID] = ()
) -> None:
    taken = db.scalar(
        select(func.count()).where(
            DatasetRow.experiment_id == experiment_id,
            DatasetRow.name.in_(names),
            DatasetRow.id.not_in(list(own)),
        )
    )
    if taken:
        raise _body_error(status.HTTP_409_CONFLICT, "duplicate_name", "name", DUPLICATE_NAME)


def _group(db: Session, d: DatasetRow) -> list[DatasetRow]:
    """The dataset, or both outputs of its split, A first."""
    if d.split_id is None:
        return [d]
    return list(
        db.scalars(
            select(DatasetRow)
            .where(DatasetRow.split_id == d.split_id)
            .order_by(DatasetRow.split_group)
        )
    )


def _descendants(datasets: list[DatasetRow], ids: set[uuid.UUID]) -> set[uuid.UUID]:
    """`ids` and every dataset below them."""
    out = set(ids)
    grew = True
    while grew:
        below = {d.id for d in datasets if d.parent_id in out} - out
        out |= below
        grew = bool(below)
    return out


def _store_assignments(
    db: Session, split_id: uuid.UUID, op: Operation, parent: ResolvedDataset
) -> None:
    """The trial assignment of each session the split divides, freshly drawn."""
    for eid, a in op.assignments(parent, {}).items():
        db.add(TrialSplit(split_id=split_id, eid=eid, **a.model_dump()))


@router.get("/data", response_model=ExperimentData)
def get_data(experiment_id: uuid.UUID, db: DbDep, workspace_id: WorkspaceDep) -> ExperimentData:
    """The pool and every dataset resolved: sources, units and trials of each."""
    _require_experiment(db, workspace_id, experiment_id)
    return experiment_data(db, experiment_id)


@router.put("/pool", response_model=ExperimentData)
def save_pool(
    experiment_id: uuid.UUID, body: PoolWrite, db: DbDep, workspace_id: WorkspaceDep
) -> ExperimentData:
    """Replace the pool's items and binning defaults. Sessions new to the app have their trials
    loaded first (from IBL, so this can be slow); 502 if that fails. Datasets keep their
    operations and resolve against the new pool."""
    _require_experiment(db, workspace_id, experiment_id)
    items = list(dict.fromkeys((i.eid, i.region) for i in body.items))
    if items:
        _require_in_catalog(db, items)
    missing = sessions_without_trials(
        db, {e for e, _ in items}, rt_min_s=body.rt_min_s, rt_max_s=body.rt_max_s
    )
    db.rollback()  # end the read transaction before the (possibly slow) trial loading
    try:
        loaded = load_trials(missing, rt_min_s=body.rt_min_s, rt_max_s=body.rt_max_s)
    except Exception as exc:  # network, missing dataset, unknown fake eid
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, f"Could not load trials: {exc}") from exc

    exp = _require_experiment(db, workspace_id, experiment_id, lock=True)
    save_trials(db, loaded, rt_min_s=body.rt_min_s, rt_max_s=body.rt_max_s)
    pool = db.get(Pool, experiment_id)
    assert pool is not None
    for field, value in body.binning.model_dump().items():
        setattr(pool, field, value)
    pool.rt_min_s = body.rt_min_s
    pool.rt_max_s = body.rt_max_s
    db.execute(delete(PoolItem).where(PoolItem.experiment_id == experiment_id))
    db.add_all(PoolItem(experiment_id=experiment_id, eid=e, region=r) for e, r in items)
    _check_descendants(db, experiment_id, None)
    exp.updated_at = func.now()
    db.commit()
    return experiment_data(db, experiment_id)


@router.post("/datasets/preview", response_model=DatasetPreview)
def preview_dataset(
    experiment_id: uuid.UUID, body: DatasetDraft, db: DbDep, workspace_id: WorkspaceDep
) -> DatasetPreview:
    """What a dataset would hold, without saving it: one part, or groups A and B."""
    _require_experiment(db, workspace_id, experiment_id)
    root, _, resolved = resolve_or_409(db, experiment_id)
    parent = _parent(root, resolved, body.parent_id)
    _check_op(body.op, parent)
    stored: Assignments = {}
    if body.dataset_id is not None:
        split_id = _require_dataset(db, experiment_id, body.dataset_id).split_id
        stored = stored_assignments(db, [split_id]).get(split_id, {}) if split_id else {}
    parts = []
    for part in body.op.parts:
        r = body.op.apply(parent, part, stored)
        parts.append(PreviewPart(split_group=part, summary=r.summary(), sources=sources_of(r)))
    return DatasetPreview(parts=parts)


@router.post("/datasets", response_model=list[Dataset], status_code=status.HTTP_201_CREATED)
def create_dataset(
    experiment_id: uuid.UUID, body: DatasetWrite, db: DbDep, workspace_id: WorkspaceDep
) -> list[Dataset]:
    """One dataset, or both outputs of a split ("<name> · A", "<name> · B"). 409 if a name is
    taken; 422 for a parent outside the experiment. A split by trials stores each session's
    assignment."""
    exp = _require_experiment(db, workspace_id, experiment_id, lock=True)
    names = _names(body.name, body.op.parts)
    _require_free_names(db, experiment_id, names)
    root, _, resolved = resolve_or_409(db, experiment_id)
    parent = _parent(root, resolved, body.parent_id)
    _check_op(body.op, parent)

    split_id = None
    if len(body.op.parts) > 1:
        split = Split(experiment_id=experiment_id)
        db.add(split)
        db.flush()
        split_id = split.id
        _store_assignments(db, split_id, body.op, parent)
    created = [
        DatasetRow(
            experiment_id=experiment_id,
            name=name,
            parent_id=body.parent_id,
            op=body.op.model_dump(mode="json"),
            split_id=split_id,
            split_group=part,
        )
        for name, part in zip(names, body.op.parts, strict=True)
    ]
    db.add_all(created)
    exp.updated_at = func.now()
    db.commit()
    ids = {d.id for d in created}
    return [d for d in experiment_data(db, experiment_id).datasets if d.id in ids]


@router.put("/datasets/{dataset_id}", response_model=list[Dataset])
def update_dataset(
    experiment_id: uuid.UUID,
    dataset_id: uuid.UUID,
    body: DatasetWrite,
    db: DbDep,
    workspace_id: WorkspaceDep,
) -> list[Dataset]:
    """Edit a dataset, or both outputs of its split together. The operation keeps its number of
    outputs (422 otherwise), and the parent cannot be the dataset or one below it. A new
    operation or parent draws new trial assignments; trained models keep their snapshot."""
    exp = _require_experiment(db, workspace_id, experiment_id, lock=True)
    group = _group(db, _require_dataset(db, experiment_id, dataset_id))
    if len(body.op.parts) != len(group):
        raise _body_error(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "parts_changed",
            "op",
            "A split stays a split and a single dataset stays single; create a new dataset",
        )
    root, datasets, resolved = resolve_or_409(db, experiment_id)
    if body.parent_id in _descendants(datasets, {d.id for d in group}):
        raise _body_error(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "cycle",
            "parent_id",
            "A dataset cannot be its own parent or sit below itself",
        )
    parent = _parent(root, resolved, body.parent_id)
    _check_op(body.op, parent)
    names = _names(body.name, body.op.parts)
    _require_free_names(db, experiment_id, names, own=[d.id for d in group])

    op_json = body.op.model_dump(mode="json")
    changed = any(d.op != op_json or d.parent_id != body.parent_id for d in group)
    for d, name in zip(group, names, strict=True):
        d.name, d.parent_id, d.op, d.updated_at = name, body.parent_id, op_json, func.now()
    split_id = group[0].split_id
    if split_id is not None and changed:
        db.execute(delete(TrialSplit).where(TrialSplit.split_id == split_id))
        _store_assignments(db, split_id, body.op, parent)
    if changed:
        _check_descendants(db, experiment_id, {d.id for d in group})
    exp.updated_at = func.now()
    db.commit()
    ids = {d.id for d in group}
    return [d for d in experiment_data(db, experiment_id).datasets if d.id in ids]


@router.delete(
    "/datasets/{dataset_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={status.HTTP_409_CONFLICT: {"description": "A comparison uses it"}},
)
def delete_dataset(
    experiment_id: uuid.UUID, dataset_id: uuid.UUID, db: DbDep, workspace_id: WorkspaceDep
) -> Response:
    """Delete a dataset (both outputs, for a split) and every dataset below it. 409 while a
    comparison uses one of them. Trained models stay; their runs keep listing them."""
    exp = _require_experiment(db, workspace_id, experiment_id, lock=True)
    group = _group(db, _require_dataset(db, experiment_id, dataset_id))
    datasets = list(db.scalars(select(DatasetRow).where(DatasetRow.experiment_id == experiment_id)))
    doomed = _descendants(datasets, {d.id for d in group})
    users = db.scalars(
        select(Comparison.name).where(
            or_(Comparison.dataset_a_id.in_(doomed), Comparison.dataset_b_id.in_(doomed))
        )
    ).all()
    if users:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f"Used by comparison {', '.join(sorted(users))}. Delete the comparison first.",
        )
    split_ids = {d.split_id for d in datasets if d.id in doomed and d.split_id}
    db.execute(delete(DatasetRow).where(DatasetRow.id.in_(doomed)))
    db.execute(delete(Split).where(Split.id.in_(split_ids)))
    exp.updated_at = func.now()
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
