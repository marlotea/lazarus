"""Comparisons of an experiment: dataset A vs dataset B."""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db import get_db
from app.deps import get_workspace_id
from app.models import Comparison as ComparisonRow
from app.models import Dataset
from app.routers.experiments import _require_experiment
from app.schemas.comparisons import Comparison, ComparisonWrite

router = APIRouter(prefix="/api/experiments/{experiment_id}/comparisons", tags=["comparisons"])

DbDep = Annotated[Session, Depends(get_db)]
WorkspaceDep = Annotated[uuid.UUID, Depends(get_workspace_id)]

DUPLICATE_NAME = "Name already used in this experiment"
_CONFLICT = {status.HTTP_409_CONFLICT: {"description": DUPLICATE_NAME}}


def _require_comparison(
    db: Session, experiment_id: uuid.UUID, comparison_id: uuid.UUID
) -> ComparisonRow:
    comp = db.scalar(
        select(ComparisonRow).where(
            ComparisonRow.id == comparison_id, ComparisonRow.experiment_id == experiment_id
        )
    )
    if comp is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Comparison not found")
    return comp


def _check(db: Session, experiment_id: uuid.UUID, body: ComparisonWrite, own: uuid.UUID | None):
    for field in ("dataset_a_id", "dataset_b_id"):
        found = db.scalar(
            select(Dataset.id).where(
                Dataset.id == getattr(body, field), Dataset.experiment_id == experiment_id
            )
        )
        if found is None:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                [
                    {
                        "type": "unknown_dataset",
                        "loc": ["body", field],
                        "msg": "Not a dataset of this experiment",
                    }
                ],
            )
    same_name = [ComparisonRow.experiment_id == experiment_id, ComparisonRow.name == body.name]
    if own is not None:
        same_name.append(ComparisonRow.id != own)
    if db.scalar(select(func.count()).where(*same_name)):
        raise _duplicate()


def _duplicate() -> HTTPException:
    return HTTPException(
        status.HTTP_409_CONFLICT,
        [{"type": "duplicate_name", "loc": ["body", "name"], "msg": DUPLICATE_NAME}],
    )


def _commit(db: Session) -> None:
    try:
        db.commit()
    except IntegrityError as exc:  # a concurrent request took the name
        db.rollback()
        raise _duplicate() from exc


@router.get("", response_model=list[Comparison])
def list_comparisons(
    experiment_id: uuid.UUID, db: DbDep, workspace_id: WorkspaceDep
) -> list[Comparison]:
    """The experiment's comparisons, oldest first."""
    _require_experiment(db, workspace_id, experiment_id)
    rows = db.scalars(
        select(ComparisonRow)
        .where(ComparisonRow.experiment_id == experiment_id)
        .order_by(ComparisonRow.created_at, ComparisonRow.id)
    )
    return [Comparison.model_validate(c, from_attributes=True) for c in rows]


@router.post(
    "", response_model=Comparison, status_code=status.HTTP_201_CREATED, responses=_CONFLICT
)
def create_comparison(
    experiment_id: uuid.UUID, body: ComparisonWrite, db: DbDep, workspace_id: WorkspaceDep
) -> Comparison:
    """Dataset A vs dataset B, both of this experiment (422 otherwise). 409 for a taken name."""
    _require_experiment(db, workspace_id, experiment_id, lock=True)
    _check(db, experiment_id, body, None)
    comp = ComparisonRow(experiment_id=experiment_id, **body.model_dump())
    db.add(comp)
    _commit(db)
    return Comparison.model_validate(comp, from_attributes=True)


@router.put("/{comparison_id}", response_model=Comparison, responses=_CONFLICT)
def replace_comparison(
    experiment_id: uuid.UUID,
    comparison_id: uuid.UUID,
    body: ComparisonWrite,
    db: DbDep,
    workspace_id: WorkspaceDep,
) -> Comparison:
    _require_experiment(db, workspace_id, experiment_id, lock=True)
    comp = _require_comparison(db, experiment_id, comparison_id)
    _check(db, experiment_id, body, comparison_id)
    for field, value in body.model_dump().items():
        setattr(comp, field, value)
    comp.updated_at = func.now()
    _commit(db)
    db.refresh(comp)
    return Comparison.model_validate(comp, from_attributes=True)


@router.delete("/{comparison_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_comparison(
    experiment_id: uuid.UUID, comparison_id: uuid.UUID, db: DbDep, workspace_id: WorkspaceDep
) -> Response:
    """Delete the pair. Its datasets and their models stay."""
    _require_experiment(db, workspace_id, experiment_id, lock=True)
    db.delete(_require_comparison(db, experiment_id, comparison_id))
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
