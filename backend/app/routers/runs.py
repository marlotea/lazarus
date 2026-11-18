"""CEBRA runs: the parameter schema that drives the form, and listing, queueing and reading
runs.

Queueing only inserts a `queued` row with a snapshot of its inputs; the worker
(`app.worker`) does the preprocessing and training. A request never trains anything.
"""

import uuid
from typing import Annotated, Any, TypeVar

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ValidationError
from sqlalchemy import exists, select, tuple_
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db import get_db
from app.deps import get_workspace_id
from app.models import Comparison, ComparisonMember, IblSession, IblSessionRegion, TrialSplit
from app.models import Run as RunRow
from app.models import RunOutput as RunOutputRow
from app.routers.experiments import _require_experiment
from app.schemas.cebra import PARAMS_BY_MODE, CebraModeSchemas, CebraSchema
from app.schemas.preprocess import PreprocessParams
from app.schemas.runs import Run, RunCreate, RunDetail, RunDetailInput, RunInput, RunOutput

router = APIRouter(tags=["runs"])

DbDep = Annotated[Session, Depends(get_db)]
WorkspaceDep = Annotated[uuid.UUID, Depends(get_workspace_id)]

DUPLICATE_NAME = "Name already used in this experiment"
NO_CATALOG_INFO = dict.fromkeys(("subject", "lab", "session_date", "n_good_units"))

M = TypeVar("M", bound=BaseModel)

_ERROR_RESPONSE = {
    "description": "`detail` is a list of `{type, loc, msg}`, like a validation error",
}


@router.get("/api/cebra/schema", response_model=CebraSchema, tags=["cebra"])
def cebra_schema() -> CebraSchema:
    """JSON Schema of each mode's CEBRA params and of the preprocessing params, built from
    the Pydantic models. The mode's hidden CEBRA arguments are not part of it."""
    return CebraSchema(
        modes=CebraModeSchemas(
            **{mode: model.model_json_schema() for mode, model in PARAMS_BY_MODE.items()}
        ),
        preprocess=PreprocessParams.model_json_schema(),
    )


def _json_safe(ctx: dict[str, Any]) -> dict[str, Any]:
    return {
        k: v if isinstance(v, str | int | float | bool | None) else str(v) for k, v in ctx.items()
    }


def _validate(
    model: type[M], data: dict[str, Any], section: str
) -> tuple[M | None, list[dict[str, Any]]]:
    """Validate one part of the body. Errors get `loc = ["body", section, *field_loc]`; a
    model-level error that names a field in `ctx.field` is attached to that field."""
    try:
        return model.model_validate(data), []
    except ValidationError as exc:
        errors = []
        for err in exc.errors(include_url=False):
            loc = tuple(err["loc"])
            ctx = err.get("ctx") or {}
            if not loc and isinstance(ctx.get("field"), str):
                loc = (ctx["field"],)
            out = {
                "type": err["type"],
                "loc": ["body", section, *loc],
                "msg": err["msg"],
                "input": err.get("input"),
            }
            if ctx:
                out["ctx"] = _json_safe(ctx)
            errors.append(out)
        return None, errors


def _body_error(status_code: int, type_: str, loc: list[str], msg: str) -> HTTPException:
    return HTTPException(status_code, [{"type": type_, "loc": loc, "msg": msg}])


@router.get("/api/experiments/{experiment_id}/runs", response_model=list[Run])
def list_runs(experiment_id: uuid.UUID, db: DbDep, workspace_id: WorkspaceDep) -> list[Run]:
    """The experiment's runs, newest first."""
    _require_experiment(db, workspace_id, experiment_id)
    rows = db.scalars(
        select(RunRow)
        .where(RunRow.experiment_id == experiment_id)
        .order_by(RunRow.created_at.desc(), RunRow.id)
    )
    return [Run.model_validate(r, from_attributes=True) for r in rows]


@router.post(
    "/api/experiments/{experiment_id}/runs",
    response_model=Run,
    status_code=status.HTTP_201_CREATED,
    responses={
        status.HTTP_409_CONFLICT: _ERROR_RESPONSE | {"description": DUPLICATE_NAME},
    },
)
def create_run(
    experiment_id: uuid.UUID, body: RunCreate, db: DbDep, workspace_id: WorkspaceDep
) -> Run:
    """Queue a CEBRA run on the chosen comparisons of the experiment.

    Validates `params` against the mode's model and `preprocess` (422), rejects a name
    already used in the experiment (409) and comparisons of another experiment or without
    data (422), snapshots one entry per model (each member of each comparison, with its
    split) into `inputs`, and inserts the run as `queued` with `progress.total` = models."""
    # Lock the experiment so the comparisons cannot change while the snapshot is taken.
    _require_experiment(db, workspace_id, experiment_id, lock=True)

    params, param_errors = _validate(PARAMS_BY_MODE[body.mode], body.params, "params")
    preprocess, pre_errors = _validate(PreprocessParams, body.preprocess, "preprocess")
    if param_errors or pre_errors:
        raise RequestValidationError(param_errors + pre_errors)
    assert params is not None and preprocess is not None

    taken = db.scalar(
        select(exists().where(RunRow.experiment_id == experiment_id, RunRow.name == body.name))
    )
    if taken:
        raise _body_error(
            status.HTTP_409_CONFLICT, "duplicate_name", ["body", "name"], DUPLICATE_NAME
        )

    wanted = list(dict.fromkeys(body.comparison_ids))
    found = set(
        db.scalars(
            select(Comparison.id).where(
                Comparison.experiment_id == experiment_id, Comparison.id.in_(wanted)
            )
        )
    )
    unknown = [str(c) for c in wanted if c not in found]
    if unknown:
        raise _body_error(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "unknown_comparison",
            ["body", "comparison_ids"],
            f"Not comparisons of this experiment: {', '.join(unknown)}",
        )

    inputs = [
        RunInput.model_validate(m, from_attributes=True).model_dump(mode="json")
        for m in db.execute(
            select(
                Comparison.id.label("comparison_id"),
                Comparison.name.label("comparison_name"),
                ComparisonMember.split_group,
                ComparisonMember.eid,
                ComparisonMember.region,
                ComparisonMember.split_id,
            )
            .join(ComparisonMember, ComparisonMember.comparison_id == Comparison.id)
            .join(IblSession, IblSession.eid == ComparisonMember.eid)
            .where(Comparison.id.in_(wanted))
            .order_by(
                Comparison.created_at,
                Comparison.id,
                IblSession.subject,
                IblSession.session_date,
                ComparisonMember.eid,
                ComparisonMember.region,
                ComparisonMember.split_group,
            )
        )
    ]
    if not inputs:
        raise _body_error(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "no_items",
            ["body", "comparison_ids"],
            "The chosen comparisons have no data",
        )

    run = RunRow(
        workspace_id=workspace_id,
        experiment_id=experiment_id,
        stage="cebra",
        name=body.name,
        mode=body.mode,
        params=params.model_dump(mode="json"),
        preprocess=preprocess.model_dump(mode="json"),
        inputs=inputs,
        status="queued",
        progress={"done": 0, "total": len(inputs)},
    )
    db.add(run)
    try:
        db.commit()
    except IntegrityError as exc:  # a concurrent request took the name
        db.rollback()
        raise _body_error(
            status.HTTP_409_CONFLICT, "duplicate_name", ["body", "name"], DUPLICATE_NAME
        ) from exc
    db.refresh(run)
    return Run.model_validate(run, from_attributes=True)


@router.get("/api/experiments/{experiment_id}/runs/{run_id}", response_model=RunDetail)
def get_run(
    experiment_id: uuid.UUID, run_id: uuid.UUID, db: DbDep, workspace_id: WorkspaceDep
) -> RunDetail:
    """One run with catalog info and split seeds for its snapshot entries, and the models
    trained so far."""
    _require_experiment(db, workspace_id, experiment_id)
    row = db.scalar(
        select(RunRow).where(RunRow.id == run_id, RunRow.experiment_id == experiment_id)
    )
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Run not found")
    run = Run.model_validate(row, from_attributes=True)

    items = list({(i.eid, i.region) for i in run.inputs})
    catalog = {
        (eid, region): {"subject": sub, "lab": lab, "session_date": day, "n_good_units": n}
        for eid, region, sub, lab, day, n in db.execute(
            select(
                IblSessionRegion.eid,
                IblSessionRegion.region,
                IblSession.subject,
                IblSession.lab,
                IblSession.session_date,
                IblSessionRegion.n_good_units,
            )
            .join(IblSession, IblSession.eid == IblSessionRegion.eid)
            .where(tuple_(IblSessionRegion.eid, IblSessionRegion.region).in_(items))
        )
    }
    split_ids = {i.split_id for i in run.inputs if i.split_id is not None}
    seeds = dict(
        db.execute(select(TrialSplit.id, TrialSplit.seed).where(TrialSplit.id.in_(split_ids))).all()
    )
    inputs = [
        RunDetailInput(
            **i.model_dump(),
            **catalog.get((i.eid, i.region), NO_CATALOG_INFO),
            split_seed=seeds.get(i.split_id),
        )
        for i in run.inputs
    ]
    outputs = db.scalars(
        select(RunOutputRow).where(RunOutputRow.run_id == run_id).order_by(RunOutputRow.created_at)
    )
    return RunDetail(
        **run.model_dump(exclude={"inputs"}),
        inputs=inputs,
        outputs=[RunOutput.model_validate(o, from_attributes=True) for o in outputs],
    )
