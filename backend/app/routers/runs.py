"""Models and runs. A model is one CEBRA config on one resolved dataset, identified by its key
in the workspace; a run is the batch one queue action asked for.

Queueing resolves each picked dataset, splits it into training units (one per source until a
merge joins them) and keys each unit with the config. A key the workspace already has is
reused and trains nothing; a failed one is queued again. The worker (`app.worker`) trains
queued models; a request never trains anything.
"""

import uuid
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Annotated, Any, TypeVar

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ValidationError
from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.data.spec import MultiSession, ResolvedDataset, model_key, sha256_json, training_problem
from app.db import get_db
from app.deps import get_workspace_id
from app.models import Dataset, Model, ModelOutput, RunModel
from app.models import Run as RunRow
from app.routers.data import resolve_or_409
from app.routers.experiments import _require_experiment
from app.schemas.binning import Binning
from app.schemas.cebra import PARAMS_BY_MODE, CebraModeSchemas, CebraParams, CebraSchema
from app.schemas.datasets import sources_of
from app.schemas.runs import (
    ModelDetail,
    ModelSummary,
    ModelUse,
    PlannedModel,
    Run,
    RunCreate,
    RunDetail,
    RunPlan,
    RunProgress,
    Status,
    TrainRequest,
)
from app.schemas.runs import ModelOutput as ModelOutputOut

router = APIRouter(tags=["runs"])

DbDep = Annotated[Session, Depends(get_db)]
WorkspaceDep = Annotated[uuid.UUID, Depends(get_workspace_id)]

DUPLICATE_NAME = "Name already used in this experiment"

M = TypeVar("M", bound=BaseModel)

_ERROR_RESPONSE = {
    "description": "`detail` is a list of `{type, loc, msg}`, like a validation error",
}


@router.get("/api/cebra/schema", response_model=CebraSchema, tags=["cebra"])
def cebra_schema() -> CebraSchema:
    """JSON Schema of each mode's CEBRA params and of the pool's binning, built from the
    Pydantic models. The mode's hidden CEBRA arguments are not part of it."""
    return CebraSchema(
        modes=CebraModeSchemas(
            **{mode: model.model_json_schema() for mode, model in PARAMS_BY_MODE.items()}
        ),
        binning=Binning.model_json_schema(),
    )


def _json_safe(ctx: dict[str, Any]) -> dict[str, Any]:
    return {
        k: v if isinstance(v, str | int | float | bool | None) else str(v) for k, v in ctx.items()
    }


def validate_params(model: type[M], data: dict[str, Any], field: str = "params") -> M:
    """Errors get `loc = ["body", field, *field_loc]`; a model-level error that names a
    field in `ctx.field` is attached to that field."""
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        errors = []
        for err in exc.errors(include_url=False):
            loc = tuple(err["loc"])
            ctx = err.get("ctx") or {}
            if not loc and isinstance(ctx.get("field"), str):
                loc = (ctx["field"],)
            out = {
                "type": err["type"],
                "loc": ["body", field, *loc],
                "msg": err["msg"],
                "input": err.get("input"),
            }
            if ctx:
                out["ctx"] = _json_safe(ctx)
            errors.append(out)
        raise RequestValidationError(errors) from exc


def _body_error(status_code: int, type_: str, loc: list[str], msg: str) -> HTTPException:
    return HTTPException(status_code, [{"type": type_, "loc": loc, "msg": msg}])


def run_status(statuses: Iterable[str]) -> tuple[Status, RunProgress]:
    """A run is queued until any of its models starts, running while any is queued or running,
    then failed if any failed, else succeeded."""
    s = list(statuses)
    done = sum(x in ("succeeded", "failed") for x in s)
    progress = RunProgress(done=done, total=len(s))
    if all(x == "queued" for x in s):
        return "queued", progress
    if any(x in ("queued", "running") for x in s):
        return "running", progress
    return ("failed" if "failed" in s else "succeeded"), progress


@dataclass(frozen=True)
class _Entry:
    dataset_id: uuid.UUID
    unit: ResolvedDataset
    params: dict[str, Any]  # with this entry's seed
    key: str

    @property
    def seed(self) -> int:
        return self.params["seed"]


@dataclass(frozen=True)
class _Plan:
    entries: list[_Entry]
    existing: dict[str, Model]

    def reused(self) -> list[bool]:
        """Per entry: a usable model has its key already, or an earlier entry trains it."""
        seen: set[str] = set()
        out = []
        for e in self.entries:
            m = self.existing.get(e.key)
            out.append(e.key in seen or (m is not None and m.status != "failed"))
            seen.add(e.key)
        return out


def _require_trainable(unit: ResolvedDataset, mode: str, params: CebraParams) -> None:
    """422 when the dataset and the config cannot go together (the rules live in
    `app.data.spec.training_problem`), on the field the problem names."""
    problem = training_problem(unit, mode, params)
    if problem is None:
        return
    loc = ["body", "params", problem.field] if problem.in_params else ["body", problem.field]
    raise _body_error(status.HTTP_422_UNPROCESSABLE_CONTENT, "untrainable", loc, problem.message)


SEED_MAX = 2**32 - 1


def _plan(
    db: Session, workspace_id: uuid.UUID, experiment_id: uuid.UUID, body: TrainRequest
) -> _Plan:
    """One entry per dataset, training unit and seed, in that order."""
    validated = validate_params(PARAMS_BY_MODE[body.mode], body.params)
    params = validated.model_dump(mode="json")
    if validated.seed + body.n_seeds - 1 > SEED_MAX:
        raise _body_error(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "seed_range",
            ["body", "n_seeds"],
            f"Seeds run from the config's seed up to at most {SEED_MAX}",
        )
    seeded = [params | {"seed": validated.seed + i} for i in range(body.n_seeds)]
    _, _, resolved = resolve_or_409(db, experiment_id)
    wanted = list(dict.fromkeys(body.dataset_ids))
    unknown = [str(d) for d in wanted if d not in resolved]
    if unknown:
        raise _body_error(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "unknown_dataset",
            ["body", "dataset_ids"],
            f"Not datasets of this experiment: {', '.join(unknown)}",
        )
    entries = [
        _Entry(d, unit, p, model_key(unit, body.mode, p))
        for d in wanted
        for unit in resolved[d].training_units()
        for p in seeded
    ]
    if not entries:
        raise _body_error(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "no_data",
            ["body", "dataset_ids"],
            "The chosen datasets have no data",
        )
    for e in entries:
        _require_trainable(e.unit, body.mode, validated)
    existing = {
        m.key: m
        for m in db.scalars(
            select(Model).where(
                Model.workspace_id == workspace_id, Model.key.in_({e.key for e in entries})
            )
        )
    }
    return _Plan(entries, existing)


@router.post("/api/experiments/{experiment_id}/runs/plan", response_model=RunPlan)
def plan_run(
    experiment_id: uuid.UUID, body: TrainRequest, db: DbDep, workspace_id: WorkspaceDep
) -> RunPlan:
    """The models queueing this would ask for, and which of them it would reuse."""
    _require_experiment(db, workspace_id, experiment_id)
    plan = _plan(db, workspace_id, experiment_id, body)
    reused = plan.reused()
    models = [
        PlannedModel(
            dataset_id=e.dataset_id,
            seed=e.seed,
            key=e.key,
            sources=sources_of(e.unit),
            model_id=plan.existing[e.key].id if e.key in plan.existing else None,
            reused=r,
        )
        for e, r in zip(plan.entries, reused, strict=True)
    ]
    return RunPlan(models=models, new=reused.count(False), reused=reused.count(True))


def _queue_model(
    db: Session, workspace_id: uuid.UUID, mode: str, target: str, plan: _Plan, e: _Entry
):
    """The id of the model for `e`, inserted or queued again if needed; and whether it was
    already there to reuse."""
    m = plan.existing.get(e.key)
    if m is not None and m.status != "failed":
        return m.id, True
    if m is not None:  # failed: train it again
        db.execute(
            update(Model)
            .where(Model.id == m.id)
            .values(
                status="queued",
                target=target,
                slurm_job_id=None,
                error=None,
                started_at=None,
                finished_at=None,
            )
        )
        return m.id, False
    stmt = (
        insert(Model)
        .values(
            workspace_id=workspace_id,
            key=e.key,
            mode=mode,
            params=e.params,
            dataset_snapshot=e.unit.model_dump(mode="json"),
            status="queued",
            target=target,
        )
        .on_conflict_do_nothing(index_elements=[Model.workspace_id, Model.key])
        .returning(Model.id)
    )
    new_id = db.scalar(stmt)
    if new_id is not None:
        return new_id, False
    # Another request inserted the key since the plan read it.
    return db.scalar(
        select(Model.id).where(Model.workspace_id == workspace_id, Model.key == e.key)
    ), True


def run_name_taken(db: Session, experiment_id: uuid.UUID, name: str) -> bool:
    return bool(
        db.scalar(
            select(func.count()).where(RunRow.experiment_id == experiment_id, RunRow.name == name)
        )
    )


def insert_run(
    db: Session,
    workspace_id: uuid.UUID,
    experiment_id: uuid.UUID,
    name: str,
    mode: str,
    plan: _Plan,
    target: str = "local",
) -> tuple[RunRow, list[uuid.UUID]]:
    """The run and one `run_models` row per entry of the plan, queueing the models the
    workspace lacks; returns the run and each entry's model id. Not committed."""
    run = RunRow(experiment_id=experiment_id, name=name)
    db.add(run)
    db.flush()
    ids: dict[str, uuid.UUID] = {}
    for e in plan.entries:
        if e.key in ids:
            model_id, reused = ids[e.key], True
        else:
            model_id, reused = _queue_model(db, workspace_id, mode, target, plan, e)
            ids[e.key] = model_id
        db.add(RunModel(run_id=run.id, model_id=model_id, dataset_id=e.dataset_id, reused=reused))
    db.flush()
    return run, [ids[e.key] for e in plan.entries]


@router.post(
    "/api/experiments/{experiment_id}/runs",
    response_model=Run,
    status_code=status.HTTP_201_CREATED,
    responses={status.HTTP_409_CONFLICT: _ERROR_RESPONSE | {"description": DUPLICATE_NAME}},
)
def create_run(
    experiment_id: uuid.UUID, body: RunCreate, db: DbDep, workspace_id: WorkspaceDep
) -> Run:
    """Queue one config on the chosen datasets of the experiment.

    Validates `params` against the mode's model (422), rejects a name already used in the
    experiment (409) and datasets of another experiment or without data (422). Inserts the run
    and one `run_models` row per model, creating the models the workspace does not have."""
    # Lock the experiment so its datasets cannot change while the snapshots are taken.
    _require_experiment(db, workspace_id, experiment_id, lock=True)
    if run_name_taken(db, experiment_id, body.name):
        raise _body_error(
            status.HTTP_409_CONFLICT, "duplicate_name", ["body", "name"], DUPLICATE_NAME
        )
    plan = _plan(db, workspace_id, experiment_id, body)
    run, _ = insert_run(db, workspace_id, experiment_id, body.name, body.mode, plan, body.target)
    try:
        db.commit()
    except IntegrityError as exc:  # a concurrent request took the name
        db.rollback()
        raise _body_error(
            status.HTTP_409_CONFLICT, "duplicate_name", ["body", "name"], DUPLICATE_NAME
        ) from exc
    return _runs(db, experiment_id, only=run.id)[0]


def _runs(db: Session, experiment_id: uuid.UUID, only: uuid.UUID | None = None) -> list[Run]:
    stmt = (
        select(RunRow, Model.status, Model.mode, RunModel.reused)
        .join(RunModel, RunModel.run_id == RunRow.id)
        .join(Model, Model.id == RunModel.model_id)
        .where(RunRow.experiment_id == experiment_id)
        .order_by(RunRow.created_at.desc(), RunRow.id)
    )
    if only is not None:
        stmt = stmt.where(RunRow.id == only)
    rows: dict[uuid.UUID, tuple[RunRow, list[tuple[str, str, bool]]]] = {}
    for run, st, mode, reused in db.execute(stmt):
        rows.setdefault(run.id, (run, []))[1].append((st, mode, reused))
    out = []
    for run, models in rows.values():
        status_, progress = run_status(st for st, _, _ in models)
        out.append(
            Run(
                id=run.id,
                name=run.name,
                created_at=run.created_at,
                mode=models[0][1],
                status=status_,
                progress=progress,
                reused=sum(r for _, _, r in models),
            )
        )
    return out


def _models(
    db: Session, experiment_id: uuid.UUID, run_id: uuid.UUID | None = None
) -> list[ModelSummary]:
    """Models the experiment's runs (or one run) asked for, newest first, each with every use
    in the experiment."""
    uses: dict[uuid.UUID, list[ModelUse]] = defaultdict(list)
    for rm, run_name, dataset_name in db.execute(
        select(RunModel, RunRow.name, Dataset.name)
        .join(RunRow, RunRow.id == RunModel.run_id)
        .outerjoin(Dataset, Dataset.id == RunModel.dataset_id)
        .where(RunRow.experiment_id == experiment_id)
        .order_by(RunRow.created_at, RunModel.id)
    ):
        uses[rm.model_id].append(
            ModelUse(
                run_id=rm.run_id,
                run_name=run_name,
                dataset_id=rm.dataset_id,
                dataset_name=dataset_name,
                reused=rm.reused,
            )
        )
    ids = [m for m, u in uses.items() if run_id is None or any(x.run_id == run_id for x in u)]
    models = db.scalars(
        select(Model).where(Model.id.in_(ids)).order_by(Model.created_at.desc(), Model.id)
    )
    return [_summary(m, uses[m.id]) for m in models]


COMPUTED = ("data_key", "config_key", "n_embeddings", "sources", "uses")


def config_key(mode: str, params: dict[str, Any]) -> str:
    """The config without its seed: equal for the seeds of one config."""
    return sha256_json({"mode": mode, "params": {k: v for k, v in params.items() if k != "seed"}})


def n_embeddings(dataset: ResolvedDataset) -> int:
    """A multi-session model embeds each session on its own; any other model has one."""
    if isinstance(dataset.merge, MultiSession):
        return len({s.eid for s in dataset.sources})
    return 1


def _summary(m: Model, uses: list[ModelUse]) -> ModelSummary:
    dataset = ResolvedDataset.model_validate(m.dataset_snapshot)
    return ModelSummary(
        **{f: getattr(m, f) for f in ModelSummary.model_fields if f not in COMPUTED},
        data_key=dataset.key,
        config_key=config_key(m.mode, m.params),
        n_embeddings=n_embeddings(dataset),
        sources=sources_of(dataset),
        uses=uses,
    )


@router.get("/api/experiments/{experiment_id}/runs", response_model=list[Run])
def list_runs(experiment_id: uuid.UUID, db: DbDep, workspace_id: WorkspaceDep) -> list[Run]:
    """The experiment's runs, newest first, with the status their models add up to."""
    _require_experiment(db, workspace_id, experiment_id)
    return _runs(db, experiment_id)


@router.get("/api/experiments/{experiment_id}/runs/{run_id}", response_model=RunDetail)
def get_run(
    experiment_id: uuid.UUID, run_id: uuid.UUID, db: DbDep, workspace_id: WorkspaceDep
) -> RunDetail:
    """One run and its models; each model's uses say which of them this run reused."""
    _require_experiment(db, workspace_id, experiment_id)
    runs = _runs(db, experiment_id, only=run_id)
    if not runs:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Run not found")
    return RunDetail(**runs[0].model_dump(), models=_models(db, experiment_id, run_id))


@router.get("/api/experiments/{experiment_id}/models", response_model=list[ModelSummary])
def list_models(
    experiment_id: uuid.UUID, db: DbDep, workspace_id: WorkspaceDep
) -> list[ModelSummary]:
    """Every model the experiment's runs asked for, newest first."""
    _require_experiment(db, workspace_id, experiment_id)
    return _models(db, experiment_id)


@router.get("/api/experiments/{experiment_id}/models/{model_id}", response_model=ModelDetail)
def get_model(
    experiment_id: uuid.UUID, model_id: uuid.UUID, db: DbDep, workspace_id: WorkspaceDep
) -> ModelDetail:
    """One model of the experiment: its dataset snapshot, config, outputs and error."""
    _require_experiment(db, workspace_id, experiment_id)
    summary = next((m for m in _models(db, experiment_id) if m.id == model_id), None)
    if summary is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Model not found")
    m = db.get(Model, model_id)
    assert m is not None
    snapshot = ResolvedDataset.model_validate(m.dataset_snapshot)
    rows = db.scalars(select(ModelOutput).where(ModelOutput.model_id == model_id))
    # In the dataset's source order: a merged model writes its rows in one transaction, so
    # created_at cannot order them.
    order = {(s.eid, s.region): i for i, s in enumerate(snapshot.sources)}
    outputs = sorted(rows, key=lambda o: order.get((o.eid, o.region), len(order)))
    return ModelDetail(
        **summary.model_dump(),
        merge=snapshot.merge,
        window=snapshot.window,
        bin_size_ms=snapshot.bin_size_ms,
        output_dir=m.output_dir,
        model_path=m.model_path,
        outputs=[ModelOutputOut.model_validate(o, from_attributes=True) for o in outputs],
    )
