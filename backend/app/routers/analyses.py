"""Analyses of an experiment: two sets of trained models (A and B) compared with the
stratified Wasserstein distance between their embeddings.

Creating one takes succeeded models of the experiment with one embedding each, and warns (in
`warnings`, kept with the analysis) when they were trained with different settings. The worker
(`app.worker`) then runs it. An analysis with the same key (params, metric and model keys) that
already succeeded in the workspace lends its result instead.
"""

import json
import uuid
from collections import defaultdict
from collections.abc import Sequence
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.data.spec import ResolvedDataset, sha256_json
from app.db import get_db
from app.deps import get_workspace_id
from app.models import Analysis as AnalysisRow
from app.models import AnalysisModel as AnalysisModelRow
from app.models import Model
from app.routers.experiments import _require_experiment
from app.routers.runs import DUPLICATE_NAME, _body_error, _models, validate_params
from app.schemas.analyses import (
    Analysis,
    AnalysisCreate,
    AnalysisDetail,
    AnalysisModel,
    AnalysisParams,
    AnalysisResult,
    Headline,
)
from app.schemas.runs import ModelSummary

router = APIRouter(tags=["analyses"])

DbDep = Annotated[Session, Depends(get_db)]
WorkspaceDep = Annotated[uuid.UUID, Depends(get_workspace_id)]

BASE = "/api/experiments/{experiment_id}/analyses"
_ERRORS = {
    status.HTTP_409_CONFLICT: {"description": DUPLICATE_NAME},
    status.HTTP_422_UNPROCESSABLE_CONTENT: {
        "description": "`detail` is a list of `{type, loc, msg}`, like a validation error"
    },
}
SIDES = ("A", "B")
LABEL_NAMES = 3  # dataset names a side's label lists before "+ n more"


@router.get("/api/analyses/schema", response_model=dict[str, Any])
def analysis_schema() -> dict[str, Any]:
    """JSON Schema of `AnalysisParams`, for the New analysis form."""
    return AnalysisParams.model_json_schema()


def _unprocessable(type_: str, field: str, msg: str) -> HTTPException:
    return _body_error(status.HTTP_422_UNPROCESSABLE_CONTENT, type_, ["body", field], msg)


def _duplicate() -> HTTPException:
    return _body_error(status.HTTP_409_CONFLICT, "duplicate_name", ["body", "name"], DUPLICATE_NAME)


def model_label(m: ModelSummary) -> str:
    """The names of the datasets the model was trained for in this experiment."""
    names = dict.fromkeys(u.dataset_name for u in m.uses if u.dataset_name)
    return " / ".join(names) or "Deleted dataset"


def side_label(models: Sequence[ModelSummary], phase: str | None = None) -> str:
    names = list(dict.fromkeys(model_label(m) for m in models))
    base = (
        ", ".join(names[:LABEL_NAMES]) + f" + {len(names) - LABEL_NAMES} more"
        if len(names) > LABEL_NAMES
        else ", ".join(names)
    )
    return f"{base} ({phase})" if phase else base


def _config(m: ModelSummary) -> dict[str, str]:
    """Mode and params but the seed, each value as compact JSON."""
    values = {"mode": m.mode} | {k: v for k, v in m.params.items() if k != "seed"}
    return {k: json.dumps(v, separators=(",", ":")).strip('"') for k, v in values.items()}


def _differing(configs: Sequence[dict[str, str]]) -> list[str]:
    keys = dict.fromkeys(k for c in configs for k in c)
    return [k for k in keys if len({c.get(k) for c in configs}) > 1]


def setting_warnings(a: Sequence[ModelSummary], b: Sequence[ModelSummary]) -> list[str]:
    """What differs in the models' settings besides the seed: within a side (its spread is then
    not seed noise alone) and between the sides (their distance then mixes data and settings)."""
    out = []
    configs = {"A": [_config(m) for m in a], "B": [_config(m) for m in b]}
    for side, side_configs in configs.items():
        fields = _differing(side_configs)
        if fields:
            out.append(
                f"The {side} models differ in more than their seed ({', '.join(fields)}), so "
                f"the spread of {side} is not seed noise alone."
            )
    between = []
    for k in _differing([*configs["A"], *configs["B"]]):
        values = {s: sorted({c.get(k, "unset") for c in configs[s]}) for s in SIDES}
        if values["A"] != values["B"]:
            between.append(f"{k} {' / '.join(values['A'])} vs {' / '.join(values['B'])}")
    if between:
        out.append(
            f"A and B were trained with different settings ({'; '.join(between)}), so their "
            "distance mixes the data with the settings."
        )
    return out


def _pick(
    by_id: dict[uuid.UUID, ModelSummary], ids: list[uuid.UUID], field: str
) -> list[ModelSummary]:
    """The models of one side, in the order given, after checking each can be compared."""
    out = []
    for model_id in dict.fromkeys(ids):
        m = by_id.get(model_id)
        if m is None:
            raise _unprocessable(
                "unknown_model", field, f"Not a model of this experiment: {model_id}"
            )
        if m.status != "succeeded":
            raise _unprocessable(
                "not_trained",
                field,
                f"Model {model_label(m)} seed {m.params['seed']} is {m.status}",
            )
        if m.n_embeddings != 1:
            raise _unprocessable(
                "not_one_embedding",
                field,
                f"Model {model_label(m)} seed {m.params['seed']} is a multi-session model with "
                f"{m.n_embeddings} embeddings; an analysis compares one embedding per model.",
            )
        out.append(m)
    return out


def _check_phase_cuttable(
    db: Session,
    models: Sequence[ModelSummary],
    field: str,
) -> None:
    """Every model on a phase-cut side must be a single-source recording aligned to stimOn_times."""
    snapshots = dict(
        db.execute(
            select(Model.id, Model.dataset_snapshot).where(Model.id.in_([m.id for m in models]))
        ).all()
    )
    for m in models:
        ds = ResolvedDataset.model_validate(snapshots[m.id])
        if len(ds.sources) != 1:
            raise _unprocessable(
                "not_phase_cuttable",
                field,
                f"Model {model_label(m)} seed {m.params['seed']} merges {len(ds.sources)} "
                "sources; post-training phase cutting requires a single-source model.",
            )
        if ds.window.align_event != "stimOn_times":
            raise _unprocessable(
                "not_phase_cuttable",
                field,
                f"Model {model_label(m)} seed {m.params['seed']} is aligned to "
                f"{ds.window.align_event}; post-training phase cutting requires stimOn_times.",
            )


@router.post(BASE, response_model=Analysis, status_code=status.HTTP_201_CREATED, responses=_ERRORS)
def create_analysis(
    experiment_id: uuid.UUID, body: AnalysisCreate, db: DbDep, workspace_id: WorkspaceDep
) -> Analysis:
    """Queue the comparison of the A models with the B models. 409 when an analysis has the
    name; 422 for params out of range, a model that is not a succeeded single-embedding model
    of this experiment, a model on both sides (unless comparing two distinct phases), or a
    reference of another experiment."""
    _require_experiment(db, workspace_id, experiment_id, lock=True)
    if db.scalar(
        select(func.count()).where(
            AnalysisRow.experiment_id == experiment_id, AnalysisRow.name == body.name
        )
    ):
        raise _duplicate()
    params = validate_params(AnalysisParams, body.analysis, "analysis")
    if body.reference_analysis_id is not None and not db.scalar(
        select(func.count()).where(
            AnalysisRow.id == body.reference_analysis_id,
            AnalysisRow.experiment_id == experiment_id,
        )
    ):
        raise _unprocessable(
            "unknown_analysis", "reference_analysis_id", "Not an analysis of this experiment"
        )
    by_id = {m.id: m for m in _models(db, experiment_id)}
    sides = {
        "A": _pick(by_id, body.model_ids_a, "model_ids_a"),
        "B": _pick(by_id, body.model_ids_b, "model_ids_b"),
    }
    distinct_phases = (
        params.phase_a is not None
        and params.phase_b is not None
        and params.phase_a != params.phase_b
    )
    if {m.id for m in sides["A"]} & {m.id for m in sides["B"]} and not distinct_phases:
        raise _unprocessable("same_models", "model_ids_b", "A model cannot be on both sides")
    if params.phase_a is not None:
        _check_phase_cuttable(db, sides["A"], "model_ids_a")
    if params.phase_b is not None:
        _check_phase_cuttable(db, sides["B"], "model_ids_b")

    models = [*sides["A"], *sides["B"]]
    metric = params.sgw_metric({m.params.get("distance", "") for m in models})
    warnings = setting_warnings(sides["A"], sides["B"])
    params_json = params.model_dump(mode="json")
    key_params = {
        k: v
        for k, v in params_json.items()
        if not (k in ("phase_a", "phase_b") and v is None)
    }
    keys = {side: sorted(m.key for m in found) for side, found in sides.items()}
    key = sha256_json({"params": key_params | {"metric": metric}, **keys})
    analysis = AnalysisRow(
        workspace_id=workspace_id,
        experiment_id=experiment_id,
        reference_analysis_id=body.reference_analysis_id,
        name=body.name,
        key=key,
        label_a=side_label(sides["A"], params.phase_a),
        label_b=side_label(sides["B"], params.phase_b),
        params=params_json,
        metric=metric,
        warnings=warnings,
        status="queued",
        target=body.target,
    )
    done = db.scalar(
        select(AnalysisRow)
        .where(
            AnalysisRow.workspace_id == workspace_id,
            AnalysisRow.key == key,
            AnalysisRow.status == "succeeded",
        )
        .order_by(AnalysisRow.finished_at.desc())
        .limit(1)
    )
    if done is not None:
        for field in ("status", "result", "output_dir", "started_at", "finished_at"):
            setattr(analysis, field, getattr(done, field))
    db.add(analysis)
    db.flush()
    db.add_all(
        AnalysisModelRow(analysis_id=analysis.id, model_id=m.id, side=side, seed=m.params["seed"])
        for side, found in sides.items()
        for m in found
    )
    try:
        db.commit()
    except IntegrityError as exc:  # a concurrent request took the name
        db.rollback()
        raise _duplicate() from exc
    return _analyses(db, experiment_id, only=analysis.id)[0]


def _headline(result: dict[str, Any] | None) -> Headline | None:
    if result is None:
        return None
    return Headline.model_validate({k: result[k] for k in Headline.model_fields})


def _analyses(
    db: Session, experiment_id: uuid.UUID, only: uuid.UUID | None = None
) -> list[Analysis]:
    stmt = (
        select(AnalysisRow)
        .where(AnalysisRow.experiment_id == experiment_id)
        .order_by(AnalysisRow.created_at.desc(), AnalysisRow.id)
    )
    if only is not None:
        stmt = stmt.where(AnalysisRow.id == only)
    rows = list(db.scalars(stmt))
    summaries = {m.id: m for m in _models(db, experiment_id)}
    models: dict[uuid.UUID, list[AnalysisModel]] = defaultdict(list)
    for am, model_status in db.execute(
        select(AnalysisModelRow, Model.status)
        .join(Model, Model.id == AnalysisModelRow.model_id)
        .where(AnalysisModelRow.analysis_id.in_([a.id for a in rows]))
        .order_by(AnalysisModelRow.side, AnalysisModelRow.seed, AnalysisModelRow.model_id)
    ):
        summary = summaries.get(am.model_id)
        models[am.analysis_id].append(
            AnalysisModel(
                model_id=am.model_id,
                side=am.side,
                seed=am.seed,
                label=model_label(summary) if summary else "Deleted dataset",
                status=model_status,
            )
        )
    return [
        Analysis(
            **{f: getattr(a, f) for f in Analysis.model_fields if f not in ("models", "headline")},
            models=models[a.id],
            headline=_headline(a.result),
        )
        for a in rows
    ]


@router.get(BASE, response_model=list[Analysis])
def list_analyses(
    experiment_id: uuid.UUID, db: DbDep, workspace_id: WorkspaceDep
) -> list[Analysis]:
    """The experiment's analyses, newest first, with their models' status and headline."""
    _require_experiment(db, workspace_id, experiment_id)
    return _analyses(db, experiment_id)


@router.get(BASE + "/{analysis_id}", response_model=AnalysisDetail)
def get_analysis(
    experiment_id: uuid.UUID, analysis_id: uuid.UUID, db: DbDep, workspace_id: WorkspaceDep
) -> AnalysisDetail:
    """One analysis with its full result."""
    _require_experiment(db, workspace_id, experiment_id)
    found = _analyses(db, experiment_id, only=analysis_id)
    if not found:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Analysis not found")
    row = db.get(AnalysisRow, analysis_id)
    assert row is not None
    return AnalysisDetail(
        **found[0].model_dump(),
        output_dir=row.output_dir,
        result=AnalysisResult.model_validate(row.result) if row.result is not None else None,
    )


@router.delete(BASE + "/{analysis_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_analysis(
    experiment_id: uuid.UUID, analysis_id: uuid.UUID, db: DbDep, workspace_id: WorkspaceDep
) -> Response:
    """Delete the analysis. Its models stay, and so do its files."""
    _require_experiment(db, workspace_id, experiment_id, lock=True)
    row = db.scalar(
        select(AnalysisRow).where(
            AnalysisRow.id == analysis_id, AnalysisRow.experiment_id == experiment_id
        )
    )
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Analysis not found")
    db.delete(row)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
