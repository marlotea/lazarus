import uuid
from datetime import date, datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, StringConstraints

from app.schemas.cebra import Mode
from app.schemas.comparisons import SplitGroup

RunName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
RunStatus = Literal["queued", "running", "succeeded", "failed"]


class RunCreate(BaseModel):
    """Queue a run on the chosen comparisons. `params` and `preprocess` are validated against
    the mode's model from `GET /api/cebra/schema`; omitted fields take their defaults.
    Validation errors use `loc = ["body", "params" | "preprocess", <field>]`, so each maps
    onto one form field."""

    name: RunName
    mode: Mode
    comparison_ids: list[uuid.UUID] = Field(min_length=1)
    params: dict[str, Any] = Field(default_factory=dict)
    preprocess: dict[str, Any] = Field(default_factory=dict)


class RunInput(BaseModel):
    """One model of the run's input snapshot. `split_id` is the split the session had at queue
    time (null: the model trains on all valid trials of the session)."""

    comparison_id: uuid.UUID
    comparison_name: str
    split_group: SplitGroup
    eid: uuid.UUID
    region: str
    split_id: uuid.UUID | None


class RunProgress(BaseModel):
    done: int
    total: int  # one per input (model)


class Run(BaseModel):
    id: uuid.UUID
    experiment_id: uuid.UUID
    stage: Literal["cebra"]
    name: str
    mode: Mode
    params: dict[str, Any]
    preprocess: dict[str, Any]
    inputs: list[RunInput]
    status: RunStatus
    progress: RunProgress
    error: str | None
    output_dir: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class RunDetailInput(RunInput):
    """A snapshot entry with its catalog info (null if the item left the catalog) and the
    seed of its split (null without a split, or if the split was deleted with its
    comparison)."""

    subject: str | None
    lab: str | None
    session_date: date | None
    n_good_units: int | None
    split_seed: int | None


class RunOutput(BaseModel):
    """One trained model."""

    comparison_id: uuid.UUID
    split_group: SplitGroup
    eid: uuid.UUID
    region: str
    n_units: int | None
    n_samples: int | None
    final_loss: float | None


class RunDetail(Run):
    inputs: list[RunDetailInput]
    outputs: list[RunOutput]
