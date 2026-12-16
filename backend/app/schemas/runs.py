import uuid
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, StringConstraints

from app.data.spec import Merge
from app.schemas.binning import Window
from app.schemas.cebra import Mode
from app.schemas.datasets import SourceInfo

RunName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
Status = Literal["queued", "running", "succeeded", "failed"]
Target = Literal["local", "arc"]


class TrainRequest(BaseModel):
    """One config for several datasets. `params` is validated against the mode's model from
    `GET /api/cebra/schema`; omitted fields take their defaults. Validation errors use
    `loc = ["body", "params", <field>]`, so each maps onto one form field."""

    mode: Mode
    dataset_ids: list[uuid.UUID] = Field(min_length=1)
    params: dict[str, Any] = Field(default_factory=dict)
    # Seeds params.seed, params.seed + 1, ...: one model each, for comparing seeds.
    n_seeds: int = Field(1, ge=1, le=20)
    # Where the models it queues train: this machine (app.worker) or UBC ARC (app.arc).
    target: Target = "local"


class RunCreate(TrainRequest):
    name: RunName


class PlannedModel(BaseModel):
    dataset_id: uuid.UUID
    seed: int
    key: str
    sources: list[SourceInfo]  # one, or every source of a merged dataset
    model_id: uuid.UUID | None  # set when a model with this key exists
    reused: bool


class RunPlan(BaseModel):
    """What queueing would do: one entry per model, and how many train vs are reused."""

    models: list[PlannedModel]
    new: int
    reused: int


class RunProgress(BaseModel):
    done: int  # models succeeded or failed
    total: int


class Run(BaseModel):
    """A batch of models. Its status follows from theirs."""

    id: uuid.UUID
    name: str
    created_at: datetime
    mode: Mode
    status: Status
    progress: RunProgress
    reused: int


class ModelUse(BaseModel):
    """A run of this experiment that asked for the model, for one of its datasets."""

    run_id: uuid.UUID
    run_name: str
    dataset_id: uuid.UUID | None  # null once the dataset is deleted
    dataset_name: str | None
    reused: bool


class ModelSummary(BaseModel):
    id: uuid.UUID
    key: str
    # Models with the same data_key saw the same data; with the same config_key they were
    # trained with the same mode and params but for the seed. Both match: seeds of one model.
    data_key: str
    config_key: str
    n_embeddings: int  # one, or one per session of a multi-session model
    mode: Mode
    params: dict[str, Any]
    status: Status
    target: Target
    slurm_job_id: str | None
    error: str | None
    final_loss: float | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    sources: list[SourceInfo]
    uses: list[ModelUse]


class ModelOutput(BaseModel):
    eid: uuid.UUID
    region: str
    n_units: int | None
    n_samples: int | None
    embedding_path: str | None


class ModelDetail(ModelSummary):
    """A model with its frozen dataset snapshot and what training wrote."""

    merge: Merge
    window: Window
    bin_size_ms: int
    output_dir: str | None
    model_path: str | None
    outputs: list[ModelOutput]


class RunDetail(Run):
    models: list[ModelSummary]
