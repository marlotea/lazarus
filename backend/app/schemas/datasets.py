import uuid
from datetime import date, datetime
from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints, model_validator

from app.data.ops import Operation
from app.data.spec import Group, ResolvedDataset, Source, Summary
from app.schemas.binning import Binning
from app.schemas.catalog import ItemRef

# A split names its outputs "<name> · A" and "<name> · B", within the 100 the table allows.
DatasetName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=96)]


class SourceInfo(BaseModel):
    """One session x region of a dataset with its catalog info and how many trials it uses."""

    eid: uuid.UUID
    region: str
    subject: str
    lab: str
    session_date: date
    n_units: int
    n_trials: int

    @classmethod
    def of(cls, s: Source) -> "SourceInfo":
        return cls(
            **s.model_dump(exclude={"pids", "trial_ids", "unit_count", "unit_seed"}),
            n_trials=len(s.trial_ids),
        )


def sources_of(r: ResolvedDataset) -> list[SourceInfo]:
    return [SourceInfo.of(s) for s in r.sources]


class Pool(BaseModel):
    """Every item the experiment uses, on all its valid trials, and the binning defaults."""

    binning: Binning
    rt_min_s: float | None = None
    rt_max_s: float | None = None
    sources: list[SourceInfo]
    summary: Summary


class PoolWrite(BaseModel):
    items: Annotated[list[ItemRef], Field(max_length=10000)]
    binning: Binning
    rt_min_s: float | None = Field(None, ge=0)
    rt_max_s: float | None = Field(None, gt=0)

    @model_validator(mode="after")
    def _rt_bounds(self) -> "PoolWrite":
        if (self.rt_min_s is None) != (self.rt_max_s is None):
            raise ValueError("rt_min_s and rt_max_s must be set together")
        if (
            self.rt_min_s is not None
            and self.rt_max_s is not None
            and self.rt_max_s <= self.rt_min_s
        ):
            raise ValueError("rt_max_s must be greater than rt_min_s")
        return self


class Dataset(BaseModel):
    id: uuid.UUID
    name: str
    parent_id: uuid.UUID | None  # null: the pool
    op: Operation
    split_id: uuid.UUID | None  # both outputs of one split share it
    split_group: Group | None
    created_at: datetime
    binning: Binning  # the pool's, or a phase's window at the pool's bin size
    summary: Summary
    sources: list[SourceInfo]


class ExperimentData(BaseModel):
    pool: Pool
    datasets: list[Dataset]  # oldest first; a parent always before its children


class DatasetWrite(BaseModel):
    """`name` names a split's outputs "<name> · A" and "<name> · B"."""

    name: DatasetName
    parent_id: uuid.UUID | None = None
    op: Operation


class DatasetDraft(BaseModel):
    """An unsaved dataset. `dataset_id` (when editing) keeps its split's stored trials."""

    parent_id: uuid.UUID | None = None
    op: Operation
    dataset_id: uuid.UUID | None = None


class PreviewPart(BaseModel):
    split_group: Group | None
    summary: Summary
    sources: list[SourceInfo]


class DatasetPreview(BaseModel):
    parts: list[PreviewPart]  # one, or A and B
