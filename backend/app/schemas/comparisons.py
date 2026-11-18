import uuid
from datetime import date, datetime
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

ComparisonKind = Literal["split", "paired"]
SplitGroup = Literal["A", "B"]
ComparisonName = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)
]


class ItemRef(BaseModel):
    """One catalog item: a Beryl region in one IBL session."""

    eid: uuid.UUID
    region: str = Field(min_length=1)


Items = Annotated[list[ItemRef], Field(min_length=1, max_length=10000)]


class SplitComparisonWrite(BaseModel):
    """Random split: every item is in both groups; each session's valid trials are split at
    random 50/50, group A trains on half A and group B on half B."""

    kind: Literal["split"]
    name: ComparisonName
    items: Items


class PairedComparisonWrite(BaseModel):
    """Two sets: group A and group B items are picked separately; each model trains on all
    valid trials of its session."""

    kind: Literal["paired"]
    name: ComparisonName
    group_a: Items
    group_b: Items


ComparisonWrite = Annotated[
    SplitComparisonWrite | PairedComparisonWrite, Field(discriminator="kind")
]


class Split(BaseModel):
    """A seeded random split of one session's valid trials into groups A and B."""

    id: uuid.UUID
    eid: uuid.UUID
    seed: int
    n_a: int
    n_b: int


class Member(BaseModel):
    """One item of a group with its catalog info. `split_id` is set for split comparisons."""

    eid: uuid.UUID
    region: str
    subject: str
    lab: str
    session_date: date
    n_good_units: int
    split_id: uuid.UUID | None


class ComparisonGroups(BaseModel):
    A: list[Member]
    B: list[Member]


class Comparison(BaseModel):
    id: uuid.UUID
    name: str
    kind: ComparisonKind
    created_at: datetime
    groups: ComparisonGroups
    splits: list[Split]  # the splits the members use, one per session
