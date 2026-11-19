import uuid
from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, StringConstraints, model_validator

ComparisonName = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)
]


class ComparisonWrite(BaseModel):
    name: ComparisonName
    dataset_a_id: uuid.UUID
    dataset_b_id: uuid.UUID

    @model_validator(mode="after")
    def _two_datasets(self) -> "ComparisonWrite":
        if self.dataset_a_id == self.dataset_b_id:
            raise ValueError("Dataset A and dataset B must differ")
        return self


class Comparison(BaseModel):
    """Dataset A vs dataset B."""

    id: uuid.UUID
    name: str
    dataset_a_id: uuid.UUID
    dataset_b_id: uuid.UUID
    created_at: datetime
