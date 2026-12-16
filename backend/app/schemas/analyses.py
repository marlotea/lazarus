"""Analyses: comparing the embeddings of two sets of trained models (A and B), typically
several CEBRA seeds each, with the stratified Wasserstein distance (app.analysis).
`AnalysisParams` is served as JSON Schema, like the CEBRA params, so the form is built from
it."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.schemas.binning import Phase
from app.schemas.runs import Status, Target

AnalysisName = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)
]
MetricChoice = Literal["auto", "geodesic", "euclidean"]
SgwMetric = Literal["Geodesic", "Euclidean"]  # app.analysis.sgw.Metric
Side = Literal["A", "B"]

MAX_MODELS = 50  # per side


class AnalysisParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metric: MetricChoice = Field(
        "auto",
        title="Metric",
        description="Distance between points of an embedding. auto: geodesic (angle on the "
        "unit sphere) when every model was trained with cosine distance, else euclidean.",
    )
    normalize: bool = Field(
        False,
        title="Normalize scale",
        description="Divide each embedding's distances by its median distance, so only shape "
        "counts, not overall size.",
    )
    n_quantile: int = Field(
        100,
        ge=2,
        le=1000,
        title="Quantiles",
        description="Each point's profile holds this many + 1 quantiles of its distances.",
    )
    max_points: int = Field(
        0,
        ge=0,
        le=1_000_000,
        title="Max points",
        description="0 uses every point. Otherwise each embedding is cut to this many random "
        "rows, for a quick preview.",
    )
    n_permutations: int = Field(
        1000,
        ge=10,
        le=100_000,
        title="Permutations",
        description="Random relabellings for the p-value; every relabelling is used instead "
        "when there are no more than this.",
    )
    min_cluster_size: int = Field(
        2,
        ge=2,
        le=50,
        title="Min cluster size",
        description="HDBSCAN: the fewest embeddings a cluster may have.",
    )
    min_samples: int = Field(
        1, ge=1, le=50, title="Min samples", description="HDBSCAN: neighbourhood size."
    )
    seed: int = Field(
        0,
        ge=0,
        le=2**32 - 1,
        title="Seed",
        description="Random seed for the permutations and for Max points.",
    )
    phase_a: Phase | None = Field(
        None,
        title="Phase A",
        description="If set, cut this task phase from each A embedding after training.",
    )
    phase_b: Phase | None = Field(
        None,
        title="Phase B",
        description="If set, cut this task phase from each B embedding after training.",
    )

    def sgw_metric(self, distances: set[str]) -> SgwMetric:
        """The metric for models trained with these CEBRA `distances`: `auto` is geodesic when
        they are all cosine (embeddings on the unit sphere), else euclidean."""
        if self.metric == "auto":
            return "Geodesic" if distances == {"cosine"} else "Euclidean"
        return "Geodesic" if self.metric == "geodesic" else "Euclidean"


class AnalysisCreate(BaseModel):
    """Compare the embeddings of the A models with those of the B models: succeeded models of
    the experiment with one embedding each. Two or more per side (seeds of one config) give
    the noise floor, the ratio and the test; with one, only the distances."""

    name: AnalysisName
    model_ids_a: list[uuid.UUID] = Field(min_length=1, max_length=MAX_MODELS)
    model_ids_b: list[uuid.UUID] = Field(min_length=1, max_length=MAX_MODELS)
    analysis: dict[str, Any] = Field(default_factory=dict)  # AnalysisParams
    reference_analysis_id: uuid.UUID | None = None
    # Where the analysis runs: this machine (app.worker) or UBC ARC (app.arc).
    target: Target = "local"


class AnalysisModel(BaseModel):
    model_id: uuid.UUID
    side: Side
    seed: int
    label: str  # the model's dataset names in this experiment
    status: Status


class Headline(BaseModel):
    """The summary a row shows. All but `between` are null unless both sides have two models
    or more."""

    between: float
    within: float | None
    ratio: float | None
    p_value: float | None
    exact: bool | None
    n_labellings: int | None


class AnalysisResult(Headline):
    """What `app.analysis.compare` found. Clouds are in model order: A's, then B's."""

    metric: SgwMetric
    sides: list[Side]
    seeds: list[int]
    n_points: list[int]
    distances: list[list[float]]
    sigma: float
    within_a: float | None
    within_b: float | None
    mmd2: float | None
    clusters: list[int]
    rand_index: float | None
    mds: list[list[float]]
    mean_profiles: list[list[float]]
    same_seed_between: float | None = None
    n_trials_kept: list[int | None] | None = None
    n_trials_dropped: list[int | None] | None = None


class Analysis(BaseModel):
    id: uuid.UUID
    name: str
    reference_analysis_id: uuid.UUID | None
    label_a: str
    label_b: str
    params: dict[str, Any]
    metric: SgwMetric
    warnings: list[str]  # what queueing it warned about, such as different settings
    status: Status
    target: Target
    slurm_job_id: str | None
    error: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    models: list[AnalysisModel]
    headline: Headline | None


class AnalysisDetail(Analysis):
    output_dir: str | None
    result: AnalysisResult | None
