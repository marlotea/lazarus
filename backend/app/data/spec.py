"""What a dataset resolves to: the concrete spec that fully determines a training matrix, the
keys that identify it, and which CEBRA configs it can be trained with. Pure: no database,
no IBL."""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, model_validator

from app.schemas.binning import Binning, Window
from app.schemas.cebra import CebraParams, LabelledParams

Group = Literal["A", "B"]


class Source(BaseModel):
    """One session x region and the trials it trains on. Subject, lab, date and unit count are
    catalog info for display; they are not part of the key (except an explicit unit subsample)."""

    eid: uuid.UUID
    region: str
    pids: list[uuid.UUID]
    trial_ids: list[int]
    subject: str
    lab: str
    session_date: date
    n_units: int
    unit_count: int | None = None
    unit_seed: int | None = None

    @model_validator(mode="after")
    def _unit_subsample_pair(self) -> Source:
        if (self.unit_count is None) != (self.unit_seed is None):
            raise ValueError("unit_count and unit_seed must be set together")
        if self.unit_count is not None and self.unit_count < 1:
            raise ValueError("unit_count must be at least 1")
        return self


class PseudoPopulation(BaseModel):
    """One population out of every source: the units of all probes and sessions in one matrix.
    Across sessions, trials are joined at random from `seed`; each session contributes as many
    trials as the smallest one has."""

    model_config = ConfigDict(extra="forbid")

    method: Literal["pseudo_population"]
    seed: int


class MultiSession(BaseModel):
    """CEBRA multi-session: one model over all sessions, each keeping its own units."""

    model_config = ConfigDict(extra="forbid")

    method: Literal["multi_session"]


# "none": every source trains its own model. Part of the dataset key, so an unmerged dataset
# keeps the key it had before merging existed.
Merge = Literal["none"] | PseudoPopulation | MultiSession


class Summary(BaseModel):
    sessions: int
    regions: int
    units: int
    # Trials one model trains on: per session, counted once however many of its regions are in;
    # for a pseudo-population, the joined count (the smallest session's).
    trials: int
    trials_dropped: int  # trials a pseudo-population join leaves out, 0 otherwise
    models: int  # one per training unit


class ResolvedDataset(BaseModel):
    sources: list[Source]
    merge: Merge = "none"
    window: Window
    bin_size_ms: int

    @property
    def merge_method(self) -> str:
        """Which merge this is: none, pseudo_population or multi_session."""
        return self.merge if isinstance(self.merge, str) else self.merge.method

    @property
    def binning(self) -> Binning:
        return Binning(bin_size_ms=self.bin_size_ms, **self.window.model_dump())

    @property
    def key(self) -> str:
        """sha256 of the canonical JSON of everything that determines X."""
        sources = []
        for s in self.sources:
            entry: dict[str, Any] = {
                "eid": str(s.eid),
                "region": s.region,
                "pids": sorted(str(p) for p in s.pids),
                "trial_ids": sorted(s.trial_ids),
            }
            if s.unit_count is not None:
                entry["unit_count"] = s.unit_count
                entry["unit_seed"] = s.unit_seed
            sources.append(entry)
        sources.sort(key=lambda s: (s["eid"], s["region"]))
        return sha256_json(
            {
                "sources": sources,
                "merge": "none" if self.merge == "none" else self.merge.model_dump(mode="json"),
                "window": self.window.model_dump(mode="json"),
                "bin_size_ms": self.bin_size_ms,
            }
        )

    def session_trials(self) -> dict[uuid.UUID, list[int]]:
        """Each session's trials. Every operation treats a session's regions alike, so its
        sources share one trial list."""
        out: dict[uuid.UUID, list[int]] = {}
        for s in self.sources:
            out.setdefault(s.eid, s.trial_ids)
        return out

    def training_units(self) -> list[ResolvedDataset]:
        """The datasets one config trains a model on each: every source on its own, or, under a
        merge, all of them as one. A dataset with no sources trains nothing."""
        if self.merge == "none":
            return [self.model_copy(update={"sources": [s]}) for s in self.sources]
        return [self] if self.sources else []

    def joined_trials(self) -> int:
        """Trials a pseudo-population join keeps per session: the smallest session's count."""
        return min((len(t) for t in self.session_trials().values()), default=0)

    def summary(self) -> Summary:
        per_session = [len(t) for t in self.session_trials().values()]
        joins = isinstance(self.merge, PseudoPopulation)
        joined = self.joined_trials()
        return Summary(
            sessions=len({s.eid for s in self.sources}),
            regions=len({s.region for s in self.sources}),
            units=sum(s.n_units for s in self.sources),
            trials=joined if joins else sum(per_session),
            trials_dropped=sum(per_session) - joined * len(per_session) if joins else 0,
            models=len(self.training_units()),
        )


# --- what a merged dataset can be trained with -------------------------------------------
#
# One place for the rules, so the router only turns a problem into a 422 and the Train panel
# shows it on the field it names.

# The only continuous label a join leaves meaningful: every session's rows share it.
SHARED_LABEL = "time_in_trial"

JOINED_BEHAVIOUR = (
    "Joined sessions have different behaviour on each row; use time_in_trial, or a "
    "multi-session merge"
)
MULTI_SESSION_MODE = (
    "A multi-session merge trains in behaviour mode: CEBRA aligns the sessions by one "
    "behaviour label (time_in_trial works for any session)"
)
MULTI_SESSION_ONE_KIND = (
    "A multi-session merge takes one kind of label: either continuous labels or a discrete "
    "one, not both"
)
MULTI_SESSION_SESSIONS = (
    "A multi-session merge needs at least two sessions. Add sessions to the pool, or merge "
    "into one population instead"
)


@dataclass(frozen=True)
class TrainingProblem:
    """Why this dataset cannot be trained with this config. `field` is the form field to show
    it on; `in_params` tells the router whether it is a CEBRA param or a request field."""

    field: str
    message: str
    in_params: bool = True


def training_problem(
    dataset: ResolvedDataset, mode: str, params: CebraParams
) -> TrainingProblem | None:
    """The first reason `dataset` cannot train with this mode and params, or None."""
    labelled = params if isinstance(params, LabelledParams) else None
    sessions = len({s.eid for s in dataset.sources})

    if isinstance(dataset.merge, PseudoPopulation) and sessions > 1 and labelled is not None:
        if any(label != SHARED_LABEL for label in labelled.continuous_labels):
            return TrainingProblem("continuous_labels", JOINED_BEHAVIOUR)
        if labelled.discrete_label is not None:
            return TrainingProblem("discrete_label", JOINED_BEHAVIOUR)

    if isinstance(dataset.merge, MultiSession):
        # cebra 0.6.1 supports multi-session only with labels, and only one kind of them
        # (cebra/integrations/sklearn/cebra.py, `_get_dataset_multi`).
        if labelled is None or mode != "behaviour":
            return TrainingProblem("mode", MULTI_SESSION_MODE, in_params=False)
        if labelled.continuous_labels and labelled.discrete_label is not None:
            return TrainingProblem("discrete_label", MULTI_SESSION_ONE_KIND)
        # cebra.data.DatasetCollection rejects a collection of one session.
        if sessions < 2:
            return TrainingProblem("dataset_ids", MULTI_SESSION_SESSIONS, in_params=False)
    return None


def canonical_json(value: Any) -> str:
    """Keys sorted, no spaces. Migration 0003 builds the same text in SQL."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def model_key(dataset: ResolvedDataset, mode: str, params: dict[str, Any]) -> str:
    """One CEBRA config on one dataset. `params` holds the seed, so a new seed is a new key."""
    return sha256_json({"dataset_key": dataset.key, "mode": mode, "params": params})
