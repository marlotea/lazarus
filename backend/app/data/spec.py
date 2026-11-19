"""What a dataset resolves to: the concrete spec that fully determines a training matrix, and
the keys that identify it. Pure: no database, no IBL."""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel

from app.schemas.binning import Binning, Window

Group = Literal["A", "B"]


class Source(BaseModel):
    """One session x region and the trials it trains on. Subject, lab, date and unit count are
    catalog info for display; they are not part of the key."""

    eid: uuid.UUID
    region: str
    pids: list[uuid.UUID]
    trial_ids: list[int]
    subject: str
    lab: str
    session_date: date
    n_units: int


class Summary(BaseModel):
    sessions: int
    regions: int
    units: int
    trials: int  # per session, counted once however many of its regions are in
    models: int  # one per training unit


class ResolvedDataset(BaseModel):
    sources: list[Source]
    merge: Literal["none"] = "none"
    window: Window
    bin_size_ms: int

    @property
    def binning(self) -> Binning:
        return Binning(bin_size_ms=self.bin_size_ms, **self.window.model_dump())

    @property
    def key(self) -> str:
        """sha256 of the canonical JSON of everything that determines X."""
        sources = [
            {
                "eid": str(s.eid),
                "region": s.region,
                "pids": sorted(str(p) for p in s.pids),
                "trial_ids": sorted(s.trial_ids),
            }
            for s in self.sources
        ]
        sources.sort(key=lambda s: (s["eid"], s["region"]))
        return sha256_json(
            {
                "sources": sources,
                "merge": self.merge,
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
        """The datasets one config trains a model on each: every source on its own, until a
        merge joins them."""
        return [self.model_copy(update={"sources": [s]}) for s in self.sources]

    def summary(self) -> Summary:
        return Summary(
            sessions=len({s.eid for s in self.sources}),
            regions=len({s.region for s in self.sources}),
            units=sum(s.n_units for s in self.sources),
            trials=sum(len(t) for t in self.session_trials().values()),
            models=len(self.training_units()),
        )


def canonical_json(value: Any) -> str:
    """Keys sorted, no spaces. Migration 0003 builds the same text in SQL."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def model_key(dataset: ResolvedDataset, mode: str, params: dict[str, Any]) -> str:
    """One CEBRA config on one dataset. `params` holds the seed, so a new seed is a new key."""
    return sha256_json({"dataset_key": dataset.key, "mode": mode, "params": params})
