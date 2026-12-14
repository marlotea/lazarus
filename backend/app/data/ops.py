"""Dataset operations. A dataset is a parent plus one operation; each kind is one typed model in
the `Operation` union and carries its own behaviour, so nothing outside this module and the
resolver looks at a kind.

Every operation has:
    parts            the outputs one save creates: (None,) for one dataset, ("A", "B") for a split
    check(...)       raise `OpNotApplicable` if it cannot sit under this parent
    apply(...)       the parent's resolved dataset -> this output's
    assignments(...) per-session trial assignments to store with the split (empty if none)
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Mapping
from typing import Annotated, Any, ClassVar, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    Tag,
    TypeAdapter,
    model_validator,
)

from app.data.spec import Group, MultiSession, PseudoPopulation, ResolvedDataset, Source
from app.pipeline.splits import make_split
from app.schemas.binning import PHASES, Phase
from app.schemas.catalog import ItemRef

Part = Group | None

ALREADY_MERGED = "This dataset is already merged; merge the dataset above it instead"


class OpNotApplicable(ValueError):
    """The operation cannot sit under this parent. The message is shown in the editor."""


class Assignment(BaseModel):
    """One session's trials, divided into A and B."""

    seed: int
    ratio: float
    group_a: list[int]
    group_b: list[int]

    def group(self, g: Group) -> list[int]:
        return self.group_a if g == "A" else self.group_b


Assignments = Mapping[uuid.UUID, Assignment]


class _Op(BaseModel):
    model_config = ConfigDict(extra="forbid")

    parts: ClassVar[tuple[Part, ...]] = (None,)

    def check(self, parent: ResolvedDataset) -> None:
        """Raise `OpNotApplicable` if this operation makes no sense under `parent`. Called
        where a dataset is saved or previewed, so `apply` stays total."""

    def apply(self, parent: ResolvedDataset, part: Part, stored: Assignments) -> ResolvedDataset:
        raise NotImplementedError

    def assignments(
        self, parent: ResolvedDataset, stored: Assignments
    ) -> dict[uuid.UUID, Assignment]:
        return {}


class SubsetOp(_Op):
    """Keep the parent's sources that pass every filter given; a list passes any of its
    values. No filter keeps everything."""

    kind: Literal["subset"]
    subjects: list[str] | None = None
    sessions: list[uuid.UUID] | None = None
    regions: list[str] | None = None
    labs: list[str] | None = None
    min_units: int | None = Field(None, ge=0)
    items: list[ItemRef] | None = None

    def _keeps(self, s: Source) -> bool:
        checks = (
            (self.subjects, lambda v: s.subject in v),
            (self.sessions, lambda v: s.eid in v),
            (self.regions, lambda v: s.region in v),
            (self.labs, lambda v: s.lab in v),
            (self.min_units, lambda v: s.n_units >= v),
            (self.items, lambda v: any(i.eid == s.eid and i.region == s.region for i in v)),
        )
        return all(passes(value) for value, passes in checks if value is not None)

    def apply(self, parent: ResolvedDataset, part: Part, stored: Assignments) -> ResolvedDataset:
        return parent.model_copy(update={"sources": [s for s in parent.sources if self._keeps(s)]})


class TrialSplitOp(_Op):
    """Each session's trials split at random: A takes `ratio` of them, B the rest. Both keep
    every source."""

    kind: Literal["split"]
    by: Literal["trials"]
    seed: int = Field(ge=0, lt=2**31)
    ratio: float = Field(0.5, gt=0, lt=1)

    parts: ClassVar[tuple[Part, ...]] = ("A", "B")

    def assignments(
        self, parent: ResolvedDataset, stored: Assignments
    ) -> dict[uuid.UUID, Assignment]:
        """Per session, the stored assignment while it still divides the parent's trials of
        that session at this ratio; otherwise a new one from `seed`."""
        out = {}
        for eid, trials in parent.session_trials().items():
            pin = stored.get(eid)
            if (
                pin is None
                or pin.ratio != self.ratio
                or sorted(pin.group_a + pin.group_b) != sorted(trials)
            ):
                a, b = make_split(trials, self.seed, self.ratio)
                pin = Assignment(
                    seed=self.seed, ratio=self.ratio, group_a=a.tolist(), group_b=b.tolist()
                )
            out[eid] = pin
        return out

    def apply(self, parent: ResolvedDataset, part: Part, stored: Assignments) -> ResolvedDataset:
        assert part is not None
        chosen = self.assignments(parent, stored)
        sources = [
            s.model_copy(update={"trial_ids": chosen[s.eid].group(part)}) for s in parent.sources
        ]
        return parent.model_copy(update={"sources": sources})


class _MergeOp(_Op):
    """Keeps every source and makes them train as one model. A subset or split below a merge
    keeps it, so each group of a split is its own merged dataset."""

    kind: Literal["merge"]

    def check(self, parent: ResolvedDataset) -> None:
        if parent.merge != "none":
            raise OpNotApplicable(ALREADY_MERGED)


class PseudoPopulationMergeOp(_MergeOp):
    """One population: units from every probe and session in one matrix, trials joined at
    random across sessions."""

    method: Literal["pseudo_population"]
    seed: int = Field(ge=0, lt=2**31)

    def apply(self, parent: ResolvedDataset, part: Part, stored: Assignments) -> ResolvedDataset:
        merge = PseudoPopulation(method="pseudo_population", seed=self.seed)
        return parent.model_copy(update={"merge": merge})


class MultiSessionMergeOp(_MergeOp):
    """CEBRA multi-session: one model learns a shared embedding; each session keeps its own
    units."""

    method: Literal["multi_session"]

    def apply(self, parent: ResolvedDataset, part: Part, stored: Assignments) -> ResolvedDataset:
        return parent.model_copy(update={"merge": MultiSession(method="multi_session")})


class PhaseOp(_Op):
    """The parent's sources and trials, binned only in one task phase's window (`PHASES`)
    instead of the pool's. The bin size stays the pool's."""

    kind: Literal["phase"]
    phase: Phase

    def check(self, parent: ResolvedDataset) -> None:
        w = PHASES[self.phase]
        if (w.pre_s + w.post_s) * 1000 < parent.bin_size_ms:
            raise OpNotApplicable(
                f"The {self.phase} window is shorter than one {parent.bin_size_ms} ms bin"
            )

    def apply(self, parent: ResolvedDataset, part: Part, stored: Assignments) -> ResolvedDataset:
        return parent.model_copy(update={"window": PHASES[self.phase]})


AttributeField = Literal["subject", "session", "region"]

ATTRIBUTES: dict[str, Callable[[Source], str]] = {
    "subject": lambda s: s.subject,
    "session": lambda s: str(s.eid),
    "region": lambda s: s.region,
}


class AttributeSplitOp(_Op):
    """A takes the sources whose subject, session or region is in `a`; B those in `b`."""

    kind: Literal["split"]
    by: Literal["attribute"]
    field: AttributeField
    a: list[str] = Field(min_length=1)
    b: list[str] = Field(min_length=1)

    parts: ClassVar[tuple[Part, ...]] = ("A", "B")

    @model_validator(mode="after")
    def _disjoint(self) -> AttributeSplitOp:
        if set(self.a) & set(self.b):
            raise ValueError("A value cannot be in both groups")
        return self

    def apply(self, parent: ResolvedDataset, part: Part, stored: Assignments) -> ResolvedDataset:
        values = set(self.a if part == "A" else self.b)
        value_of = ATTRIBUTES[self.field]
        return parent.model_copy(
            update={"sources": [s for s in parent.sources if value_of(s) in values]}
        )


def _tag(value: Any) -> str | None:
    """`kind`, refined by `by` for a split and `method` for a merge: one flat discriminator,
    so the OpenAPI schema is a plain oneOf of the six models."""
    get = value.get if isinstance(value, dict) else lambda k: getattr(value, k, None)
    kind = get("kind")
    if kind == "split":
        return f"split:{get('by')}"
    if kind == "merge":
        return f"merge:{get('method')}"
    return kind


Operation = Annotated[
    Annotated[SubsetOp, Tag("subset")]
    | Annotated[PhaseOp, Tag("phase")]
    | Annotated[TrialSplitOp, Tag("split:trials")]
    | Annotated[AttributeSplitOp, Tag("split:attribute")]
    | Annotated[PseudoPopulationMergeOp, Tag("merge:pseudo_population")]
    | Annotated[MultiSessionMergeOp, Tag("merge:multi_session")],
    Discriminator(_tag),
]

OPERATION: TypeAdapter[Operation] = TypeAdapter(Operation)
