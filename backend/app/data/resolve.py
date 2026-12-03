"""Resolution: from the pool down a dataset's ancestors, apply each operation in order. Pure;
`app.data.store` loads the inputs from the database."""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from app.data.ops import Assignments, Operation, Part
from app.data.spec import ResolvedDataset, Source
from app.schemas.binning import Binning


@dataclass(frozen=True)
class Node:
    """A dataset: its parent (None: the pool), operation, which output of the operation it is,
    and the trial assignments its split stored."""

    parent_id: uuid.UUID | None
    op: Operation
    part: Part = None
    stored: Assignments = field(default_factory=dict)


def pool_root(binning: Binning, sources: list[Source]) -> ResolvedDataset:
    """The pool as a dataset: every item on all its valid trials, with the pool's binning."""
    ordered = sorted(sources, key=lambda s: (s.subject, s.session_date, str(s.eid), s.region))
    return ResolvedDataset(
        sources=ordered, window=binning.window, bin_size_ms=binning.bin_size_ms
    )


def resolve(root: ResolvedDataset, chain: Sequence[Node]) -> ResolvedDataset:
    """The dataset at the end of `chain` (its ancestors first, itself last)."""
    state = root
    for node in chain:
        state = node.op.apply(state, node.part, node.stored)
    return state


def chain_of(nodes: Mapping[uuid.UUID, Node], dataset_id: uuid.UUID) -> list[Node]:
    chain: list[Node] = []
    seen: set[uuid.UUID] = set()
    current: uuid.UUID | None = dataset_id
    while current is not None:
        if current in seen:
            raise ValueError(f"Dataset {dataset_id} is its own ancestor")
        seen.add(current)
        node = nodes[current]
        chain.append(node)
        current = node.parent_id
    return chain[::-1]


def resolve_tree(
    root: ResolvedDataset, nodes: Mapping[uuid.UUID, Node]
) -> dict[uuid.UUID, ResolvedDataset]:
    return {i: resolve(root, chain_of(nodes, i)) for i in nodes}
