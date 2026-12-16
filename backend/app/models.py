"""ORM classes mapped to the tables in supabase/migrations/.

The migration is the source of truth for the schema; these classes only mirror it.
Defaults are server-side (`server_default`) so the database fills them, as it does for raw SQL.
"""

import uuid
from datetime import date, datetime
from typing import Any

from sqlalchemy import (
    REAL,
    BigInteger,
    Boolean,
    Date,
    DateTime,
    Double,
    ForeignKey,
    ForeignKeyConstraint,
    Integer,
    Text,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

GEN_UUID = text("gen_random_uuid()")
NOW = text("now()")


class Base(DeclarativeBase):
    pass


def uuid_pk() -> Mapped[uuid.UUID]:
    return mapped_column(UUID(as_uuid=True), primary_key=True, server_default=GEN_UUID)


class Workspace(Base):
    __tablename__ = "workspaces"

    id: Mapped[uuid.UUID] = uuid_pk()
    name: Mapped[str] = mapped_column(Text, unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=NOW)


class IblSession(Base):
    __tablename__ = "ibl_sessions"

    eid: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    subject: Mapped[str] = mapped_column(Text)
    lab: Mapped[str] = mapped_column(Text)
    session_date: Mapped[date] = mapped_column(Date)
    n_trials: Mapped[int | None] = mapped_column(Integer)
    # Loaded from IBL when the session joins a pool; a split divides exactly these.
    valid_trial_ids: Mapped[list[int] | None] = mapped_column(ARRAY(Integer))
    synced_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=NOW)


class IblSessionTrialFilter(Base):
    """Per-session cached valid trial ids under a reaction-time filter."""

    __tablename__ = "ibl_session_trial_filters"

    eid: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("ibl_sessions.eid", ondelete="CASCADE"), primary_key=True
    )
    rt_min_s: Mapped[float] = mapped_column(Double, primary_key=True)
    rt_max_s: Mapped[float] = mapped_column(Double, primary_key=True)
    trial_ids: Mapped[list[int]] = mapped_column(ARRAY(Integer))


class IblSessionRegion(Base):
    __tablename__ = "ibl_session_regions"

    eid: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("ibl_sessions.eid", ondelete="CASCADE"), primary_key=True
    )
    region: Mapped[str] = mapped_column(Text, primary_key=True)  # Beryl acronym
    n_good_units: Mapped[int] = mapped_column(Integer)
    pids: Mapped[list[uuid.UUID]] = mapped_column(ARRAY(UUID(as_uuid=True)))


class Experiment(Base):
    __tablename__ = "experiments"

    id: Mapped[uuid.UUID] = uuid_pk()
    workspace_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("workspaces.id"))
    title: Mapped[str] = mapped_column(Text)
    description: Mapped[str] = mapped_column(Text, server_default=text("''"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=NOW)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=NOW)


class Pool(Base):
    """Binning defaults of an experiment's data; its items are `PoolItem` rows."""

    __tablename__ = "pools"

    experiment_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("experiments.id", ondelete="CASCADE"), primary_key=True
    )
    bin_size_ms: Mapped[int] = mapped_column(Integer, server_default=text("20"))
    align_event: Mapped[str] = mapped_column(Text, server_default=text("'stimOn_times'"))
    pre_s: Mapped[float] = mapped_column(Double, server_default=text("0.5"))
    post_s: Mapped[float] = mapped_column(Double, server_default=text("1.0"))
    rt_min_s: Mapped[float | None] = mapped_column(Double)
    rt_max_s: Mapped[float | None] = mapped_column(Double)


class PoolItem(Base):
    __tablename__ = "pool_items"
    __table_args__ = (
        ForeignKeyConstraint(
            ["eid", "region"], ["ibl_session_regions.eid", "ibl_session_regions.region"]
        ),
    )

    experiment_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("pools.experiment_id", ondelete="CASCADE"), primary_key=True
    )
    eid: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    region: Mapped[str] = mapped_column(Text, primary_key=True)


class Split(Base):
    """One split operation; its outputs are the datasets A and B that name it."""

    __tablename__ = "splits"

    id: Mapped[uuid.UUID] = uuid_pk()
    experiment_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("experiments.id", ondelete="CASCADE")
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=NOW)


class Dataset(Base):
    __tablename__ = "datasets"

    id: Mapped[uuid.UUID] = uuid_pk()
    experiment_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("experiments.id", ondelete="CASCADE")
    )
    name: Mapped[str] = mapped_column(Text)
    parent_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("datasets.id", ondelete="CASCADE")
    )  # null: the pool
    op: Mapped[dict[str, Any]] = mapped_column(JSONB)  # app.data.ops.Operation
    split_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("splits.id", ondelete="CASCADE")
    )
    split_group: Mapped[str | None] = mapped_column(Text)  # 'A' | 'B' with split_id
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=NOW)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=NOW)


class TrialSplit(Base):
    """The trial assignment a split chose for one session."""

    __tablename__ = "trial_splits"

    id: Mapped[uuid.UUID] = uuid_pk()
    split_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("splits.id", ondelete="CASCADE")
    )
    eid: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("ibl_sessions.eid"))
    seed: Mapped[int] = mapped_column(BigInteger)
    ratio: Mapped[float] = mapped_column(Double, server_default=text("0.5"))
    group_a: Mapped[list[int]] = mapped_column(ARRAY(Integer))  # trial indices
    group_b: Mapped[list[int]] = mapped_column(ARRAY(Integer))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=NOW)


class Comparison(Base):
    __tablename__ = "comparisons"

    id: Mapped[uuid.UUID] = uuid_pk()
    experiment_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("experiments.id", ondelete="CASCADE")
    )
    name: Mapped[str] = mapped_column(Text)
    dataset_a_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("datasets.id"))
    dataset_b_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("datasets.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=NOW)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=NOW)


class Model(Base):
    """One CEBRA config trained on one resolved dataset, identified by `key` in the workspace."""

    __tablename__ = "models"

    id: Mapped[uuid.UUID] = uuid_pk()
    workspace_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("workspaces.id"))
    key: Mapped[str] = mapped_column(Text)
    mode: Mapped[str] = mapped_column(Text)  # time | behaviour | hybrid
    params: Mapped[dict[str, Any]] = mapped_column(JSONB)
    dataset_snapshot: Mapped[dict[str, Any]] = mapped_column(JSONB)  # ResolvedDataset
    status: Mapped[str] = mapped_column(Text, server_default=text("'queued'"))
    target: Mapped[str] = mapped_column(Text, server_default=text("'local'"))  # local | arc
    slurm_job_id: Mapped[str | None] = mapped_column(Text)
    error: Mapped[str | None] = mapped_column(Text)
    output_dir: Mapped[str | None] = mapped_column(Text)
    model_path: Mapped[str | None] = mapped_column(Text)
    final_loss: Mapped[float | None] = mapped_column(REAL)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=NOW)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ModelOutput(Base):
    __tablename__ = "model_outputs"

    id: Mapped[uuid.UUID] = uuid_pk()
    model_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("models.id", ondelete="CASCADE")
    )
    eid: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True))
    region: Mapped[str] = mapped_column(Text)
    n_units: Mapped[int | None] = mapped_column(Integer)
    n_samples: Mapped[int | None] = mapped_column(Integer)
    embedding_path: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=NOW)


class Run(Base):
    """One queue action: the batch of models in `run_models`."""

    __tablename__ = "runs"

    id: Mapped[uuid.UUID] = uuid_pk()
    experiment_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("experiments.id", ondelete="CASCADE")
    )
    name: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=NOW)


class RunModel(Base):
    __tablename__ = "run_models"

    id: Mapped[uuid.UUID] = uuid_pk()
    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("runs.id", ondelete="CASCADE")
    )
    model_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("models.id", ondelete="CASCADE")
    )
    dataset_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("datasets.id", ondelete="SET NULL")
    )
    reused: Mapped[bool] = mapped_column(Boolean)


class Analysis(Base):
    """A stratified Wasserstein comparison of two sets of trained models, A and B."""

    __tablename__ = "analyses"

    id: Mapped[uuid.UUID] = uuid_pk()
    workspace_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("workspaces.id"))
    experiment_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("experiments.id", ondelete="CASCADE")
    )
    reference_analysis_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("analyses.id", ondelete="SET NULL")
    )
    name: Mapped[str] = mapped_column(Text)
    key: Mapped[str] = mapped_column(Text)
    label_a: Mapped[str] = mapped_column(Text)
    label_b: Mapped[str] = mapped_column(Text)
    params: Mapped[dict[str, Any]] = mapped_column(JSONB)  # AnalysisParams
    metric: Mapped[str] = mapped_column(Text)  # Geodesic | Euclidean
    warnings: Mapped[list[str]] = mapped_column(JSONB, server_default=text("'[]'::jsonb"))
    status: Mapped[str] = mapped_column(Text, server_default=text("'queued'"))
    target: Mapped[str] = mapped_column(Text, server_default=text("'local'"))  # local | arc
    slurm_job_id: Mapped[str | None] = mapped_column(Text)
    error: Mapped[str | None] = mapped_column(Text)
    output_dir: Mapped[str | None] = mapped_column(Text)
    result: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=NOW)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class AnalysisModel(Base):
    __tablename__ = "analysis_models"

    analysis_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("analyses.id", ondelete="CASCADE"), primary_key=True
    )
    model_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("models.id"), primary_key=True
    )
    side: Mapped[str] = mapped_column(Text, primary_key=True)  # 'A' | 'B'
    seed: Mapped[int] = mapped_column(BigInteger)


class WorkerHeartbeat(Base):
    __tablename__ = "worker_heartbeats"

    worker_id: Mapped[str] = mapped_column(Text, primary_key=True)
    last_seen: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=NOW)
