-- Analyses: the stratified Wasserstein comparison of two sets of trained models, A and B
-- (backend/app/analysis). Only adds tables.
--
-- An analysis lists succeeded models only, so the worker claims it once queued. `key` is
-- sha256 of the analysis params, the resolved metric and the model keys of both sides, so a
-- second analysis with the same key copies the first one's result instead of recomputing it.

create table analyses (
  id                     uuid primary key default gen_random_uuid(),
  workspace_id           uuid not null references workspaces(id),
  experiment_id          uuid not null references experiments(id) on delete cascade,
  reference_analysis_id  uuid references analyses(id) on delete set null,
  name                   text not null check (length(name) between 1 and 100),
  key                    text not null,
  label_a                text not null,              -- dataset names of the A models when queued
  label_b                text not null,
  params                 jsonb not null,             -- app.schemas.analyses.AnalysisParams
  metric                 text not null check (metric in ('Geodesic', 'Euclidean')),
  warnings               jsonb not null default '[]'::jsonb,  -- e.g. different settings
  status                 text not null default 'queued'
                         check (status in ('queued', 'running', 'succeeded', 'failed')),
  error                  text,
  output_dir             text,
  result                 jsonb,
  created_at             timestamptz not null default now(),
  started_at             timestamptz,
  finished_at            timestamptz,
  unique (experiment_id, name)
);
create index on analyses (status, created_at);
create index on analyses (workspace_id, key);

create table analysis_models (
  analysis_id  uuid not null references analyses(id) on delete cascade,
  model_id     uuid not null references models(id),
  side         text not null check (side in ('A', 'B')),
  seed         bigint not null,
  primary key (analysis_id, model_id)
);
create index on analysis_models (model_id);
