-- Reaction-time trial filtering per pool (with its own per-session cache so
-- ibl_sessions.valid_trial_ids and existing experiments never change) and comparing two phases
-- of the same trained models (allowing one model on both sides of an analysis).

create table ibl_session_trial_filters (
  eid        uuid not null references ibl_sessions(eid) on delete cascade,
  rt_min_s   double precision not null,
  rt_max_s   double precision not null,
  trial_ids  integer[] not null,
  primary key (eid, rt_min_s, rt_max_s)
);

alter table pools
  add column rt_min_s double precision,
  add column rt_max_s double precision,
  add constraint pools_rt_bounds_pair check ((rt_min_s is null) = (rt_max_s is null)),
  add constraint pools_rt_bounds_order
    check (rt_min_s is null or (rt_min_s >= 0 and rt_max_s > rt_min_s));

alter table analysis_models
  drop constraint analysis_models_pkey,
  add primary key (analysis_id, side, model_id);
