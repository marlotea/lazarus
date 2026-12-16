-- v1 data model (docs/v1-data-design.md). An experiment's data is a pool of session x region
-- items and a tree of named datasets under it; a comparison is a pair of datasets; the model
-- (one CEBRA config on one dataset, identified by a key) is the unit of work, and a run is the
-- batch of models one queue action asked for.
--
-- The v0.1 data is converted in place:
--   pool        = the union of the experiment's comparison members; binning from its newest run
--   random split comparison -> a subset of its items with two split(by=trials) children that
--                 keep the existing per-session splits; two-sets comparison -> two subsets
--   run         -> a run plus one model per input entry, keyed from its snapshot; outputs move
--                 to model_outputs with their file paths unchanged.
-- Keys are sha256 of canonical JSON (keys sorted, no spaces), the same text app.data.spec
-- hashes, so queueing the same dataset and config again reuses a converted model.

-- Valid trials of a session (stimOn, firstMovement and feedback all present), loaded once from
-- IBL when the session joins a pool. A split divides exactly these trials.
alter table ibl_sessions add column valid_trial_ids int[];

create table pools (
  experiment_id  uuid primary key references experiments(id) on delete cascade,
  bin_size_ms    int not null default 20 check (bin_size_ms between 1 and 1000),
  align_event    text not null default 'stimOn_times'
                 check (align_event in ('stimOn_times', 'firstMovement_times', 'feedback_times')),
  pre_s          double precision not null default 0.5 check (pre_s between 0 and 10),
  post_s         double precision not null default 1.0 check (post_s between 0 and 10)
);

create table pool_items (
  experiment_id  uuid not null references pools(experiment_id) on delete cascade,
  eid            uuid not null,
  region         text not null,
  primary key (experiment_id, eid, region),
  foreign key (eid, region) references ibl_session_regions(eid, region)
);

-- One split operation. Its two outputs are datasets A and B; it owns their trial assignments.
create table splits (
  id             uuid primary key default gen_random_uuid(),
  experiment_id  uuid not null references experiments(id) on delete cascade,
  created_at     timestamptz not null default now()
);

-- A dataset is a parent (null: the pool) plus one operation (app.data.ops). Both outputs of a
-- split store the split's operation and name the split and their group.
create table datasets (
  id             uuid primary key default gen_random_uuid(),
  experiment_id  uuid not null references experiments(id) on delete cascade,
  name           text not null check (length(name) between 1 and 100),
  parent_id      uuid references datasets(id) on delete cascade,
  op             jsonb not null,
  split_id       uuid references splits(id) on delete cascade,
  split_group    text check (split_group in ('A', 'B')),
  created_at     timestamptz not null default now(),
  updated_at     timestamptz not null default now(),
  unique (experiment_id, name),
  unique (split_id, split_group),
  check ((split_id is null) = (split_group is null))
);
create index on datasets (parent_id);

create table models (
  id                uuid primary key default gen_random_uuid(),
  workspace_id      uuid not null references workspaces(id),
  key               text not null,                -- sha256(dataset key + mode + params)
  mode              text not null check (mode in ('time', 'behaviour', 'hybrid')),
  params            jsonb not null,
  dataset_snapshot  jsonb not null,               -- the resolved dataset at queue time
  status            text not null default 'queued'
                    check (status in ('queued', 'running', 'succeeded', 'failed')),
  error             text,
  output_dir        text,
  model_path        text,
  final_loss        real,
  created_at        timestamptz not null default now(),
  started_at        timestamptz,
  finished_at       timestamptz,
  unique (workspace_id, key)
);
create index on models (status, created_at);

create table model_outputs (
  id              uuid primary key default gen_random_uuid(),
  model_id        uuid not null references models(id) on delete cascade,
  eid             uuid not null,
  region          text not null,
  n_units         int,
  n_samples       int,
  embedding_path  text,
  created_at      timestamptz not null default now(),
  unique (model_id, eid, region)
);

-- The models a run asked for, each for one of the experiment's datasets. `reused`: the model
-- already existed (or came earlier in the same run), so this run trained nothing for it.
create table run_models (
  id          uuid primary key default gen_random_uuid(),
  run_id      uuid not null references runs(id) on delete cascade,
  model_id    uuid not null references models(id) on delete cascade,
  dataset_id  uuid references datasets(id) on delete set null,
  reused      boolean not null
);
create index on run_models (run_id);
create index on run_models (model_id);

-- --- convert v0.1 data ----------------------------------------------------------------------

create function pg_temp.canonical_json(j jsonb) returns text language plpgsql immutable as $$
begin
  return case jsonb_typeof(j)
    when 'object' then '{' || coalesce((
      select string_agg(to_jsonb(k)::text || ':' || pg_temp.canonical_json(v), ',' order by k collate "C")
      from jsonb_each(j) as e (k, v)), '') || '}'
    when 'array' then '[' || coalesce((
      select string_agg(pg_temp.canonical_json(v), ',' order by n)
      from jsonb_array_elements(j) with ordinality as a (v, n)), '') || ']'
    else j::text
  end;
end $$;

create function pg_temp.sha256_json(j jsonb) returns text language sql immutable as $$
  select encode(sha256(convert_to(pg_temp.canonical_json(j), 'UTF8')), 'hex')
$$;

-- Each v0.1 comparison and the ids of the datasets it becomes.
create temp table comparison_map as
select c.id as comparison_id, c.experiment_id, c.name, c.kind,
       gen_random_uuid() as subset_id, gen_random_uuid() as split_id,
       gen_random_uuid() as a_id, gen_random_uuid() as b_id
from comparisons c;

insert into pools (experiment_id, bin_size_ms, align_event, pre_s, post_s)
select e.id,
       coalesce((r.preprocess ->> 'bin_size_ms')::int, 20),
       coalesce(r.preprocess ->> 'align_event', 'stimOn_times'),
       coalesce((r.preprocess ->> 'window_pre_s')::float8, 0.5),
       coalesce((r.preprocess ->> 'window_post_s')::float8, 1.0)
from experiments e
left join lateral (
  select preprocess from runs where experiment_id = e.id order by created_at desc limit 1
) r on true;

insert into pool_items (experiment_id, eid, region)
select distinct c.experiment_id, m.eid, m.region
from comparison_members m
join comparisons c on c.id = m.comparison_id;

update ibl_sessions s set valid_trial_ids = v.ids
from (
  select distinct on (eid) eid,
         (select array_agg(t order by t) from unnest(group_a || group_b) as t) as ids
  from trial_splits
  order by eid, created_at desc
) v
where v.eid = s.eid;

create function pg_temp.items(comparison uuid, grp text) returns jsonb language sql stable as $$
  select coalesce(jsonb_agg(jsonb_build_object('eid', eid, 'region', region) order by eid, region),
                  '[]'::jsonb)
  from comparison_members where comparison_id = comparison and split_group = grp
$$;

-- Random split: a subset of its items, split by trials. The op's seed (used for sessions added
-- later) is the first session's; every existing session keeps its own split below.
insert into datasets (id, experiment_id, name, op)
select subset_id, experiment_id, name,
       jsonb_build_object('kind', 'subset', 'items', pg_temp.items(comparison_id, 'A'))
from comparison_map where kind = 'split';

insert into splits (id, experiment_id)
select split_id, experiment_id from comparison_map where kind = 'split';

insert into datasets (id, experiment_id, name, parent_id, op, split_id, split_group)
select case g.grp when 'A' then m.a_id else m.b_id end,
       m.experiment_id, m.name || ' · ' || g.grp, m.subset_id,
       jsonb_build_object('kind', 'split', 'by', 'trials', 'seed', coalesce(s.seed, 0), 'ratio', 0.5),
       m.split_id, g.grp
from comparison_map m
cross join (values ('A'), ('B')) as g (grp)
left join lateral (
  select ts.seed from comparison_members cm join trial_splits ts on ts.id = cm.split_id
  where cm.comparison_id = m.comparison_id order by cm.eid limit 1
) s on true
where m.kind = 'split';

-- Two sets: one subset per group.
insert into datasets (id, experiment_id, name, op)
select case g.grp when 'A' then m.a_id else m.b_id end,
       m.experiment_id, m.name || ' · ' || g.grp,
       jsonb_build_object('kind', 'subset', 'items', pg_temp.items(m.comparison_id, g.grp))
from comparison_map m
cross join (values ('A'), ('B')) as g (grp)
where m.kind = 'paired';

alter table comparisons
  add column dataset_a_id uuid references datasets(id),
  add column dataset_b_id uuid references datasets(id);
update comparisons c set dataset_a_id = m.a_id, dataset_b_id = m.b_id
from comparison_map m where m.comparison_id = c.id;

-- The splits members use become the split's per-session assignments. ratio becomes double
-- precision so a ratio like 0.3 reads back exactly.
alter table trial_splits
  add column split_id uuid references splits(id) on delete cascade,
  alter column ratio type double precision;
update trial_splits ts set split_id = m.split_id
from comparison_map m
where ts.comparison_id = m.comparison_id and m.kind = 'split'
  and ts.id in (select split_id from comparison_members where split_id is not null);

-- One row per run input entry: its trials, snapshot, keys and the model it maps to.
create temp table model_map as
select r.id as run_id, r.workspace_id, r.created_at as run_created, r.started_at, r.finished_at,
       r.status as run_status, r.error as run_error, r.mode, r.params, r.preprocess,
       x.n, (x.item ->> 'comparison_id')::uuid as comparison_id, x.item ->> 'split_group' as split_group,
       (x.item ->> 'eid')::uuid as eid, x.item ->> 'region' as region,
       (x.item ->> 'split_id')::uuid as split_id,
       null::int[] as trial_ids, null::jsonb as snapshot, null::text as key,
       null::uuid as model_id, null::boolean as reused
from runs r, jsonb_array_elements(r.inputs) with ordinality as x (item, n);

-- A split entry trained on its half of the split; an entry without a split on every valid trial.
update model_map mm set trial_ids = case
  when mm.split_id is null then (select valid_trial_ids from ibl_sessions where eid = mm.eid)
  else (select case mm.split_group when 'A' then group_a else group_b end
        from trial_splits where id = mm.split_id)
end;

update model_map mm set snapshot = jsonb_build_object(
  'sources', jsonb_build_array(jsonb_build_object(
    'eid', mm.eid,
    'region', mm.region,
    'pids', (select jsonb_agg(p::text order by p::text collate "C") from unnest(r.pids) as p),
    'trial_ids', (select jsonb_agg(t order by t) from unnest(mm.trial_ids) as t),
    'subject', s.subject,
    'lab', s.lab,
    'session_date', s.session_date,
    'n_units', r.n_good_units)),
  'merge', 'none',
  'window', jsonb_build_object(
    'align_event', coalesce(mm.preprocess -> 'align_event', '"stimOn_times"'),
    'pre_s', coalesce(mm.preprocess -> 'window_pre_s', '0.5'),
    'post_s', coalesce(mm.preprocess -> 'window_post_s', '1.0')),
  'bin_size_ms', coalesce(mm.preprocess -> 'bin_size_ms', '20'))
from ibl_sessions s, ibl_session_regions r
where s.eid = mm.eid and r.eid = mm.eid and r.region = mm.region and mm.trial_ids is not null;

-- dataset key: the snapshot without the catalog info; model key: dataset key + mode + params.
update model_map set key = pg_temp.sha256_json(jsonb_build_object(
  'dataset_key', pg_temp.sha256_json(snapshot || jsonb_build_object('sources', (
    select jsonb_agg(src - 'subject' - 'lab' - 'session_date' - 'n_units')
    from jsonb_array_elements(snapshot -> 'sources') as src))),
  'mode', mode,
  'params', params))
where snapshot is not null;

do $$
begin
  if exists (select 1 from model_map where key is null) then
    raise exception 'a run input has no trials or catalog entry, so its model cannot be rebuilt';
  end if;
  if exists (
    select 1 from run_outputs o where not exists (
      select 1 from model_map mm
      where (mm.run_id, mm.comparison_id, mm.eid, mm.region, mm.split_group)
          = (o.run_id, o.comparison_id, o.eid, o.region, o.split_group))
  ) then
    raise exception 'an output matches no run input';
  end if;
end $$;

-- The first entry with a key (oldest run first) owns the model; later ones reuse it.
create temp table key_owner as
select distinct on (workspace_id, key) workspace_id, key, run_id, n, gen_random_uuid() as model_id
from model_map
order by workspace_id, key, run_created, run_id, n;
update model_map mm set model_id = k.model_id, reused = (mm.run_id, mm.n) <> (k.run_id, k.n)
from key_owner k where k.workspace_id = mm.workspace_id and k.key = mm.key;

insert into models (id, workspace_id, key, mode, params, dataset_snapshot, status, error,
                    output_dir, model_path, final_loss, created_at, started_at, finished_at)
select mm.model_id, mm.workspace_id, mm.key, mm.mode, mm.params, mm.snapshot,
       case when o.id is not null then 'succeeded' when mm.run_status = 'failed' then 'failed'
            else 'queued' end,
       case when o.id is null and mm.run_status = 'failed' then mm.run_error end,
       regexp_replace(o.embedding_path, '/[^/]*$', ''), o.model_path, o.final_loss,
       mm.run_created,
       case when o.id is not null or mm.run_status = 'failed' then mm.started_at end,
       case when o.id is not null then o.created_at
            when mm.run_status = 'failed' then mm.finished_at end
from model_map mm
left join run_outputs o
  on (o.run_id, o.comparison_id, o.eid, o.region, o.split_group)
   = (mm.run_id, mm.comparison_id, mm.eid, mm.region, mm.split_group)
where not mm.reused;

insert into model_outputs (model_id, eid, region, n_units, n_samples, embedding_path, created_at)
select mm.model_id, o.eid, o.region, o.n_units, o.n_samples, o.embedding_path, o.created_at
from model_map mm
join run_outputs o
  on (o.run_id, o.comparison_id, o.eid, o.region, o.split_group)
   = (mm.run_id, mm.comparison_id, mm.eid, mm.region, mm.split_group)
where not mm.reused;

insert into run_models (run_id, model_id, dataset_id, reused)
select mm.run_id, mm.model_id, case mm.split_group when 'A' then m.a_id else m.b_id end, mm.reused
from model_map mm
left join comparison_map m on m.comparison_id = mm.comparison_id
order by mm.run_id, mm.n;

-- --- drop what the new tables replace -------------------------------------------------------

-- Splits only old run snapshots used: the models now hold their trials.
delete from trial_splits where split_id is null;
alter table trial_splits alter column split_id set not null, drop column comparison_id;
alter table trial_splits add unique (split_id, eid);

alter table comparisons
  drop column kind,
  alter column dataset_a_id set not null,
  alter column dataset_b_id set not null,
  add check (dataset_a_id <> dataset_b_id);

alter table runs
  drop column workspace_id, drop column stage, drop column mode, drop column params,
  drop column preprocess, drop column inputs, drop column status, drop column progress,
  drop column error, drop column output_dir, drop column started_at, drop column finished_at;

drop table comparison_members;
drop table run_outputs;
drop table comparison_map, model_map, key_owner;
drop function pg_temp.items(uuid, text);
drop function pg_temp.sha256_json(jsonb);
drop function pg_temp.canonical_json(jsonb);
