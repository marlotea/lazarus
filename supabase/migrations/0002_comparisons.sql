-- Comparisons. An experiment holds several comparisons; each has group A and group B members
-- (session x region). A 'split' comparison puts the same items in both groups and trains each
-- group on its half of the session's random trial split. A 'paired' comparison picks the two
-- groups separately and trains every model on all valid trials of its session.
--
-- Existing data is converted, not dropped: each experiment with a selection becomes one
-- 'split' comparison named 'Comparison 1' holding its items and every split it made, and run
-- snapshots and outputs are re-keyed to that comparison.

create table comparisons (
  id             uuid primary key default gen_random_uuid(),
  experiment_id  uuid not null references experiments(id) on delete cascade,
  name           text not null check (length(name) between 1 and 100),
  kind           text not null check (kind in ('split','paired')),
  created_at     timestamptz not null default now(),
  updated_at     timestamptz not null default now(),
  unique (experiment_id, name)
);

-- Splits outlive removed items (old runs point at them), so an experiment with splits but no
-- items still gets its comparison.
insert into comparisons (experiment_id, name, kind)
select e.id, 'Comparison 1', 'split'
from experiments e
where exists (select 1 from experiment_items i where i.experiment_id = e.id)
   or exists (select 1 from trial_splits s where s.experiment_id = e.id);

-- Splits belong to a comparison. Every row is kept; the current split of a session is the one
-- its members point at.
alter table trial_splits
  add column comparison_id uuid references comparisons(id) on delete cascade;
update trial_splits s set comparison_id = c.id
from comparisons c
where c.experiment_id = s.experiment_id;
alter table trial_splits alter column comparison_id set not null;
create index on trial_splits (comparison_id, eid);

create table comparison_members (
  id             uuid primary key default gen_random_uuid(),
  comparison_id  uuid not null references comparisons(id) on delete cascade,
  split_group    text not null check (split_group in ('A','B')),
  eid            uuid not null,
  region         text not null,
  -- 'split' kind: trials are split.group_a or group_b, by split_group.
  -- 'paired' kind: null, all valid trials of the session.
  split_id       uuid references trial_splits(id),
  unique (comparison_id, split_group, eid, region),
  foreign key (eid, region) references ibl_session_regions(eid, region)
);

do $$
begin
  if exists (
    select 1 from experiment_items i
    where not exists (
      select 1 from trial_splits s
      where s.experiment_id = i.experiment_id and s.eid = i.eid and s.superseded_at is null
    )
  ) then
    raise exception 'an experiment item has no current split, so it cannot become a member';
  end if;
end $$;

-- Each item becomes an A and a B member on its session's current split.
insert into comparison_members (comparison_id, split_group, eid, region, split_id)
select c.id, g.split_group, i.eid, i.region, s.id
from experiment_items i
join comparisons c on c.experiment_id = i.experiment_id
join trial_splits s
  on s.experiment_id = i.experiment_id and s.eid = i.eid and s.superseded_at is null
cross join (values ('A'), ('B')) as g (split_group);

-- Run snapshots: each {eid, region, split_id} becomes an A and a B entry of the comparison,
-- one entry per model, so progress.total (items x 2) still equals the number of entries.
update runs r set inputs = (
  select coalesce(
    jsonb_agg(
      jsonb_build_object(
        'comparison_id', c.id,
        'comparison_name', c.name,
        'split_group', g.split_group,
        'eid', x.item -> 'eid',
        'region', x.item -> 'region',
        'split_id', x.item -> 'split_id'
      )
      order by x.n, g.split_group
    ),
    '[]'::jsonb
  )
  from jsonb_array_elements(r.inputs) with ordinality as x (item, n)
  cross join (values ('A'), ('B')) as g (split_group)
  join comparisons c on c.experiment_id = r.experiment_id
);

-- Outputs name their comparison. No foreign key: the comparison may be deleted later.
alter table run_outputs add column comparison_id uuid;
update run_outputs o set comparison_id = c.id
from runs r
join comparisons c on c.experiment_id = r.experiment_id
where r.id = o.run_id;
alter table run_outputs alter column comparison_id set not null;
alter table run_outputs drop constraint run_outputs_run_id_eid_region_split_group_key;
alter table run_outputs add unique (run_id, comparison_id, eid, region, split_group);

drop index one_current_split;
alter table trial_splits drop column superseded_at, drop column experiment_id;
drop table experiment_items;
