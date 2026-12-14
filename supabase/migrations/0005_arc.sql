-- Where a model trains: `local` (app.worker) or `arc` (app.arc, a Slurm job on UBC ARC
-- Sockeye). Not part of the model key: the same data and config is the same model wherever it
-- trained. `slurm_job_id` is set once the job is submitted, so a restarted dispatcher keeps
-- polling the jobs it left running. Only adds columns.

alter table models
  add column target text not null default 'local' check (target in ('local', 'arc')),
  add column slurm_job_id text;
