-- Where an analysis runs: `local` (app.worker) or `arc` (app.arc, a CPU Slurm job on UBC ARC
-- Sockeye). Not part of the analysis key: the same models and params give the same result
-- wherever it ran. `slurm_job_id` is set once the job is submitted, so a restarted dispatcher
-- keeps polling the jobs it left running. Only adds columns.

alter table analyses
  add column target text not null default 'local' check (target in ('local', 'arc')),
  add column slurm_job_id text;
