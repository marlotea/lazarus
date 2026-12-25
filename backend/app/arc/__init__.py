"""Run models and GWOT analyses on UBC ARC Sockeye with Slurm, next to the local worker.

A model or analysis queued with `target = 'arc'` is left alone by `app.worker`. The dispatcher
(`python -m app.arc`, or `make arc`) claims it and:

1. prepares its inputs here: preprocesses sources for a model
   (`app.pipeline.fit.preprocess_dataset`) or gathers trained embeddings for an analysis
   (`app.worker.analysis_clouds`);
2. writes a bundle (`job.json`, `inputs/`, `submit.sh`):
   - models: `DATA_DIR/arc/<model_id>/` (GPU job under `<ARC_ACCOUNT>-gpu` when `ARC_GPUS > 0`)
   - analyses: `DATA_DIR/arc/analyses/<analysis_id>/` (CPU job under `ARC_ACCOUNT`)
3. copies the backend code and the bundle to Sockeye over ssh/rsync, and `sbatch`es it;
4. polls `sacct`; when the job completes, copies `out/` back to `DATA_DIR/models/<model_id>/`
   or `DATA_DIR/analyses/<analysis_id>/` and records the result as the local worker would.

On Sockeye the job runs `python -m app.arc.job <bundle>` (`app.arc.job`), which uses the same
DB-free computation as the local worker (`app.pipeline.fit.fit` or `app.analysis.run.run_analysis`).

With `ARC_DRY_RUN` (the default), steps 3 and 4 are skipped: the bundle and the exact commands are
written, and the model or analysis fails with a message pointing at them, so nothing reaches ARC.
"""
