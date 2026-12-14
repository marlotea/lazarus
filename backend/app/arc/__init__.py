"""Train models on UBC ARC Sockeye with Slurm, next to the local worker.

A model queued with `target = 'arc'` is left alone by `app.worker`. The dispatcher
(`python -m app.arc`, or `make arc`) claims it and:

1. preprocesses its sources here, where the IBL cache is (`app.pipeline.fit.preprocess_dataset`);
2. writes a bundle to `DATA_DIR/arc/<model_id>/`: `job.json`, `inputs/*.npz`, `submit.sh`;
3. copies the backend code and the bundle to Sockeye over ssh/rsync, and `sbatch`es it;
4. polls `sacct`; when the job completes, copies `out/` back to `DATA_DIR/models/<model_id>/`
   and records the outputs as the local worker would.

On Sockeye the job runs `python -m app.arc.job <bundle>` (`app.arc.job`), which trains with the
same `app.pipeline.fit.fit` as the local worker and needs no database or network.

With `ARC_DRY_RUN` (the default), step 3 and 4 are skipped: the bundle and the exact commands are
written, and the model fails with a message pointing at them, so nothing reaches ARC.
"""
