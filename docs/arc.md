# Training on UBC ARC (Sockeye)

Lazarus can queue model training onto ARC Sockeye with Slurm, next to local runs. In the Train
panel, set **Train on** to **UBC ARC**. Those models are skipped by the local worker (`make worker`)
and picked up by the ARC dispatcher (`make arc`).

Open OnDemand (<https://ondemand.arc.ubc.ca/>) is only a web portal, so the app does not use it to
submit jobs. It goes through plain `ssh` and `rsync` to the Sockeye login node. OnDemand stays
useful for the one-time setup below (Files, **Open in Terminal**) and for watching jobs
(**Jobs → Active Jobs**).

## How a model runs on ARC

1. The dispatcher claims a queued `arc` model.
2. It preprocesses the model's sources **on this computer**, where the IBL cache is. Compute nodes
   need no internet.
3. It writes a bundle to `DATA_DIR/arc/<model_id>/`: `job.json`, `inputs/*.npz` and `submit.sh`.
4. It copies the backend code to `/scratch/<alloc>/lazarus/code/` and the bundle to
   `/scratch/<alloc>/lazarus/models/<model_id>/`, then runs `sbatch`. The Slurm job id appears on
   the model in the app.
5. Every 30 s it polls `sacct`. When a job completes, it copies `out/` back to
   `DATA_DIR/models/<model_id>/` and records the model as the local worker would, so analyses
   work the same way. If a job fails, times out or runs out of memory, the model fails with the end
   of `slurm.log`.

On Sockeye, the job runs `python -m app.arc.job <bundle>`. That trains with the same code as the
local worker (`app/pipeline/fit.py`) and needs no database.

**Dry run.** `ARC_DRY_RUN=1` is the default. In a dry run, the dispatcher only does steps 1–3 and
also writes `commands.sh`, the exact `ssh`, `rsync`, `sbatch` and `sacct` commands it would run.
The model then fails with a message that points at them, and nothing reaches ARC. Set
`ARC_DRY_RUN=0` once the setup below works. Then queue the run again: failed models are queued
again.

## One-time setup

### 1. Account and network

- Your CWL account must be on the allocation, `st-mmadha01-1`. That's the `/arc/project` and
  `/scratch` folders shown in OnDemand.
- Off campus, connect to UBC myVPN first. Sockeye's login node accepts ssh only from UBC networks.

### 2. SSH from this computer

Add an SSH key to Sockeye. From this computer:

```sh
ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519_arc        # if you have no key yet
ssh-copy-id -i ~/.ssh/id_ed25519_arc.pub <cwl>@sockeye.arc.ubc.ca
```

If `ssh-copy-id` is refused, append the `.pub` file to `~/.ssh/authorized_keys` on Sockeye
yourself (OnDemand → Open in Terminal).

Then add a host alias to `~/.ssh/config`. The dispatcher only knows the name `sockeye`:

```
Host sockeye
    HostName sockeye.arc.ubc.ca
    User <cwl>
    IdentityFile ~/.ssh/id_ed25519_arc
    ControlMaster auto
    ControlPath ~/.ssh/cm-%r@%h:%p
    ControlPersist 12h
```

The dispatcher runs ssh with `BatchMode=yes`, so it never waits on a password or Duo prompt. If
Sockeye asks for MFA, run `ssh sockeye true` once a day and answer the prompt. Every later
dispatcher call then reuses that connection (ControlMaster). Check that it works with
`ssh -o BatchMode=yes sockeye hostname`.

### 3. Python on Sockeye

Do this once, in OnDemand → Open in Terminal or over ssh. The environment goes in project storage,
because scratch is purged:

```sh
module load intel-oneapi-compilers/2023.1.0 python/3.11.6   # module spider python lists others
mkdir -p /arc/project/st-mmadha01-1/lazarus
python -m venv /arc/project/st-mmadha01-1/lazarus/venv
/arc/project/st-mmadha01-1/lazarus/venv/bin/pip install -r requirements.txt
```

`requirements.txt` is `backend/arc/requirements.txt`. Upload it with OnDemand → Files, or copy it
with `scp backend/arc/requirements.txt sockeye:`. If the job needs the module loaded at run time,
put the same line in `ARC_SETUP`. The venv's Python comes from that module, so jobs load it.

### 4. `backend/.env`

```sh
ARC_HOST=sockeye
ARC_ACCOUNT=st-mmadha01-1
ARC_SETUP=module load intel-oneapi-compilers/2023.1.0 python/3.11.6
ARC_SBATCH_ARGS=--nodes=1 --ntasks=1 --time=02:00:00 --cpus-per-task=4 --mem=16G
ARC_DRY_RUN=1                             # 0 to really submit
```

Optional: `ARC_REMOTE_DIR` (default `/scratch/<ARC_ACCOUNT>/lazarus`), `ARC_PYTHON` (default
`/arc/project/<ARC_ACCOUNT>/lazarus/venv/bin/python`), `ARC_POLL_S` (default 30).

Jobs request one GPU by default (`ARC_GPUS=1`, which adds `--gpus-per-node=1`). They are charged
to the allocation's GPU account, `<ARC_ACCOUNT>-gpu` (`st-mmadha01-1-gpu`); set `ARC_GPU_ACCOUNT`
if yours is named differently. `ARC_GPUS=0` runs on CPU under `ARC_ACCOUNT`. CEBRA uses the GPU
when the job has one. `sacctmgr show assoc user=$USER` on Sockeye lists the accounts (checked 2026-12-14:
`st-mmadha01-1` and `st-mmadha01-1-gpu`).

## Running it

```sh
make arc      # in its own terminal, next to make api / make worker / make web
```

Restart `make worker` after updating. Older workers do not know about `target` and would train
ARC models locally.

Stopping the dispatcher does not stop jobs. On restart it keeps polling every submitted job. A
model that was claimed but never submitted (the dispatcher stopped in between) is marked failed.
To cancel a job, run `scancel <job id>` on Sockeye; the model then fails with `CANCELLED`.

## First real job: checklist

1. `ssh -o BatchMode=yes sockeye hostname` prints a login node name.
2. Queue one small ARC model with `ARC_DRY_RUN=1`. Read `DATA_DIR/arc/<model_id>/submit.sh` and
   `commands.sh`.
3. On Sockeye, run the job by hand on a copy of the bundle:
   `cd /scratch/st-mmadha01-1/lazarus/code && /arc/project/st-mmadha01-1/lazarus/venv/bin/python -m app.arc.job <bundle>`.
   Copy the code and bundle first with the `rsync` lines from `commands.sh`.
4. Set `ARC_DRY_RUN=0`, restart `make arc`, and queue the run again.

## Status and limits (2026-12-14)

- **Training works on ARC.** It was checked end to end: Control 02, 40 models, on one GPU each
  under `st-mmadha01-1-gpu`. Each took under a minute on the node.
- **Analyses (GWOT) do not run on ARC yet.** The local worker (`make worker`) still runs them, on
  this computer. Moving them to ARC as CPU jobs under `st-mmadha01-1` is the next step. Until
  then, a worker started with queued analyses runs them locally. POT's native code ignores Ctrl-C
  in the middle of a comparison, so stopping it then needs `kill -9`, and the analysis stays
  `running` until it is requeued.
- Sockeye specifics found while testing, and now handled:
  - jobs must give `--nodes`;
  - `sbatch` must run from `/scratch`, not `/arc/home`;
  - `/arc/home` is read-only on compute nodes, so caches go to `/scratch/<alloc>/lazarus/cache`;
  - the default torch (CUDA 13) wheel has no kernels for Sockeye's GPUs, so the CUDA 12.6 build is
    used;
  - Python is `module load intel-oneapi-compilers/2023.1.0 python/3.11.6`.
