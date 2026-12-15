# Research Tracker: developer guide

The technical reference for the app: architecture, setup, the worker, real IBL data, commands,
configuration, known limits and troubleshooting. For a short overview, see the
[root README](../README.md).

Track Experiments and the CEBRA models trained on them. An experiment's **pool** holds the IBL
session × brain-region items it uses and the binning defaults. **Datasets** form a tree under
the pool: each is a parent plus one operation, a **subset** (keep some sources), a **merge**
(train its sources as one model, as a pseudo-population or with CEBRA multi-session) or a
**split** into exactly A and B (each session's trials at random, or by subject, session or
region). A **comparison** is dataset A vs dataset B. A **run** queues one CEBRA config over
several datasets; it trains one **model** per source of each dataset (one per merged dataset),
and a model whose dataset and config were trained before (in any experiment) is reused instead
of trained again. v1 is described in [`v1-data-design.md`](v1-data-design.md), v0 in
[`v0-build-plan.md`](v0-build-plan.md).

| Folder | What |
| --- | --- |
| `frontend/` | Next.js (App Router, TypeScript, Tailwind, shadcn/ui), talks only to the API |
| `backend/` | FastAPI app and the CEBRA worker, managed by uv |
| `supabase/` | Local Supabase config, SQL migrations (`0001` to `0004`) and seed |
| `docs/` | This guide and the v0 and v1 design documents |
| `development/` | Standalone research scripts (its own uv project, see `development/README.md`); the app does not import it |

### Backend layout

| Module | What |
| --- | --- |
| `app/routers/` | HTTP endpoints: `experiments`, `data` (pool and datasets), `comparisons`, `catalog`, `runs` (runs, models and `GET /api/cebra/schema`), `analyses` (analyses and `GET /api/analyses/schema`) |
| `app/data/` | Dataset logic, no HTTP: `ops` (the five operation models), `resolve` (pool down the tree to a resolved dataset), `spec` (resolved dataset, keys, which configs a merged dataset can train with), `store` (database loading) |
| `app/analysis/` | Comparing embeddings, no HTTP or database: `sgw` (stratified Wasserstein distance, MMD test and HDBSCAN, adapted from [Cebra_GW](https://github.com/HBXK/Cebra_GW)), `compare` (two sides of embeddings: distances, noise floor, test, map), `run` (DB-free entry point shared by the local worker and ARC jobs) |
| `app/pipeline/` | Importable without FastAPI: `preprocess` (binning), `splits` (valid trials, random splits), `merge` (pseudo-population join, per-session stacking), `cebra_train` |
| `app/ibl/` | Catalog sync, the ONE client, real and fake (`IBL_FAKE=1`) data loaders |
| `app/schemas/` | Pydantic request and response models; `cebra.py` holds the per-mode CEBRA params the Train form is built from |
| `app/worker.py` | The local training and analysis loop |
| `app/arc/` | UBC ARC Sockeye Slurm dispatcher (`dispatcher`, `slurm`, `job`) for models and analyses |

### Current status

v1 is built in phases ([`v1-data-design.md`](v1-data-design.md#phases)). Done: P0 (separate
test database), P1 (pool, dataset tree with subset and split, comparisons as dataset pairs,
models as the unit of work, the four model views), P3 (merge as a pseudo-population) and P4
(merge with CEBRA multi-session). P2 is in part: the `phase` operation cuts a dataset to one
task phase's window (`pre_stim`, `stim`, `move`, `feedback`), so one experiment can hold every
phase; a free `binning` override and comparison phases are not built yet. Both model training
(GPU) and GWOT analyses (CPU) can run on UBC ARC Sockeye with Slurm ([arc.md](arc.md)), alongside
the local worker. Analyses compare the embeddings of trained models (see [Analyses](#analyses)).

Five processes on one machine: Postgres (local Supabase in Docker), the API (`make api`), the
worker (`make worker`), the web app (`make web`) and your browser. The browser only talks to the
API; the API and the worker only meet in Postgres (the worker polls it for queued models).

## Prerequisites

- Node 20+ and [pnpm](https://pnpm.io/installation)
- [uv](https://docs.astral.sh/uv/). The backend pins Python 3.11 (`backend/.python-version`);
  uv uses an installed 3.11 or downloads one.
- Docker (Docker Desktop on macOS), running
- The [Supabase CLI](https://supabase.com/docs/guides/local-development/cli/getting-started)
  is optional: the Makefile runs it as `npx --yes supabase@3.2.0`. To use a global install,
  pass `SUPABASE=supabase`, e.g. `make db SUPABASE=supabase`.
- GNU make (the macOS one is fine)
- Disk: about 3 GB for the dependencies (PyTorch, CEBRA, ibllib, Next.js) and about 2 GB for
  the Supabase Postgres image (plus a small Kong gateway image). Real IBL data needs much more; see [Real IBL data](#real-ibl-data).
- A CUDA GPU is optional; CEBRA falls back to CPU.

## Setup

```sh
git clone <repo-url> research-tracker && cd research-tracker

# 1. Environment files + dependencies. `make install` copies backend/.env.example to
#    backend/.env and frontend/.env.local.example to frontend/.env.local if they are
#    missing (it never overwrites them), then runs `uv sync` and `pnpm install`.
make install

# 2. Database: start local Supabase (Postgres on 127.0.0.1:54322), then create the tables
#    and the default workspace from supabase/migrations + supabase/seed.sql.
make db
make db-reset

# 3. IBL catalog. With IBL_FAKE=1 (the default in .env.example) this writes 10 synthetic
#    sessions (subjects FAKE01 to FAKE06, regions CA1, DG, LP, VISp, MOs, PO) and needs
#    no network.
make sync-catalog
```

The first `make db` pulls the Postgres image and takes a minute or two. `supabase/config.toml`
disables every Supabase service the app does not use (the REST API, Studio, Auth, Storage,
Realtime, ...), so it starts only Postgres; FastAPI is the only database client.

`make db-reset` drops and re-creates the whole local database: experiments, runs and the
catalog. Run `make sync-catalog` again after it. Files under `DATA_DIR` are not touched. To
apply new migrations to a database and keep its data, run `npx --yes supabase@3.2.0 migration up`
instead.

Check the setup with `make test` (backend `pytest` + frontend `vitest`). The backend tests run
on their own database, `postgres_test` on the same local server, which `make test` recreates
from the migrations first (`make test-db` does only that step). They never read or write the
dev database; set `TEST_DATABASE_URL` to use another one (its name must end in `_test`). The suite
always runs on the fake IBL data (`tests/conftest.py` sets `IBL_FAKE=1`), whatever
`backend/.env` says.

## Running

Each in its own terminal, from the repo root:

```sh
make api      # FastAPI on http://localhost:8000 (interactive docs at /docs)
make worker   # CEBRA worker: polls Postgres every 3 s, trains one model at a time
make web      # Next.js on http://localhost:3000
make arc      # optional: ARC dispatcher for models trained on Sockeye (docs/arc.md)
```

Open http://localhost:3000. The sidebar footer (top bar on a phone) shows "Worker online"
while `make worker` is running and "Worker offline" otherwise. Stop each with Ctrl-C. make may
print an error line for the stopped command; that is expected (the worker still fails its
current model with "worker stopped" and removes its heartbeat).

## Walkthrough: from an empty database to trained models

With the fake catalog synced and the three processes running:

1. **Create an experiment.** On **Experiments**, click **New experiment**, give it a title
   (for example "CA1 smoke test") and click **Create experiment**. You land on its page.
2. **Fill the pool.** In **1 Data**, click **Edit pool**. A panel opens on the right with the
   binning defaults (align event, window, bin size) and the catalog. Group by **Region**, open
   `CA1`, tick FAKE01 2026-01-12 and FAKE02 2026-02-03 and click **Save**. The pool line shows
   its size: "2 sessions · 1 region · 101 units · 1,267 trials".
3. **Split it.** Click **New dataset**. Keep the parent **Pool**, pick **Split by trials** (a
   random seed is filled in; A takes 50%) and name it `CA1 halves`. The preview shows groups A
   and B with each source's units and trials. Keep **Also create the comparison A vs B** ticked
   and click **Save**: the tree gets `CA1 halves · A` and `CA1 halves · B`, and **2 Comparisons**
   gets `CA1 halves`. **Split by attribute** puts subjects, sessions or regions into A or B
   instead; **Subset** keeps the sources that match its filters; **Merge** makes every source
   of its parent train as one model, either as one population (units of every session side by
   side, trials joined at random from a seed) or with CEBRA multi-session (one shared
   embedding, each session keeps its own units). A merge cannot sit under another merge; a
   split below a merge keeps it, so A and B each train one merged model. The + on a row makes
   a dataset under it; a row's menu deletes a dataset with everything below it (refused while
   a comparison uses one of them) or a comparison.
4. **Train.** In **3 Models**, click **Train models**. Tick datasets, or a comparison (which
   ticks both of its datasets). Keep mode **Time** and the suggested name `time-01`. For a quick
   check set **Max iterations** to `100` (the default, 5000, takes several minutes per model on
   a CPU). **Seeds** queues that many models per dataset, seeds counting up from the config's
   **Seed**; an analysis needs 2 or more per side to measure seed noise. The footer says what queueing does, e.g. "Trains 4 new models · reuses 0". Click
   **Queue**: the panel switches to the run's details.
5. **Let the worker train them.** If `make worker` is not running, a yellow bar says so ("The
   worker is not running, so queued models will wait..."); start it. Each model goes
   **Queued**, **Running**, **Succeeded** (a few seconds each for this example on a laptop CPU).
   Lists poll every 3 s while something is queued or running. Queue the same datasets and
   config again and the footer says "Trains 0 new models · reuses 4": the run finishes at once.

The models table has four views: **Flat** (newest first), **By dataset**, **By comparison**
(A and B side by side) and **By run** (with which models each run reused). Click a model for its
details: the frozen dataset (sources, trial counts, window, bin size), the config, the runs that
asked for it, its timing, loss and output files, and the error when it **Failed**. Outputs land
in `DATA_DIR/models/<model_id>/` (see below). Editing a dataset never changes a trained model;
the next queue makes new models for the new data.

### What the worker does

`make worker` (`python -m app.worker`) claims the oldest queued model (`for update skip
locked`, so several workers never take the same one). A model holds a frozen snapshot of its
dataset: its sources (session × region, its probes and the trial ids it trains on; one source
unless the dataset is merged), the merge, the window and the bin size. The worker preprocesses
each source into `DATA_DIR/preprocess/<hash>.npz` (reused whenever the source, trials and
binning match): good units only, spike counts in `bin_size_ms` bins over a window around the
align event of each trial. Then, by merge:

| Merge | Training matrix | Files in `DATA_DIR/models/<model_id>/` |
| --- | --- | --- |
| none | the source's npz | `embedding.npy`, `model.pt`, `labels.npz` |
| pseudo-population | one session's regions side by side; across sessions, each keeps a seeded random `n` of its trials (`n` = the smallest session's count) and row block `i` holds trial `i` of every session. Cached in `DATA_DIR/merged/<hash>.npz` | `embedding.npy`, `model.pt`, `labels.npz` |
| multi-session | one matrix per session (its regions side by side), trained into one shared embedding | `model.pt`, and `embedding_<i>.npy`, `labels_<i>.npz` per session |

Every model also logs to `train.log` there and gets one `model_outputs` row per source (a merged
source's row points at the embedding it is part of). A failed model keeps the end of its
traceback in `models.error`, and queueing it again trains it again. Ctrl-C or SIGTERM fails the current model with "worker stopped"; a
worker that died mid-model (e.g. `kill -9`) fails that model with "worker restarted mid-run"
when it starts again. A run's status follows from its models. With `IBL_FAKE=1` the data is a
synthetic recording whose neurons follow wheel velocity, stimulus contrast and movement.

The pipeline is importable without FastAPI, e.g. from a notebook:

```python
from app.pipeline.preprocess import preprocess_item, load_preprocessed
from app.pipeline.cebra_train import train_group, train_multi_session
from app.pipeline.merge import join_pseudo_population
```

## Analyses

An analysis asks how different the embeddings of two sets of trained models are, beyond the
noise of training. It trains nothing: train the datasets first, with several seeds each
(**Seeds** in **Train models**). Then either tick models in **3 Models** and click **Compare**,
click **Compare** on a model's panel, or click **New analysis** in **4 Analyses**. The panel
lists the succeeded models with one embedding as groups: the seeds of one config on the same
data. Tick a group for all its seeds, or pick seeds one by one, for side A and for side B. Once
one side has models, the other side lists first, highlighted, the models they were compared
with: the same config trained on the other dataset of a comparison. Any other model can be
picked too. Models trained with different settings (anything but the seed, within a side or
between the sides) get a warning before queueing, and the analysis keeps it. **Queue** and the
worker runs it when no model is waiting to train.

Each embedding is one point cloud, used whole (**Max points** cuts it down for a quick
preview). Every point gets a profile, the quantiles of its distances to the other points of its
embedding; the distance D between two embeddings is the exact optimal-transport cost between
their profiles. D ignores rotation, reflection, shifts and the order of the points, so it
compares the shape of two separately trained models. The **Metric** `auto` is geodesic (the
angle on the unit sphere) when every model was trained with cosine distance, the CEBRA
default, and euclidean otherwise.

The result:

- **Between ÷ within**: the mean D between an A and a B embedding over the mean D between two
  seeds of the same side. About 1 means A and B differ no more than retraining does. It and the
  test need two or more models on each side; with one, the result is D alone.
- **Permutation test**: MMD² on the kernel exp(−D² / 2σ²) (σ the median D), with a p-value over
  every way of relabelling the embeddings into two groups of the same sizes (random
  relabellings when there are more than **Permutations**). With n seeds per side the smallest
  possible p is 2 / C(2n, n): 0.1 for 3, 0.008 for 5, so use at least 4.
- **vs reference**: this ratio over another analysis's, e.g. a random trial split of the same
  data, which adds the noise of which trials were recorded.
- Charts: the D matrix, a 2-D map of the embeddings (classical MDS of D), each embedding's mean
  distance profile, and HDBSCAN clusters found without the labels.

The worker (or the ARC dispatcher for analyses queued with **UBC ARC**, see [arc.md](arc.md))
writes `DATA_DIR/analyses/<analysis_id>/analysis.log` and `result.npz` (D, the kernel, the map,
the mean profiles, sides and seeds). Locally, transports run in parallel threads
(`ANALYSIS_THREADS`, 0 = every core) within a memory budget (`ANALYSIS_MEMORY_GB`, default 8);
on ARC, threads and memory come from the Slurm allocation (`ARC_ANALYSIS_SBATCH_ARGS`). One pair
needs about 40 bytes × n_A × n_B, so two 11k-point embeddings take ~4.8 GB and a few minutes. An
analysis with a pair over the budget fails before any work, saying so. An analysis whose params
and models match one that already succeeded in the workspace reuses its result.

## Real IBL data

`IBL_FAKE=1` (the default in `.env.example`) uses synthetic data and never touches the network.
To use the public IBL server (openalyx), set `IBL_FAKE=0` per command (an environment variable
wins over `.env`) for the catalog sync, the API and the worker alike:

```sh
# Catalog: Brain Wide Map sessions with CA1 units. --limit N keeps the first N sessions by
# date, --eids picks sessions by eid.
IBL_FAKE=0 make sync-catalog ARGS="--regions CA1 --limit 5"
IBL_FAKE=0 make sync-catalog ARGS="--regions CA1 --eids 9a6e127b-bb07-4be2-92e2-53dd858c2762,446f4724-1690-49f9-819a-2bd8e2ea88ce"

IBL_FAKE=0 make api
IBL_FAKE=0 make worker
```

(Or set `IBL_FAKE=0` in `backend/.env`; `make test` still runs on fake data.)

- The two eids above are good first sessions for CA1: PL015 2022-02-21 (62 CA1 units, one
  probe, 627 valid trials) and KS096 2022-06-20 (39 CA1 units, one probe, 701 valid trials).
  The first sessions by date have only 10-11 CA1 units, which is little to train on.
- The catalog comes from `brainwidemap` (pinned to commit `705b7cb`; later commits change the
  aggregate tag that `bwm_units` checks). `bwm_query` reads the bundled 2023-12 BWM freeze and
  `bwm_units` downloads two aggregate tables (about 115 MB, once) into
  `ONE_CACHE_DIR/bwm_tables`. A sync takes about 30 s.
- Adding a session to the pool loads its trials table (a few MB) to find its valid trials, so
  **Save** in the pool panel takes a few seconds per new session. The worker downloads each
  probe's spike
  sorting (about 0.5-0.7 GB per probe, about a minute each), the wheel, and once the 25 µm
  Allen atlas (about 40 MB), all under `ONE_CACHE_DIR` (default `~/448-data/ONE`). Later runs
  on the same sessions reuse the cache: a 2-session Time run with 500 iterations takes about
  90 s once the data is cached.
- Fake and real sessions live side by side in the catalog (fake subjects are `FAKE01` to
  `FAKE06`); sync only adds or updates rows. Keep each experiment to one kind, and run the API
  and the worker in the matching mode: a worker started with `IBL_FAKE=0` cannot preprocess
  fake sessions and vice versa (the model fails with a message saying so), and an API in the
  wrong mode cannot load their trials (Save in the pool panel shows the error).
- ONE writes its settings to `~/.one` and warns that the shared public account will be retired
  at some point; register your own account on openalyx if it stops working. It also prints
  `ALFWarning`s about multiple dataset revisions (it picks the latest; harmless).

## Code graph for coding agents

[code-review-graph](https://github.com/tirth8205/code-review-graph) keeps a local graph of the
code (functions, classes, imports, calls, tests) in `.code-review-graph/graph.db`, which git
ignores, and serves it to Claude Code as an MCP server (`.mcp.json`). Set it up once per clone:

```sh
make graph   # installs code-review-graph 2.4.0, points git at .githooks, builds the graph
```

Restart Claude Code afterwards and approve the `code-review-graph` server. `CLAUDE.md` tells
agents to use the graph first. The hooks in `.claude/settings.json` update it at session start,
after each Edit or Write, and at the end of each turn; the git hooks in `.githooks/` update it
after commits, checkouts, merges and rebases. Without the tool installed, all of them do
nothing.

## Other commands

| Command | Does |
| --- | --- |
| `make db-stop` | Stop local Supabase (the data survives; `make db` starts it again) |
| `make db-reset` | Drop and re-create the local database from `supabase/migrations` + `seed.sql` |
| `make types` | Regenerate `frontend/lib/api-types.ts` from the running API's OpenAPI schema |
| `make sync-catalog ARGS="--regions CA1,DG --limit 50"` | Fill the IBL catalog tables (fake or real per `IBL_FAKE`; also `--eids EID,EID`) |
| `make test` | Recreate the test database, then backend `pytest` + frontend `vitest run` |
| `make test-db` | Recreate `postgres_test` from the migrations and the seed |
| `make lint` | `ruff` + `eslint` |
| `cd frontend && pnpm build` | Production build of the web app |

## Environment variables

| File | Variable | Meaning |
| --- | --- | --- |
| `backend/.env` | `DATABASE_URL` | `postgresql+psycopg://postgres:postgres@127.0.0.1:54322/postgres` (local Supabase) |
| `backend/.env` | `DATA_DIR` | Preprocessing cache and run outputs, default `~/448-data` (`~` is expanded) |
| `backend/.env` | `ONE_BASE_URL` | Public IBL server, `https://openalyx.internationalbrainlab.org` |
| `backend/.env` | `ONE_CACHE_DIR` | Where ONE stores downloaded IBL files (default `~/448-data/ONE`) |
| `backend/.env` | `IBL_FAKE` | `1` = synthetic IBL data instead of real downloads (dev and tests) |
| `backend/.env` | `ANALYSIS_MEMORY_GB` | Memory the worker's analysis transports may use at once (default `8`) |
| `backend/.env` | `ANALYSIS_THREADS` | Threads for an analysis's transports, `0` = every core (default) |
| `backend/.env` | `ARC_*` | UBC ARC dispatcher: `ARC_DRY_RUN`, `ARC_HOST`, `ARC_ACCOUNT`, `ARC_SETUP`, `ARC_SBATCH_ARGS` and more; see [arc.md](arc.md) |
| `backend/.env` | `CORS_ORIGINS` | Comma-separated allowed origins, e.g. `http://localhost:3000` |
| `frontend/.env.local` | `NEXT_PUBLIC_API_URL` | `http://localhost:8000` |

## Known limits (v1: P0, P1, P3 and P4 built)

- Trials are concatenated before CEBRA training, so CEBRA's time offsets can pair bins across a
  trial boundary.
- Hybrid mode cannot use a discrete label: CEBRA 0.6.1's sklearn API does not implement that
  combination, so the API rejects it.
- A model needs at least `batch_size` rows (time bins; 75 per trial with the default window);
  otherwise it fails with a message.
- A merged dataset limits its labels, checked at queue time: a pseudo-population of more than
  one session can only use `time_in_trial` as a behaviour label (Time mode works), and
  multi-session needs Behaviour mode, at least two sessions and either continuous labels or a
  discrete one, not both (see [`v1-data-design.md`](v1-data-design.md)).
- A dataset's window is the pool's unless a `phase` operation sets one of the four phase
  windows (`app/schemas/binning.py`, `PHASES`); the bin size is always the pool's. A free
  `binning` override and comparison phases (P2 in
  [`v1-data-design.md`](v1-data-design.md)) are not built yet.
- Trial splits are a plain seeded random split of the valid trials (not stratified by choice or
  contrast). A trial is valid when its stimulus, first-movement and feedback times all exist.
- Models and analyses cannot be cancelled. Embeddings are compared by analyses only; read
  anything else from `DATA_DIR/models/<model_id>/` (the model panel shows the paths).
- An analysis compares one embedding per model, so a multi-session model (one embedding per
  session) cannot be picked. A dataset with several unmerged sources trains one model per
  source; each is its own group in the picker.
- The worker-online dot uses a 15 s heartbeat, so a worker killed with `kill -9` still shows
  online for up to 15 s.
- The pool editor's catalog shows at most 2000 rows per filter (the API's default limit);
  narrow the filters on a big real catalog.

## Troubleshooting

- **"Cannot reach the API at http://localhost:8000"** (toast or card): `make api` is not
  running, or `NEXT_PUBLIC_API_URL` in `frontend/.env.local` points elsewhere (restart
  `make web` after changing it). A browser on another origin than `CORS_ORIGINS` sees the same
  message.
- **"Cannot reach the database. Is Supabase running?"**: start it with `make db`. **"Workspace
  'cpsc-448' missing; run `make db-reset`"** or **"Database error. If the tables are
  missing..."**: the tables or the seed are missing; run `make db-reset`, then
  `make sync-catalog`.
- **Empty Region filter / no catalog items in Edit pool**: the catalog is empty (for
  example right after `make db-reset`); run `make sync-catalog`.
- **Queued models never start / "Worker offline"**: start `make worker`, in the same `IBL_FAKE`
  mode as the experiment's data.
- **Sandboxed shells (e.g. AI coding agents):** ONE writes `~/.one`, the worker and the sync
  write to `DATA_DIR` and `ONE_CACHE_DIR` under your home folder, and the servers bind local
  ports; run these commands outside the sandbox. If uv cannot write its cache inside a sandbox,
  point it elsewhere: `UV_CACHE_DIR=$TMPDIR/uv-cache make test`.
- **SSL certificate errors on IBL downloads** (`CERTIFICATE_VERIFY_FAILED`): the python.org
  macOS Python ships without a CA bundle. The loader points `SSL_CERT_FILE` at certifi's bundle
  when it is unset; if that is not enough, run `Install Certificates.command` from the Python
  folder in Applications, or `export SSL_CERT_FILE="$(backend/.venv/bin/python -m certifi)"`.
- **Disk full:** check `df -h`. The ONE cache (`ONE_CACHE_DIR`) grows by about 0.5-0.7 GB per
  real probe; delete session folders there to free space (they are downloaded again when
  needed). `DATA_DIR/preprocess/` and `DATA_DIR/merged/` are caches and safe to delete; `DATA_DIR/models/` holds the
  trained models (v0.1 runs stay in `DATA_DIR/runs/`). If Docker runs out of space while
  pulling the Supabase image, free space and run `make db` again.
- **Matplotlib cache warnings** from ibllib when your home folder is read-only: set
  `MPLCONFIGDIR=/tmp/mpl`.
- **Port already in use:** another `make api` (8000) or `make web` (3000) is still running;
  stop it first.
