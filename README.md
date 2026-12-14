# Research Tracker

A small web app for running and keeping track of CEBRA experiments on the International Brain
Laboratory (IBL) Brain Wide Map data.

You pick recording sessions and brain regions, carve them into datasets (keep some, split
them in two, or merge them), and train CEBRA embeddings on them with a few clicks. The app
remembers what each model was trained on and never trains the same thing twice.

## What you can do

- **Create an experiment** and fill its pool with the sessions × brain regions you care about.
- **Build datasets** from that pool:
  - keep only some sessions, subjects or regions,
  - split it into two halves (A and B) by trials, subject, session or region,
  - merge several sessions into one model.
- **Compare** two datasets side by side (for example, half A against half B).
- **Train** CEBRA models (time, behaviour or hybrid mode) on any datasets, and watch them go
  from queued to running to done.
- **Look up** any model: what data it saw, its settings, its loss and where its files are.
- **Analyse** trained models: pick models for A and B (several seeds each) and measure how far
  apart their embeddings are against how far seeds of the same data land, with a permutation
  test.

It runs on synthetic data out of the box, so you can try it without downloading anything.
Real IBL data works too; see the developer guide.

## Quick start

You need Node 20+ with pnpm, [uv](https://docs.astral.sh/uv/), Docker (running) and make.

```sh
make install        # dependencies and .env files
make db             # start the local database (Docker)
make db-reset       # create the tables
make sync-catalog   # load the synthetic sessions
```

Then, each in its own terminal:

```sh
make api      # the backend, http://localhost:8000
make worker   # trains the models
make web      # the app, http://localhost:3000
```

Open http://localhost:3000 and click **New experiment**.

## What's where

| Folder | What |
| --- | --- |
| `frontend/` | The web app (Next.js) |
| `backend/` | The API and the training worker (Python, FastAPI, CEBRA) |
| `supabase/` | The database setup |
| `docs/` | Technical documentation |
| `development/` | Standalone research scripts, separate from the app |

## More details

- [**Developer guide**](docs/developer-guide.md): how it fits together, a full walkthrough,
  using real IBL data, all commands and settings, known limits and troubleshooting.
- [Training on UBC ARC](docs/arc.md): queue models as Slurm jobs on Sockeye, and the one-time
  setup.
- [v1 data design](docs/v1-data-design.md): how pools, datasets, comparisons and models work,
  and what is still planned.
- [v0 build plan](docs/v0-build-plan.md): the original design.

## Credits

The stratified Wasserstein comparison of embeddings (`backend/app/analysis/sgw.py`) is adapted
from [Cebra_GW](https://github.com/HBXK/Cebra_GW) by Henri Klinteback, Deven Shidfar,
Khanh Dao Duc, Manu Madhav and Lior Silberman.
