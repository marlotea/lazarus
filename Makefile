# Research Tracker dev commands. Paths are quoted because the repo path may contain spaces.

SUPABASE ?= npx --yes supabase@3.2.0
API_URL  ?= http://localhost:8000
ARGS     ?=
CRG_VERSION ?= 2.4.0

ROOT     := $(CURDIR)
BACKEND  := $(ROOT)/backend
FRONTEND := $(ROOT)/frontend

.PHONY: help install graph db db-stop db-reset api worker arc web types sync-catalog test test-db test-backend test-frontend lint

help:
	@echo "make install       create missing .env files, install backend (uv) and frontend (pnpm) deps"
	@echo "make graph         install code-review-graph, enable .githooks, build the code graph"
	@echo "make db            start local Supabase (Postgres on 127.0.0.1:54322)"
	@echo "make db-stop       stop local Supabase"
	@echo "make db-reset      re-run migrations + seed on the local database"
	@echo "make api           FastAPI on :8000 with reload"
	@echo "make worker        run the CEBRA worker loop"
	@echo "make arc           run the UBC ARC dispatcher (Slurm on Sockeye, docs/arc.md)"
	@echo "make web           Next.js dev server on :3000"
	@echo "make types         regenerate frontend/lib/api-types.ts (API must be running)"
	@echo "make sync-catalog  fill the IBL catalog, e.g. ARGS=\"--regions CA1,DG --limit 50\""
	@echo "make test-db       recreate the test database (postgres_test) from the migrations"
	@echo "make test          make test-db, then backend pytest + frontend vitest (needs make db)"
	@echo "make lint          ruff + eslint"

install:
	@test -f "$(BACKEND)/.env" || { cp "$(BACKEND)/.env.example" "$(BACKEND)/.env" && echo "created backend/.env from .env.example"; }
	@test -f "$(FRONTEND)/.env.local" || { cp "$(FRONTEND)/.env.local.example" "$(FRONTEND)/.env.local" && echo "created frontend/.env.local from .env.local.example"; }
	cd "$(BACKEND)" && uv sync
	cd "$(FRONTEND)" && pnpm install

graph:
	uv tool install code-review-graph==$(CRG_VERSION)
	cd "$(ROOT)" && git config core.hooksPath .githooks && code-review-graph build

db:
	cd "$(ROOT)" && $(SUPABASE) start

db-stop:
	cd "$(ROOT)" && $(SUPABASE) stop

db-reset:
	cd "$(ROOT)" && $(SUPABASE) db reset

api:
	cd "$(BACKEND)" && uv run uvicorn app.main:app --reload --port 8000

worker:
	cd "$(BACKEND)" && uv run python -m app.worker

arc:
	cd "$(BACKEND)" && uv run python -m app.arc

web:
	cd "$(FRONTEND)" && pnpm dev

types:
	cd "$(FRONTEND)" && pnpm openapi-typescript $(API_URL)/openapi.json -o lib/api-types.ts

sync-catalog:
	cd "$(BACKEND)" && uv run python -m app.ibl.catalog_sync $(ARGS)

test: test-backend test-frontend

test-db:
	cd "$(BACKEND)" && uv run python -m tests.testdb

test-backend: test-db
	cd "$(BACKEND)" && uv run pytest

test-frontend:
	cd "$(FRONTEND)" && pnpm exec vitest run

lint:
	cd "$(BACKEND)" && uv run ruff check .
	cd "$(FRONTEND)" && pnpm lint
