# Research Tracker v1: datasets, comparisons and models (draft)

Nov 18, 2026 · draft for review

## Why

v0.1 stores each comparison as fixed lists of group A and group B items. That cannot express
"merge the CA1 units of KS096 and PL015, then split the merged population into A and B", and it
lists runs, not the models a run trains. This draft makes data a tree of named datasets, keeps
comparisons as pairs of datasets, and makes the model the unit of work.

## Decisions from the review

| Question | Answer |
| --- | --- |
| Merge across sessions | Support both methods behind one operation: pseudo-population and CEBRA multi-session |
| A random split divides | Trials |
| Trial phase lives in | Both: a dataset can be cut to a phase window, and a comparison can slice embeddings by phase |
| A batch queues | Several datasets with one config |
| Datasets are | Named and reusable inside the experiment |
| A comparison holds | Exactly two datasets, A vs B. No split produces more than two parts |
| Same dataset + config queued again | Reuse the trained model (cache). A new seed makes a new model |
| Model list views | Flat (default), by dataset, by comparison, by run |
| Pseudo-population joining | Random, seeded: one trial from each session is joined into one row block. Each session contributes as many trials as the smallest one has; extras are dropped |
| Split and join order | Split each session's trials first, then join A halves with A halves (reuses the stored per-session splits; with random joining the order does not matter) |
| Binning and window | Flexible: the pool sets defaults, any dataset can override them, children inherit |
| Cache scope | The whole workspace: the same resolved dataset and config train once, in any experiment |
| Multi-session in a comparison | One model per group: A and B each train their own multi-session model |

## Terms

| Term | Meaning |
| --- | --- |
| Pool | Every session × region item the experiment uses. The root of the dataset tree |
| Dataset | A named node: a parent (the pool or another dataset) plus one operation |
| Operation | Subset, merge, split or binning. One typed model per kind, in one registry |
| Comparison | Dataset A vs dataset B, plus the phases to compare them in |
| Model | One CEBRA config trained on one dataset. Identified by a key, so it is trained once |
| Run | One queue action: a batch of models. A view over models, not the unit of work |

"Trial" still means an IBL behavioural trial.

## Data shape

### Dataset tree

A dataset is `parent + operation`. Resolving a dataset walks up to the pool and applies each
operation in order. The result is a concrete spec that fully determines the training matrix:

```
ResolvedDataset
  sources:  [{eid, region, pids, trial_ids}]   # one per session x region
  merge:    none | pseudo_population{seed} | multi_session
  window:   {align_event, pre_s, post_s}
  bin_size_ms
key = sha256(canonical json of ResolvedDataset)
```

Operations (a Pydantic discriminated union in the backend, a matching union in the frontend):

| Operation | Fields | Output |
| --- | --- | --- |
| `subset` | any of `subjects`, `sessions`, `regions`, `labs`, `min_units`, or explicit `items` | One dataset with fewer sources |
| `merge` | `method: pseudo_population \| multi_session`, `seed` (pseudo-population joins trials at random) | One dataset whose sources train as one model |
| `split` | `by: trials` with `seed`, `ratio`; or `by: attribute` with `field` (subject, session, region) and the values for A and B | Two sibling datasets, A and B |
| `binning` | any of `phase` (pre_stim, stim, move, feedback), `align_event`, `pre_s`, `post_s`, `bin_size_ms` | The same sources, binned or cut differently. Unset fields inherit |

A merge cannot sit under a merge; a subset or split below one keeps it, so each group of a
split is its own merged dataset. What a merged dataset can be trained with follows from how
the matrix is built, and is rejected at queue time (422) rather than at training time:

- A pseudo-population of more than one session joins different sessions' behaviour on one
  row, so only `time_in_trial` can be a label there. One session joins nothing and keeps all
  of its labels.
- cebra 0.6.1 trains multi-session only in behaviour mode, with continuous labels or one
  discrete label but not both, and from at least two sessions. `time_in_trial` joins the
  continuous labels for it, and is useful to any model on its own.

Binning (`bin_size_ms`) and the window move from the run's preprocessing params into the data
tree. The pool holds the defaults; a `binning` dataset overrides any of them for itself and its
children. The dataset alone determines X, and two bin sizes give two keys. CEBRA params stay in
the model config.

Control 1 with merging, as a tree:

```
Pool: KS096 CA1, PL015 CA1
└─ D1  "CA1 merged"            merge(pseudo_population, seed=5)
   ├─ D1a "CA1 merged · A"     split(by=trials, seed=81723)  group A
   └─ D1b "CA1 merged · B"     split(by=trials, seed=81723)  group B
Comparison C1: D1a vs D1b, phases: all four
```

Control 2 (one animal, two sessions) is `split(by=attribute, field=session)` on a pool of one
subject's sessions. Control 3 uses `field=subject`.

### Tables (sketch)

```sql
pool_items      (experiment_id, eid, region)                        -- replaces comparison_members
pools           (experiment_id, bin_size_ms, align_event, pre_s, post_s)   -- binning defaults
datasets        (id, experiment_id, name, parent_id null, op jsonb, split_group 'A'|'B' null, split_id null)
trial_splits    (id, dataset_id, eid, seed, ratio, group_a int[], group_b int[])   -- owned by the split node
comparisons     (id, experiment_id, name, dataset_a_id, dataset_b_id, phases text[])
models          (id, workspace_id, key unique, dataset_id, dataset_snapshot jsonb,
                 mode, params jsonb, status, progress, error, output_dir, final_loss, ...)
model_outputs   (model_id, eid, region, n_units, n_samples, embedding_path)       -- one row per source, whatever the merge
runs            (id, experiment_id, name, created_at)
run_models      (run_id, model_id, reused bool)
```

- `models.key = sha256(dataset key + mode + params + seed)`. Queueing an existing key adds a
  `run_models` row with `reused = true` and trains nothing.
- `dataset_snapshot` freezes the resolved spec at queue time, so editing a dataset later never
  changes a trained model. Editing a dataset that has models creates a new key on the next queue.
- The worker claims models, not runs (`for update skip locked` on `models`). A run's status is
  derived from its models.

## UI flow

The experiment page keeps the experiments sidebar and the docked right panel. Sections:

1. **Data.** The pool at the top ("2 sessions · 2 regions · 101 units"), then the dataset tree
   with one row per dataset: name, operation chip, size (sessions, units, trials). "Edit pool" and
   "New dataset" open the panel.
2. **Comparisons.** One row per pair: `D1a vs D1b`, phases, and the status of each group's models.
3. **Models.** A table with a view switch: Flat (default, newest first), By dataset, By
   comparison (A and B models side by side), By run. Each row shows dataset, mode, status, loss and
   created time, and opens a model detail panel. "Train models" opens the queue panel.

Panels:

- **Dataset editor.** Parent picker, operation picker, the operation's form, and a live preview
  of what it produces (sources, units, trials; both groups for a split). A split creates both
  datasets in one save.
- **Train models.** Pick datasets, or pick comparisons, which add their two datasets. Then one
  config (mode, params, seed). Footer: "Trains 3 new models · reuses 1".
- **Model detail.** Dataset snapshot (sources, trial counts, merge, window), config, outputs, error.
- **Run detail.** The run's models, with which ones were reused.

## How v0.1 data migrates

- Pool = the union of each experiment's comparison members.
- A random-split comparison becomes a `subset` dataset with its items and two `split(by=trials)`
  children that keep the existing seeds and `trial_splits` rows. The comparison points at them.
- A two-sets comparison becomes two `subset` datasets.
- Each run becomes a run plus one model per input entry, with keys computed from the snapshot.
  Existing outputs become `model_outputs`.

## Phases

Each phase ends with tests green and a browser check.

| # | Build | Done when |
| --- | --- | --- |
| P0 | Separate test database | `make test` never touches the dev database |
| P1 | Pool, dataset tree with `subset` and `split`, comparisons as dataset pairs, models as the unit of work, cache by key, the four model views | Control 1, 2 and 3 can each be built and trained without merge |
| P2 | `binning` operation and comparison phases | A stim-only dataset and a 10 ms dataset train in one experiment; a comparison stores its phases |
| P3 | `merge` with pseudo-population | Control 1 on merged KS096 + PL015 CA1 trains one model per group |
| P4 | `merge` with CEBRA multi-session | One model trains on both sessions; outputs hold one embedding per session |

## Open questions

None blocking P0 and P1.
