// Pure helpers for the model views: labels, status counts and the four groupings.

import type { Comparison, Dataset, ModelSummary, Run, RunStatus, SourceInfo } from "@/lib/api";

export type ModelView = "flat" | "dataset" | "comparison" | "run";

export const MODEL_VIEWS: { value: ModelView; label: string }[] = [
  { value: "flat", label: "Flat" },
  { value: "dataset", label: "By dataset" },
  { value: "comparison", label: "By comparison" },
  { value: "run", label: "By run" },
];

export const isActive = (status: RunStatus) => status === "queued" || status === "running";

/** `KS096 · 2020-01-14 · CA1` */
export function sourceLabel(s: Pick<SourceInfo, "subject" | "session_date" | "region">): string {
  return `${s.subject} · ${s.session_date} · ${s.region}`;
}

export const formatLoss = (loss: number | null) => (loss === null ? "—" : loss.toFixed(4));

/** A model trains on one source until merging lands. */
export function modelLabel(m: Pick<ModelSummary, "sources">): string {
  return m.sources.map(sourceLabel).join(" + ");
}

/** The datasets the experiment's runs asked for this model for, without repeats. */
export function datasetNames(m: Pick<ModelSummary, "uses">): string[] {
  return [...new Set(m.uses.map((u) => u.dataset_name ?? "Deleted dataset"))];
}

const ORDER: RunStatus[] = ["running", "queued", "failed", "succeeded"];

/** `1 running · 2 succeeded`, busiest first; `No models` when empty. */
export function statusCounts(models: readonly Pick<ModelSummary, "status">[]): string {
  if (!models.length) return "No models";
  const n = new Map<RunStatus, number>();
  for (const m of models) n.set(m.status, (n.get(m.status) ?? 0) + 1);
  return ORDER.filter((s) => n.has(s))
    .map((s) => `${n.get(s)} ${s}`)
    .join(" · ");
}

const usedFor = (m: ModelSummary, datasetId: string) =>
  m.uses.some((u) => u.dataset_id === datasetId);

export type DatasetGroup = { id: string; name: string; models: ModelSummary[] };

/** One group per dataset with models (tree order), then models whose datasets are deleted. */
export function byDataset(models: ModelSummary[], datasets: readonly Dataset[]): DatasetGroup[] {
  const groups = datasets
    .map((d) => ({ id: d.id, name: d.name, models: models.filter((m) => usedFor(m, d.id)) }))
    .filter((g) => g.models.length);
  const known = new Set(datasets.map((d) => d.id));
  const orphans = models.filter((m) => !m.uses.some((u) => known.has(u.dataset_id ?? "")));
  if (orphans.length) groups.push({ id: "deleted", name: "Deleted datasets", models: orphans });
  return groups;
}

export type ComparisonGroup = { comparison: Comparison; A: ModelSummary[]; B: ModelSummary[] };

export function byComparison(
  models: ModelSummary[],
  comparisons: readonly Comparison[],
): ComparisonGroup[] {
  return comparisons.map((c) => ({
    comparison: c,
    A: models.filter((m) => usedFor(m, c.dataset_a_id)),
    B: models.filter((m) => usedFor(m, c.dataset_b_id)),
  }));
}

export type RunGroup = { run: Run; models: { model: ModelSummary; reused: boolean }[] };

/** Runs as listed (newest first), each with the models it asked for. A model asked for by
 *  two datasets of one run was trained once, so it counts as reused only if every ask was. */
export function byRun(models: ModelSummary[], runs: readonly Run[]): RunGroup[] {
  return runs.map((run) => ({
    run,
    models: models.flatMap((model) => {
      const uses = model.uses.filter((u) => u.run_id === run.id);
      return uses.length ? [{ model, reused: uses.every((u) => u.reused) }] : [];
    }),
  }));
}
