// Pure helpers for runs: the Data summary of a snapshot and the run detail's groups.

import type { RunDetail, RunDetailInput, RunInput, RunOutput } from "@/lib/api";
import { plural } from "@/lib/format";

/** Runs table Data cell: `2 comparisons · 8 models`. */
export function runDataSummary(inputs: readonly Pick<RunInput, "comparison_id">[]): string {
  const comparisons = new Set(inputs.map((i) => i.comparison_id)).size;
  return `${plural(comparisons, "comparison")} · ${plural(inputs.length, "model")}`;
}

export type RunModel = RunDetailInput & { output?: RunOutput };

export type RunComparison = {
  id: string;
  name: string;
  A: RunModel[];
  B: RunModel[];
};

function modelKey(m: Pick<RunOutput, "comparison_id" | "split_group" | "eid" | "region">) {
  return `${m.comparison_id}|${m.split_group}|${m.eid}|${m.region}`;
}

/** The snapshot grouped by comparison then group, in snapshot order, each model with its
 *  output once trained. */
export function groupRunModels(run: Pick<RunDetail, "inputs" | "outputs">): RunComparison[] {
  const outputs = new Map(run.outputs.map((o) => [modelKey(o), o]));
  const byId = new Map<string, RunComparison>();
  for (const input of run.inputs) {
    let c = byId.get(input.comparison_id);
    if (!c) {
      c = { id: input.comparison_id, name: input.comparison_name, A: [], B: [] };
      byId.set(c.id, c);
    }
    c[input.split_group].push({ ...input, output: outputs.get(modelKey(input)) });
  }
  return [...byId.values()];
}
