import { describe, expect, it } from "vitest";
import type { Comparison, Dataset, ModelSummary, Run } from "@/lib/api";
import {
  byComparison,
  byDataset,
  byRun,
  datasetNames,
  formatLoss,
  modelLabel,
  statusCounts,
} from "@/lib/models";

const askedBy = (run_id: string, dataset_id: string | null, reused = false) => ({
  run_id,
  run_name: run_id,
  dataset_id,
  dataset_name: dataset_id,
  reused,
});

const model = (id: string, status: ModelSummary["status"], uses: ModelSummary["uses"]) =>
  ({
    id,
    status,
    uses,
    sources: [
      {
        eid: "e",
        region: "CA1",
        subject: "KS096",
        lab: "lab",
        session_date: "2020-01-14",
        n_units: 5,
        n_trials: 50,
      },
    ],
  }) as ModelSummary;

const m1 = model("m1", "succeeded", [askedBy("r1", "a"), askedBy("r2", "a", true)]);
const m2 = model("m2", "queued", [askedBy("r1", "b")]);
const m3 = model("m3", "failed", [askedBy("r2", null), askedBy("r2", "b", true)]);
const models = [m1, m2, m3];

describe("model views", () => {
  it("labels a model and counts statuses", () => {
    expect(modelLabel(m1)).toBe("KS096 · 2020-01-14 · CA1");
    expect(datasetNames(m1)).toEqual(["a"]);
    expect(datasetNames(m3)).toEqual(["Deleted dataset", "b"]);
    expect(statusCounts(models)).toBe("1 queued · 1 failed · 1 succeeded");
    expect(statusCounts([])).toBe("No models");
    expect([formatLoss(6.19284), formatLoss(null)]).toEqual(["6.1928", "—"]);
  });

  it("groups by dataset, models of deleted datasets last", () => {
    const datasets = [{ id: "a", name: "A" }, { id: "b", name: "B" }, { id: "c", name: "C" }];
    const orphan = model("m4", "succeeded", [askedBy("r1", null)]);
    expect(byDataset([orphan], datasets as Dataset[]).map((g) => g.name)).toEqual([
      "Deleted datasets",
    ]);
    const groups = byDataset(models, datasets as Dataset[]);
    expect(groups.map((g) => [g.name, g.models.map((m) => m.id)])).toEqual([
      ["A", ["m1"]],
      ["B", ["m2", "m3"]],
    ]);
  });

  it("puts A and B side by side for a comparison", () => {
    const c = { id: "c1", name: "C1", dataset_a_id: "a", dataset_b_id: "b" } as Comparison;
    const [g] = byComparison(models, [c]);
    expect([g.A.map((m) => m.id), g.B.map((m) => m.id)]).toEqual([["m1"], ["m2", "m3"]]);
  });

  it("lists each run's models with whether they were reused", () => {
    const runs = [{ id: "r2" }, { id: "r1" }] as Run[];
    expect(
      byRun(models, runs).map((g) => [g.run.id, g.models.map((x) => `${x.model.id}:${x.reused}`)]),
    ).toEqual([
      ["r2", ["m1:true", "m3:false"]],
      ["r1", ["m1:false", "m2:false"]],
    ]);
  });
});
