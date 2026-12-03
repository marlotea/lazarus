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

const source = (eid: string, region: string) => ({
  eid,
  region,
  subject: "KS096",
  lab: "lab",
  session_date: "2020-01-14",
  n_units: 5,
  n_trials: 50,
});

const model = (
  id: string,
  status: ModelSummary["status"],
  uses: ModelSummary["uses"],
  sources = [source("e", "CA1")],
) => ({ id, status, uses, sources }) as ModelSummary;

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

  it("lists both sides of a comparison in the datasets' source order", () => {
    const c = { id: "c1", name: "C1", dataset_a_id: "a", dataset_b_id: "b" } as Comparison;
    const sources = [source("e1", "CA1"), source("e2", "CA1")];
    // The models arrive newest first, which is the reverse of the sources on one side.
    const a2 = model("a2", "succeeded", [askedBy("r1", "a")], [sources[1]]);
    const a1 = model("a1", "succeeded", [askedBy("r1", "a")], [sources[0]]);
    const b1 = model("b1", "succeeded", [askedBy("r1", "b")], [sources[0]]);
    const b2 = model("b2", "succeeded", [askedBy("r1", "b")], [sources[1]]);
    const datasets = [
      { id: "a", name: "A", sources },
      { id: "b", name: "B", sources },
    ] as Dataset[];
    const [g] = byComparison([a2, a1, b1, b2], [c], datasets);
    expect([g.A.map((m) => m.id), g.B.map((m) => m.id)]).toEqual([
      ["a1", "a2"],
      ["b1", "b2"],
    ]);
    // A merged dataset trains one model over every source; it stays first.
    const merged = model("merged", "succeeded", [askedBy("r1", "a")], sources);
    const [one] = byComparison([a2, merged], [c], datasets);
    expect(one.A.map((m) => m.id)).toEqual(["merged", "a2"]);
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
