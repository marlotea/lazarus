import { describe, expect, it } from "vitest";
import type { RunDetailInput, RunOutput } from "@/lib/api";
import { groupRunModels, runDataSummary } from "@/lib/runs";

function input(comparison: string, group: "A" | "B", eid: string): RunDetailInput {
  return {
    comparison_id: comparison,
    comparison_name: `Name ${comparison}`,
    split_group: group,
    eid,
    region: "CA1",
    split_id: null,
    subject: "FAKE01",
    lab: "lab",
    session_date: "2026-01-12",
    n_good_units: 10,
    split_seed: null,
  };
}

describe("runs", () => {
  const inputs = [input("c1", "A", "e1"), input("c1", "B", "e1"), input("c2", "B", "e2")];

  it("summarises the snapshot", () => {
    expect(runDataSummary(inputs)).toBe("2 comparisons · 3 models");
    expect(runDataSummary(inputs.slice(0, 1))).toBe("1 comparison · 1 model");
  });

  it("groups models by comparison and group, with their outputs", () => {
    const output: RunOutput = {
      comparison_id: "c1",
      split_group: "B",
      eid: "e1",
      region: "CA1",
      n_units: 10,
      n_samples: 900,
      final_loss: 5.1,
    };
    const groups = groupRunModels({ inputs, outputs: [output] });
    expect(groups.map((g) => [g.id, g.name, g.A.length, g.B.length])).toEqual([
      ["c1", "Name c1", 1, 1],
      ["c2", "Name c2", 0, 1],
    ]);
    expect(groups[0].A[0].output).toBeUndefined();
    expect(groups[0].B[0].output).toEqual(output);
  });
});
