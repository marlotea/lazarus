import { describe, expect, it } from "vitest";
import { panelParam, parsePanel, type Panel } from "@/lib/panel";

describe("panel param", () => {
  it("round-trips every panel", () => {
    const panels: Panel[] = [
      { kind: "pool" },
      { kind: "new-dataset" },
      { kind: "new-dataset", parentId: "d1" },
      { kind: "dataset", id: "d1" },
      { kind: "new-comparison" },
      { kind: "comparison", id: "c1" },
      { kind: "train" },
      { kind: "model", id: "m1" },
      { kind: "run", id: "8f0c-1" },
      { kind: "new-analysis" },
      { kind: "new-analysis", modelIds: ["m1", "m2"] },
      { kind: "analysis", id: "a1" },
    ];
    for (const p of panels) expect(parsePanel(panelParam(p))).toEqual(p);
    expect(panelParam({ kind: "run", id: "r1" })).toBe("run:r1");
    expect(panelParam({ kind: "new-dataset", parentId: "d1" })).toBe("new-dataset:d1");
    expect(panelParam({ kind: "new-analysis", modelIds: ["m1", "m2"] })).toBe(
      "new-analysis:m1,m2",
    );
  });

  it("ignores anything else", () => {
    const invalid = [null, "", "run", "run:", "model", "settings", "train:1", "pool:x", "new-run", "analysis"];
    for (const v of invalid) expect(parsePanel(v)).toBeNull();
  });
});
