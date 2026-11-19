import { describe, expect, it } from "vitest";
import { panelParam, parsePanel, type Panel } from "@/lib/panel";

describe("panel param", () => {
  it("round-trips every panel", () => {
    const panels: Panel[] = [
      { kind: "new-comparison" },
      { kind: "comparison", id: "c1" },
      { kind: "new-run" },
      { kind: "run", id: "8f0c-1" },
    ];
    for (const p of panels) expect(parsePanel(panelParam(p))).toEqual(p);
    expect(panelParam({ kind: "run", id: "r1" })).toBe("run:r1");
  });

  it("ignores anything else", () => {
    for (const v of [null, "", "run", "run:", "comparison", "settings", "new-run:1"]) {
      expect(parsePanel(v)).toBeNull();
    }
  });
});
