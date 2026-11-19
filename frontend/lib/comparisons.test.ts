import { describe, expect, it } from "vitest";
import { comparisonBody, draftCounts, nextComparisonName } from "@/lib/comparisons";

const a = [{ eid: "e1", region: "CA1" }];
const b = [{ eid: "e2", region: "CA1" }];

describe("comparisons", () => {
  it("suggests the next free Comparison N", () => {
    expect(nextComparisonName([])).toBe("Comparison 1");
    expect(nextComparisonName(["Comparison 1", "Comparison 4", "Across animals"])).toBe(
      "Comparison 5",
    );
  });

  it("counts what a draft trains", () => {
    expect(draftCounts("split", 3, 5)).toEqual({ items: 3, models: 6 });
    expect(draftCounts("paired", 3, 5)).toEqual({ items: 8, models: 8 });
  });

  it("builds the body for each kind; a random split ignores group B", () => {
    expect(comparisonBody("C", "split", a, b)).toEqual({ kind: "split", name: "C", items: a });
    expect(comparisonBody("C", "paired", a, b)).toEqual({
      kind: "paired",
      name: "C",
      group_a: a,
      group_b: b,
    });
  });
});
