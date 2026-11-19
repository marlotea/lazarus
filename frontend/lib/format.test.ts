import { describe, expect, it } from "vitest";
import {
  comparisonsAndRuns,
  experimentMeta,
  formatDate,
  formatDuration,
  plural,
} from "@/lib/format";

describe("formatDate", () => {
  it("formats like Nov 4, 2026", () => {
    // Midday UTC, so the local date is Nov 4 in every time zone from UTC-11 to UTC+11.
    expect(formatDate("2026-11-04T12:00:00+00:00")).toBe("Nov 4, 2026");
    expect(formatDate("2026-01-15T12:00:00Z")).toBe("Jan 15, 2026");
  });
});

describe("counts", () => {
  it("pluralises", () => {
    expect(plural(0, "run")).toBe("0 runs");
    expect(plural(1, "run")).toBe("1 run");
    expect(plural(2, "run")).toBe("2 runs");
  });

  it("builds the list and header lines", () => {
    const e = { created_at: "2026-11-04T12:00:00Z", comparison_count: 2, run_count: 1 };
    expect(comparisonsAndRuns(e)).toBe("2 comparisons · 1 run");
    expect(experimentMeta(e)).toBe("Created Nov 4, 2026 · 2 comparisons · 1 run");
  });
});

describe("formatDuration", () => {
  it("uses the two largest units", () => {
    expect(formatDuration(0)).toBe("0 s");
    expect(formatDuration(44_600)).toBe("45 s");
    expect(formatDuration(185_000)).toBe("3 min 05 s");
    expect(formatDuration(7_830_000)).toBe("2 h 10 min");
  });
});
