import { describe, expect, it } from "vitest";
import type { Dataset } from "@/lib/api";
import {
  countBelow,
  joinLine,
  nextName,
  sizeLine,
  splitGroup,
  subtree,
  treeRows,
} from "@/lib/datasets";

const summary = (fields: Partial<Dataset["summary"]> = {}): Dataset["summary"] => ({
  sessions: 1,
  regions: 1,
  units: 1,
  trials: 1,
  trials_dropped: 0,
  models: 1,
  ...fields,
});

const ds = (id: string, parent_id: string | null = null): Dataset => ({
  id,
  name: id,
  parent_id,
  op: { kind: "subset" },
  split_id: null,
  split_group: null,
  created_at: "2026-11-18T12:00:00Z",
  binning: { align_event: "stimOn_times", pre_s: 0.5, post_s: 1, bin_size_ms: 20 },
  summary: summary(),
  sources: [],
});

describe("dataset tree", () => {
  it("puts children under their parent with a depth", () => {
    const rows = treeRows([ds("a"), ds("b"), ds("a1", "a"), ds("a1x", "a1"), ds("b1", "b")]);
    expect(rows.map((r) => `${r.dataset.id}:${r.depth}`)).toEqual([
      "a:0",
      "a1:1",
      "a1x:2",
      "b:0",
      "b1:1",
    ]);
  });

  it("finds a dataset's subtree and split group", () => {
    const all = [ds("a"), ds("a1", "a"), ds("a1x", "a1"), ds("b")];
    expect([...subtree(all, ["a"])].sort()).toEqual(["a", "a1", "a1x"]);
    expect([...subtree(all, ["b"])]).toEqual(["b"]);
    const [sa, sb] = [{ ...ds("sa"), split_id: "s" }, { ...ds("sb"), split_id: "s" }];
    expect(splitGroup([...all, sa, sb], sb).map((d) => d.id)).toEqual(["sa", "sb"]);
    expect(splitGroup(all, all[0])).toEqual([all[0]]);
    const under = { ...ds("sb1"), parent_id: "sb" };
    expect(countBelow([...all, sa, sb, under], sa)).toBe(1);
    expect(countBelow(all, all[0])).toBe(2);
  });

  it("describes a size and suggests names", () => {
    expect(
      sizeLine(summary({ sessions: 2, regions: 1, units: 101, trials: 1204, models: 2 })),
    ).toBe("2 sessions · 1 region · 101 units · 1,204 trials");
    expect(joinLine(summary({ trials: 1204 }))).toBeNull();
    expect(joinLine(summary({ trials: 1204, trials_dropped: 1111 }))).toBe(
      "joins 1,204 trials per session · drops 1,111",
    );
    expect(nextName("Dataset", [])).toBe("Dataset 1");
    expect(nextName("Dataset", ["Dataset 2", "Dataset 4 · A", "Dataset 4 · B", "Other 9"])).toBe(
      "Dataset 5",
    );
  });
});
