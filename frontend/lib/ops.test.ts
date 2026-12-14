import { describe, expect, it } from "vitest";
import type { Operation, SourceInfo } from "@/lib/api";
import {
  MERGE_METHODS,
  OPS,
  OP_KINDS,
  attributeValues,
  describeOp,
  mergeLabel,
  opKind,
  opLabel,
  opParts,
  opProblem,
  splitBase,
} from "@/lib/ops";

const src = (subject: string, region: string, eid = `e-${subject}`): SourceInfo => ({
  eid,
  region,
  subject,
  lab: "lab",
  session_date: "2020-01-14",
  n_units: 10,
  n_trials: 100,
});

describe("operation registry", () => {
  it("has one entry per member of the union", () => {
    expect(OP_KINDS).toEqual(["subset", "phase", "merge", "split:trials", "split:attribute"]);
    for (const k of OP_KINDS) expect(opKind(OPS[k].initial())).toBe(k);
  });

  it("labels and describes each kind", () => {
    const subset: Operation = { kind: "subset", regions: ["CA1"], min_units: 20 };
    expect(opLabel(subset)).toBe("Subset");
    expect(describeOp(subset)).toBe("regions CA1 · ≥ 20 units");
    expect(describeOp({ kind: "subset" })).toBe("everything");
    expect(describeOp({ kind: "subset", sessions: ["a", "b"] })).toBe("2 sessions");

    const trials: Operation = { kind: "split", by: "trials", seed: 5, ratio: 0.7 };
    expect([opLabel(trials), describeOp(trials), opParts(trials)]).toEqual([
      "Split by trials",
      "seed 5 · 70/30",
      2,
    ]);
    const bySubject: Operation = {
      kind: "split",
      by: "attribute",
      field: "subject",
      a: ["KS096"],
      b: ["PL015"],
    };
    expect(describeOp(bySubject)).toBe("by subject · KS096 vs PL015");
    expect(describeOp({ ...bySubject, field: "session", a: ["x"], b: ["y", "z"] })).toBe(
      "by session · 1 vs 2",
    );
    expect(opParts({ kind: "subset" })).toBe(1);

    const move: Operation = { kind: "phase", phase: "move" };
    expect([opLabel(move), describeOp(move), opParts(move)]).toEqual([
      "Phase",
      "first movement −100 → 200 ms",
      1,
    ]);

    const pseudo: Operation = { kind: "merge", method: "pseudo_population", seed: 5 };
    expect([opLabel(pseudo), describeOp(pseudo), opParts(pseudo)]).toEqual([
      "Merge",
      "one population · seed 5",
      1,
    ]);
    expect(describeOp({ kind: "merge", method: "multi_session" })).toBe("CEBRA multi-session");
  });

  it("names a trained model's merge", () => {
    expect(mergeLabel("none")).toBe("Not merged");
    expect(mergeLabel({ method: "pseudo_population", seed: 7 })).toBe("One population · seed 7");
    expect(mergeLabel({ method: "multi_session" })).toBe("CEBRA multi-session");
    expect(MERGE_METHODS.map((m) => m.value)).toEqual(["pseudo_population", "multi_session"]);
  });

  it("says what blocks a save", () => {
    expect(opProblem({ kind: "subset" })).toBeNull();
    expect(opProblem({ kind: "split", by: "trials", seed: 1.5, ratio: 0.5 })).toMatch(/seed/);
    expect(opProblem({ kind: "split", by: "trials", seed: 1, ratio: 1 })).toMatch(/trials/);
    expect(
      opProblem({ kind: "split", by: "attribute", field: "region", a: ["CA1"], b: [] }),
    ).toMatch(/A and one in B/);
    expect(opProblem({ kind: "merge", method: "multi_session" })).toBeNull();
    expect(opProblem({ kind: "merge", method: "pseudo_population", seed: NaN })).toMatch(/seed/);
    for (const k of ["split:trials", "merge"] as const) {
      const op = OPS[k].initial();
      const seed = "seed" in op ? op.seed : NaN;
      expect(Number.isInteger(seed) && seed >= 0 && seed < 2 ** 31).toBe(true);
    }
  });

  it("strips a split's group from its name", () => {
    expect(splitBase("CA1 halves · A")).toBe("CA1 halves");
    expect(splitBase("CA1 halves · B")).toBe("CA1 halves");
    expect(splitBase("A · B · C")).toBe("A · B · C");
  });

  it("lists attribute values in source order", () => {
    const sources = [src("KS096", "CA1"), src("KS096", "DG"), src("PL015", "CA1")];
    expect(attributeValues(sources, "subject").map((v) => v.value)).toEqual(["KS096", "PL015"]);
    expect(attributeValues(sources, "region").map((v) => v.value)).toEqual(["CA1", "DG"]);
    expect(attributeValues(sources, "session")).toEqual([
      { value: "e-KS096", label: "KS096 · 2020-01-14" },
      { value: "e-PL015", label: "PL015 · 2020-01-14" },
    ]);
  });
});
