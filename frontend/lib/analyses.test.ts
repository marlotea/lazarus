import { describe, expect, it } from "vitest";
import type { Comparison, Headline, ModelSummary } from "@/lib/api";
import {
  cloudLabels,
  comparable,
  counterpartOf,
  extent,
  formatDistance,
  formatP,
  formatRatio,
  headlineSentence,
  headlineShort,
  linear,
  minPValue,
  modelGroups,
  nextAnalysisName,
  rampColor,
  ratioToReference,
  settingWarnings,
  statusText,
} from "@/lib/analyses";

const headline = (over: Partial<Headline> = {}): Headline => ({
  between: 0.3,
  within: 0.1,
  ratio: 3,
  p_value: 2 / 252,
  exact: true,
  n_labellings: 252,
  ...over,
});

const FAST = { max_iterations: 100, distance: "cosine" };

/** A model of dataset `data` (also its id and name) with config `config`. */
const model = (
  id: string,
  data: string,
  seed: number,
  params: Record<string, unknown> = FAST,
  over: Partial<ModelSummary> = {},
) =>
  ({
    id,
    status: "succeeded",
    n_embeddings: 1,
    data_key: data,
    config_key: JSON.stringify(params),
    mode: "time",
    params: { ...params, seed },
    uses: [{ run_id: "r", run_name: "r", dataset_id: data, dataset_name: data, reused: false }],
    ...over,
  }) as ModelSummary;

describe("analysis helpers", () => {
  it("names the next analysis", () => {
    expect(nextAnalysisName([])).toBe("sgw-01");
    expect(nextAnalysisName(["sgw-01", "sgw-09", "other"])).toBe("sgw-10");
  });

  it("knows the smallest p of the exact test", () => {
    expect(minPValue(3, 3)).toBeCloseTo(0.1);
    expect(minPValue(5, 5)).toBeCloseTo(2 / 252);
    expect(minPValue(2, 4)).toBeCloseTo(1 / 15);
  });

  it("formats numbers", () => {
    expect(formatP(0.0004)).toBe("p < 0.001");
    expect(formatP(2 / 252)).toBe("p = 0.008");
    expect(formatP(0.42)).toBe("p = 0.42");
    expect(formatRatio(3.104)).toBe("3.10×");
    expect(formatRatio(null)).toBe("—");
    expect(formatDistance(0)).toBe("0");
    expect(formatDistance(0.123456)).toBe("0.1235");
    expect(formatDistance(0.00001234)).toBe("1.23e-5");
    expect(headlineShort(headline())).toBe("3.00× · p = 0.008");
  });

  it("says what a pending analysis is doing", () => {
    expect(statusText("queued")).toBe("Waiting for the worker");
    expect(statusText("running")).toBe("Comparing embeddings");
  });

  it("says what the result means", () => {
    const labels = { a: "Phase 1", b: "Phase 2" };
    expect(headlineSentence(headline(), labels, { a: 5, b: 5 })).toBe(
      "Embeddings of Phase 1 and Phase 2 are 3.00× as far apart as two seeds of the same side. " +
        "The sides differ (p = 0.008, exact test over 252 relabellings).",
    );
    const weak = headline({ ratio: 1.1, p_value: 0.4 });
    expect(headlineSentence(weak, labels, { a: 5, b: 5 })).toMatch(
      /No clear difference beyond seed noise \(p = 0.40, exact test/,
    );
    const few = headline({ p_value: 0.1, n_labellings: 20 });
    expect(headlineSentence(few, labels, { a: 3, b: 3 })).toMatch(
      /cannot reach p < 0.05 \(smallest possible p is 0.10\); add seeds/,
    );
    expect(headlineSentence(headline({ ratio: null }), labels, { a: 5, b: 5 })).toMatch(
      /^The seeds of each side landed on identical embeddings/,
    );
    const single = headline({ within: null, ratio: null, p_value: null, exact: null });
    expect(headlineSentence(single, labels, { a: 1, b: 3 })).toMatch(
      /^Embeddings of Phase 1 and Phase 2 are 0.3000 apart. With one model on a side/,
    );
    expect(headlineShort(single)).toBe("D = 0.3000");
  });

  it("relates an analysis to its reference", () => {
    expect(ratioToReference(headline({ ratio: 3 }), headline({ ratio: 1.5 }))).toBe(2);
    expect(ratioToReference(headline(), null)).toBeNull();
  });

  it("groups comparable models into the seeds of one config on one dataset", () => {
    const longer = { ...FAST, max_iterations: 200 };
    const groups = modelGroups([
      model("a1", "A", 1),
      model("a0", "A", 0),
      model("b0", "B", 0),
      model("b0-long", "B", 0, longer),
      model("queued", "A", 2, FAST, { status: "queued" }),
      model("multi", "M", 0, FAST, { n_embeddings: 2 }),
    ]);
    expect(groups.map((g) => [g.label, g.models.map((m) => m.id)])).toEqual([
      ["A", ["a0", "a1"]],
      ["B", ["b0"]],
      ["B", ["b0-long"]],
    ]);
    expect(comparable({ status: "succeeded", n_embeddings: 2 })).toBe(false);
  });

  it("finds the models a group was compared with", () => {
    const [a, b, bLong, c] = modelGroups([
      model("a0", "A", 0),
      model("b0", "B", 0),
      model("b0-long", "B", 0, { ...FAST, max_iterations: 200 }),
      model("c0", "C", 0),
    ]);
    const comparisons = [{ id: "ab", name: "A vs B", dataset_a_id: "A", dataset_b_id: "B" }];
    const found = (g: typeof a, others: (typeof a)[]) =>
      counterpartOf(g, others, comparisons as Comparison[])?.name;
    expect(found(b, [a])).toBe("A vs B");
    expect(found(a, [b])).toBe("A vs B"); // either way round
    expect(found(bLong, [a])).toBeUndefined(); // another config
    expect(found(c, [a])).toBeUndefined(); // not compared
  });

  it("warns when the models differ in more than their seed", () => {
    const fast = [model("a0", "A", 0), model("a1", "A", 1)];
    expect(settingWarnings(fast, [model("b0", "B", 0)])).toEqual([]);
    const long = [model("b0", "B", 0, { max_iterations: 200, distance: "euclidean" })];
    expect(settingWarnings(fast, long)).toEqual([
      "A and B were trained with different settings (max_iterations 100 vs 200; distance " +
        "cosine vs euclidean), so their distance mixes the data with the settings.",
    ]);
    expect(settingWarnings([fast[0], long[0]], fast)[0]).toBe(
      "The A models differ in more than their seed (max_iterations, distance), so the spread " +
        "of A is not seed noise alone.",
    );
  });

  it("labels clouds and scales charts", () => {
    expect(cloudLabels({ sides: ["A", "B"], seeds: [0, 4] })).toEqual(["A seed 0", "B seed 4"]);
    const x = linear([0, 10], [100, 200]);
    expect(x(5)).toBe(150);
    expect(linear([2, 2], [0, 10])(2)).toBe(5);
    expect(extent([1, 3], 0.5)).toEqual([0, 4]);
    expect(rampColor(-1)).toBe("#cde2fb");
    expect(rampColor(2)).toBe("#0d366b");
  });
});
