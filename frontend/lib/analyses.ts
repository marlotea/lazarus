// Pure helpers for the analysis views: picking models, the headline sentence, number formats
// and chart scales.

import type { AnalysisResult, Comparison, Headline, ModelSummary, RunStatus } from "@/lib/api";
import { datasetNames } from "@/lib/models";

/** Below this the headline calls A and B different. */
export const ALPHA = 0.05;

/** `sgw-01`, `sgw-02`: one more than the highest number used. */
export function nextAnalysisName(names: string[]): string {
  let max = 0;
  for (const name of names) {
    const m = /^sgw-(\d+)$/.exec(name);
    if (m) max = Math.max(max, Number(m[1]));
  }
  return `sgw-${String(max + 1).padStart(2, "0")}`;
}

function choose(n: number, k: number): number {
  let r = 1;
  for (let i = 1; i <= k; i++) r = (r * (n - k + i)) / i;
  return Math.round(r);
}

/** The smallest p the exact test can give with these group sizes: with equal sizes the
 *  swapped labelling ties with the observed one, so 2 / C(2n, n). */
export function minPValue(nA: number, nB: number): number {
  const labellings = choose(nA + nB, nA);
  return (nA === nB ? 2 : 1) / labellings;
}

/** `p = 0.008`, `p < 0.001`. */
export function formatP(p: number | null): string {
  if (p === null) return "—";
  if (p < 0.001) return "p < 0.001";
  return `p = ${p < 0.01 ? p.toFixed(3) : p.toFixed(2)}`;
}

/** `3.10×`; `—` when there is no ratio. */
export function formatRatio(r: number | null | undefined): string {
  return r === null || r === undefined || !Number.isFinite(r) ? "—" : `${r.toFixed(2)}×`;
}

/** Four significant digits: distances have no natural unit. `—` when there is none. */
export function formatDistance(d: number | null): string {
  if (d === null) return "—";
  if (d === 0) return "0";
  return Math.abs(d) < 1e-3 ? d.toExponential(2) : d.toPrecision(4);
}

/** What a queued or running analysis is doing. */
export function statusText(status: RunStatus): string {
  if (status === "queued") return "Waiting for the worker";
  if (status === "running") return "Comparing embeddings";
  return status === "succeeded" ? "Done" : "Failed";
}

/** `3.10× · p = 0.008`, or `D = 0.0123` without a noise floor: the short form a row shows. */
export function headlineShort(h: Headline): string {
  if (h.p_value === null) return `D = ${formatDistance(h.between)}`;
  return `${formatRatio(h.ratio)} · ${formatP(h.p_value)}`;
}

/** One plain sentence on what the result says. */
export function headlineSentence(
  h: Headline,
  labels: { a: string; b: string },
  counts: { a: number; b: number },
): string {
  if (h.p_value === null) {
    return (
      `Embeddings of ${labels.a} and ${labels.b} are ${formatDistance(h.between)} apart. ` +
      "With one model on a side there is no seed noise to measure that against: pick two or " +
      "more seeds per side for the ratio and a test."
    );
  }
  const ratio =
    h.ratio === null
      ? "The seeds of each side landed on identical embeddings, " +
        "so there is no noise floor to compare with."
      : `Embeddings of ${labels.a} and ${labels.b} are ${formatRatio(h.ratio)} as far apart ` +
        "as two seeds of the same side.";
  const test = h.exact
    ? `exact test over ${h.n_labellings} relabellings`
    : `${h.n_labellings} random relabellings`;
  const floor = minPValue(counts.a, counts.b);
  if (h.p_value < ALPHA) {
    return `${ratio} The sides differ (${formatP(h.p_value)}, ${test}).`;
  }
  if (h.exact && floor >= ALPHA) {
    return (
      `${ratio} With ${counts.a} and ${counts.b} models the test cannot reach p < ${ALPHA} ` +
      `(smallest possible p is ${floor.toFixed(2)}); add seeds for a test.`
    );
  }
  return `${ratio} No clear difference beyond seed noise (${formatP(h.p_value)}, ${test}).`;
}

/** This analysis's ratio over its reference's: how far above that noise floor it is. */
export function ratioToReference(a?: Headline | null, ref?: Headline | null): number | null {
  if (!a?.ratio || !ref?.ratio) return null;
  return a.ratio / ref.ratio;
}

/** A model an analysis can use: trained, with one embedding. */
export const comparable = (m: Pick<ModelSummary, "status" | "n_embeddings">) =>
  m.status === "succeeded" && m.n_embeddings === 1;

export const seedOf = (m: Pick<ModelSummary, "params">) => Number(m.params.seed);

/** The seeds of one config on the same data. */
export type ModelGroup = {
  key: string;
  configKey: string;
  label: string; // the datasets' names
  datasetIds: string[];
  models: ModelSummary[]; // by seed
};

/** Comparable models grouped into the seeds of one config on the same data, in the order the
 *  models come (newest first). */
export function modelGroups(models: readonly ModelSummary[]): ModelGroup[] {
  const groups = new Map<string, ModelGroup>();
  for (const m of models) {
    if (!comparable(m)) continue;
    const key = `${m.data_key}|${m.config_key}`;
    const g = groups.get(key) ?? {
      key,
      configKey: m.config_key,
      label: "",
      datasetIds: [],
      models: [],
    };
    groups.set(key, g);
    g.models.push(m);
    for (const u of m.uses) {
      if (u.dataset_id && !g.datasetIds.includes(u.dataset_id)) g.datasetIds.push(u.dataset_id);
    }
  }
  return [...groups.values()].map((g) => ({
    ...g,
    label: [...new Set(g.models.flatMap(datasetNames))].join(" / "),
    models: [...g.models].sort((x, y) => seedOf(x) - seedOf(y)),
  }));
}

/** The comparison that pairs `group` with one of `others` trained with the same config: the
 *  models it was compared with, for the picker to point out. */
export function counterpartOf(
  group: ModelGroup,
  others: readonly ModelGroup[],
  comparisons: readonly Comparison[],
): Comparison | undefined {
  for (const other of others) {
    if (other.key === group.key || other.configKey !== group.configKey) continue;
    const found = comparisons.find(
      (c) =>
        (group.datasetIds.includes(c.dataset_a_id) && other.datasetIds.includes(c.dataset_b_id)) ||
        (group.datasetIds.includes(c.dataset_b_id) && other.datasetIds.includes(c.dataset_a_id)),
    );
    if (found) return found;
  }
  return undefined;
}

type Config = Record<string, string>;

/** Mode and params but the seed, each value as compact JSON (strings unquoted). */
function configOf(m: Pick<ModelSummary, "mode" | "params">): Config {
  const values: Record<string, unknown> = { mode: m.mode, ...m.params };
  delete values.seed;
  return Object.fromEntries(
    Object.entries(values).map(([k, v]) => [k, JSON.stringify(v).replace(/^"|"$/g, "")]),
  );
}

function differing(configs: readonly Config[]): string[] {
  const keys = [...new Set(configs.flatMap((c) => Object.keys(c)))];
  return keys.filter((k) => new Set(configs.map((c) => c[k])).size > 1);
}

/** What differs in the models' settings besides the seed: the same sentences the backend
 *  keeps with the analysis (`setting_warnings` in app/routers/analyses.py). */
export function settingWarnings(
  a: readonly Pick<ModelSummary, "mode" | "params">[],
  b: readonly Pick<ModelSummary, "mode" | "params">[],
): string[] {
  const configs = { A: a.map(configOf), B: b.map(configOf) };
  const out: string[] = [];
  for (const side of ["A", "B"] as const) {
    const fields = differing(configs[side]);
    if (fields.length) {
      out.push(
        `The ${side} models differ in more than their seed (${fields.join(", ")}), so the ` +
          `spread of ${side} is not seed noise alone.`,
      );
    }
  }
  const values = (side: "A" | "B", k: string) =>
    [...new Set(configs[side].map((c) => c[k] ?? "unset"))].sort().join(" / ");
  const between = differing([...configs.A, ...configs.B])
    .filter((k) => values("A", k) !== values("B", k))
    .map((k) => `${k} ${values("A", k)} vs ${values("B", k)}`);
  if (between.length) {
    out.push(
      `A and B were trained with different settings (${between.join("; ")}), so their ` +
        "distance mixes the data with the settings.",
    );
  }
  return out;
}

/** `A seed 0`, `B seed 3`: one label per cloud of a result. Two models of a side can share a
 *  seed, so lists key by index. */
export function cloudLabels(r: Pick<AnalysisResult, "sides" | "seeds">): string[] {
  return r.sides.map((s, i) => `${s} seed ${r.seeds[i]}`);
}

/** A linear map from `domain` to `range`; a zero-width domain maps to the range's middle. */
export function linear(
  [d0, d1]: [number, number],
  [r0, r1]: [number, number],
): (v: number) => number {
  const width = d1 - d0;
  if (width === 0) return () => (r0 + r1) / 2;
  return (v) => r0 + ((v - d0) / width) * (r1 - r0);
}

/** [min, max] of the values, padded by `pad` of the span on each side. */
export function extent(values: readonly number[], pad = 0): [number, number] {
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  const margin = (hi - lo) * pad;
  return [lo - margin, hi + margin];
}

/** The sequential blue ramp (light to dark) the distance heatmap uses. */
export const BLUES = [
  "#cde2fb",
  "#b7d3f6",
  "#9ec5f4",
  "#86b6ef",
  "#6da7ec",
  "#5598e7",
  "#3987e5",
  "#2a78d6",
  "#256abf",
  "#1c5cab",
  "#184f95",
  "#104281",
  "#0d366b",
];

/** Ramp colour for `t` in [0, 1] (clamped). */
export function rampColor(t: number, ramp: readonly string[] = BLUES): string {
  const i = Math.round(Math.min(1, Math.max(0, t)) * (ramp.length - 1));
  return ramp[i];
}

/** Side colours: categorical slots 1 (blue) and 2 (orange). */
export const SIDE_COLORS = { A: "#2a78d6", B: "#eb6834" } as const;
