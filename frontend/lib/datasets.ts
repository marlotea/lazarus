// Pure helpers for the dataset tree: rows with depth, valid parents, size lines and names.

import type { Dataset, Summary } from "@/lib/api";
import { plural } from "@/lib/format";

/** `2 sessions · 3 regions · 101 units · 1,204 trials`. */
export function sizeLine(s: Summary): string {
  return [
    plural(s.sessions, "session"),
    plural(s.regions, "region"),
    plural(s.units, "unit"),
    `${s.trials.toLocaleString("en-US")} ${s.trials === 1 ? "trial" : "trials"}`,
  ].join(" · ");
}

/** `joins 578 trials per session · drops 111`, or null when no join drops anything. */
export function joinLine(s: Summary): string | null {
  if (!s.trials_dropped) return null;
  return `joins ${s.trials.toLocaleString("en-US")} trials per session · drops ${s.trials_dropped.toLocaleString("en-US")}`;
}

export type TreeRow = { dataset: Dataset; depth: number };

/** Datasets as the API lists them (a parent before its children), each with its depth under
 *  the pool, children right under their parent. */
export function treeRows(datasets: readonly Dataset[]): TreeRow[] {
  const children = new Map<string | null, Dataset[]>();
  for (const d of datasets) {
    const siblings = children.get(d.parent_id) ?? [];
    siblings.push(d);
    children.set(d.parent_id, siblings);
  }
  const rows: TreeRow[] = [];
  const walk = (parent: string | null, depth: number) => {
    for (const d of children.get(parent) ?? []) {
      rows.push({ dataset: d, depth });
      walk(d.id, depth + 1);
    }
  };
  walk(null, 0);
  return rows;
}

/** The datasets one save made: the dataset, or both outputs of its split. */
export function splitGroup(datasets: readonly Dataset[], d: Dataset): Dataset[] {
  return d.split_id ? datasets.filter((x) => x.split_id === d.split_id) : [d];
}

/** `ids` and every dataset under them (the API lists parents first). */
export function subtree(datasets: readonly Dataset[], ids: Iterable<string>): Set<string> {
  const out = new Set(ids);
  for (const d of datasets) if (d.parent_id && out.has(d.parent_id)) out.add(d.id);
  return out;
}

/** How many datasets under `d` (and its split partner) a delete also removes. */
export function countBelow(datasets: readonly Dataset[], d: Dataset): number {
  const group = splitGroup(datasets, d);
  return subtree(datasets, group.map((g) => g.id)).size - group.length;
}

/** `Dataset 3`: one more than the highest `<prefix> N` used, a split's ` · A` ignored. */
export function nextName(prefix: string, names: readonly string[]): string {
  const re = new RegExp(`^${prefix} (\\d+)(?: · [AB])?$`);
  let max = 0;
  for (const name of names) {
    const m = re.exec(name);
    if (m) max = Math.max(max, Number(m[1]));
  }
  return `${prefix} ${max + 1}`;
}
