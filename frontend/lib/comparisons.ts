// Pure helpers for comparisons: kind labels, the editor's request body, model counts.

import type { Comparison, ComparisonKind, ComparisonWrite, ItemRef } from "@/lib/api";

export type Group = "A" | "B";

export const KINDS: { value: ComparisonKind; label: string; hint: string }[] = [
  {
    value: "split",
    label: "Random split",
    hint: "one set of items; each session's trials are split 50/50 into A and B.",
  },
  { value: "paired", label: "Two sets", hint: "pick group A and group B separately." },
];

export function kindLabel(kind: ComparisonKind): string {
  return KINDS.find((k) => k.value === kind)!.label;
}

/** `Comparison 3`: one more than the highest `Comparison N` already used. */
export function nextComparisonName(names: string[]): string {
  let max = 0;
  for (const name of names) {
    const m = /^Comparison (\d+)$/.exec(name);
    if (m) max = Math.max(max, Number(m[1]));
  }
  return `Comparison ${max + 1}`;
}

/** Models a comparison trains: one per member of each group. */
export function modelCount(c: Pick<Comparison, "groups">): number {
  return c.groups.A.length + c.groups.B.length;
}

/** What the editor's selection trains: a random split uses group A's items for both groups. */
export function draftCounts(kind: ComparisonKind, a: number, b: number) {
  return kind === "split" ? { items: a, models: 2 * a } : { items: a + b, models: a + b };
}

export function comparisonBody(
  name: string,
  kind: ComparisonKind,
  a: ItemRef[],
  b: ItemRef[],
): ComparisonWrite {
  return kind === "split"
    ? { kind, name, items: a }
    : { kind, name, group_a: a, group_b: b };
}
