// The dataset operations: one entry per member of the backend's `Operation` union. Nothing
// else in the frontend reads an operation's `kind` or `by`.

import type {
  AttributeSplitOp,
  Operation,
  SourceInfo,
  SubsetOp,
  TrialSplitOp,
} from "@/lib/api";
import { plural } from "@/lib/format";

export type OpKind = "subset" | "split:trials" | "split:attribute";
export type OpOf<K extends OpKind> = K extends "subset"
  ? SubsetOp
  : K extends "split:trials"
    ? TrialSplitOp
    : AttributeSplitOp;

export type AttributeField = AttributeSplitOp["field"];

type Entry<K extends OpKind> = {
  label: string;
  hint: string;
  /** Datasets one save creates: 1, or 2 (A and B) for a split. */
  parts: 1 | 2;
  initial: () => OpOf<K>;
  /** Chip text after the label, e.g. `regions CA1 · ≥ 20 units`. */
  describe: (op: OpOf<K>) => string;
  /** Why the op cannot be saved yet, or null. */
  problem: (op: OpOf<K>) => string | null;
};

export const randomSeed = () => Math.floor(Math.random() * 2 ** 31);

/** `regions CA1, DG`, or with `count`, `2 sessions`. */
const list = (word: string, values: readonly unknown[] | null | undefined, count = false) =>
  values ? (count ? plural(values.length, word) : `${word} ${values.join(", ")}`) : null;

export const OPS: { [K in OpKind]: Entry<K> } = {
  subset: {
    label: "Subset",
    hint: "keep the parent's sources that match every filter; an empty filter keeps all.",
    parts: 1,
    initial: () => ({ kind: "subset" }),
    describe: (op) =>
      [
        list("subjects", op.subjects),
        list("session", op.sessions, true),
        list("regions", op.regions),
        list("labs", op.labs),
        op.min_units != null ? `≥ ${op.min_units} units` : null,
        list("item", op.items, true),
      ]
        .filter(Boolean)
        .join(" · ") || "everything",
    problem: () => null,
  },
  "split:trials": {
    label: "Split by trials",
    hint: "each session's trials split at random into A and B; both keep every source.",
    parts: 2,
    initial: () => ({ kind: "split", by: "trials", seed: randomSeed(), ratio: 0.5 }),
    describe: (op) => {
      const a = Math.round((op.ratio ?? 0.5) * 100);
      return `seed ${op.seed} · ${a}/${100 - a}`;
    },
    problem: (op) =>
      !Number.isInteger(op.seed) || op.seed < 0 || op.seed >= 2 ** 31
        ? "The seed is a whole number from 0 to 2147483647"
        : !((op.ratio ?? 0.5) > 0 && (op.ratio ?? 0.5) < 1)
          ? "A takes more than 0% and less than 100% of the trials"
          : null,
  },
  "split:attribute": {
    label: "Split by attribute",
    hint: "sources go to A or B by their subject, session or region.",
    parts: 2,
    initial: () => ({ kind: "split", by: "attribute", field: "subject", a: [], b: [] }),
    describe: (op) =>
      op.field === "session"
        ? `by session · ${op.a.length} vs ${op.b.length}`
        : `by ${op.field} · ${op.a.join(", ")} vs ${op.b.join(", ")}`,
    problem: (op) =>
      !op.a.length || !op.b.length ? "Put at least one value in A and one in B" : null,
  },
};

export const OP_KINDS = Object.keys(OPS) as OpKind[];

export function opKind(op: Operation): OpKind {
  return op.kind === "split" ? `split:${op.by}` : op.kind;
}

export function opEntry<K extends OpKind>(op: OpOf<K>): Entry<K> {
  return OPS[opKind(op) as K];
}

export const opLabel = (op: Operation) => OPS[opKind(op)].label;
export const describeOp = (op: Operation) => opEntry(op).describe(op);
export const opProblem = (op: Operation) => opEntry(op).problem(op);
export const opParts = (op: Operation) => OPS[opKind(op)].parts;

/** A split's two outputs are `<base> · A` and `<base> · B`. */
export function splitBase(name: string): string {
  return name.replace(/ · [AB]$/, "");
}

export const ATTRIBUTE_FIELDS: { value: AttributeField; label: string }[] = [
  { value: "subject", label: "Subject" },
  { value: "session", label: "Session" },
  { value: "region", label: "Region" },
];

/** The distinct values of `field` among `sources`, in source order, with a readable label. */
export function attributeValues(
  sources: readonly SourceInfo[],
  field: AttributeField,
): { value: string; label: string }[] {
  const seen = new Map<string, string>();
  for (const s of sources) {
    const value = field === "session" ? s.eid : s[field];
    if (!seen.has(value)) {
      seen.set(value, field === "session" ? `${s.subject} · ${s.session_date}` : value);
    }
  }
  return [...seen].map(([value, label]) => ({ value, label }));
}
