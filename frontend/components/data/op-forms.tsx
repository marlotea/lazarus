"use client";

import { useId, useState } from "react";
import { Shuffle } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import type { Operation, SourceInfo, SubsetOp } from "@/lib/api";
import {
  ATTRIBUTE_FIELDS,
  MERGE_METHODS,
  PHASES,
  attributeValues,
  opKind,
  randomSeed,
  type AttributeField,
  type MergeMethod,
  type OpKind,
  type Phase,
  type OpOf,
} from "@/lib/ops";

type FormProps<K extends OpKind> = {
  op: OpOf<K>;
  onChange: (op: OpOf<K>) => void;
  /** The parent's sources, which the operation picks from. */
  sources: readonly SourceInfo[];
};

/** The form of each operation kind, keyed like `OPS`. */
const OP_FORMS: { [K in OpKind]: (props: FormProps<K>) => React.ReactNode } = {
  subset: SubsetForm,
  phase: PhaseForm,
  merge: MergeForm,
  "split:trials": TrialSplitForm,
  "split:attribute": AttributeSplitForm,
};

export function OpForm(props: FormProps<OpKind> & { op: Operation }) {
  const Form = OP_FORMS[opKind(props.op)] as (p: FormProps<OpKind>) => React.ReactNode;
  return <Form {...props} />;
}

type Filter = "subjects" | "sessions" | "regions" | "labs";

const FILTERS: { key: Filter; field: AttributeField | "lab"; label: string }[] = [
  { key: "subjects", field: "subject", label: "Subjects" },
  { key: "sessions", field: "session", label: "Sessions" },
  { key: "regions", field: "region", label: "Regions" },
  { key: "labs", field: "lab", label: "Labs" },
];

function values(sources: readonly SourceInfo[], field: AttributeField | "lab") {
  if (field !== "lab") return attributeValues(sources, field);
  return [...new Set(sources.map((s) => s.lab))].map((lab) => ({ value: lab, label: lab }));
}

function SubsetForm({ op, onChange, sources }: FormProps<"subset">) {
  const minId = useId();
  return (
    <div className="grid gap-4" data-testid="subset-form">
      {FILTERS.map(({ key, field, label }) => {
        const options = values(sources, field);
        // A filter with one choice keeps or drops everything; shown only once it is set.
        if (options.length < 2 && !op[key]) return null;
        return (
          <ChipFilter
            key={key}
            label={label}
            options={options}
            value={op[key] ?? []}
            onChange={(v) => onChange({ ...op, [key]: v.length ? v : null } as SubsetOp)}
          />
        );
      })}
      <div className="grid max-w-40 gap-1.5">
        <Label htmlFor={minId}>Minimum units</Label>
        <Input
          id={minId}
          type="number"
          min={0}
          inputMode="numeric"
          placeholder="Any"
          value={op.min_units ?? ""}
          onChange={(e) =>
            onChange({ ...op, min_units: e.target.value === "" ? null : Number(e.target.value) })
          }
        />
      </div>
    </div>
  );
}

function ChipFilter({
  label,
  options,
  value,
  onChange,
}: {
  label: string;
  options: { value: string; label: string }[];
  value: string[];
  onChange: (value: string[]) => void;
}) {
  const id = useId();
  return (
    <div className="grid gap-1.5">
      <div className="flex items-baseline gap-2">
        <span id={id} className="text-sm font-medium">
          {label}
        </span>
        <span className="text-xs text-zinc-500">
          {value.length ? `${value.length} picked` : "all"}
        </span>
      </div>
      <ToggleGroup
        type="multiple"
        variant="outline"
        size="sm"
        className="flex-wrap"
        value={value}
        onValueChange={onChange}
        aria-labelledby={id}
      >
        {options.map((o) => (
          <ToggleGroupItem key={o.value} value={o.value} className="px-2.5">
            {o.label}
          </ToggleGroupItem>
        ))}
      </ToggleGroup>
    </div>
  );
}

function SeedField({
  value,
  onChange,
}: {
  value: number;
  onChange: (seed: number) => void;
}) {
  const id = useId();
  return (
    <div className="grid gap-1.5">
      <Label htmlFor={id}>Seed</Label>
      <div className="flex gap-1.5">
        <Input
          id={id}
          type="number"
          min={0}
          inputMode="numeric"
          className="font-mono text-xs"
          value={Number.isNaN(value) ? "" : value}
          onChange={(e) => onChange(e.target.value === "" ? NaN : Number(e.target.value))}
        />
        <Button
          type="button"
          variant="outline"
          size="icon"
          aria-label="New random seed"
          title="New random seed"
          onClick={() => onChange(randomSeed())}
        >
          <Shuffle aria-hidden />
        </Button>
      </div>
    </div>
  );
}

function PhaseForm({ op, onChange }: FormProps<"phase">) {
  const phaseId = useId();
  const phase = PHASES.find((p) => p.value === op.phase)!;
  return (
    <div className="grid gap-1.5" data-testid="phase-form">
      <span id={phaseId} className="text-sm font-medium">
        Phase
      </span>
      <ToggleGroup
        type="single"
        variant="outline"
        size="sm"
        spacing={0}
        value={op.phase}
        onValueChange={(v) => v && onChange({ kind: "phase", phase: v as Phase })}
        aria-labelledby={phaseId}
      >
        {PHASES.map((p) => (
          <ToggleGroupItem key={p.value} value={p.value} className="px-3">
            {p.label}
          </ToggleGroupItem>
        ))}
      </ToggleGroup>
      <p className="text-zinc-500" data-testid="phase-hint">
        {phase.window}, at the pool&apos;s bin size.
      </p>
    </div>
  );
}

function MergeForm({ op, onChange }: FormProps<"merge">) {
  const methodId = useId();
  // Kept so switching to multi-session and back does not lose the seed that was typed.
  const [lastSeed, setLastSeed] = useState(
    op.method === "pseudo_population" ? op.seed : randomSeed(),
  );
  const method = MERGE_METHODS.find((m) => m.value === op.method)!;

  function pick(next: MergeMethod) {
    if (op.method === "pseudo_population") setLastSeed(op.seed);
    onChange(
      next === "pseudo_population"
        ? { kind: "merge", method: next, seed: lastSeed }
        : { kind: "merge", method: next },
    );
  }

  return (
    <div className="grid gap-4" data-testid="merge-form">
      <div className="grid gap-1.5">
        <span id={methodId} className="text-sm font-medium">
          Method
        </span>
        <ToggleGroup
          type="single"
          variant="outline"
          size="sm"
          spacing={0}
          value={op.method}
          onValueChange={(v) => v && pick(v as MergeMethod)}
          aria-labelledby={methodId}
        >
          {MERGE_METHODS.map((m) => (
            <ToggleGroupItem key={m.value} value={m.value} className="px-3">
              {m.label}
            </ToggleGroupItem>
          ))}
        </ToggleGroup>
        <p className="text-zinc-500" data-testid="merge-hint">
          {method.hint}
        </p>
      </div>
      {op.method === "pseudo_population" && (
        <div className="max-w-56">
          <SeedField value={op.seed} onChange={(v) => onChange({ ...op, seed: v })} />
        </div>
      )}
    </div>
  );
}

function TrialSplitForm({ op, onChange }: FormProps<"split:trials">) {
  const ratioId = useId();
  const ratio = op.ratio ?? 0.5;
  return (
    <div className="grid grid-cols-2 gap-x-5 gap-y-4" data-testid="trial-split-form">
      <SeedField value={op.seed} onChange={(seed) => onChange({ ...op, seed })} />
      <div className="grid gap-1.5">
        <Label htmlFor={ratioId}>A takes (% of trials)</Label>
        <Input
          id={ratioId}
          type="number"
          min={1}
          max={99}
          inputMode="numeric"
          value={Number.isNaN(ratio) ? "" : Math.round(ratio * 1000) / 10}
          onChange={(e) =>
            onChange({ ...op, ratio: e.target.value === "" ? NaN : Number(e.target.value) / 100 })
          }
        />
      </div>
    </div>
  );
}

const NEITHER = "-";

function AttributeSplitForm({ op, onChange, sources }: FormProps<"split:attribute">) {
  const fieldId = useId();
  const options = attributeValues(sources, op.field);
  const groupOf = (v: string) => (op.a.includes(v) ? "A" : op.b.includes(v) ? "B" : NEITHER);

  function assign(value: string, group: string) {
    const drop = (list: string[]) => list.filter((x) => x !== value);
    onChange({
      ...op,
      a: group === "A" ? [...drop(op.a), value] : drop(op.a),
      b: group === "B" ? [...drop(op.b), value] : drop(op.b),
    });
  }

  return (
    <div className="grid gap-4" data-testid="attribute-split-form">
      <div className="grid gap-1.5">
        <span id={fieldId} className="text-sm font-medium">
          Split by
        </span>
        <ToggleGroup
          type="single"
          variant="outline"
          size="sm"
          spacing={0}
          value={op.field}
          onValueChange={(v) => v && onChange({ ...op, field: v as AttributeField, a: [], b: [] })}
          aria-labelledby={fieldId}
        >
          {ATTRIBUTE_FIELDS.map((f) => (
            <ToggleGroupItem key={f.value} value={f.value} className="px-3">
              {f.label}
            </ToggleGroupItem>
          ))}
        </ToggleGroup>
      </div>
      <ul className="grid gap-1" role="list" data-testid="attribute-values">
        {options.map((o) => (
          <li key={o.value} className="flex items-center justify-between gap-3 py-0.5">
            <span className="min-w-0 truncate">{o.label}</span>
            <ToggleGroup
              type="single"
              variant="outline"
              size="sm"
              spacing={0}
              value={groupOf(o.value)}
              onValueChange={(g) => g && assign(o.value, g)}
              aria-label={`Group of ${o.label}`}
            >
              <ToggleGroupItem value="A" className="w-10">
                A
              </ToggleGroupItem>
              <ToggleGroupItem value="B" className="w-10">
                B
              </ToggleGroupItem>
              <ToggleGroupItem value={NEITHER} className="w-14" aria-label="Neither">
                Neither
              </ToggleGroupItem>
            </ToggleGroup>
          </li>
        ))}
      </ul>
    </div>
  );
}
