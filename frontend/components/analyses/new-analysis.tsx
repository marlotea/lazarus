"use client";

import { useState } from "react";
import { useForm } from "react-hook-form";
import { useMutation } from "@tanstack/react-query";
import { AlertTriangle, Loader2, Plus } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import {
  Form,
  FormControl,
  FormDescription,
  FormField,
  FormItem,
  FormLabel,
  FormMessage,
} from "@/components/ui/form";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { SchemaField } from "@/components/cebra/SchemaField";
import { FormSection, schemaDefaults } from "@/components/cebra/config-sections";
import {
  PanelBody,
  PanelError,
  PanelFooter,
  PanelLoading,
  PanelMessage,
} from "@/components/panel";
import {
  ApiError,
  api,
  errorMessage,
  type Analysis,
  type AnalysisCreate,
  type Comparison,
  type ModelSummary,
} from "@/lib/api";
import {
  comparable,
  counterpartOf,
  minPValue,
  modelGroups,
  nextAnalysisName,
  seedOf,
  settingWarnings,
  type ModelGroup,
} from "@/lib/analyses";
import { modelLabel } from "@/lib/models";
import { setPanel } from "@/lib/panel";
import {
  useAnalyses,
  useAnalysisSchema,
  useComparisons,
  useModels,
  useRefreshExperiment,
} from "@/lib/queries";
import {
  errorDetails,
  fieldFromLoc,
  modeLabel,
  toSubmitObject,
  type FieldValue,
  type JsonSchema,
} from "@/lib/schema-form";
import { cn } from "@/lib/utils";

const NAME_MAX = 100;
const DUPLICATE_NAME = "Name already used in this experiment";
/** Radix Select cannot hold an empty value. */
const NONE = "__none__";

type Side = "A" | "B";
const OTHER: Record<Side, Side> = { A: "B", B: "A" };
type Target = AnalysisCreate["target"] & string;

const TARGETS: { value: Target; label: string; hint: string }[] = [
  { value: "local", label: "This computer", hint: "The local worker runs the analysis." },
  {
    value: "arc",
    label: "UBC ARC",
    hint:
      "CPU Slurm job on Sockeye, submitted by the ARC dispatcher (make arc). Embeddings are " +
      "bundled and copied there first. In a dry run nothing is submitted.",
  },
];

type FormValues = {
  name: string;
  reference_analysis_id: string;
  target: Target;
  analysis: Record<string, FieldValue>;
};

/** Side panel to compare trained models: pick models for A and for B (several seeds each
 *  give the noise floor), then queue the comparison. `modelIds` start on side A. */
export function NewAnalysisPanel({
  experimentId,
  modelIds,
}: {
  experimentId: string;
  modelIds?: string[];
}) {
  const schema = useAnalysisSchema();
  const models = useModels(experimentId);
  const comparisons = useComparisons(experimentId);
  const analyses = useAnalyses(experimentId);
  const queries = [schema, models, comparisons, analyses];
  if (queries.some((q) => q.isError)) {
    return <PanelError title="Could not load the analysis form" queries={queries} />;
  }
  if (!schema.data || !models.data || !comparisons.data || !analyses.data) {
    return <PanelLoading />;
  }
  if (!models.data.some(comparable)) {
    return (
      <PanelMessage title="No trained models yet">
        <p>
          An analysis compares the embeddings of trained models. Train the datasets you want to
          compare first, with several seeds each (the Seeds field of Train models).
        </p>
        <Button className="mt-4" onClick={() => setPanel({ kind: "train" })}>
          <Plus aria-hidden />
          Train models
        </Button>
      </PanelMessage>
    );
  }
  const usable = new Set(models.data.filter(comparable).map((m) => m.id));
  return (
    <AnalysisForm
      experimentId={experimentId}
      schema={schema.data}
      models={models.data}
      comparisons={comparisons.data}
      analyses={analyses.data}
      initialA={(modelIds ?? []).filter((id) => usable.has(id))}
    />
  );
}

function AnalysisForm({
  experimentId,
  schema,
  models,
  comparisons,
  analyses,
  initialA,
}: {
  experimentId: string;
  schema: JsonSchema;
  models: ModelSummary[];
  comparisons: Comparison[];
  analyses: Analysis[];
  initialA: string[];
}) {
  const refresh = useRefreshExperiment(experimentId);
  const analysisProps = Object.entries(schema.properties ?? {});
  const groups = modelGroups(models);
  const byId = new Map(models.map((m) => [m.id, m]));

  const [sides, setSides] = useState<Record<Side, Set<string>>>(() => ({
    A: new Set(initialA),
    B: new Set(),
  }));
  const [sideErrors, setSideErrors] = useState<Partial<Record<Side, string>>>({});
  const picked = (side: Side) =>
    [...sides[side]].flatMap((id) => byId.get(id) ?? []).sort((x, y) => seedOf(x) - seedOf(y));
  const a = picked("A");
  const b = picked("B");
  const warnings = settingWarnings(a, b);
  const groupsOn = (side: Side) =>
    groups.filter((g) => g.models.some((m) => sides[side].has(m.id)));
  // Groups the other side's picks were compared with (same config, paired datasets).
  const highlights = (side: Side) =>
    new Map(
      groups.flatMap((g) => {
        const c = counterpartOf(g, groupsOn(OTHER[side]), comparisons);
        return c ? [[g.key, c] as const] : [];
      }),
    );
  const setSide = (side: Side, next: Set<string>) => {
    setSides((s) => ({ ...s, [side]: next }));
    setSideErrors((e) => ({ ...e, [side]: undefined }));
  };

  const [defaultValues] = useState<FormValues>(() => ({
    name: nextAnalysisName(analyses.map((x) => x.name)),
    reference_analysis_id: NONE,
    target: "local",
    analysis: schemaDefaults(schema),
  }));
  const form = useForm<FormValues>({ defaultValues });

  const known = (field: string | null) =>
    !!field &&
    (["name", "reference_analysis_id", "target"].includes(field) ||
      (field.startsWith("analysis.") && analysisProps.some(([k]) => `analysis.${k}` === field)));

  function showServerErrors(err: unknown) {
    if (err instanceof ApiError && err.status === 409) {
      form.setError("name", { type: "server", message: DUPLICATE_NAME }, { shouldFocus: true });
      return;
    }
    if (err instanceof ApiError && err.status === 422) {
      const other: string[] = [];
      let first = true;
      for (const d of errorDetails(err.body)) {
        const field = fieldFromLoc(d.loc);
        const message = d.msg ?? "Invalid value";
        if (field === "model_ids_a" || field === "model_ids_b") {
          setSideErrors((e) => ({ ...e, [field === "model_ids_a" ? "A" : "B"]: message }));
        } else if (known(field)) {
          form.setError(
            field as keyof FormValues,
            { type: "server", message },
            { shouldFocus: first },
          );
          first = false;
        } else {
          other.push(message);
        }
      }
      if (other.length) toast.error(other.join(". "));
      return;
    }
    toast.error(errorMessage(err, "Could not queue the analysis"));
  }

  const mutation = useMutation({
    mutationFn: (v: FormValues) =>
      api.experiments.createAnalysis(experimentId, {
        name: v.name.trim(),
        model_ids_a: a.map((m) => m.id),
        model_ids_b: b.map((m) => m.id),
        analysis: toSubmitObject(schema, v.analysis),
        reference_analysis_id: v.reference_analysis_id === NONE ? null : v.reference_analysis_id,
        target: v.target,
      }),
    onSuccess: async (created) => {
      toast.success(
        created.status === "succeeded"
          ? "Reused the result of an identical analysis"
          : `Queued ${created.name}`,
      );
      setPanel({ kind: "analysis", id: created.id });
      await refresh();
    },
    onError: showServerErrors,
  });

  function submit(v: FormValues) {
    const missing = (["A", "B"] as const).filter((s) => !sides[s].size);
    if (missing.length) {
      setSideErrors(Object.fromEntries(missing.map((s) => [s, `Pick models for ${s}`])));
      return;
    }
    mutation.mutate(v);
  }

  const footer =
    !a.length || !b.length
      ? "Pick models for A and B"
      : `A: ${a.length} · B: ${b.length} · ` +
        (Math.min(a.length, b.length) < 2
          ? "one model on a side gives the distance only"
          : `smallest possible p ${minPValue(a.length, b.length).toPrecision(2)}`);

  return (
    <Form {...form}>
      <form
        onSubmit={form.handleSubmit(submit)}
        noValidate
        className="flex min-h-0 flex-1 flex-col"
        data-testid="analysis-form"
      >
        <PanelBody>
          <FormSection title="Analysis">
            <div className="grid gap-x-5 gap-y-4 sm:grid-cols-2">
              <FormField
                control={form.control}
                name="name"
                rules={{
                  validate: (v) => {
                    const name = String(v).trim();
                    if (!name) return "Name is required";
                    if (name.length > NAME_MAX) return `At most ${NAME_MAX} characters`;
                    return true;
                  },
                }}
                render={({ field }) => (
                  <FormItem className="content-start gap-1.5">
                    <FormLabel>Name</FormLabel>
                    <FormControl>
                      <Input className="font-mono text-xs" autoComplete="off" {...field} />
                    </FormControl>
                    <FormMessage className="text-xs" />
                  </FormItem>
                )}
              />
              <FormField
                control={form.control}
                name="reference_analysis_id"
                render={({ field }) => (
                  <FormItem className="content-start gap-1.5">
                    <FormLabel>Reference (optional)</FormLabel>
                    <Select value={field.value} onValueChange={field.onChange} name={field.name}>
                      <FormControl>
                        <SelectTrigger className="w-full" onBlur={field.onBlur} ref={field.ref}>
                          <SelectValue />
                        </SelectTrigger>
                      </FormControl>
                      <SelectContent>
                        <SelectItem value={NONE}>None</SelectItem>
                        {analyses.map((x) => (
                          <SelectItem key={x.id} value={x.id}>
                            {x.name} · {x.label_a} vs {x.label_b}
                          </SelectItem>
                        ))}
                      </SelectContent>
                    </Select>
                    <FormDescription className="text-xs">
                      Another analysis to measure against, such as a random trial split of the
                      same data.
                    </FormDescription>
                    <FormMessage className="text-xs" />
                  </FormItem>
                )}
              />
              <FormField
                control={form.control}
                name="target"
                render={({ field }) => (
                  <FormItem className="content-start gap-1.5 sm:col-span-2">
                    <FormLabel>Run on</FormLabel>
                    <FormControl>
                      <ToggleGroup
                        type="single"
                        variant="outline"
                        size="sm"
                        spacing={0}
                        value={field.value}
                        onValueChange={(v) => v && field.onChange(v as Target)}
                        data-testid="analysis-target"
                      >
                        {TARGETS.map((t) => (
                          <ToggleGroupItem key={t.value} value={t.value} className="px-3">
                            {t.label}
                          </ToggleGroupItem>
                        ))}
                      </ToggleGroup>
                    </FormControl>
                    <FormDescription className="text-xs">
                      {TARGETS.find((t) => t.value === field.value)?.hint}
                    </FormDescription>
                    <FormMessage className="text-xs" />
                  </FormItem>
                )}
              />
            </div>
          </FormSection>

          {(["A", "B"] as const).map((side) => (
            <FormSection key={side} title={`Side ${side}`}>
              <p className="mb-2 text-xs text-zinc-500">
                Tick a group for all its seeds, or pick seeds one by one. Two or more seeds per
                side give the noise floor and the test.
              </p>
              <ModelPicker
                side={side}
                groups={groups}
                selected={sides[side]}
                taken={sides[OTHER[side]]}
                highlights={highlights(side)}
                onChange={(next) => setSide(side, next)}
              />
              {sideErrors[side] && (
                <p className="mt-2 text-xs text-destructive" role="alert">
                  {sideErrors[side]}
                </p>
              )}
            </FormSection>
          ))}

          {warnings.length > 0 && (
            <div
              role="status"
              className="mx-5 mt-4 grid gap-1.5 rounded-lg border border-amber-200 bg-amber-50 px-4 py-2.5 text-[13px] text-amber-900"
              data-testid="analysis-warnings"
            >
              {warnings.map((w) => (
                <p key={w} className="flex items-start gap-2">
                  <AlertTriangle className="mt-0.5 size-4 shrink-0" aria-hidden />
                  {w}
                </p>
              ))}
              <p className="pl-6 text-xs">The analysis keeps this warning.</p>
            </div>
          )}

          <FormSection title="Comparison settings" className="border-b-0">
            <div className="grid gap-x-5 gap-y-4 sm:grid-cols-2">
              {analysisProps.map(([key, s]) => (
                <SchemaField key={key} name={`analysis.${key}`} schema={s} control={form.control} />
              ))}
            </div>
          </FormSection>
        </PanelBody>

        <PanelFooter>
          <p className="text-[13px] text-zinc-600" aria-live="polite" data-testid="analysis-plan">
            {footer}
          </p>
          <div className="flex gap-2">
            <Button type="button" variant="outline" onClick={() => setPanel(null)}>
              Cancel
            </Button>
            <Button type="submit" disabled={mutation.isPending}>
              {mutation.isPending && <Loader2 className="animate-spin" aria-hidden />}
              Queue
            </Button>
          </div>
        </PanelFooter>
      </form>
    </Form>
  );
}

/** `Time · offset10-model · 5000 iterations · 8-D · cosine`. */
function configLine(m: ModelSummary): string {
  const p = m.params;
  return [
    modeLabel(m.mode),
    p.model_architecture,
    p.max_iterations !== undefined && `${p.max_iterations} iterations`,
    p.output_dimension !== undefined && `${p.output_dimension}-D`,
    p.distance,
  ]
    .filter(Boolean)
    .join(" · ");
}

/** The comparable models as groups of seeds, the ones the other side was compared with
 *  highlighted. Models on the other side cannot be picked. */
function ModelPicker({
  side,
  groups,
  selected,
  taken,
  highlights,
  onChange,
}: {
  side: Side;
  groups: ModelGroup[];
  selected: ReadonlySet<string>;
  taken: ReadonlySet<string>;
  highlights: ReadonlyMap<string, Comparison>;
  onChange: (next: Set<string>) => void;
}) {
  // Pointed out first, then what this side has picked; groups the other side took last.
  const rank = (g: ModelGroup) =>
    highlights.has(g.key)
      ? 0
      : g.models.some((m) => selected.has(m.id))
        ? 1
        : g.models.every((m) => taken.has(m.id))
          ? 3
          : 2;
  const ordered = [...groups].sort((x, y) => rank(x) - rank(y));
  return (
    <ul
      className="grid max-h-80 gap-1.5 overflow-y-auto pr-1"
      role="list"
      aria-label={`Models for side ${side}`}
      data-testid={`picker-${side}`}
    >
      {ordered.map((g) => {
        const free = g.models.filter((m) => !taken.has(m.id));
        const on = free.filter((m) => selected.has(m.id)).length;
        const all = on > 0 && on === free.length;
        const comparison = highlights.get(g.key);
        const toggle = (ids: string[], add: boolean) => {
          const next = new Set(selected);
          for (const id of ids) {
            if (add) next.add(id);
            else next.delete(id);
          }
          onChange(next);
        };
        return (
          <li
            key={g.key}
            className={cn(
              "flex items-start gap-2.5 rounded-md border px-3 py-2",
              comparison ? "border-blue-300 bg-blue-50/60" : "border-zinc-200",
            )}
            data-testid="model-group-option"
            data-group={g.label}
            data-highlight={comparison ? "true" : undefined}
          >
            <Checkbox
              className="mt-0.5"
              checked={all ? true : on ? "indeterminate" : false}
              disabled={!free.length}
              onCheckedChange={() =>
                toggle(
                  free.map((m) => m.id),
                  !all,
                )
              }
              aria-label={`All seeds of ${g.label} (${configLine(g.models[0])}) for ${side}`}
            />
            <div className="grid min-w-0 flex-1 gap-1">
              <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
                <span className="truncate font-medium" title={modelLabel(g.models[0])}>
                  {g.label}
                </span>
                {comparison && (
                  <span className="rounded-full bg-blue-100 px-2 text-xs text-blue-800">
                    Compared with your {OTHER[side]} pick in {comparison.name}
                  </span>
                )}
              </div>
              <p className="text-xs text-zinc-500">
                {configLine(g.models[0])}
                <span className="ml-1.5 font-mono text-zinc-400" title="Config id">
                  {g.configKey.slice(0, 6)}
                </span>
              </p>
              <div className="flex flex-wrap gap-1" role="group" aria-label="Seeds">
                {g.models.map((m) => {
                  const isOn = selected.has(m.id);
                  const elsewhere = taken.has(m.id);
                  return (
                    <button
                      key={m.id}
                      type="button"
                      aria-pressed={isOn}
                      disabled={elsewhere}
                      title={elsewhere ? `Picked for ${OTHER[side]}` : undefined}
                      onClick={() => toggle([m.id], !isOn)}
                      className={cn(
                        "h-6 rounded-full border px-2 font-mono text-xs outline-none focus-visible:ring-3 focus-visible:ring-ring/50 disabled:cursor-not-allowed disabled:opacity-40",
                        isOn
                          ? "border-zinc-900 bg-zinc-900 text-white"
                          : "border-zinc-200 bg-white text-zinc-700 hover:bg-zinc-50",
                      )}
                    >
                      seed {seedOf(m)}
                    </button>
                  );
                })}
              </div>
            </div>
          </li>
        );
      })}
    </ul>
  );
}
