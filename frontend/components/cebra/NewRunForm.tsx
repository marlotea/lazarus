"use client";

import { useEffect, useRef, useState } from "react";
import { useForm, useWatch, type FieldErrors } from "react-hook-form";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ChevronRight, Loader2, Plus } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import {
  Form,
  FormControl,
  FormField,
  FormItem,
  FormLabel,
  FormMessage,
} from "@/components/ui/form";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { SchemaField } from "@/components/cebra/SchemaField";
import { TreeCheckbox } from "@/components/data/grouped-tree";
import { ErrorState } from "@/components/error-state";
import { PanelBody, PanelFooter } from "@/components/panel";
import { ApiError, api, errorMessage, queryKeys, type CebraSchema, type Comparison } from "@/lib/api";
import { kindLabel, modelCount } from "@/lib/comparisons";
import { plural } from "@/lib/format";
import { setPanel } from "@/lib/panel";
import {
  MODES,
  errorDetails,
  fieldFromLoc,
  initialValue,
  nextRunName,
  preprocessSummary,
  toSubmitObject,
  type FieldValue,
  type JsonSchema,
  type Mode,
} from "@/lib/schema-form";
import { cn } from "@/lib/utils";

const NAME_MAX = 100;
export const DUPLICATE_NAME = "Name already used in this experiment";

type FormValues = {
  comparison_ids: string[];
  name: string;
  mode: Mode;
  params: Record<string, FieldValue>;
  preprocess: Record<string, FieldValue>;
};

/** Side panel to queue a run: loads what the form needs, then renders it. */
export function NewRunPanel({ experimentId }: { experimentId: string }) {
  const schema = useQuery({
    queryKey: queryKeys.cebraSchema,
    queryFn: api.cebraSchema,
    staleTime: Infinity,
  });
  const runs = useQuery({
    queryKey: queryKeys.runs(experimentId),
    queryFn: () => api.experiments.runs(experimentId),
  });
  const comparisons = useQuery({
    queryKey: queryKeys.comparisons(experimentId),
    queryFn: () => api.experiments.comparisons(experimentId),
  });

  const failed = [schema, runs, comparisons].filter((q) => q.isError);
  if (failed.length) {
    return (
      <PanelBody>
        <ErrorState
          title="Could not load the run form"
          error={failed[0].error}
          onRetry={() => failed.forEach((q) => void q.refetch())}
          retrying={failed.some((q) => q.isFetching)}
        />
      </PanelBody>
    );
  }
  if (!schema.data || !runs.data || !comparisons.data) {
    return (
      <PanelBody>
        <div className="grid gap-4 p-5" aria-busy="true" aria-label="Loading">
          <Skeleton className="h-20" />
          <Skeleton className="h-9 w-2/3" />
          <Skeleton className="h-8 w-64" />
          <Skeleton className="h-64" />
        </div>
      </PanelBody>
    );
  }
  if (comparisons.data.length === 0) {
    return (
      <PanelBody className="px-5 py-10 text-center">
        <p className="font-medium">No comparisons yet</p>
        <p className="mt-1 text-zinc-500">A run trains the models of the comparisons it picks.</p>
        <Button className="mt-4" onClick={() => setPanel({ kind: "new-comparison" })}>
          <Plus aria-hidden />
          New comparison
        </Button>
      </PanelBody>
    );
  }

  return (
    <NewRunFormBody
      experimentId={experimentId}
      schema={schema.data}
      runNames={runs.data.map((r) => r.name)}
      comparisons={comparisons.data}
    />
  );
}

function Section({
  title,
  children,
  className,
}: {
  title: string;
  children: React.ReactNode;
  className?: string;
}) {
  const id = `section-${title.toLowerCase().replace(/\W+/g, "-")}`;
  return (
    <section aria-labelledby={id} className={cn("border-b border-zinc-200 px-5 py-5", className)}>
      <h3 id={id} className="mb-3 text-[15px] font-semibold">
        {title}
      </h3>
      {children}
    </section>
  );
}

function ComparisonOption({
  comparison: c,
  checked,
  onCheckedChange,
}: {
  comparison: Comparison;
  checked: boolean;
  onCheckedChange: (checked: boolean) => void;
}) {
  const id = `run-comparison-${c.id}`;
  return (
    <li className="flex items-center gap-3 rounded-md py-1 hover:bg-zinc-50">
      <TreeCheckbox id={id} checked={checked} onCheckedChange={onCheckedChange} />
      <label
        htmlFor={id}
        className="flex min-w-0 flex-1 cursor-pointer flex-wrap items-baseline gap-x-2"
      >
        <span className="font-medium">{c.name}</span>
        <span className="text-zinc-500">{kindLabel(c.kind)}</span>
        <span className="ml-auto font-mono text-xs text-zinc-500">
          {plural(modelCount(c), "model")}
        </span>
      </label>
    </li>
  );
}

function NewRunFormBody({
  experimentId,
  schema,
  runNames,
  comparisons,
}: {
  experimentId: string;
  schema: CebraSchema;
  runNames: string[];
  comparisons: Comparison[];
}) {
  const queryClient = useQueryClient();
  const modeSchemas = schema.modes as Record<Mode, JsonSchema>;
  const preSchema = schema.preprocess as JsonSchema;
  const preProps = Object.entries(preSchema.properties ?? {});

  // Form state holds every mode's params, so a value typed in one mode survives a switch.
  const [defaultValues] = useState<FormValues>(() => {
    const params: Record<string, FieldValue> = {};
    for (const m of MODES) {
      for (const [key, s] of Object.entries(modeSchemas[m.value].properties ?? {})) {
        if (!(key in params)) params[key] = initialValue(s);
      }
    }
    const preprocess = Object.fromEntries(preProps.map(([k, s]) => [k, initialValue(s)]));
    return {
      comparison_ids: comparisons.map((c) => c.id),
      name: nextRunName("time", runNames),
      mode: "time",
      params,
      preprocess,
    };
  });

  const form = useForm<FormValues>({ defaultValues });
  const mode = useWatch({ control: form.control, name: "mode" });
  const preValues = useWatch({ control: form.control, name: "preprocess" });
  const picked = useWatch({ control: form.control, name: "comparison_ids" });
  const nameEdited = useRef(false);
  const [preOpen, setPreOpen] = useState(false);

  // Keep the suggested name free when the runs list refreshes, unless the user typed one.
  const takenNames = runNames.join("\n");
  useEffect(() => {
    if (!nameEdited.current) form.setValue("name", nextRunName(form.getValues("mode"), runNames));
    // runNames is a new array each render; its content is tracked by takenNames.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [takenNames, form]);

  const modeProps = Object.entries(modeSchemas[mode].properties ?? {});
  const labelProps = modeProps.filter(([, s]) => s["x-group"] === "labels");
  const modelProps = modeProps.filter(([, s]) => s["x-group"] !== "labels");
  const modeInfo = MODES.find((m) => m.value === mode)!;
  const models = comparisons
    .filter((c) => picked.includes(c.id))
    .reduce((n, c) => n + modelCount(c), 0);

  function changeMode(next: Mode) {
    form.setValue("mode", next);
    if (!nameEdited.current) {
      form.setValue("name", nextRunName(next, runNames));
      form.clearErrors("name");
    }
  }

  function isFormField(field: string): field is keyof FormValues | `params.${string}` {
    const [section, key] = field.split(".");
    if (field === "name" || field === "mode" || field === "comparison_ids") return true;
    if (section === "params") return modeProps.some(([k]) => k === key);
    if (section === "preprocess") return preProps.some(([k]) => k === key);
    return false;
  }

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
        if (field && isFormField(field)) {
          if (field.startsWith("preprocess.")) setPreOpen(true);
          form.setError(
            field as keyof FormValues,
            { type: "server", message: d.msg ?? "Invalid value" },
            { shouldFocus: first },
          );
          first = false;
        } else {
          other.push(d.msg ?? "Invalid request");
        }
      }
      if (other.length) toast.error(other.join(". "));
      return;
    }
    toast.error(errorMessage(err, "Could not queue the run"));
  }

  const mutation = useMutation({
    mutationFn: (values: FormValues) =>
      api.experiments.createRun(experimentId, {
        comparison_ids: values.comparison_ids,
        name: values.name.trim(),
        mode: values.mode,
        params: toSubmitObject(modeSchemas[values.mode], values.params),
        preprocess: toSubmitObject(preSchema, values.preprocess),
      }),
    onSuccess: async (run) => {
      toast.success("Run queued");
      setPanel({ kind: "run", id: run.id });
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: queryKeys.experiment(experimentId) }),
        queryClient.invalidateQueries({ queryKey: queryKeys.experiments, exact: true }),
      ]);
    },
    onError: showServerErrors,
  });

  function onInvalid(errors: FieldErrors<FormValues>) {
    if (errors.preprocess) setPreOpen(true);
  }

  return (
    <Form {...form}>
      <form
        onSubmit={form.handleSubmit((values) => mutation.mutate(values), onInvalid)}
        noValidate
        className="flex min-h-0 flex-1 flex-col"
        data-testid="new-run-form"
      >
        <PanelBody>
          <FormField
            control={form.control}
            name="comparison_ids"
            rules={{ validate: (ids) => ids.length > 0 || "Pick at least one comparison" }}
            render={({ field }) => (
              <FormItem className="gap-0 border-b border-zinc-200 px-5 py-5">
                <fieldset>
                  <legend className="mb-3 text-[15px] font-semibold">Data</legend>
                  <ul className="grid gap-1" role="list" data-testid="run-comparisons">
                    {comparisons.map((c) => (
                      <ComparisonOption
                        key={c.id}
                        comparison={c}
                        checked={field.value.includes(c.id)}
                        onCheckedChange={(checked) =>
                          field.onChange(
                            checked
                              ? [...field.value, c.id]
                              : field.value.filter((id) => id !== c.id),
                          )
                        }
                      />
                    ))}
                  </ul>
                </fieldset>
                <FormMessage className="mt-2 text-xs" />
              </FormItem>
            )}
          />

          <Section title="Basics">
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
                <FormItem className="max-w-sm gap-1.5">
                  <FormLabel>Run name</FormLabel>
                  <FormControl>
                    <Input
                      className="font-mono text-xs"
                      autoComplete="off"
                      {...field}
                      onChange={(e) => {
                        nameEdited.current = true;
                        field.onChange(e);
                      }}
                    />
                  </FormControl>
                  <FormMessage className="text-xs" />
                </FormItem>
              )}
            />
          </Section>

          <Section title="Mode">
            <ToggleGroup
              type="single"
              variant="outline"
              spacing={0}
              value={mode}
              onValueChange={(v) => v && changeMode(v as Mode)}
              aria-label="Mode"
              aria-describedby="mode-hint"
            >
              {MODES.map((m) => (
                <ToggleGroupItem key={m.value} value={m.value} className="px-4">
                  {m.label}
                </ToggleGroupItem>
              ))}
            </ToggleGroup>
            <p id="mode-hint" className="mt-2 text-zinc-500" data-testid="mode-hint">
              {modeInfo.hint}
            </p>
          </Section>

          {labelProps.length > 0 && (
            <Section title="Behaviour labels">
              <div className="grid gap-x-5 gap-y-4 sm:grid-cols-2">
                {labelProps.map(([key, s]) => (
                  <SchemaField key={key} name={`params.${key}`} schema={s} control={form.control} />
                ))}
              </div>
            </Section>
          )}

          <Section title="Model and training">
            <div className="grid gap-x-5 gap-y-4 sm:grid-cols-2">
              {modelProps.map(([key, s]) => (
                <SchemaField key={key} name={`params.${key}`} schema={s} control={form.control} />
              ))}
            </div>
          </Section>

          <Collapsible open={preOpen} onOpenChange={setPreOpen}>
            <CollapsibleTrigger className="group flex w-full items-start gap-2 px-5 py-4 text-left outline-none focus-visible:ring-3 focus-visible:ring-ring/50">
              <ChevronRight
                className="mt-0.5 size-4 shrink-0 text-zinc-500 transition-transform group-data-[state=open]:rotate-90"
                aria-hidden
              />
              <span className="grid min-w-0 gap-0.5">
                <span className="text-[15px] font-semibold">Preprocessing</span>
                <span
                  className="truncate font-mono text-xs text-zinc-500"
                  data-testid="preprocess-summary"
                >
                  {preprocessSummary(preValues)}
                </span>
              </span>
            </CollapsibleTrigger>
            {/* Kept mounted while closed so its fields still validate. */}
            <CollapsibleContent forceMount className="px-5 pb-5 data-[state=closed]:hidden">
              <div className="grid gap-x-5 gap-y-4 sm:grid-cols-2">
                {preProps.map(([key, s]) => (
                  <div key={key} className={cn(s.type === "boolean" && "sm:col-span-2")}>
                    <SchemaField name={`preprocess.${key}`} schema={s} control={form.control} />
                  </div>
                ))}
              </div>
            </CollapsibleContent>
          </Collapsible>
        </PanelBody>

        <PanelFooter>
          <p className="text-[13px] text-zinc-600" aria-live="polite" data-testid="run-summary">
            Trains {plural(models, "model")}
          </p>
          <div className="flex gap-2">
            <Button type="button" variant="outline" onClick={() => setPanel(null)}>
              Cancel
            </Button>
            <Button type="submit" disabled={mutation.isPending}>
              {mutation.isPending && <Loader2 className="animate-spin" aria-hidden />}
              Queue run
            </Button>
          </div>
        </PanelFooter>
      </form>
    </Form>
  );
}
