"use client";

import { useEffect, useRef, useState } from "react";
import { useForm, useWatch } from "react-hook-form";
import { keepPreviousData, useMutation, useQuery } from "@tanstack/react-query";
import { Loader2, Plus } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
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
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import {
  CebraConfigSections,
  FormSection,
  allModeParams,
} from "@/components/cebra/config-sections";
import { TreeCheckbox } from "@/components/data/grouped-tree";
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
  queryKeys,
  type CebraSchema,
  type Comparison,
  type Dataset,
  type TrainRequest,
} from "@/lib/api";
import { sizeLine, treeRows } from "@/lib/datasets";
import { plural } from "@/lib/format";
import { setPanel } from "@/lib/panel";
import {
  useCebraSchema,
  useComparisons,
  useExperimentData,
  useRefreshExperiment,
  useRuns,
} from "@/lib/queries";
import {
  SEEDS_MAX,
  errorDetails,
  fieldFromLoc,
  nextRunName,
  toSubmitObject,
  type FieldValue,
  type JsonSchema,
  type Mode,
  validateSeeds,
} from "@/lib/schema-form";
import { useDebouncedValue } from "@/lib/use-debounced-value";

const NAME_MAX = 100;
const PLAN_DEBOUNCE_MS = 300;
const DUPLICATE_NAME = "Name already used in this experiment";

type FormValues = {
  dataset_ids: string[];
  name: string;
  /** Text, as typed. */
  n_seeds: string;
  target: Target;
  mode: Mode;
  params: Record<string, FieldValue>;
};

type Target = TrainRequest["target"] & string;

const TARGETS: { value: Target; label: string; hint: string }[] = [
  { value: "local", label: "This computer", hint: "The local worker trains the models." },
  {
    value: "arc",
    label: "UBC ARC",
    hint:
      "Slurm jobs on Sockeye, submitted by the ARC dispatcher (make arc). Data is " +
      "preprocessed here first. In a dry run nothing is submitted.",
  },
];


/** Side panel to queue one config over several datasets as one run. */
export function TrainPanel({ experimentId }: { experimentId: string }) {
  const schema = useCebraSchema();
  const runs = useRuns(experimentId);
  const data = useExperimentData(experimentId);
  const comparisons = useComparisons(experimentId);
  const queries = [schema, runs, data, comparisons];
  if (queries.some((q) => q.isError)) {
    return <PanelError title="Could not load the training form" queries={queries} />;
  }
  if (!schema.data || !runs.data || !data.data || !comparisons.data) return <PanelLoading />;
  if (!data.data.datasets.length) {
    return (
      <PanelMessage title="No datasets yet">
        <p>Models train on datasets: a subset or a split of the pool.</p>
        <Button className="mt-4" onClick={() => setPanel({ kind: "new-dataset" })}>
          <Plus aria-hidden />
          New dataset
        </Button>
      </PanelMessage>
    );
  }
  return (
    <TrainForm
      experimentId={experimentId}
      schema={schema.data}
      runNames={runs.data.map((r) => r.name)}
      datasets={data.data.datasets}
      comparisons={comparisons.data}
    />
  );
}

function Option({
  id,
  checked,
  onCheckedChange,
  children,
  end,
}: {
  id: string;
  checked: boolean | "indeterminate";
  onCheckedChange: (checked: boolean) => void;
  children: React.ReactNode;
  end: React.ReactNode;
}) {
  return (
    <li className="flex items-center gap-3 rounded-md py-1 hover:bg-zinc-50">
      <TreeCheckbox id={id} checked={checked} onCheckedChange={onCheckedChange} />
      <label
        htmlFor={id}
        className="flex min-w-0 flex-1 cursor-pointer flex-wrap items-baseline gap-x-2"
      >
        {children}
        <span className="ml-auto font-mono text-xs text-zinc-500">{end}</span>
      </label>
    </li>
  );
}

function TrainForm({
  experimentId,
  schema,
  runNames,
  datasets,
  comparisons,
}: {
  experimentId: string;
  schema: CebraSchema;
  runNames: string[];
  datasets: Dataset[];
  comparisons: Comparison[];
}) {
  const refresh = useRefreshExperiment(experimentId);
  const modeSchemas = schema.modes as Record<Mode, JsonSchema>;

  const [defaultValues] = useState<FormValues>(() => ({
    dataset_ids: [],
    name: nextRunName("time", runNames),
    n_seeds: "1",
    target: "local",
    mode: "time",
    params: allModeParams(modeSchemas),
  }));
  const form = useForm<FormValues>({ defaultValues });
  const values = useWatch({ control: form.control });
  const mode = values.mode ?? "time";
  const picked = values.dataset_ids ?? [];
  const nameEdited = useRef(false);

  // Keep the suggested name free when the runs list refreshes, unless the user typed one.
  const takenNames = runNames.join("\n");
  useEffect(() => {
    if (!nameEdited.current) form.setValue("name", nextRunName(form.getValues("mode"), runNames));
    // runNames is a new array each render; its content is tracked by takenNames.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [takenNames, form]);

  const modeProps = Object.entries(modeSchemas[mode].properties ?? {});

  const request = (v: {
    mode?: Mode;
    dataset_ids?: string[];
    n_seeds?: string;
    target?: Target;
    params?: Record<string, unknown>;
  }): TrainRequest => ({
    target: v.target ?? "local",
    mode: v.mode ?? "time",
    dataset_ids: v.dataset_ids ?? [],
    n_seeds: validateSeeds(v.n_seeds ?? "", 1) === true ? Number(v.n_seeds) : 1,
    params: toSubmitObject(modeSchemas[v.mode ?? "time"], v.params),
  });
  // Debounced as text: a new object each render would never settle.
  const planText = useDebouncedValue(JSON.stringify(request(values)), PLAN_DEBOUNCE_MS);
  const planBody = JSON.parse(planText) as TrainRequest;
  const plan = useQuery({
    queryKey: [...queryKeys.runs(experimentId), "plan", planText],
    queryFn: () => api.experiments.planRun(experimentId, planBody),
    enabled: planBody.dataset_ids.length > 0,
    placeholderData: keepPreviousData,
    retry: false,
    meta: { silent: true },
  });

  function setDatasets(ids: string[], checked: boolean) {
    const current = form.getValues("dataset_ids");
    const next = checked
      ? [...new Set([...current, ...ids])]
      : current.filter((id) => !ids.includes(id));
    form.setValue("dataset_ids", next, { shouldValidate: form.formState.isSubmitted });
  }

  function changeMode(next: Mode) {
    form.clearErrors("mode");
    form.setValue("mode", next);
    if (!nameEdited.current) {
      form.setValue("name", nextRunName(next, runNames));
      form.clearErrors("name");
    }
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
        const known =
          field === "name" ||
          field === "n_seeds" ||
          field === "target" ||
          field === "dataset_ids" ||
          field === "mode" ||
          (field?.startsWith("params.") && modeProps.some(([k]) => `params.${k}` === field));
        if (known) {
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
    toast.error(errorMessage(err, "Could not queue the models"));
  }

  const mutation = useMutation({
    mutationFn: (v: FormValues) =>
      api.experiments.createRun(experimentId, { ...request(v), name: v.name.trim() }),
    onSuccess: async (run) => {
      const fresh = run.progress.total - run.reused;
      const reused = run.reused ? `, reused ${run.reused}` : "";
      toast.success(`Queued ${plural(fresh, "model")}${reused}`);
      setPanel({ kind: "run", id: run.id });
      await refresh();
    },
    onError: showServerErrors,
  });

  const planned = plan.data && picked.length > 0 && !plan.isError ? plan.data : null;

  return (
    <Form {...form}>
      <form
        onSubmit={form.handleSubmit((v) => mutation.mutate(v))}
        noValidate
        className="flex min-h-0 flex-1 flex-col"
        data-testid="train-form"
      >
        <PanelBody>
          <FormField
            control={form.control}
            name="dataset_ids"
            rules={{ validate: (ids) => ids.length > 0 || "Pick at least one dataset" }}
            render={() => (
              <FormItem className="gap-0 border-b border-zinc-200 px-5 py-5">
                <fieldset>
                  <legend className="mb-3 text-[15px] font-semibold">Datasets</legend>
                  <ul className="grid gap-1" role="list" data-testid="train-datasets">
                    {treeRows(datasets).map(({ dataset: d, depth }) => (
                      <Option
                        key={d.id}
                        id={`train-dataset-${d.id}`}
                        checked={picked.includes(d.id)}
                        onCheckedChange={(checked) => setDatasets([d.id], checked)}
                        end={plural(d.summary.models, "model")}
                      >
                        <span className="font-medium" style={{ paddingLeft: depth * 16 }}>
                          {d.name}
                        </span>
                        <span className="text-[13px] text-zinc-500">{sizeLine(d.summary)}</span>
                      </Option>
                    ))}
                  </ul>
                </fieldset>
                {comparisons.length > 0 && (
                  <fieldset className="mt-4">
                    <legend className="mb-2 text-[13px] font-semibold text-zinc-500">
                      Or pick comparisons (adds both datasets)
                    </legend>
                    <ul className="grid gap-1" role="list" data-testid="train-comparisons">
                      {comparisons.map((c) => {
                        const ids = [c.dataset_a_id, c.dataset_b_id];
                        const n = ids.filter((id) => picked.includes(id)).length;
                        return (
                          <Option
                            key={c.id}
                            id={`train-comparison-${c.id}`}
                            checked={n === 2 ? true : n === 1 ? "indeterminate" : false}
                            onCheckedChange={(checked) => setDatasets(ids, checked)}
                            end="A + B"
                          >
                            <span className="font-medium">{c.name}</span>
                          </Option>
                        );
                      })}
                    </ul>
                  </fieldset>
                )}
                <FormMessage className="mt-2 text-xs" />
              </FormItem>
            )}
          />

          <FormSection title="Basics">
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
              <FormField
                control={form.control}
                name="n_seeds"
                rules={{ validate: (v) => validateSeeds(v, 1) }}
                render={({ field }) => (
                  <FormItem className="content-start gap-1.5">
                    <FormLabel>Seeds</FormLabel>
                    <FormControl>
                      <Input
                        type="number"
                        inputMode="numeric"
                        min={1}
                        max={SEEDS_MAX}
                        className="font-mono text-xs"
                        {...field}
                      />
                    </FormControl>
                    <FormDescription className="text-xs">
                      One model per seed, from the config&apos;s seed up. Analyses need 2 or
                      more to measure seed noise.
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
                    <FormLabel>Train on</FormLabel>
                    <FormControl>
                      <ToggleGroup
                        type="single"
                        variant="outline"
                        size="sm"
                        spacing={0}
                        value={field.value}
                        onValueChange={(v) => v && field.onChange(v as Target)}
                        data-testid="train-target"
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

          <CebraConfigSections
            control={form.control}
            modeSchemas={modeSchemas}
            mode={mode}
            onModeChange={changeMode}
            className="border-b-0"
          />
        </PanelBody>

        <PanelFooter>
          <p className="text-[13px] text-zinc-600" aria-live="polite" data-testid="train-plan">
            {!picked.length
              ? "Pick datasets to train"
              : planned
                ? `Trains ${plural(planned.new, "new model")} · reuses ${planned.reused}`
                : plan.isError
                  ? errorMessage(plan.error, "Cannot count the models")
                  : "Counting models…"}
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
