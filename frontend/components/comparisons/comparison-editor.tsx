"use client";

import { useId, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { Loader2 } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import {
  PanelBody,
  PanelError,
  PanelFooter,
  PanelLoading,
  PanelMessage,
} from "@/components/panel";
import { ApiError, api, errorMessage, type Comparison, type Dataset } from "@/lib/api";
import { nextName, sizeLine, treeRows } from "@/lib/datasets";
import { setPanel } from "@/lib/panel";
import { useComparisons, useExperimentData, useRefreshExperiment } from "@/lib/queries";

const NAME_MAX = 100;
const DUPLICATE_NAME = "Name already used in this experiment";

/** Side panel to create a comparison, or edit `comparisonId`: a name and two datasets. */
export function ComparisonEditor({
  experimentId,
  comparisonId,
}: {
  experimentId: string;
  comparisonId?: string;
}) {
  const comparisons = useComparisons(experimentId);
  const data = useExperimentData(experimentId);
  if (comparisons.isError || data.isError) {
    return <PanelError title="Could not load the comparisons" queries={[comparisons, data]} />;
  }
  if (!comparisons.data || !data.data) return <PanelLoading />;
  const comparison = comparisons.data.find((c) => c.id === comparisonId);
  if (comparisonId && !comparison) {
    return <PanelMessage title="Comparison not found">It may have been deleted.</PanelMessage>;
  }
  return (
    <EditorForm
      experimentId={experimentId}
      comparison={comparison}
      datasets={data.data.datasets}
      otherNames={comparisons.data.filter((c) => c !== comparison).map((c) => c.name)}
    />
  );
}

function EditorForm({
  experimentId,
  comparison,
  datasets,
  otherNames,
}: {
  experimentId: string;
  comparison?: Comparison;
  datasets: Dataset[];
  otherNames: string[];
}) {
  const refresh = useRefreshExperiment(experimentId);
  const nameId = useId();
  const [name, setName] = useState(comparison?.name ?? nextName("Comparison", otherNames));
  const [nameError, setNameError] = useState<string | null>(null);
  const [picked, setPicked] = useState({
    A: comparison?.dataset_a_id ?? "",
    B: comparison?.dataset_b_id ?? "",
  });
  const missing =
    (!picked.A && "pick dataset A") ||
    (!picked.B && "pick dataset B") ||
    (picked.A === picked.B && "A and B must differ");

  const save = useMutation({
    mutationFn: () => {
      const body = { name: name.trim(), dataset_a_id: picked.A, dataset_b_id: picked.B };
      return comparison
        ? api.experiments.updateComparison(experimentId, comparison.id, body)
        : api.experiments.createComparison(experimentId, body);
    },
    onSuccess: async (saved) => {
      toast.success(`Saved ${saved.name}`);
      setPanel(null);
      await refresh();
    },
    onError: (err) => {
      if (err instanceof ApiError && err.status === 409) setNameError(DUPLICATE_NAME);
      else toast.error(errorMessage(err, "Could not save the comparison"));
    },
  });

  function submit(e: React.FormEvent) {
    e.preventDefault();
    const trimmed = name.trim();
    const problem = !trimmed
      ? "Name is required"
      : otherNames.includes(trimmed)
        ? DUPLICATE_NAME
        : null;
    setNameError(problem);
    if (!problem && !missing) save.mutate();
  }

  return (
    <form
      onSubmit={submit}
      noValidate
      className="flex min-h-0 flex-1 flex-col"
      data-testid="comparison-editor"
    >
      <PanelBody className="grid content-start gap-5 px-5 py-5">
        <div className="grid max-w-sm gap-1.5">
          <Label htmlFor={nameId}>Name</Label>
          <Input
            id={nameId}
            value={name}
            maxLength={NAME_MAX}
            autoComplete="off"
            aria-invalid={!!nameError}
            onChange={(e) => {
              setName(e.target.value);
              setNameError(null);
            }}
          />
          {nameError && <p className="text-xs text-red-700">{nameError}</p>}
        </div>
        {(["A", "B"] as const).map((g) => (
          <DatasetPicker
            key={g}
            group={g}
            datasets={datasets}
            value={picked[g]}
            onChange={(id) => setPicked((prev) => ({ ...prev, [g]: id }))}
          />
        ))}
      </PanelBody>
      <PanelFooter>
        <p className="text-[13px] text-zinc-600" aria-live="polite">
          {missing ? <span className="text-zinc-500">{missing}</span> : "Dataset A vs dataset B"}
        </p>
        <div className="flex gap-2">
          <Button type="button" variant="outline" onClick={() => setPanel(null)}>
            Cancel
          </Button>
          <Button type="submit" disabled={save.isPending || !!missing}>
            {save.isPending && <Loader2 className="animate-spin" aria-hidden />}
            Save
          </Button>
        </div>
      </PanelFooter>
    </form>
  );
}

function DatasetPicker({
  group,
  datasets,
  value,
  onChange,
}: {
  group: "A" | "B";
  datasets: Dataset[];
  value: string;
  onChange: (id: string) => void;
}) {
  const labelId = useId();
  const chosen = datasets.find((d) => d.id === value);
  return (
    <div className="grid max-w-sm gap-1.5">
      <Label id={labelId}>Dataset {group}</Label>
      <Select value={value} onValueChange={onChange}>
        <SelectTrigger aria-labelledby={labelId} data-testid={`dataset-${group}`}>
          <SelectValue placeholder="Pick a dataset" />
        </SelectTrigger>
        <SelectContent>
          {treeRows(datasets).map(({ dataset: d, depth }) => (
            <SelectItem key={d.id} value={d.id} style={{ paddingLeft: 8 + depth * 12 }}>
              {d.name}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
      {chosen && <p className="text-xs text-zinc-500">{sizeLine(chosen.summary)}</p>}
    </div>
  );
}
