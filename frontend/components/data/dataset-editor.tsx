"use client";

import { useId, useMemo, useState } from "react";
import { keepPreviousData, useMutation, useQuery } from "@tanstack/react-query";
import { Loader2 } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { OpForm } from "@/components/data/op-forms";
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
  type Dataset,
  type DatasetDraft,
  type DatasetPreview,
  type ExperimentData,
  type Operation,
} from "@/lib/api";
import { joinLine, nextName, sizeLine, splitGroup, subtree, treeRows } from "@/lib/datasets";
import { plural } from "@/lib/format";
import { sourceLabel } from "@/lib/models";
import { OPS, OP_KINDS, opKind, opParts, opProblem, splitBase, type OpKind } from "@/lib/ops";
import { setPanel } from "@/lib/panel";
import { useComparisons, useExperimentData, useRefreshExperiment } from "@/lib/queries";
import { errorDetails, fieldFromLoc } from "@/lib/schema-form";
import { useDebouncedValue } from "@/lib/use-debounced-value";

const NAME_MAX = 96;
const POOL = "__pool__";
const PREVIEW_DEBOUNCE_MS = 300;
const PREVIEW_ROWS = 30;
const DUPLICATE_NAME = "Name already used by a dataset of this experiment";

/** Side panel to create a dataset (under `parentId`, or the pool), or edit `datasetId`. A
 *  split's two outputs are edited together. */
export function DatasetEditor({
  experimentId,
  datasetId,
  parentId,
}: {
  experimentId: string;
  datasetId?: string;
  parentId?: string;
}) {
  const data = useExperimentData(experimentId);
  const comparisons = useComparisons(experimentId);
  if (data.isError || comparisons.isError) {
    return <PanelError title="Could not load the datasets" queries={[data, comparisons]} />;
  }
  if (!data.data || !comparisons.data) return <PanelLoading />;
  const dataset = data.data.datasets.find((d) => d.id === datasetId);
  if (datasetId && !dataset) {
    return <PanelMessage title="Dataset not found">It may have been deleted.</PanelMessage>;
  }
  const parent = data.data.datasets.some((d) => d.id === parentId) ? parentId : undefined;
  return (
    <EditorForm
      experimentId={experimentId}
      data={data.data}
      dataset={dataset}
      parentId={parent}
      comparisonNames={comparisons.data.map((c) => c.name)}
    />
  );
}

function EditorForm({
  experimentId,
  data,
  dataset,
  parentId,
  comparisonNames,
}: {
  experimentId: string;
  data: ExperimentData;
  dataset?: Dataset;
  parentId?: string;
  comparisonNames: string[];
}) {
  const refresh = useRefreshExperiment(experimentId);
  const nameId = useId();
  const parentLabelId = useId();
  const kindLabelId = useId();
  const { pool, datasets } = data;
  const group = useMemo(() => (dataset ? splitGroup(datasets, dataset) : []), [datasets, dataset]);
  const otherNames = datasets.filter((d) => !group.includes(d)).map((d) => d.name);

  const [name, setName] = useState(() => {
    if (!dataset) return nextName("Dataset", otherNames);
    return dataset.split_id ? splitBase(dataset.name) : dataset.name;
  });
  const [nameError, setNameError] = useState<string | null>(null);
  const [parent, setParent] = useState<string | null>(dataset?.parent_id ?? parentId ?? null);
  const [parentError, setParentError] = useState<string | null>(null);
  // Each kind keeps its own draft, so switching kinds and back loses nothing.
  const [drafts, setDrafts] = useState<Partial<Record<OpKind, Operation>>>(() =>
    dataset ? { [opKind(dataset.op)]: dataset.op } : { subset: OPS.subset.initial() },
  );
  const [kind, setKind] = useState<OpKind>(dataset ? opKind(dataset.op) : "subset");
  const [opError, setOpError] = useState<string | null>(null);
  const [withComparison, setWithComparison] = useState(true);

  const op = drafts[kind]!;
  const parts = opParts(op);
  // An edit keeps the number of outputs: a split stays a split.
  const kinds = dataset ? OP_KINDS.filter((k) => OPS[k].parts === opParts(dataset.op)) : OP_KINDS;
  const blocked = subtree(datasets, group.map((d) => d.id));
  const parents = treeRows(datasets).filter((r) => !blocked.has(r.dataset.id));
  const parentSources = parent
    ? (datasets.find((d) => d.id === parent)?.sources ?? [])
    : pool.sources;
  const problem = opProblem(op);

  // Debounced as text: a new object each render would never settle.
  const draftText = useDebouncedValue(
    JSON.stringify({ parent_id: parent, op, dataset_id: dataset?.id ?? null }),
    PREVIEW_DEBOUNCE_MS,
  );
  const draft = JSON.parse(draftText) as DatasetDraft;
  const preview = useQuery({
    queryKey: [...queryKeys.experiment(experimentId), "preview", draftText],
    queryFn: () => api.experiments.previewDataset(experimentId, draft),
    enabled: !opProblem(draft.op),
    placeholderData: keepPreviousData,
    retry: false,
    meta: { silent: true },
  });

  function names(base: string) {
    return parts === 2 ? [`${base} · A`, `${base} · B`] : [base];
  }

  const save = useMutation({
    mutationFn: async () => {
      const body = { name: name.trim(), parent_id: parent, op };
      if (dataset) return api.experiments.updateDataset(experimentId, dataset.id, body);
      const created = await api.experiments.createDataset(experimentId, body);
      const [a, b] = (["A", "B"] as const).map((g) => created.find((d) => d.split_group === g));
      if (a && b && withComparison) {
        const base = body.name;
        await api.experiments.createComparison(experimentId, {
          name: comparisonNames.includes(base) ? nextName(base, comparisonNames) : base,
          dataset_a_id: a.id,
          dataset_b_id: b.id,
        });
      }
      return created;
    },
    onSuccess: async (saved) => {
      toast.success(`Saved ${saved.map((d) => d.name).join(" and ")}`);
      setPanel(null);
      await refresh();
    },
    onError: async (err) => {
      const setters: Record<string, (msg: string) => void> = {
        name: setNameError,
        parent_id: setParentError,
        op: setOpError,
      };
      const details = err instanceof ApiError && err.status < 500 ? errorDetails(err.body) : [];
      for (const d of details) setters[fieldFromLoc(d.loc) ?? ""]?.(d.msg ?? "Invalid value");
      if (!details.length || details.some((d) => !setters[fieldFromLoc(d.loc) ?? ""])) {
        toast.error(errorMessage(err, "Could not save the dataset"));
      }
      // The datasets of a split may be saved even when its comparison was not.
      if (!dataset) await refresh();
    },
  });

  function submit(e: React.FormEvent) {
    e.preventDefault();
    const trimmed = name.trim();
    const problemName = !trimmed
      ? "Name is required"
      : names(trimmed).some((n) => otherNames.includes(n))
        ? DUPLICATE_NAME
        : null;
    setNameError(problemName);
    if (!problemName && !problem) save.mutate();
  }

  return (
    <form
      onSubmit={submit}
      noValidate
      className="flex min-h-0 flex-1 flex-col"
      data-testid="dataset-editor"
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
            aria-describedby={`${nameId}-hint`}
            onChange={(e) => {
              setName(e.target.value);
              setNameError(null);
            }}
          />
          <p id={`${nameId}-hint`} className={nameError ? "text-xs text-red-700" : "text-xs text-zinc-500"}>
            {nameError ??
              (parts === 2 ? `Saves ${names(name.trim() || "…").join(" and ")}` : null)}
          </p>
        </div>

        <div className="grid max-w-sm gap-1.5">
          <Label id={parentLabelId}>Parent</Label>
          <Select
            value={parent ?? POOL}
            onValueChange={(v) => {
              setParent(v === POOL ? null : v);
              setParentError(null);
            }}
          >
            <SelectTrigger aria-labelledby={parentLabelId} aria-invalid={!!parentError}>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={POOL}>Pool</SelectItem>
              {parents.map(({ dataset: d, depth }) => (
                // Indented on the item, not its text, so the trigger shows the bare name.
                <SelectItem key={d.id} value={d.id} style={{ paddingLeft: 8 + (depth + 1) * 12 }}>
                  {d.name}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          {parentError && <p className="text-xs text-red-700">{parentError}</p>}
        </div>

        <div className="grid gap-2">
          <Label id={kindLabelId}>Operation</Label>
          <ToggleGroup
            type="single"
            variant="outline"
            spacing={0}
            value={kind}
            onValueChange={(v) => {
              if (!v) return;
              const next = v as OpKind;
              setDrafts((prev) => (prev[next] ? prev : { ...prev, [next]: OPS[next].initial() }));
              setKind(next);
              setOpError(null);
            }}
            aria-labelledby={kindLabelId}
          >
            {kinds.map((k) => (
              <ToggleGroupItem key={k} value={k} className="px-3">
                {OPS[k].label}
              </ToggleGroupItem>
            ))}
          </ToggleGroup>
          <p className="text-zinc-500">
            {OPS[kind].label}: {OPS[kind].hint}
          </p>
        </div>

        <OpForm
          op={op}
          sources={parentSources}
          onChange={(next) => {
            setDrafts((prev) => ({ ...prev, [kind]: next }));
            setOpError(null);
          }}
        />
        {(opError ?? problem) && (
          <p className="text-xs text-red-700" role="alert" data-testid="op-error">
            {opError ?? problem}
          </p>
        )}

        {!dataset && parts === 2 && (
          <label className="flex items-center gap-2">
            <Checkbox
              checked={withComparison}
              onCheckedChange={(v) => setWithComparison(v === true)}
            />
            Also create the comparison A vs B
          </label>
        )}

        <Preview preview={preview.data} error={preview.error} stale={preview.isPlaceholderData} />
      </PanelBody>

      <PanelFooter>
        <p className="text-[13px] text-zinc-600" aria-live="polite">
          {parts === 2 ? "Saves 2 datasets" : "Saves 1 dataset"}
        </p>
        <div className="flex gap-2">
          <Button type="button" variant="outline" onClick={() => setPanel(null)}>
            Cancel
          </Button>
          <Button type="submit" disabled={save.isPending || !!problem}>
            {save.isPending && <Loader2 className="animate-spin" aria-hidden />}
            Save
          </Button>
        </div>
      </PanelFooter>
    </form>
  );
}

function Preview({
  preview,
  error,
  stale,
}: {
  preview?: DatasetPreview;
  error: unknown;
  stale: boolean;
}) {
  return (
    <section aria-labelledby="dataset-preview" data-testid="dataset-preview">
      <h3 id="dataset-preview" className="mb-2 text-[15px] font-semibold">
        Preview
      </h3>
      {error ? (
        <p className="text-red-700">{errorMessage(error, "Could not preview this dataset")}</p>
      ) : !preview ? (
        <p className="text-zinc-500">Shows what the dataset holds once the operation is valid.</p>
      ) : (
        <div className={stale ? "grid gap-3 opacity-60" : "grid gap-3"}>
          {preview.parts.map((p) => (
            <div
              key={p.split_group ?? "one"}
              className="rounded-md border border-zinc-200"
              data-testid="preview-part"
              data-group={p.split_group ?? undefined}
            >
              <div className="grid gap-0.5 border-b border-zinc-200 px-3 py-2">
                <p>
                  {p.split_group && <span className="mr-2 font-semibold">{p.split_group}</span>}
                  <span className="mr-2">
                    Trains {plural(p.summary.models, "model")}
                  </span>
                  <span className="text-[13px] text-zinc-600">{sizeLine(p.summary)}</span>
                </p>
                {joinLine(p.summary) && (
                  <p className="text-[13px] text-zinc-600" data-testid="join-line">
                    {joinLine(p.summary)}
                  </p>
                )}
              </div>
              <ul className="grid gap-0.5 px-3 py-2" role="list">
                {p.sources.slice(0, PREVIEW_ROWS).map((s) => (
                  <li key={`${s.eid}|${s.region}`} className="flex justify-between gap-3">
                    <span className="truncate">{sourceLabel(s)}</span>
                    <span className="shrink-0 font-mono text-xs text-zinc-500">
                      {s.n_units} units · {s.n_trials} trials
                    </span>
                  </li>
                ))}
                {p.sources.length > PREVIEW_ROWS && (
                  <li className="text-zinc-500">
                    and {plural(p.sources.length - PREVIEW_ROWS, "more source")}
                  </li>
                )}
                {!p.sources.length && <li className="text-zinc-500">No sources.</li>}
              </ul>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}
