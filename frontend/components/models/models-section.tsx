"use client";

import { useState } from "react";
import { AlertTriangle, GitCompareArrows, Plus } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { ErrorState } from "@/components/error-state";
import { ModelList, ModelsTable, type Selection } from "@/components/models/models-table";
import { StatusBadge } from "@/components/models/status-badge";
import { SectionHeading } from "@/components/section-heading";
import { useHealth } from "@/components/worker-status";
import type { Comparison, Dataset, ModelSummary, Run } from "@/lib/api";
import { formatDateTime, plural } from "@/lib/format";
import { comparable } from "@/lib/analyses";
import { MODEL_VIEWS, byComparison, byDataset, byRun, type ModelView } from "@/lib/models";
import { setPanel } from "@/lib/panel";
import { useComparisons, useExperimentData, useModels, useRuns } from "@/lib/queries";
import { modeLabel } from "@/lib/schema-form";
import { isWorkerOnline } from "@/lib/worker";

const CARD = "rounded-lg border border-zinc-200 bg-white";

function TrainButton({ ready }: { ready: boolean }) {
  const label = (
    <>
      <Plus aria-hidden />
      Train models
    </>
  );
  if (ready) return <Button onClick={() => setPanel({ kind: "train" })}>{label}</Button>;
  // A disabled button gets no pointer events, so the tooltip hangs on a focusable wrapper.
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <span tabIndex={0} className="inline-flex rounded-lg" data-testid="train-disabled">
          <Button disabled>{label}</Button>
        </span>
      </TooltipTrigger>
      <TooltipContent>Add a dataset first</TooltipContent>
    </Tooltip>
  );
}

/** Section 3 of the experiment page: every model the experiment's runs asked for, in four
 *  views. Trained models can be ticked and compared in a new analysis. */
export function ModelsSection({ experimentId }: { experimentId: string }) {
  const [view, setView] = useState<ModelView>("flat");
  const [ticked, setTicked] = useState<ReadonlySet<string>>(new Set());
  const models = useModels(experimentId);
  const runs = useRuns(experimentId);
  const data = useExperimentData(experimentId);
  const comparisons = useComparisons(experimentId);
  const health = useHealth();
  const workerOnline =
    !health.isError && isWorkerOnline(health.data?.worker_last_seen, health.dataUpdatedAt);
  const waiting =
    health.isFetched && !workerOnline && !!models.data?.some((m) => m.status === "queued");
  const queries = [models, runs, data, comparisons];
  const failed = queries.find((q) => q.isError);
  // Ticks of models since deleted or no longer comparable drop out.
  const selected = new Set(
    models.data?.filter((m) => comparable(m) && ticked.has(m.id)).map((m) => m.id),
  );
  const selection: Selection = {
    selected,
    toggle: (id) => {
      const next = new Set(selected);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      setTicked(next);
    },
  };

  return (
    <section aria-labelledby="models-heading" className="mb-8">
      <SectionHeading
        n={3}
        id="models-heading"
        action={<TrainButton ready={!!data.data?.datasets.length} />}
      >
        Models
      </SectionHeading>

      {waiting && (
        <div
          role="status"
          className="mb-3 flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 px-4 py-2.5 text-amber-900"
          data-testid="worker-offline-warning"
        >
          <AlertTriangle className="mt-0.5 size-4 shrink-0" aria-hidden />
          <p>
            The worker is not running, so queued models will wait. Start it with{" "}
            <code className="rounded bg-amber-100 px-1 font-mono text-xs">make worker</code>.
          </p>
        </div>
      )}

      <div className="mb-3 flex flex-wrap items-center gap-3">
        <ToggleGroup
          type="single"
          variant="outline"
          size="sm"
          spacing={0}
          value={view}
          onValueChange={(v) => v && setView(v as ModelView)}
          aria-label="Model view"
          data-testid="model-views"
        >
          {MODEL_VIEWS.map((v) => (
            <ToggleGroupItem key={v.value} value={v.value} className="px-3">
              {v.label}
            </ToggleGroupItem>
          ))}
        </ToggleGroup>
        {selected.size > 0 && (
          <div className="ml-auto flex items-center gap-2" data-testid="model-selection">
            <span className="text-[13px] text-zinc-600">
              {plural(selected.size, "model")} ticked
            </span>
            <Button variant="ghost" size="sm" onClick={() => setTicked(new Set())}>
              Clear
            </Button>
            <Button
              size="sm"
              onClick={() => {
                setPanel({ kind: "new-analysis", modelIds: [...selected] });
                setTicked(new Set());
              }}
            >
              <GitCompareArrows aria-hidden />
              Compare
            </Button>
          </div>
        )}
      </div>

      <div className={CARD} data-testid="models-card" data-view={view}>
        {failed ? (
          <ErrorState
            title="Could not load the models"
            error={failed.error}
            onRetry={() => queries.forEach((q) => q.isError && void q.refetch())}
            retrying={queries.some((q) => q.isFetching)}
          />
        ) : !models.data || !runs.data || !data.data || !comparisons.data ? (
          <div className="grid gap-3 px-5 py-4" aria-busy="true" aria-label="Loading models">
            <Skeleton className="h-5 w-full" />
            <Skeleton className="h-5 w-2/3" />
          </div>
        ) : models.data.length === 0 ? (
          <p className="px-5 py-8 text-center text-zinc-500">
            No models yet. Train models picks datasets and one CEBRA config.
          </p>
        ) : (
          <ModelViewBody
            view={view}
            selection={selection}
            models={models.data}
            runs={runs.data}
            datasets={data.data.datasets}
            comparisons={comparisons.data}
          />
        )}
      </div>
    </section>
  );
}

function GroupHeading({ children }: { children: React.ReactNode }) {
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 border-b border-zinc-200 bg-zinc-50 px-5 py-2">
      {children}
    </div>
  );
}

function ModelViewBody({
  view,
  selection,
  models,
  runs,
  datasets,
  comparisons,
}: {
  view: ModelView;
  selection: Selection;
  models: ModelSummary[];
  runs: Run[];
  datasets: Dataset[];
  comparisons: Comparison[];
}) {
  if (view === "flat") return <ModelsTable models={models} selection={selection} />;
  if (view === "dataset") {
    return byDataset(models, datasets).map((g) => (
      <div key={g.id} data-testid="model-group" data-group={g.name}>
        <GroupHeading>
          <h3 className="font-semibold">{g.name}</h3>
          <span className="text-[13px] text-zinc-500">{plural(g.models.length, "model")}</span>
        </GroupHeading>
        <ModelsTable models={g.models} selection={selection} />
      </div>
    ));
  }
  if (view === "comparison") {
    const groups = byComparison(models, comparisons, datasets);
    if (!groups.length) return <p className="px-5 py-8 text-center text-zinc-500">No comparisons yet.</p>;
    const name = (id: string) => datasets.find((d) => d.id === id)?.name;
    return groups.map(({ comparison: c, A, B }) => (
      <div key={c.id} data-testid="model-group" data-group={c.name}>
        <GroupHeading>
          <h3 className="font-semibold">{c.name}</h3>
          <span className="text-[13px] text-zinc-500">
            {name(c.dataset_a_id)} vs {name(c.dataset_b_id)}
          </span>
        </GroupHeading>
        <div className="grid gap-x-6 gap-y-4 px-5 py-3 sm:grid-cols-2">
          {([["A", A, c.dataset_a_id], ["B", B, c.dataset_b_id]] as const).map(([g, list, id]) => (
            <div key={g} data-testid={`side-${g}`}>
              <p className="mb-1.5 text-[13px] text-zinc-500">
                <span className="mr-1.5 font-semibold text-zinc-950">{g}</span>
                {name(id)}
              </p>
              <ModelList models={list} />
            </div>
          ))}
        </div>
      </div>
    ));
  }
  return byRun(models, runs).map(({ run, models: list }) => (
    <div key={run.id} data-testid="model-group" data-group={run.name}>
      <GroupHeading>
        <h3 className="font-mono font-semibold">{run.name}</h3>
        <StatusBadge status={run.status} progress={run.progress} />
        <span className="text-[13px] text-zinc-500">
          {[
            modeLabel(run.mode),
            plural(run.progress.total, "model"),
            `${run.reused} reused`,
            formatDateTime(run.created_at),
          ].join(" · ")}
        </span>
        <Button
          className="ml-auto"
          variant="outline"
          size="sm"
          onClick={() => setPanel({ kind: "run", id: run.id })}
        >
          Details
        </Button>
      </GroupHeading>
      <ModelsTable
        selection={selection}
        models={list.map((x) => x.model)}
        reused={new Set(list.filter((x) => x.reused).map((x) => x.model.id))}
      />
    </div>
  ));
}
