"use client";

import { CornerDownRight, Pencil, Plus } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { DeleteMenu } from "@/components/delete-menu";
import { ErrorState } from "@/components/error-state";
import { useActivePanel } from "@/components/panel";
import { SectionHeading } from "@/components/section-heading";
import { api, type Dataset, type ExperimentData } from "@/lib/api";
import { countBelow, sizeLine, treeRows } from "@/lib/datasets";
import { describeOp, opLabel, splitBase } from "@/lib/ops";
import { setPanel } from "@/lib/panel";
import { useExperimentData, useRefreshExperiment } from "@/lib/queries";
import { binningSummary } from "@/lib/schema-form";
import { cn } from "@/lib/utils";

const CARD = "rounded-lg border border-zinc-200 bg-white";

/** Section 1 of the experiment page: the pool, then the dataset tree under it. */
export function DataSection({ experimentId }: { experimentId: string }) {
  const { data, isPending, isError, error, refetch, isFetching } = useExperimentData(experimentId);

  return (
    <section aria-labelledby="data-heading" className="mb-8">
      <SectionHeading
        n={1}
        id="data-heading"
        action={
          !!data?.pool.sources.length && (
            <Button variant="outline" onClick={() => setPanel({ kind: "new-dataset" })}>
              <Plus aria-hidden />
              New dataset
            </Button>
          )
        }
      >
        Data
      </SectionHeading>
      <div className={CARD} data-testid="data-card">
        {isPending ? (
          <div className="grid gap-3 px-5 py-4" aria-busy="true" aria-label="Loading">
            <Skeleton className="h-6 w-64" />
            <Skeleton className="h-5 w-1/2" />
            <Skeleton className="h-5 w-1/3" />
          </div>
        ) : isError ? (
          <ErrorState
            title="Could not load the data"
            error={error}
            onRetry={() => void refetch()}
            retrying={isFetching}
          />
        ) : (
          <Tree experimentId={experimentId} data={data} />
        )}
      </div>
    </section>
  );
}

function Tree({ experimentId, data }: { experimentId: string; data: ExperimentData }) {
  const panel = useActivePanel();
  const { pool, datasets } = data;
  const open = panel?.kind === "dataset" ? panel.id : null;
  const openGroup = datasets.find((d) => d.id === open)?.split_id;

  return (
    <>
      <div
        className={cn(
          "flex flex-wrap items-center gap-x-3 gap-y-1 py-3 pr-3 pl-5",
          panel?.kind === "pool" && "bg-blue-50",
        )}
        data-testid="pool"
      >
        <div className="grid min-w-0 gap-0.5">
          <span className="font-semibold">Pool</span>
          <span className="text-[13px] text-zinc-600" data-testid="pool-size">
            {pool.sources.length ? sizeLine(pool.summary) : "No sessions yet"}
          </span>
          <span className="font-mono text-xs text-zinc-500">{binningSummary(pool.binning)}</span>
        </div>
        <Button
          className="ml-auto"
          variant={pool.sources.length ? "outline" : "default"}
          size="sm"
          onClick={() => setPanel({ kind: "pool" })}
        >
          <Pencil aria-hidden />
          Edit pool
        </Button>
      </div>

      {!pool.sources.length ? (
        <p className="border-t border-zinc-200 px-5 py-6 text-center text-zinc-500">
          The pool holds every session and region the experiment uses. Datasets cut it down and
          split it into A and B.
        </p>
      ) : !datasets.length ? (
        <div className="border-t border-zinc-200 px-5 py-6 text-center">
          <p className="text-zinc-500">No datasets yet. A dataset is a subset or a split.</p>
          <Button className="mt-3" onClick={() => setPanel({ kind: "new-dataset" })}>
            <Plus aria-hidden />
            New dataset
          </Button>
        </div>
      ) : (
        <ul role="list" className="border-t border-zinc-200" data-testid="dataset-tree">
          {treeRows(datasets).map(({ dataset, depth }) => (
            <DatasetRow
              key={dataset.id}
              experimentId={experimentId}
              dataset={dataset}
              depth={depth}
              below={countBelow(datasets, dataset)}
              active={dataset.id === open || (!!openGroup && dataset.split_id === openGroup)}
            />
          ))}
        </ul>
      )}
    </>
  );
}

function DatasetRow({
  experimentId,
  dataset: d,
  depth,
  below,
  active,
}: {
  experimentId: string;
  dataset: Dataset;
  depth: number;
  below: number;
  active: boolean;
}) {
  const refresh = useRefreshExperiment(experimentId);
  const name = d.split_id ? splitBase(d.name) : d.name;
  return (
    <li
      className={cn(
        "flex flex-wrap items-center gap-x-3 gap-y-1 border-b border-zinc-100 py-2 pr-3",
        "last:border-b-0",
        active && "bg-blue-50",
      )}
      style={{ paddingLeft: 20 + depth * 20 }}
      data-testid="dataset-row"
      data-dataset={d.name}
    >
      <CornerDownRight className="size-3.5 shrink-0 text-zinc-400" aria-hidden />
      <button
        type="button"
        className="min-w-0 truncate rounded-sm text-left font-medium outline-none hover:underline focus-visible:ring-3 focus-visible:ring-ring/50"
        onClick={() => setPanel({ kind: "dataset", id: d.id })}
        aria-label={`Edit ${d.name}`}
      >
        {d.name}
      </button>
      <span
        className="inline-flex h-6 max-w-full items-center truncate rounded-full border border-zinc-200 bg-zinc-50 px-2.5 text-xs text-zinc-700"
        data-testid="op-chip"
        title={describeOp(d.op)}
      >
        {opLabel(d.op)} · {describeOp(d.op)}
      </span>
      <span className="text-[13px] text-zinc-500" data-testid="dataset-size">
        {sizeLine(d.summary)}
      </span>
      <div className="ml-auto flex items-center gap-1">
        <Button
          variant="ghost"
          size="icon-sm"
          aria-label={`New dataset under ${d.name}`}
          title="New dataset under this one"
          onClick={() => setPanel({ kind: "new-dataset", parentId: d.id })}
        >
          <Plus aria-hidden />
        </Button>
        <DeleteMenu
          name={d.name}
          title="Delete dataset"
          description={
            <>
              Delete {d.split_id ? `both halves of ${name}` : d.name}
              {below > 0 && ` and the ${below === 1 ? "dataset" : `${below} datasets`} under it`}?
              Models already trained stay, and their runs still list them.
            </>
          }
          remove={() => api.experiments.deleteDataset(experimentId, d.id)}
          onDeleted={() => {
            if (active) setPanel(null);
            return refresh();
          }}
        />
      </div>
    </li>
  );
}
