"use client";

import { Pencil, Plus } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { DeleteMenu } from "@/components/delete-menu";
import { ErrorState } from "@/components/error-state";
import { useActivePanel } from "@/components/panel";
import { SectionHeading } from "@/components/section-heading";
import { api, type Comparison, type Dataset, type ModelSummary } from "@/lib/api";
import { sizeLine } from "@/lib/datasets";
import { byComparison, statusCounts } from "@/lib/models";
import { setPanel } from "@/lib/panel";
import { useComparisons, useExperimentData, useModels, useRefreshExperiment } from "@/lib/queries";
import { cn } from "@/lib/utils";

const CARD = "rounded-lg border border-zinc-200 bg-white";

/** Section 2 of the experiment page: one row per pair of datasets, A vs B. */
export function ComparisonsSection({ experimentId }: { experimentId: string }) {
  const panel = useActivePanel();
  const comparisons = useComparisons(experimentId);
  const data = useExperimentData(experimentId);
  const models = useModels(experimentId);
  const failed = [comparisons, data, models].find((q) => q.isError);
  const enoughData = (data.data?.datasets.length ?? 0) >= 2;
  const open = panel?.kind === "comparison" ? panel.id : null;
  const newComparison = () => setPanel({ kind: "new-comparison" });

  return (
    <section aria-labelledby="comparisons-heading" className="mb-8">
      <SectionHeading
        n={2}
        id="comparisons-heading"
        action={
          !!comparisons.data?.length && (
            <Button variant="outline" onClick={newComparison}>
              <Plus aria-hidden />
              New comparison
            </Button>
          )
        }
      >
        Comparisons
      </SectionHeading>
      <div className={CARD}>
        {failed ? (
          <ErrorState
            title="Could not load the comparisons"
            error={failed.error}
            onRetry={() => void failed.refetch()}
            retrying={failed.isFetching}
          />
        ) : !comparisons.data || !data.data || !models.data ? (
          <div className="grid gap-3 px-5 py-4" aria-busy="true" aria-label="Loading">
            <Skeleton className="h-6 w-64" />
            <Skeleton className="h-5 w-1/2" />
          </div>
        ) : comparisons.data.length === 0 ? (
          <div className="px-5 py-8 text-center">
            <p className="mx-auto max-w-prose text-zinc-500">
              A comparison is dataset A vs dataset B. A split can create one as it saves.
            </p>
            {enoughData && (
              <Button className="mt-3" variant="outline" onClick={newComparison}>
                <Plus aria-hidden />
                New comparison
              </Button>
            )}
          </div>
        ) : (
          <ul role="list" data-testid="comparisons">
            {byComparison(models.data, comparisons.data).map(({ comparison, A, B }) => (
              <ComparisonRow
                key={comparison.id}
                experimentId={experimentId}
                comparison={comparison}
                datasets={data.data.datasets}
                models={{ A, B }}
                active={comparison.id === open}
              />
            ))}
          </ul>
        )}
      </div>
    </section>
  );
}

function ComparisonRow({
  experimentId,
  comparison: c,
  datasets,
  models,
  active,
}: {
  experimentId: string;
  comparison: Comparison;
  datasets: Dataset[];
  models: { A: ModelSummary[]; B: ModelSummary[] };
  active: boolean;
}) {
  const refresh = useRefreshExperiment(experimentId);
  const side = {
    A: datasets.find((d) => d.id === c.dataset_a_id),
    B: datasets.find((d) => d.id === c.dataset_b_id),
  };
  return (
    <li
      className={cn("border-b border-zinc-200 last:border-b-0", active && "bg-blue-50")}
      data-testid="comparison-row"
      data-comparison={c.name}
    >
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 py-2.5 pr-3 pl-5">
        <h3 className="min-w-0 truncate font-semibold">{c.name}</h3>
        <span className="text-zinc-600" data-testid="comparison-pair">
          {side.A?.name} <span className="text-zinc-400">vs</span> {side.B?.name}
        </span>
        <div className="ml-auto flex items-center gap-1">
          <Button
            variant="outline"
            size="sm"
            onClick={() => setPanel({ kind: "comparison", id: c.id })}
          >
            <Pencil aria-hidden />
            Edit
          </Button>
          <DeleteMenu
            name={c.name}
            title="Delete comparison"
            description={<>Delete {c.name}? Its datasets and models stay.</>}
            remove={() => api.experiments.deleteComparison(experimentId, c.id)}
            onDeleted={() => {
              if (active) setPanel(null);
              return refresh();
            }}
          />
        </div>
      </div>
      <div className="grid gap-x-6 gap-y-2 px-5 pb-3 sm:grid-cols-2">
        {(["A", "B"] as const).map((g) => (
          <div key={g} className="text-[13px]" data-testid={`group-${g}`}>
            <span className="mr-1.5 font-semibold">{g}</span>
            <span className="text-zinc-600">{side[g] && sizeLine(side[g].summary)}</span>
            <p className="text-zinc-500" data-testid="group-models">
              {statusCounts(models[g])}
            </p>
          </div>
        ))}
      </div>
    </li>
  );
}
