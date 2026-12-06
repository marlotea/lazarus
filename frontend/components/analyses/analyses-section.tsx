"use client";

import { Plus } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { DeleteMenu } from "@/components/delete-menu";
import { ErrorState } from "@/components/error-state";
import { StatusBadge } from "@/components/models/status-badge";
import { useActivePanel } from "@/components/panel";
import { SectionHeading } from "@/components/section-heading";
import { api, type Analysis } from "@/lib/api";
import { comparable, headlineShort, statusText } from "@/lib/analyses";
import { formatDateTime } from "@/lib/format";
import { setPanel } from "@/lib/panel";
import { useAnalyses, useModels, useRefreshExperiment } from "@/lib/queries";
import { cn } from "@/lib/utils";

const CARD = "rounded-lg border border-zinc-200 bg-white";

/** Section 4 of the experiment page: comparisons of trained models, newest first. */
export function AnalysesSection({ experimentId }: { experimentId: string }) {
  const panel = useActivePanel();
  const analyses = useAnalyses(experimentId);
  const models = useModels(experimentId);
  const failed = [analyses, models].find((q) => q.isError);
  const open = panel?.kind === "analysis" ? panel.id : null;
  const canAnalyse = !!models.data?.some(comparable);
  const newAnalysis = () => setPanel({ kind: "new-analysis" });

  return (
    <section aria-labelledby="analyses-heading">
      <SectionHeading
        n={4}
        id="analyses-heading"
        action={
          !!analyses.data?.length && (
            <Button variant="outline" onClick={newAnalysis}>
              <Plus aria-hidden />
              New analysis
            </Button>
          )
        }
      >
        Analyses
      </SectionHeading>
      <div className={CARD}>
        {failed ? (
          <ErrorState
            title="Could not load the analyses"
            error={failed.error}
            onRetry={() => void failed.refetch()}
            retrying={failed.isFetching}
          />
        ) : !analyses.data || !models.data ? (
          <div className="grid gap-3 px-5 py-4" aria-busy="true" aria-label="Loading">
            <Skeleton className="h-6 w-64" />
            <Skeleton className="h-5 w-1/2" />
          </div>
        ) : analyses.data.length === 0 ? (
          <div className="px-5 py-8 text-center">
            <p className="mx-auto max-w-prose text-zinc-500">
              An analysis compares trained models: how far apart the embeddings of A and B are,
              against how far seeds of the same data land.{" "}
              {!canAnalyse && "Train some models first, several seeds per dataset."}
            </p>
            {canAnalyse && (
              <Button className="mt-3" variant="outline" onClick={newAnalysis}>
                <Plus aria-hidden />
                New analysis
              </Button>
            )}
          </div>
        ) : (
          <ul role="list" data-testid="analyses">
            {analyses.data.map((a) => (
              <AnalysisRow
                key={a.id}
                experimentId={experimentId}
                analysis={a}
                active={a.id === open}
              />
            ))}
          </ul>
        )}
      </div>
    </section>
  );
}

/** `3.10× · p = 0.008`, or what a pending analysis is doing. */
function AnalysisSummary({ analysis: a }: { analysis: Analysis }) {
  if (a.headline) return <span className="font-mono text-xs">{headlineShort(a.headline)}</span>;
  if (a.status === "failed") return null;
  return <span className="text-xs text-zinc-500">{statusText(a.status)}</span>;
}

const count = (a: Analysis, side: "A" | "B") => a.models.filter((m) => m.side === side).length;

function AnalysisRow({
  experimentId,
  analysis: a,
  active,
}: {
  experimentId: string;
  analysis: Analysis;
  active: boolean;
}) {
  const refresh = useRefreshExperiment(experimentId);
  return (
    <li
      className={cn("border-b border-zinc-200 last:border-b-0", active && "bg-blue-50")}
      data-testid="analysis-row"
      data-analysis={a.name}
    >
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 py-2.5 pr-3 pl-5">
        <button
          type="button"
          onClick={() => setPanel({ kind: "analysis", id: a.id })}
          className="min-w-0 truncate rounded-sm font-mono font-semibold outline-none hover:underline focus-visible:ring-3 focus-visible:ring-ring/50"
        >
          {a.name}
        </button>
        <span className="min-w-0 truncate text-zinc-600">
          {a.label_a} <span className="text-zinc-400">vs</span> {a.label_b}
        </span>
        <div className="ml-auto flex items-center gap-2">
          <AnalysisSummary analysis={a} />
          <StatusBadge status={a.status} />
          <DeleteMenu
            name={a.name}
            title="Delete analysis"
            description={<>Delete {a.name}? Its models stay.</>}
            remove={() => api.experiments.deleteAnalysis(experimentId, a.id)}
            onDeleted={() => {
              if (active) setPanel(null);
              return refresh();
            }}
          />
        </div>
      </div>
      <p className="flex flex-wrap gap-x-2 px-5 pb-2.5 text-xs text-zinc-500">
        <span>
          {count(a, "A")} A + {count(a, "B")} B models · {formatDateTime(a.created_at)}
        </span>
        {a.warnings.length > 0 && (
          <span className="text-amber-700" data-testid="analysis-warning-tag">
            {a.warnings.length === 1 ? "1 warning" : `${a.warnings.length} warnings`}
          </span>
        )}
      </p>
    </li>
  );
}
