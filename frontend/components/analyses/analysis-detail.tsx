"use client";

import { useQuery } from "@tanstack/react-query";
import { AlertTriangle } from "lucide-react";
import { DistanceMatrix, EmbeddingMap, ProfileChart } from "@/components/analyses/charts";
import {
  Pairs,
  PanelBody,
  PanelError,
  PanelLoading,
  PanelMessage,
  PanelSection,
} from "@/components/panel";
import { StatusBadge } from "@/components/models/status-badge";
import { ApiError, api, queryKeys, type Analysis, type AnalysisDetail } from "@/lib/api";
import {
  cloudLabels,
  formatDistance,
  formatP,
  formatRatio,
  headlineSentence,
  ratioToReference,
  statusText,
} from "@/lib/analyses";
import { formatDateTime, formatDuration } from "@/lib/format";
import { setPanel } from "@/lib/panel";
import { pollWhileActive, useAnalyses, useAnalysisSchema } from "@/lib/queries";
import { paramRows, type JsonSchema } from "@/lib/schema-form";

const notFound = (err: unknown) =>
  err instanceof ApiError && (err.status === 404 || err.status === 422);

/** Side panel with one analysis: its headline, charts, models and settings. */
export function AnalysisDetailPanel({
  experimentId,
  analysisId,
}: {
  experimentId: string;
  analysisId: string;
}) {
  const schema = useAnalysisSchema();
  const analyses = useAnalyses(experimentId);
  const analysis = useQuery({
    queryKey: queryKeys.analysis(experimentId, analysisId),
    queryFn: () => api.experiments.analysis(experimentId, analysisId),
    refetchInterval: (query) => pollWhileActive(query.state.data),
  });
  if (notFound(analysis.error)) {
    return <PanelMessage title="Analysis not found">It may have been deleted.</PanelMessage>;
  }
  const queries = [analysis, schema];
  if (queries.some((q) => q.isError)) {
    return <PanelError title="Could not load the analysis" queries={queries} />;
  }
  if (!analysis.data || !schema.data) return <PanelLoading />;
  const reference = analyses.data?.find((a) => a.id === analysis.data.reference_analysis_id);
  return (
    <PanelBody>
      <AnalysisBody
        a={analysis.data}
        schema={schema.data}
        reference={reference}
        fetchedAt={analysis.dataUpdatedAt}
      />
    </PanelBody>
  );
}

function AnalysisBody({
  a,
  schema,
  reference,
  fetchedAt,
}: {
  a: AnalysisDetail;
  schema: JsonSchema;
  reference?: Analysis;
  fetchedAt: number;
}) {
  const r = a.result;
  const labels = { a: a.label_a, b: a.label_b };
  const end = a.finished_at ? Date.parse(a.finished_at) : fetchedAt;
  const vsReference = ratioToReference(a.headline, reference?.headline);
  const count = (side: "A" | "B") => a.models.filter((m) => m.side === side).length;

  return (
    <div data-testid="analysis-detail" data-status={a.status}>
      <header className="grid gap-1 border-b border-zinc-200 px-5 py-4">
        <h3 className="font-mono text-[15px] font-semibold break-all">{a.name}</h3>
        <p className="text-zinc-600">
          <span className="font-semibold">A</span> {a.label_a}{" "}
          <span className="text-zinc-400">vs</span> <span className="font-semibold">B</span>{" "}
          {a.label_b}
        </p>
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <StatusBadge status={a.status} />
          {(a.status === "queued" || a.status === "running") && (
            <span className="text-zinc-500" data-testid="analysis-stage">
              {statusText(a.status)}
            </span>
          )}
        </div>
      </header>

      {a.warnings.length > 0 && (
        <div
          role="status"
          className="mx-5 mt-4 grid gap-1.5 rounded-lg border border-amber-200 bg-amber-50 px-4 py-2.5 text-[13px] text-amber-900"
          data-testid="analysis-warnings"
        >
          {a.warnings.map((w) => (
            <p key={w} className="flex items-start gap-2">
              <AlertTriangle className="mt-0.5 size-4 shrink-0" aria-hidden />
              {w}
            </p>
          ))}
        </div>
      )}

      {a.headline && (
        <PanelSection title="Result">
          <p className="mb-3 text-[15px] leading-6" data-testid="analysis-headline">
            {headlineSentence(a.headline, labels, { a: count("A"), b: count("B") })}
          </p>
          <div className="mb-3 grid grid-cols-3 gap-2">
            <Stat label="Between ÷ within" value={formatRatio(a.headline.ratio)} />
            <Stat label="Permutation test" value={formatP(a.headline.p_value)} />
            <Stat
              label={reference ? `vs ${reference.name}` : "Reference"}
              value={vsReference === null ? "—" : formatRatio(vsReference)}
            />
          </div>
          {r && (
            <Pairs
              rows={[
                ["Between sides (mean D)", formatDistance(r.between)],
                ["Within A", formatDistance(r.within_a)],
                ["Within B", formatDistance(r.within_b)],
                ["MMD²", formatDistance(r.mmd2)],
                [
                  "Clusters vs sides",
                  r.rand_index === null ? "—" : `adjusted Rand ${r.rand_index.toFixed(2)}`,
                ],
                ["Metric", r.metric],
                ["Points per embedding", [...new Set(r.n_points)].join(", ")],
              ]}
            />
          )}
        </PanelSection>
      )}

      {a.status === "failed" && (
        <PanelSection title="Error">
          <pre
            className="max-h-64 overflow-auto rounded-md border border-red-200 bg-red-50 p-3 font-mono text-xs break-words whitespace-pre-wrap text-red-900"
            data-testid="analysis-error"
          >
            {a.error || "No error message was recorded."}
          </pre>
        </PanelSection>
      )}

      {r && (
        <>
          <PanelSection title="Distances between embeddings">
            <DistanceMatrix result={r} />
          </PanelSection>
          <PanelSection title="Map of the embeddings">
            <EmbeddingMap result={r} labels={labels} />
          </PanelSection>
          <PanelSection title="Distance profiles">
            <ProfileChart result={r} labels={labels} />
          </PanelSection>
          <PanelSection title="Clusters found without the labels">
            <ul className="grid gap-1" role="list" data-testid="analysis-clusters">
              {cloudLabels(r).map((label, i) => (
                <li key={i} className="flex justify-between gap-3">
                  <span>{label}</span>
                  <span className="font-mono text-xs text-zinc-500">
                    {r.clusters[i] < 0 ? "noise" : `cluster ${r.clusters[i]}`}
                  </span>
                </li>
              ))}
            </ul>
          </PanelSection>
          <PanelSection title="Distances as a table">
            <DistanceTable a={a} />
          </PanelSection>
        </>
      )}

      <PanelSection title={`Models · ${count("A")} A + ${count("B")} B`}>
        <ul className="grid gap-1" role="list" data-testid="analysis-models">
          {a.models.map((m) => (
            <li key={m.model_id}>
              <button
                type="button"
                onClick={() => setPanel({ kind: "model", id: m.model_id })}
                className="flex w-full items-center justify-between gap-3 rounded-md px-2 py-1 text-left outline-none hover:bg-zinc-50 focus-visible:ring-3 focus-visible:ring-ring/50"
              >
                <span className="min-w-0 truncate">
                  <span className="font-semibold">{m.side}</span> {m.label}{" "}
                  <span className="text-zinc-500">seed {m.seed}</span>
                </span>
                <StatusBadge status={m.status} />
              </button>
            </li>
          ))}
        </ul>
      </PanelSection>

      <PanelSection title="Comparison settings">
        <Pairs rows={[...paramRows(a.params, schema), ["Metric used", a.metric]]} />
      </PanelSection>

      <PanelSection title="Run">
        <Pairs
          rows={[
            ["Runs on", a.target === "arc" ? "UBC ARC (Sockeye)" : "This computer"],
            ...(a.slurm_job_id ? [["Slurm job", a.slurm_job_id] as [string, string]] : []),
            ["Created", formatDateTime(a.created_at)],
            ["Started", a.started_at ? formatDateTime(a.started_at) : "—"],
            ["Finished", a.finished_at ? formatDateTime(a.finished_at) : "—"],
            ["Duration", a.started_at ? formatDuration(end - Date.parse(a.started_at)) : "—"],
            ["Output folder", a.output_dir ?? "Written once the worker starts the analysis."],
          ]}
        />
      </PanelSection>
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-md border border-zinc-200 px-3 py-2">
      <p className="truncate text-xs text-zinc-500">{label}</p>
      <p className="font-mono text-[15px] font-semibold">{value}</p>
    </div>
  );
}

function DistanceTable({ a }: { a: AnalysisDetail }) {
  const r = a.result!;
  const labels = r.sides.map((s, i) => `${s}${r.seeds[i]}`);
  // Two models of a side can share a seed, so rows and columns key by index.
  return (
    <div className="overflow-x-auto">
      <table className="font-mono text-xs" data-testid="distance-table">
        <thead>
          <tr>
            <th className="px-1.5 py-1" />
            {labels.map((l, i) => (
              <th key={i} scope="col" className="px-1.5 py-1 text-right font-medium text-zinc-500">
                {l}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {r.distances.map((row, i) => (
            <tr key={i}>
              <th scope="row" className="px-1.5 py-1 text-left font-medium text-zinc-500">
                {labels[i]}
              </th>
              {row.map((d, j) => (
                <td key={j} className="px-1.5 py-1 text-right">
                  {i === j ? "·" : formatDistance(d)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
