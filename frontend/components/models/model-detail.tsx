"use client";

import { useQuery } from "@tanstack/react-query";
import { GitCompareArrows } from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  Pairs,
  PanelBody,
  PanelError,
  PanelLoading,
  PanelMessage,
  PanelSection,
} from "@/components/panel";
import { ReusedTag } from "@/components/models/models-table";
import { StatusBadge } from "@/components/models/status-badge";
import { ApiError, api, modeSchemas, queryKeys, type CebraSchema, type ModelDetail } from "@/lib/api";
import { comparable } from "@/lib/analyses";
import { formatDateTime, formatDuration } from "@/lib/format";
import { formatLoss, modelLabel, sourceLabel } from "@/lib/models";
import { mergeLabel } from "@/lib/ops";
import { setPanel } from "@/lib/panel";
import { pollWhileActive, useCebraSchema } from "@/lib/queries";
import { binningSummary, modeLabel, paramRows } from "@/lib/schema-form";

const notFound = (err: unknown) =>
  err instanceof ApiError && (err.status === 404 || err.status === 422);

/** An output row names its source: a merged model has one row per source. */
function outputLabel(m: ModelDetail, o: ModelDetail["outputs"][number]): string {
  const source = m.sources.find((s) => s.eid === o.eid && s.region === o.region);
  return source ? sourceLabel(source) : o.region;
}

/** Side panel with one model: its frozen dataset, its config, what training wrote. */
export function ModelDetailPanel({
  experimentId,
  modelId,
}: {
  experimentId: string;
  modelId: string;
}) {
  const schema = useCebraSchema();
  const model = useQuery({
    queryKey: queryKeys.model(experimentId, modelId),
    queryFn: () => api.experiments.model(experimentId, modelId),
    refetchInterval: (query) => pollWhileActive(query.state.data),
  });
  if (notFound(model.error)) {
    return (
      <PanelMessage title="Model not found">It may belong to another experiment.</PanelMessage>
    );
  }
  if (model.isError || schema.isError) {
    return <PanelError title="Could not load the model" queries={[model, schema]} />;
  }
  if (!model.data || !schema.data) return <PanelLoading />;
  return (
    <PanelBody>
      <ModelBody model={model.data} schema={schema.data} fetchedAt={model.dataUpdatedAt} />
    </PanelBody>
  );
}

function ModelBody({
  model: m,
  schema,
  fetchedAt,
}: {
  model: ModelDetail;
  schema: CebraSchema;
  fetchedAt: number;
}) {
  // While training, the duration so far, as of the latest poll.
  const end = m.finished_at ? Date.parse(m.finished_at) : fetchedAt;
  return (
    <div data-testid="model-detail" data-status={m.status}>
      <header className="grid gap-1 border-b border-zinc-200 px-5 py-4">
        <h3 className="text-[15px] font-semibold break-words">{modelLabel(m)}</h3>
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <StatusBadge status={m.status} />
          <span className="text-zinc-500">{modeLabel(m.mode)}</span>
          <span className="font-mono text-xs text-zinc-500" title={m.key}>
            key {m.key.slice(0, 12)}
          </span>
          {comparable(m) && (
            <Button
              className="ml-auto"
              variant="outline"
              size="sm"
              onClick={() => setPanel({ kind: "new-analysis", modelIds: [m.id] })}
            >
              <GitCompareArrows aria-hidden />
              Compare
            </Button>
          )}
        </div>
      </header>

      {m.status === "failed" && (
        <PanelSection title="Error">
          <pre
            className="max-h-64 overflow-auto rounded-md border border-red-200 bg-red-50 p-3 font-mono text-xs break-words whitespace-pre-wrap text-red-900"
            data-testid="model-error"
          >
            {m.error || "No error message was recorded."}
          </pre>
        </PanelSection>
      )}

      <PanelSection title="Dataset snapshot">
        <ul className="mb-3 grid gap-1" role="list" data-testid="model-sources">
          {m.sources.map((s) => (
            <li key={`${s.eid}|${s.region}`} className="flex justify-between gap-3">
              <span className="truncate">{sourceLabel(s)}</span>
              <span className="shrink-0 font-mono text-xs text-zinc-500">
                {s.n_units} units · {s.n_trials} trials
              </span>
            </li>
          ))}
        </ul>
        <Pairs
          rows={[
            ["Merge", mergeLabel(m.merge)],
            ["Binning", binningSummary({ ...m.window, bin_size_ms: m.bin_size_ms })],
          ]}
        />
      </PanelSection>

      <PanelSection title="Used by">
        <ul className="grid gap-1" role="list" data-testid="model-uses">
          {m.uses.map((u, i) => (
            <li key={`${u.run_id}|${u.dataset_id}|${i}`} className="flex flex-wrap items-center gap-x-2">
              <button
                type="button"
                className="font-mono text-xs underline-offset-2 hover:underline"
                onClick={() => setPanel({ kind: "run", id: u.run_id })}
              >
                {u.run_name}
              </button>
              <span className="text-zinc-500">{u.dataset_name ?? "Deleted dataset"}</span>
              {u.reused && <ReusedTag />}
            </li>
          ))}
        </ul>
      </PanelSection>

      <PanelSection title="Config">
        <Pairs rows={paramRows(m.params, modeSchemas(schema)[m.mode])} />
      </PanelSection>

      <PanelSection title="Training">
        <Pairs
          rows={[
            ["Trains on", m.target === "arc" ? "UBC ARC (Sockeye)" : "This computer"],
            ...(m.slurm_job_id ? [["Slurm job", m.slurm_job_id] as [string, string]] : []),
            ["Created", formatDateTime(m.created_at)],
            ["Started", m.started_at ? formatDateTime(m.started_at) : "—"],
            ["Finished", m.finished_at ? formatDateTime(m.finished_at) : "—"],
            ["Duration", m.started_at ? formatDuration(end - Date.parse(m.started_at)) : "—"],
            ["Final loss", formatLoss(m.final_loss)],
            ["Model file", m.model_path ?? "—"],
            ["Output folder", m.output_dir ?? "Written once the worker starts the model."],
          ]}
        />
      </PanelSection>

      <PanelSection title="Outputs">
        {m.outputs.length ? (
          <ul className="grid gap-2" role="list" data-testid="model-outputs">
            {m.outputs.map((o) => (
              <li key={`${o.eid}|${o.region}`} className="rounded-md border border-zinc-200 px-3 py-2">
                <p className="font-mono text-xs text-zinc-500">
                  {outputLabel(m, o)} · {o.n_units ?? "—"} units · {o.n_samples ?? "—"} samples
                </p>
                <p className="mt-0.5 font-mono text-xs break-all">{o.embedding_path ?? "—"}</p>
              </li>
            ))}
          </ul>
        ) : (
          <p className="text-zinc-500">{m.status === "failed" ? "No output" : "Not trained yet"}</p>
        )}
      </PanelSection>
    </div>
  );
}
