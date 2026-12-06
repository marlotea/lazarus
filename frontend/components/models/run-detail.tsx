"use client";

import { useQuery } from "@tanstack/react-query";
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
import { ApiError, api, modeSchemas, queryKeys, type CebraSchema, type RunDetail } from "@/lib/api";
import { formatDateTime, plural } from "@/lib/format";
import { formatLoss, modelLabel } from "@/lib/models";
import { setPanel } from "@/lib/panel";
import { pollWhileActive, useCebraSchema } from "@/lib/queries";
import { modeLabel, paramRows } from "@/lib/schema-form";

/** Side panel with one run: its models, and which of them it reused. */
export function RunDetailPanel({ experimentId, runId }: { experimentId: string; runId: string }) {
  const schema = useCebraSchema();
  const run = useQuery({
    queryKey: queryKeys.run(experimentId, runId),
    queryFn: () => api.experiments.run(experimentId, runId),
    refetchInterval: (query) => pollWhileActive(query.state.data),
  });
  if (run.error instanceof ApiError && (run.error.status === 404 || run.error.status === 422)) {
    return <PanelMessage title="Run not found">It may belong to another experiment.</PanelMessage>;
  }
  if (run.isError || schema.isError) {
    return <PanelError title="Could not load the run" queries={[run, schema]} />;
  }
  if (!run.data || !schema.data) return <PanelLoading />;
  return (
    <PanelBody>
      <RunBody run={run.data} schema={schema.data} />
    </PanelBody>
  );
}

function RunBody({ run, schema }: { run: RunDetail; schema: CebraSchema }) {
  return (
    <div data-testid="run-detail" data-status={run.status}>
      <header className="flex flex-wrap items-center gap-x-3 gap-y-1 border-b border-zinc-200 px-5 py-4">
        <h3 className="min-w-0 font-mono text-[15px] font-semibold break-all">{run.name}</h3>
        <StatusBadge status={run.status} progress={run.progress} />
        <span className="text-zinc-500">{modeLabel(run.mode)}</span>
      </header>

      <PanelSection title="Summary">
        <Pairs
          rows={[
            ["Created", formatDateTime(run.created_at)],
            ["Models", String(run.progress.total)],
            ["Trained here", String(run.progress.total - run.reused)],
            ["Reused", String(run.reused)],
            ["Done", `${run.progress.done} of ${run.progress.total}`],
          ]}
        />
      </PanelSection>

      <PanelSection title={`Models · ${plural(run.models.length, "model")}`}>
        <ul className="grid gap-1.5" role="list" data-testid="run-models">
          {run.models.map((m) => {
            const uses = m.uses.filter((u) => u.run_id === run.id);
            // Asked for twice in one run (two datasets), it was trained once: not reused.
            const reused = uses.every((u) => u.reused);
            return (
              <li key={m.id}>
                <button
                  type="button"
                  onClick={() => setPanel({ kind: "model", id: m.id })}
                  className="grid w-full gap-0.5 rounded-md border border-zinc-200 px-3 py-2 text-left outline-none hover:bg-zinc-50 focus-visible:ring-3 focus-visible:ring-ring/50"
                  data-testid="run-model"
                  data-reused={reused || undefined}
                >
                  <span className="flex flex-wrap items-center gap-x-2 gap-y-1">
                    <span className="min-w-0 flex-1 truncate">{modelLabel(m)}</span>
                    {reused && <ReusedTag />}
                    <StatusBadge status={m.status} />
                  </span>
                  <span className="text-xs text-zinc-500">
                    {[...new Set(uses.map((u) => u.dataset_name ?? "Deleted dataset"))].join(", ")}
                    {" · loss "}
                    <span className="font-mono">{formatLoss(m.final_loss)}</span>
                  </span>
                </button>
              </li>
            );
          })}
        </ul>
      </PanelSection>

      {run.models[0] && (
        <PanelSection title="Config">
          <Pairs rows={paramRows(run.models[0].params, modeSchemas(schema)[run.mode])} />
        </PanelSection>
      )}
    </div>
  );
}
