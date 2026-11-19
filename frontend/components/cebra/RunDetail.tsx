"use client";

import { useQuery } from "@tanstack/react-query";
import { Skeleton } from "@/components/ui/skeleton";
import { RUNS_POLL_MS } from "@/components/cebra/CebraSection";
import { RunStatusBadge } from "@/components/cebra/RunStatusBadge";
import { ErrorState } from "@/components/error-state";
import { PanelBody } from "@/components/panel";
import { ApiError, api, queryKeys, type CebraSchema, type RunDetail } from "@/lib/api";
import { formatDateTime, formatDuration } from "@/lib/format";
import { groupRunModels, type RunModel } from "@/lib/runs";
import { formatParam, modeLabel, type JsonSchema } from "@/lib/schema-form";

const isActive = (run?: RunDetail) => run?.status === "queued" || run?.status === "running";

/** Side panel with everything about one run; polls while the run can still change. */
export function RunDetailPanel({ experimentId, runId }: { experimentId: string; runId: string }) {
  const schema = useQuery({
    queryKey: queryKeys.cebraSchema,
    queryFn: api.cebraSchema,
    staleTime: Infinity,
  });
  const run = useQuery({
    queryKey: queryKeys.run(experimentId, runId),
    queryFn: () => api.experiments.run(experimentId, runId),
    refetchInterval: (query) => (isActive(query.state.data) ? RUNS_POLL_MS : false),
    retry: (count, err) => !(err instanceof ApiError && err.status < 500) && count < 2,
  });

  if (run.error instanceof ApiError && (run.error.status === 404 || run.error.status === 422)) {
    return (
      <PanelBody className="px-5 py-10 text-center">
        <p className="font-medium" role="alert">
          Run not found
        </p>
        <p className="mt-1 text-zinc-500">It may belong to another experiment.</p>
      </PanelBody>
    );
  }
  if (run.isError || schema.isError) {
    return (
      <PanelBody>
        <ErrorState
          title="Could not load the run"
          error={run.error ?? schema.error}
          onRetry={() => {
            if (run.isError) void run.refetch();
            if (schema.isError) void schema.refetch();
          }}
          retrying={run.isFetching || schema.isFetching}
        />
      </PanelBody>
    );
  }
  if (!run.data || !schema.data) {
    return (
      <PanelBody>
        <div className="grid gap-4 p-5" aria-busy="true" aria-label="Loading">
          <Skeleton className="h-7 w-2/3" />
          <Skeleton className="h-16" />
          <Skeleton className="h-48" />
        </div>
      </PanelBody>
    );
  }
  return (
    <PanelBody>
      <RunDetailBody run={run.data} schema={schema.data} fetchedAt={run.dataUpdatedAt} />
    </PanelBody>
  );
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  const id = `run-${title.toLowerCase().replace(/\W+/g, "-")}`;
  return (
    <section aria-labelledby={id} className="border-b border-zinc-200 px-5 py-4 last:border-b-0">
      <h4 id={id} className="mb-2 text-[13px] font-semibold text-zinc-500">
        {title}
      </h4>
      {children}
    </section>
  );
}

/** Key/value rows; `mono` values are numbers, paths and the like. */
function Pairs({ rows }: { rows: [string, React.ReactNode][] }) {
  return (
    <dl className="grid grid-cols-[minmax(0,2fr)_minmax(0,3fr)] gap-x-4 gap-y-1.5">
      {rows.map(([k, v]) => (
        <div key={k} className="contents">
          <dt className="text-zinc-500">{k}</dt>
          <dd className="font-mono text-xs leading-5 break-words">{v}</dd>
        </div>
      ))}
    </dl>
  );
}

function schemaRows(values: Record<string, unknown>, schema: JsonSchema): [string, string][] {
  const props = schema.properties ?? {};
  return Object.entries(values).map(([k, v]) => [props[k]?.title ?? k, formatParam(v)]);
}

function RunDetailBody({
  run,
  schema,
  fetchedAt,
}: {
  run: RunDetail;
  schema: CebraSchema;
  fetchedAt: number;
}) {
  const comparisons = groupRunModels(run);
  // While running, the duration so far, as of the latest poll.
  const end = run.finished_at ? Date.parse(run.finished_at) : fetchedAt;
  const duration = run.started_at ? formatDuration(end - Date.parse(run.started_at)) : "—";
  const modeSchema = schema.modes[run.mode as keyof typeof schema.modes] as JsonSchema;

  return (
    <div data-testid="run-detail" data-status={run.status}>
      <header className="flex flex-wrap items-center gap-x-3 gap-y-1 border-b border-zinc-200 px-5 py-4">
        <h3 className="min-w-0 font-mono text-[15px] font-semibold break-all">{run.name}</h3>
        <RunStatusBadge run={run} />
        <span className="text-zinc-500">{modeLabel(run.mode)}</span>
      </header>

      <Section title="Timing">
        <Pairs
          rows={[
            ["Created", formatDateTime(run.created_at)],
            ["Started", run.started_at ? formatDateTime(run.started_at) : "—"],
            ["Finished", run.finished_at ? formatDateTime(run.finished_at) : "—"],
            ["Duration", duration],
          ]}
        />
      </Section>

      {run.status === "failed" && (
        <Section title="Error">
          <pre
            className="max-h-64 overflow-auto rounded-md border border-red-200 bg-red-50 p-3 font-mono text-xs whitespace-pre-wrap break-words text-red-900"
            data-testid="run-error"
          >
            {run.error || "No error message was recorded."}
          </pre>
        </Section>
      )}

      <Section title="Data">
        <div className="grid gap-4">
          {comparisons.map((c) => (
            <div key={c.id} data-testid="run-comparison">
              <p className="mb-1.5 font-medium">{c.name}</p>
              <div className="grid gap-3">
                {(["A", "B"] as const).map((g) => (
                  <div key={g}>
                    <p className="mb-1 text-[13px] text-zinc-500">Group {g}</p>
                    <ul className="grid gap-1.5" role="list">
                      {c[g].map((m) => (
                        <ModelRow key={`${m.eid}|${m.region}`} model={m} status={run.status} />
                      ))}
                    </ul>
                  </div>
                ))}
              </div>
            </div>
          ))}
        </div>
      </Section>

      <Section title="Parameters">
        <Pairs rows={schemaRows(run.params, modeSchema)} />
      </Section>

      <Section title="Preprocessing">
        <Pairs rows={schemaRows(run.preprocess, schema.preprocess as JsonSchema)} />
      </Section>

      <Section title="Output">
        <p className="font-mono text-xs break-all" data-testid="run-output-dir">
          {run.output_dir ?? "Written once the worker starts the run."}
        </p>
      </Section>
    </div>
  );
}

/** `KS023 · 2019-12-10 · CA1`, then what training recorded for it. */
function ModelRow({ model: m, status }: { model: RunModel; status: RunDetail["status"] }) {
  const label = [m.subject ?? m.eid.slice(0, 8), m.session_date, m.region]
    .filter(Boolean)
    .join(" · ");
  const o = m.output;
  return (
    <li className="rounded-md border border-zinc-200 px-3 py-2" data-testid="run-model">
      <div className="flex flex-wrap items-baseline justify-between gap-x-3">
        <span>{label}</span>
        {m.split_seed !== null && (
          <span className="font-mono text-xs text-zinc-500">seed {m.split_seed}</span>
        )}
      </div>
      {o ? (
        <p className="mt-0.5 font-mono text-xs text-zinc-500">
          {o.n_units ?? "—"} units · {o.n_samples ?? "—"} samples · loss{" "}
          {o.final_loss === null ? "—" : o.final_loss.toFixed(4)}
        </p>
      ) : (
        <p className="mt-0.5 text-xs text-zinc-500">
          {status === "failed" ? "No output" : "Not trained yet"}
        </p>
      )}
    </li>
  );
}
