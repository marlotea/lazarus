"use client";

import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { StatusBadge } from "@/components/models/status-badge";
import { useActivePanel } from "@/components/panel";
import type { ModelSummary } from "@/lib/api";
import { formatDateTime } from "@/lib/format";
import { datasetNames, formatLoss, modelLabel } from "@/lib/models";
import { setPanel } from "@/lib/panel";
import { modeLabel } from "@/lib/schema-form";

/** Reused, as a tag: the run asked for a model that was already trained or queued. */
export function ReusedTag() {
  return (
    <span className="inline-flex h-5 items-center rounded-full border border-zinc-200 px-2 text-xs text-zinc-600">
      reused
    </span>
  );
}

/** One row per model; a row opens the model's detail panel. `reused` marks models a run
 *  took from the cache. */
export function ModelsTable({
  models,
  reused,
}: {
  models: ModelSummary[];
  reused?: ReadonlySet<string>;
}) {
  const panel = useActivePanel();
  const open = panel?.kind === "model" ? panel.id : null;
  return (
    <Table data-testid="models-table">
      <TableHeader>
        <TableRow className="hover:bg-transparent">
          <TableHead className="pl-5">Model</TableHead>
          <TableHead>Dataset</TableHead>
          <TableHead>Mode</TableHead>
          <TableHead>Status</TableHead>
          <TableHead className="text-right">Loss</TableHead>
          <TableHead className="pr-5">Created</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {models.map((m) => (
          <TableRow
            key={m.id}
            data-model={m.id}
            data-state={m.id === open ? "selected" : undefined}
            onClick={() => setPanel({ kind: "model", id: m.id })}
            className="cursor-pointer hover:bg-zinc-50 data-[state=selected]:bg-blue-50"
          >
            <TableCell className="pl-5">
              <button
                type="button"
                className="rounded-sm text-left font-medium outline-none focus-visible:ring-3 focus-visible:ring-ring/50"
                aria-label={`Show model ${modelLabel(m)}`}
              >
                {modelLabel(m)}
              </button>
              {reused?.has(m.id) && (
                <span className="ml-2">
                  <ReusedTag />
                </span>
              )}
            </TableCell>
            <TableCell className="max-w-56 truncate" title={datasetNames(m).join(", ")}>
              {datasetNames(m).join(", ")}
            </TableCell>
            <TableCell>{modeLabel(m.mode)}</TableCell>
            <TableCell>
              <StatusBadge status={m.status} />
            </TableCell>
            <TableCell className="text-right font-mono text-xs">{formatLoss(m.final_loss)}</TableCell>
            <TableCell className="pr-5 font-mono text-xs whitespace-nowrap text-zinc-500">
              {formatDateTime(m.created_at)}
            </TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}

/** Compact list for side-by-side views: label, status and loss. */
export function ModelList({ models }: { models: ModelSummary[] }) {
  if (!models.length) return <p className="text-zinc-500">No models yet.</p>;
  return (
    <ul className="grid gap-1" role="list">
      {models.map((m) => (
        <li key={m.id}>
          <button
            type="button"
            onClick={() => setPanel({ kind: "model", id: m.id })}
            className="grid w-full gap-1 rounded-md border border-zinc-200 px-3 py-2 text-left outline-none hover:bg-zinc-50 focus-visible:ring-3 focus-visible:ring-ring/50"
            data-model={m.id}
          >
            <span className="truncate">{modelLabel(m)}</span>
            <span className="flex items-center gap-2">
              <StatusBadge status={m.status} />
              <span className="font-mono text-xs text-zinc-500">
                loss {formatLoss(m.final_loss)}
              </span>
            </span>
          </button>
        </li>
      ))}
    </ul>
  );
}
