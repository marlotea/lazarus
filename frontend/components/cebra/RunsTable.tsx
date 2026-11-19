"use client";

import { useMemo } from "react";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { RunStatusBadge } from "@/components/cebra/RunStatusBadge";
import { useActivePanel } from "@/components/panel";
import type { CebraSchema, Run } from "@/lib/api";
import { formatDateTime } from "@/lib/format";
import { setPanel } from "@/lib/panel";
import { runDataSummary } from "@/lib/runs";
import { formatParam, modeLabel, schemaColumns, type JsonSchema } from "@/lib/schema-form";
import { cn } from "@/lib/utils";

// Run name and Status stay put on horizontal scroll. The name column has a fixed width so
// the status column knows its left offset; the inset shadow marks the sticky edge. Sticky
// cells are opaque, so they repeat the row's hover and selected colours.
const ROW_BG = "hover:bg-zinc-50 data-[state=selected]:bg-blue-50";
const STICKY = "sticky z-10 bg-white group-hover:bg-zinc-50 group-data-[state=selected]:bg-blue-50";
const NAME_COL = cn(STICKY, "left-0 w-[160px] min-w-[160px] max-w-[160px] pl-5");
const STATUS_COL = cn(STICKY, "left-[160px] shadow-[inset_-1px_0_0_var(--color-zinc-200)] pr-4");

function Cell({ value, present }: { value: unknown; present: boolean }) {
  if (!present) {
    return (
      <TableCell className="text-zinc-400">
        <span aria-hidden>—</span>
        <span className="sr-only">not used by this mode</span>
      </TableCell>
    );
  }
  return (
    <TableCell className="font-mono text-xs whitespace-nowrap">{formatParam(value)}</TableCell>
  );
}

/** One column per parameter across every mode's schema; a parameter the run's mode does not
 *  use shows "—". A row opens the run's details in the side panel. */
export function RunsTable({ runs, schema }: { runs: Run[]; schema: CebraSchema }) {
  const panel = useActivePanel();
  const openId = panel?.kind === "run" ? panel.id : null;
  const { paramCols, preCols } = useMemo(
    () => ({
      paramCols: schemaColumns([
        schema.modes.time as JsonSchema,
        schema.modes.behaviour as JsonSchema,
        schema.modes.hybrid as JsonSchema,
      ]),
      preCols: schemaColumns([schema.preprocess as JsonSchema]),
    }),
    [schema],
  );

  return (
    <Table data-testid="runs-table">
      <TableHeader>
        <TableRow className="hover:bg-transparent">
          <TableHead className={NAME_COL}>Run name</TableHead>
          <TableHead className={STATUS_COL}>Status</TableHead>
          <TableHead className="pl-4">Mode</TableHead>
          <TableHead>Data</TableHead>
          {paramCols.map((c) => (
            <TableHead key={`p.${c.key}`} data-param={c.key}>
              {c.title}
            </TableHead>
          ))}
          {preCols.map((c) => (
            <TableHead key={`pre.${c.key}`} data-preprocess={c.key}>
              {c.title}
            </TableHead>
          ))}
          <TableHead className="pr-5">Created</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {runs.map((run) => (
          <TableRow
            key={run.id}
            data-run={run.name}
            data-state={run.id === openId ? "selected" : undefined}
            onClick={() => setPanel({ kind: "run", id: run.id })}
            className={cn("group cursor-pointer", ROW_BG)}
          >
            <TableCell className={NAME_COL}>
              {/* The keyboard way in; the whole row takes clicks. */}
              <button
                type="button"
                className="block w-full truncate rounded-sm text-left font-medium outline-none focus-visible:ring-3 focus-visible:ring-ring/50"
                title={run.name}
                aria-label={`Show details of ${run.name}`}
                aria-current={run.id === openId || undefined}
              >
                {run.name}
              </button>
            </TableCell>
            <TableCell className={STATUS_COL}>
              <RunStatusBadge run={run} />
            </TableCell>
            <TableCell className="pl-4">{modeLabel(run.mode)}</TableCell>
            <TableCell className="whitespace-nowrap" data-testid="run-data">
              {runDataSummary(run.inputs)}
            </TableCell>
            {paramCols.map((c) => (
              <Cell key={c.key} value={run.params[c.key]} present={c.key in run.params} />
            ))}
            {preCols.map((c) => (
              <Cell key={c.key} value={run.preprocess[c.key]} present={c.key in run.preprocess} />
            ))}
            <TableCell className="pr-5 font-mono text-xs whitespace-nowrap text-zinc-500">
              {formatDateTime(run.created_at)}
            </TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}
