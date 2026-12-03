"use client";

import { Check } from "lucide-react";
import type { Run, RunStatus } from "@/lib/api";
import { cn } from "@/lib/utils";

const BASE =
  "inline-flex h-6 items-center gap-1 rounded-full border px-2.5 text-xs font-medium whitespace-nowrap";

/** Status is always spelled out, never shown by colour alone. A run also shows its progress
 *  while running. */
export function StatusBadge({
  status,
  progress,
}: {
  status: RunStatus;
  progress?: Run["progress"];
}) {
  switch (status) {
    case "queued":
      return (
        <span
          className={cn(BASE, "border-dashed border-zinc-300 bg-white text-zinc-600")}
          data-status="queued"
        >
          Queued
        </span>
      );
    case "running":
      return (
        <span
          className={cn(BASE, "border-blue-200 bg-blue-50 text-blue-600")}
          data-status="running"
        >
          Running
          {progress && (
            <span className="font-mono">
              {progress.done}/{progress.total}
            </span>
          )}
        </span>
      );
    case "succeeded":
      return (
        <span
          className={cn(BASE, "border-zinc-200 bg-zinc-100 text-zinc-700")}
          data-status="succeeded"
        >
          <Check className="size-3" aria-hidden />
          Succeeded
        </span>
      );
    case "failed":
      return (
        <span className={cn(BASE, "border-red-200 bg-red-50 text-red-700")} data-status="failed">
          Failed
        </span>
      );
  }
}
