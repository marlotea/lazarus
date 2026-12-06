"use client";

import { useQuery } from "@tanstack/react-query";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { api } from "@/lib/api";
import { isWorkerOnline } from "@/lib/worker";
import { cn } from "@/lib/utils";

export function useHealth() {
  return useQuery({
    queryKey: ["health"],
    queryFn: api.health,
    refetchInterval: 5_000,
    retry: false,
    // An unreachable API is shown as "Worker offline" here, not as a toast.
    meta: { silent: true },
  });
}

export function WorkerStatus() {
  const { data, dataUpdatedAt, isError } = useHealth();
  // Compare against the fetch time: it changes on every poll, so the dot re-renders even when
  // the heartbeat value itself has not moved.
  const online = !isError && isWorkerOnline(data?.worker_last_seen, dataUpdatedAt);

  const label = online ? "Worker online" : "Worker offline";

  // On the icon rail (md and up) only the dot shows; the label is the tooltip.
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <div
          className="flex items-center gap-2 rounded-md px-1 text-xs text-zinc-500 outline-none focus-visible:ring-3 focus-visible:ring-ring/50 md:size-9 md:justify-center md:px-0"
          role="status"
          tabIndex={0}
        >
          <span
            className={cn("size-2 rounded-full", online ? "bg-green-500" : "bg-zinc-300")}
            aria-hidden
          />
          <span className="md:sr-only">{label}</span>
        </div>
      </TooltipTrigger>
      <TooltipContent side="right">{label}</TooltipContent>
    </Tooltip>
  );
}
