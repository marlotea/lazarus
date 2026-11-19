"use client";

import { useState } from "react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useQuery } from "@tanstack/react-query";
import { Plus } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import { ExperimentDialog } from "@/components/experiments/experiment-dialog";
import { api, queryKeys } from "@/lib/api";
import { comparisonsAndRuns } from "@/lib/format";
import { cn } from "@/lib/utils";

const FRAME =
  "sticky top-0 hidden h-screen w-[248px] shrink-0 flex-col border-r border-zinc-200 bg-white lg:flex";

function Header() {
  return (
    <div className="flex items-center justify-between gap-2 px-4 pt-4 pb-2">
      <h2 className="font-semibold">Experiments</h2>
      <ExperimentDialog
        trigger={
          <Button variant="ghost" size="icon-sm" aria-label="New experiment">
            <Plus aria-hidden />
          </Button>
        }
      />
    </div>
  );
}

export function ExperimentsSidebarSkeleton() {
  return (
    <aside className={FRAME} aria-label="Experiments" aria-busy="true">
      <Header />
      <div className="grid gap-3 px-4 py-2">
        {[0, 1, 2].map((i) => (
          <Skeleton key={i} className="h-9" />
        ))}
      </div>
    </aside>
  );
}

/** Second sidebar of the experiment pages: switch between experiments. Hidden under lg. */
export function ExperimentsSidebar() {
  const { id } = useParams<{ id: string }>();
  const [filter, setFilter] = useState("");
  const { data, isError } = useQuery({
    queryKey: queryKeys.experiments,
    queryFn: api.experiments.list,
  });
  const needle = filter.trim().toLowerCase();
  const shown = (data ?? []).filter((e) => e.title.toLowerCase().includes(needle));

  return (
    <aside className={FRAME} aria-label="Experiments">
      <Header />
      <div className="px-3 pb-2">
        <Input
          type="search"
          placeholder="Filter"
          aria-label="Filter experiments"
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
          className="h-8"
        />
      </div>
      <nav aria-label="Experiment list" className="min-h-0 flex-1 overflow-y-auto px-2 pb-3">
        {isError ? (
          <p className="px-2 py-2 text-[13px] text-zinc-500">Could not load experiments.</p>
        ) : data && shown.length === 0 ? (
          <p className="px-2 py-2 text-[13px] text-zinc-500">
            {data.length ? "No experiment matches." : "No experiments yet."}
          </p>
        ) : (
          <ul className="grid gap-0.5">
            {shown.map((e) => {
              const active = e.id === id;
              return (
                <li key={e.id}>
                  <Link
                    href={`/experiments/${e.id}`}
                    aria-current={active ? "page" : undefined}
                    className={cn(
                      "grid gap-0.5 rounded-md px-2 py-1.5 outline-none hover:bg-zinc-100 focus-visible:ring-3 focus-visible:ring-ring/50",
                      active && "bg-zinc-100",
                    )}
                  >
                    <span className={cn("truncate", active && "font-medium")}>{e.title}</span>
                    <span className="text-xs text-zinc-500">{comparisonsAndRuns(e)}</span>
                  </Link>
                </li>
              );
            })}
          </ul>
        )}
      </nav>
    </aside>
  );
}
