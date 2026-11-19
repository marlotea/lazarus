"use client";

import { useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Loader2, MoreHorizontal, Pencil, Plus, Trash2 } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Skeleton } from "@/components/ui/skeleton";
import { ErrorState } from "@/components/error-state";
import { useActivePanel } from "@/components/panel";
import { SectionHeading } from "@/components/section-heading";
import { RegionChip } from "@/components/data/grouped-tree";
import { SplitBadge } from "@/components/data/split-badge";
import { api, errorMessage, queryKeys, type Comparison, type Member } from "@/lib/api";
import { kindLabel, modelCount } from "@/lib/comparisons";
import { plural } from "@/lib/format";
import { groupItems } from "@/lib/group-items";
import { setPanel } from "@/lib/panel";
import { cn } from "@/lib/utils";

const CARD = "rounded-lg border border-zinc-200 bg-white";

/** Section 1 of the experiment page: one card per comparison. */
export function ComparisonsSection({ experimentId }: { experimentId: string }) {
  const panel = useActivePanel();
  const { data, isPending, isError, error, refetch, isFetching } = useQuery({
    queryKey: queryKeys.comparisons(experimentId),
    queryFn: () => api.experiments.comparisons(experimentId),
  });
  const openId = panel?.kind === "comparison" ? panel.id : null;
  const newComparison = () => setPanel({ kind: "new-comparison" });

  return (
    <section aria-labelledby="comparisons-heading" className="mb-8">
      <SectionHeading
        n={1}
        id="comparisons-heading"
        action={
          !!data?.length && (
            <Button variant="outline" onClick={newComparison}>
              <Plus aria-hidden />
              New comparison
            </Button>
          )
        }
      >
        Comparisons
      </SectionHeading>

      {isPending ? (
        <div className={cn(CARD, "grid gap-3 px-5 py-4")} aria-busy="true" aria-label="Loading">
          <Skeleton className="h-6 w-64" />
          <Skeleton className="h-5 w-1/2" />
          <Skeleton className="h-5 w-1/3" />
        </div>
      ) : isError ? (
        <div className={CARD}>
          <ErrorState
            title="Could not load the comparisons"
            error={error}
            onRetry={() => void refetch()}
            retrying={isFetching}
          />
        </div>
      ) : data.length === 0 ? (
        <div className={cn(CARD, "px-5 py-10 text-center")}>
          <p className="font-medium">No comparisons yet</p>
          <p className="mx-auto mt-1 max-w-prose text-zinc-500">
            A comparison picks group A and group B data from IBL sessions and brain regions. Each
            group trains its own CEBRA models.
          </p>
          <Button className="mt-4" onClick={newComparison}>
            <Plus aria-hidden />
            New comparison
          </Button>
        </div>
      ) : (
        <div className="grid gap-3">
          {data.map((c) => (
            <ComparisonCard
              key={c.id}
              experimentId={experimentId}
              comparison={c}
              active={c.id === openId}
            />
          ))}
        </div>
      )}
    </section>
  );
}

function ComparisonCard({
  experimentId,
  comparison: c,
  active,
}: {
  experimentId: string;
  comparison: Comparison;
  active: boolean;
}) {
  const splits = useMemo(() => new Map(c.splits.map((s) => [s.eid, s])), [c.splits]);
  return (
    <article
      aria-labelledby={`comparison-${c.id}`}
      data-testid="comparison-card"
      data-active={active || undefined}
      className={cn(CARD, active && "border-blue-300 ring-3 ring-blue-100")}
    >
      <header className="flex flex-wrap items-center gap-x-3 gap-y-1 border-b border-zinc-200 py-2.5 pr-3 pl-5">
        <h3 id={`comparison-${c.id}`} className="min-w-0 truncate font-semibold">
          {c.name}
        </h3>
        <span className="inline-flex h-6 items-center rounded-full border border-zinc-200 bg-zinc-50 px-2.5 text-xs text-zinc-700">
          {kindLabel(c.kind)}
        </span>
        <span className="text-[13px] text-zinc-500">trains {plural(modelCount(c), "model")}</span>
        <div className="ml-auto flex items-center gap-1">
          <Button
            variant="outline"
            size="sm"
            onClick={() => setPanel({ kind: "comparison", id: c.id })}
          >
            <Pencil aria-hidden />
            Edit
          </Button>
          <ComparisonMenu experimentId={experimentId} comparison={c} active={active} />
        </div>
      </header>

      {c.kind === "split" ? (
        // Both groups hold the same items, so they are listed once with each session's split.
        <div className="px-5 py-3">
          <p className="mb-2 text-[13px] text-zinc-500">
            Groups A and B: the same items, each session&apos;s valid trials split at random.
          </p>
          <Sessions
            members={c.groups.A}
            end={(eid) => {
              const split = splits.get(eid);
              return (
                split && (
                  <SplitBadge experimentId={experimentId} comparisonId={c.id} split={split} />
                )
              );
            }}
          />
        </div>
      ) : (
        <div className="grid gap-x-6 gap-y-4 px-5 py-3 sm:grid-cols-2">
          {(["A", "B"] as const).map((g) => (
            <div key={g} data-testid={`group-${g}`}>
              <h4 className="mb-1 text-[13px] font-medium text-zinc-500">
                Group {g} · {plural(c.groups[g].length, "item")}
              </h4>
              <Sessions members={c.groups[g]} />
            </div>
          ))}
        </div>
      )}
    </article>
  );
}

/** `subject · date · lab` per session, its regions as chips below. */
function Sessions({
  members,
  end,
}: {
  members: Member[];
  end?: (eid: string) => React.ReactNode;
}) {
  const sessions = useMemo(() => groupItems(members, "session"), [members]);
  return (
    <ul className="grid gap-2" role="list">
      {sessions.map((s) => (
        <li key={s.key} data-testid="session">
          <div className="flex min-h-7 flex-wrap items-center gap-x-2 gap-y-1">
            <span className="font-medium">{s.label}</span>
            {end && <span className="ml-auto">{end(s.session!.eid)}</span>}
          </div>
          <div className="mt-1 flex flex-wrap gap-1.5">
            {s.items.map((m) => (
              <RegionChip key={m.region} region={m.region} units={m.n_good_units} />
            ))}
          </div>
        </li>
      ))}
    </ul>
  );
}

function ComparisonMenu({
  experimentId,
  comparison,
  active,
}: {
  experimentId: string;
  comparison: Comparison;
  active: boolean;
}) {
  const [confirming, setConfirming] = useState(false);
  const queryClient = useQueryClient();
  const remove = useMutation({
    mutationFn: () => api.experiments.deleteComparison(experimentId, comparison.id),
    onSuccess: async () => {
      if (active) setPanel(null);
      setConfirming(false);
      toast.success(`Deleted ${comparison.name}`);
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: queryKeys.experiment(experimentId) }),
        queryClient.invalidateQueries({ queryKey: queryKeys.experiments, exact: true }),
      ]);
    },
    onError: (err) => toast.error(errorMessage(err, "Could not delete the comparison")),
  });

  return (
    <>
      {/* Not modal, so the confirm dialog it opens gets the focus cleanly. */}
      <DropdownMenu modal={false}>
        <DropdownMenuTrigger asChild>
          <Button variant="ghost" size="icon-sm" aria-label={`More actions for ${comparison.name}`}>
            <MoreHorizontal aria-hidden />
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end">
          <DropdownMenuItem variant="destructive" onSelect={() => setConfirming(true)}>
            <Trash2 aria-hidden />
            Delete
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
      <Dialog open={confirming} onOpenChange={(next) => !remove.isPending && setConfirming(next)}>
        <DialogContent className="sm:max-w-md">
          <DialogHeader>
            <DialogTitle>Delete comparison</DialogTitle>
            <DialogDescription>
              Delete {comparison.name} and its splits? Runs that used it keep their record of its
              data.
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <DialogClose asChild>
              <Button variant="outline" disabled={remove.isPending}>
                Cancel
              </Button>
            </DialogClose>
            <Button
              variant="destructive"
              onClick={() => remove.mutate()}
              disabled={remove.isPending}
            >
              {remove.isPending && <Loader2 className="animate-spin" aria-hidden />}
              Delete
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </>
  );
}
