"use client";

import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Loader2 } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Skeleton } from "@/components/ui/skeleton";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { CatalogBrowser } from "@/components/data/catalog-browser";
import { ErrorState } from "@/components/error-state";
import { PanelBody, PanelFooter } from "@/components/panel";
import {
  ApiError,
  api,
  errorMessage,
  queryKeys,
  type CatalogItem,
  type Comparison,
  type ComparisonKind,
  type ItemRef,
} from "@/lib/api";
import { KINDS, comparisonBody, draftCounts, nextComparisonName, type Group } from "@/lib/comparisons";
import { plural } from "@/lib/format";
import { itemKey } from "@/lib/group-items";
import { setPanel } from "@/lib/panel";

const NAME_MAX = 100;
const DUPLICATE_NAME = "Name already used in this experiment";

type Picked = ReadonlyMap<string, ItemRef>;

const picked = (items: ItemRef[]): Picked =>
  new Map(items.map(({ eid, region }) => [itemKey({ eid, region }), { eid, region }]));

/** Side panel to create a comparison, or edit `comparisonId`. */
export function ComparisonEditor({
  experimentId,
  comparisonId,
}: {
  experimentId: string;
  comparisonId?: string;
}) {
  const { data, isError, error, refetch, isFetching } = useQuery({
    queryKey: queryKeys.comparisons(experimentId),
    queryFn: () => api.experiments.comparisons(experimentId),
  });

  if (isError) {
    return (
      <PanelBody>
        <ErrorState
          title="Could not load the comparisons"
          error={error}
          onRetry={() => void refetch()}
          retrying={isFetching}
        />
      </PanelBody>
    );
  }
  if (!data) {
    return (
      <PanelBody>
        <div className="grid gap-4 p-5" aria-busy="true" aria-label="Loading">
          <Skeleton className="h-9 w-2/3" />
          <Skeleton className="h-8 w-48" />
          <Skeleton className="h-64" />
        </div>
      </PanelBody>
    );
  }

  const comparison = data.find((c) => c.id === comparisonId);
  if (comparisonId && !comparison) {
    return (
      <PanelBody className="px-5 py-10 text-center">
        <p className="font-medium" role="alert">
          Comparison not found
        </p>
        <p className="mt-1 text-zinc-500">It may have been deleted.</p>
      </PanelBody>
    );
  }
  const otherNames = data.filter((c) => c.id !== comparisonId).map((c) => c.name);
  return <EditorForm experimentId={experimentId} comparison={comparison} otherNames={otherNames} />;
}

function EditorForm({
  experimentId,
  comparison,
  otherNames,
}: {
  experimentId: string;
  comparison?: Comparison;
  otherNames: string[];
}) {
  const queryClient = useQueryClient();
  const [name, setName] = useState(() => comparison?.name ?? nextComparisonName(otherNames));
  const [nameError, setNameError] = useState<string | null>(null);
  const [kind, setKind] = useState<ComparisonKind>(comparison?.kind ?? "split");
  // Both groups are kept across a kind switch; a random split trains on group A's items.
  const [groups, setGroups] = useState<Record<Group, Picked>>(() => ({
    A: picked(comparison?.groups.A ?? []),
    B: picked(comparison?.kind === "paired" ? comparison.groups.B : []),
  }));
  const [tab, setTab] = useState<Group>("A");
  const kindInfo = KINDS.find((k) => k.value === kind)!;
  const counts = draftCounts(kind, groups.A.size, groups.B.size);
  const missing =
    kind === "split"
      ? groups.A.size === 0 && "pick at least one item"
      : (groups.A.size === 0 && "group A is empty") || (groups.B.size === 0 && "group B is empty");

  function toggle(group: Group, items: CatalogItem[], checked: boolean) {
    setGroups((prev) => {
      const next = new Map(prev[group]);
      for (const { eid, region } of items) {
        if (checked) next.set(itemKey({ eid, region }), { eid, region });
        else next.delete(itemKey({ eid, region }));
      }
      return { ...prev, [group]: next };
    });
  }

  const save = useMutation({
    mutationFn: () => {
      const body = comparisonBody(name.trim(), kind, [...groups.A.values()], [...groups.B.values()]);
      return comparison
        ? api.experiments.updateComparison(experimentId, comparison.id, body)
        : api.experiments.createComparison(experimentId, body);
    },
    onSuccess: async (saved) => {
      toast.success(`Saved ${saved.name}`);
      setPanel(null);
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: queryKeys.experiment(experimentId) }),
        queryClient.invalidateQueries({ queryKey: queryKeys.experiments, exact: true }),
      ]);
    },
    onError: (err) => {
      if (err instanceof ApiError && err.status === 409) setNameError(DUPLICATE_NAME);
      else toast.error(errorMessage(err, "Could not save the comparison"));
    },
  });

  function submit(e: React.FormEvent) {
    e.preventDefault();
    const trimmed = name.trim();
    const problem = !trimmed
      ? "Name is required"
      : otherNames.includes(trimmed)
        ? DUPLICATE_NAME
        : null;
    setNameError(problem);
    if (!problem) save.mutate();
  }

  const browser = (group: Group) => (
    <CatalogBrowser
      selected={groups[group]}
      onCheckedChange={(items, checked) => toggle(group, items, checked)}
    />
  );

  return (
    <form
      onSubmit={submit}
      noValidate
      className="flex min-h-0 flex-1 flex-col"
      data-testid="comparison-editor"
    >
      <PanelBody className="grid content-start gap-5 px-5 py-5">
        <div className="grid max-w-sm gap-1.5">
          <Label htmlFor="comparison-name">Name</Label>
          <Input
            id="comparison-name"
            value={name}
            maxLength={NAME_MAX}
            autoComplete="off"
            aria-invalid={!!nameError}
            aria-describedby={nameError ? "comparison-name-error" : undefined}
            onChange={(e) => {
              setName(e.target.value);
              setNameError(null);
            }}
          />
          {nameError && (
            <p id="comparison-name-error" className="text-xs text-red-700">
              {nameError}
            </p>
          )}
        </div>

        <div className="grid gap-2">
          <Label id="comparison-kind-label">Kind</Label>
          <ToggleGroup
            type="single"
            variant="outline"
            spacing={0}
            value={kind}
            onValueChange={(v) => v && setKind(v as ComparisonKind)}
            aria-labelledby="comparison-kind-label"
            aria-describedby="comparison-kind-hint"
          >
            {KINDS.map((k) => (
              <ToggleGroupItem key={k.value} value={k.value} className="px-4">
                {k.label}
              </ToggleGroupItem>
            ))}
          </ToggleGroup>
          <p id="comparison-kind-hint" className="text-zinc-500">
            {kindInfo.label}: {kindInfo.hint}
          </p>
        </div>

        {kind === "split" ? (
          browser("A")
        ) : (
          <Tabs value={tab} onValueChange={(v) => setTab(v as Group)} className="gap-4">
            <TabsList className="w-full">
              {(["A", "B"] as const).map((g) => (
                <TabsTrigger key={g} value={g}>
                  Group {g}
                  <span className="font-mono text-xs text-zinc-500">{groups[g].size}</span>
                </TabsTrigger>
              ))}
            </TabsList>
            {/* One browser for the active tab, so its filters stay put across tabs. */}
            <TabsContent value={tab}>{browser(tab)}</TabsContent>
          </Tabs>
        )}
      </PanelBody>

      <PanelFooter>
        <p className="text-[13px] text-zinc-600" aria-live="polite" data-testid="comparison-counts">
          {plural(counts.items, "item")} · trains {plural(counts.models, "model")}
          {missing && <span className="text-zinc-500"> · {missing}</span>}
        </p>
        <div className="flex gap-2">
          <Button type="button" variant="outline" onClick={() => setPanel(null)}>
            Cancel
          </Button>
          <Button type="submit" disabled={save.isPending || !!missing}>
            {save.isPending && <Loader2 className="animate-spin" aria-hidden />}
            Save
          </Button>
        </div>
      </PanelFooter>
    </form>
  );
}
