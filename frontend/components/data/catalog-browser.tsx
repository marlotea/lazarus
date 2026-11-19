"use client";

import { useEffect, useMemo, useState } from "react";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { ChevronsUpDown, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  Command,
  CommandEmpty,
  CommandGroup,
  CommandInput,
  CommandItem,
  CommandList,
} from "@/components/ui/command";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { ErrorState } from "@/components/error-state";
import {
  GroupByToggle,
  GroupedTree,
  RegionChip,
  TreeCheckbox,
} from "@/components/data/grouped-tree";
import {
  api,
  queryKeys,
  type CatalogItem,
  type CatalogQuery,
  type CatalogRegion,
} from "@/lib/api";
import { groupItems, itemKey, type GroupBy, type GroupNode } from "@/lib/group-items";
import { plural } from "@/lib/format";

const ALL_LABS = "__all__";
const DEBOUNCE_MS = 300;

function useDebouncedValue<T>(value: T, ms: number): T {
  const [debounced, setDebounced] = useState(value);
  useEffect(() => {
    const t = setTimeout(() => setDebounced(value), ms);
    return () => clearTimeout(t);
  }, [value, ms]);
  return debounced;
}

type Props = {
  /** Checked items, by `itemKey`. */
  selected: ReadonlyMap<string, unknown>;
  onCheckedChange: (items: CatalogItem[], checked: boolean) => void;
};

/** Catalog filters stacked above a grouped checkbox tree of session x region items. */
export function CatalogBrowser({ selected, onCheckedChange }: Props) {
  const [regions, setRegions] = useState<string[]>([]);
  const [subject, setSubject] = useState("");
  const [lab, setLab] = useState(ALL_LABS);
  const [minUnits, setMinUnits] = useState("0");
  const [by, setBy] = useState<GroupBy>("subject");

  const filters = useMemo<CatalogQuery>(() => {
    const min = Math.max(0, Math.floor(Number(minUnits)) || 0);
    return {
      region: regions.length ? regions : undefined,
      subject: subject.trim() || undefined,
      lab: lab === ALL_LABS ? undefined : lab,
      min_units: min || undefined,
    };
  }, [regions, subject, lab, minUnits]);
  const query = useDebouncedValue(filters, DEBOUNCE_MS);

  const catalog = useQuery({
    queryKey: queryKeys.catalogItems(query),
    queryFn: () => api.catalogItems(query),
    placeholderData: keepPreviousData,
  });
  const regionOptions = useQuery({
    queryKey: queryKeys.catalogRegions,
    queryFn: api.catalogRegions,
  });
  // Labs come from the unfiltered catalog (same request as the browser's first fetch).
  const labs = useQuery({
    queryKey: queryKeys.catalogItems({}),
    queryFn: () => api.catalogItems({}),
    select: (rows) => [...new Set(rows.map((r) => r.lab))].sort(),
  });

  const rows = useMemo(() => catalog.data ?? [], [catalog.data]);
  const nodes = useMemo(() => groupItems(rows, by), [rows, by]);
  const hiddenSelected = useMemo(() => {
    const shown = new Set(rows.map(itemKey));
    return [...selected.keys()].filter((k) => !shown.has(k)).length;
  }, [rows, selected]);

  function groupState(node: GroupNode<CatalogItem>): boolean | "indeterminate" {
    let n = 0;
    for (const i of node.items) if (selected.has(itemKey(i))) n++;
    return n === 0 ? false : n === node.items.length ? true : "indeterminate";
  }

  // Group by subject has sessions nested inside; open those once their subject is opened.
  const defaultOpen = (depth: number) => depth > 0;

  return (
    <div className="grid gap-4">
      <div className="grid gap-3 sm:grid-cols-3" role="group" aria-label="Filters">
        <div className="sm:col-span-3">
          <RegionFilter options={regionOptions.data ?? []} value={regions} onChange={setRegions} />
        </div>
        <div className="grid gap-1.5">
          <Label htmlFor="subject-filter">Subject</Label>
          <Input
            id="subject-filter"
            type="search"
            placeholder="Search subjects"
            value={subject}
            onChange={(e) => setSubject(e.target.value)}
          />
        </div>
        <div className="grid gap-1.5">
          <Label htmlFor="lab-filter">Lab</Label>
          <Select value={lab} onValueChange={setLab}>
            <SelectTrigger id="lab-filter" className="w-full">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={ALL_LABS}>All labs</SelectItem>
              {(labs.data ?? []).map((l) => (
                <SelectItem key={l} value={l}>
                  {l}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
        <div className="grid gap-1.5">
          <Label htmlFor="min-units-filter">Min good units</Label>
          <Input
            id="min-units-filter"
            type="number"
            min={0}
            step={1}
            inputMode="numeric"
            value={minUnits}
            onChange={(e) => setMinUnits(e.target.value)}
            className="font-mono"
          />
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2">
        <GroupByToggle value={by} onChange={setBy} />
        <span className="text-[13px] text-zinc-500" aria-live="polite">
          {catalog.isFetching ? "Loading…" : plural(rows.length, "catalog item")}
        </span>
      </div>

      <div data-testid="catalog-tree">
        {catalog.isPending ? (
          <div className="grid gap-2">
            {[0, 1, 2, 3].map((k) => (
              <Skeleton key={k} className="h-6 w-2/3" />
            ))}
          </div>
        ) : catalog.isError ? (
          <ErrorState
            title="Could not load the catalog"
            error={catalog.error}
            onRetry={() => void catalog.refetch()}
            retrying={catalog.isFetching}
            className="px-0"
          />
        ) : rows.length === 0 ? (
          <p className="py-6 text-center text-zinc-500">No catalog items match the filters.</p>
        ) : (
          <GroupedTree
            key={by}
            nodes={nodes}
            defaultOpen={defaultOpen}
            renderStart={(node) => (
              <TreeCheckbox
                checked={groupState(node)}
                onCheckedChange={(c) => onCheckedChange(node.items, c)}
                aria-label={`Select all in ${node.label}`}
              />
            )}
            renderLeaves={(node) => (
              <ul className="grid" role="list">
                {node.items.map((i) => (
                  <CatalogLeaf
                    key={itemKey(i)}
                    item={i}
                    checked={selected.has(itemKey(i))}
                    onCheckedChange={(c) => onCheckedChange([i], c)}
                  />
                ))}
              </ul>
            )}
          />
        )}
        {hiddenSelected > 0 && (
          <p className="mt-3 text-[13px] text-zinc-500">
            {plural(hiddenSelected, "selected item")} hidden by the filters.
          </p>
        )}
      </div>
    </div>
  );
}

function CatalogLeaf({
  item,
  checked,
  onCheckedChange,
}: {
  item: CatalogItem;
  checked: boolean;
  onCheckedChange: (checked: boolean) => void;
}) {
  const id = `leaf-${itemKey(item)}`;
  return (
    <li className="flex items-center gap-3 rounded-md py-1 pr-2 hover:bg-zinc-50">
      <TreeCheckbox
        id={id}
        checked={checked}
        onCheckedChange={onCheckedChange}
        aria-label={`${item.region} in ${item.subject} ${item.session_date}`}
      />
      <label htmlFor={id} className="flex min-w-0 flex-1 cursor-pointer flex-wrap items-center gap-x-3 gap-y-1">
        <RegionChip region={item.region} units={item.n_good_units} />
        <span>{item.subject}</span>
        <span className="font-mono text-xs text-zinc-500">{item.session_date}</span>
        <span className="text-zinc-500">{item.lab}</span>
      </label>
    </li>
  );
}

function RegionFilter({
  options,
  value,
  onChange,
}: {
  options: CatalogRegion[];
  value: string[];
  onChange: (regions: string[]) => void;
}) {
  const [open, setOpen] = useState(false);
  const toggle = (region: string) =>
    onChange(value.includes(region) ? value.filter((r) => r !== region) : [...value, region]);

  return (
    <div className="grid gap-1.5">
      <Label id="region-filter-label">Region</Label>
      <Popover open={open} onOpenChange={setOpen}>
        <PopoverTrigger asChild>
          <Button
            variant="outline"
            role="combobox"
            aria-expanded={open}
            aria-labelledby="region-filter-label"
            className="w-full justify-between font-normal"
          >
            <span className={value.length ? "" : "text-zinc-500"}>
              {value.length ? `${plural(value.length, "region")} selected` : "Any region"}
            </span>
            <ChevronsUpDown aria-hidden className="text-zinc-400" />
          </Button>
        </PopoverTrigger>
        <PopoverContent align="start" className="w-(--radix-popover-trigger-width) min-w-56 p-0">
          <Command>
            <CommandInput placeholder="Search regions" />
            <CommandList>
              <CommandEmpty>No region found.</CommandEmpty>
              <CommandGroup>
                {options.map((o) => (
                  <CommandItem
                    key={o.region}
                    value={o.region}
                    data-checked={value.includes(o.region)}
                    onSelect={() => toggle(o.region)}
                  >
                    <span className="font-medium">{o.region}</span>
                    <span className="text-xs text-zinc-500">
                      {plural(o.n_sessions, "session")}
                    </span>
                  </CommandItem>
                ))}
              </CommandGroup>
            </CommandList>
          </Command>
        </PopoverContent>
      </Popover>
      {value.length > 0 && (
        <div className="flex flex-wrap gap-1" aria-label="Selected regions">
          {value.map((r) => (
            <span
              key={r}
              className="inline-flex h-6 items-center gap-1 rounded-md border border-zinc-200 bg-zinc-50 pr-1 pl-2 text-[13px] font-medium"
            >
              {r}
              <button
                type="button"
                aria-label={`Remove ${r}`}
                onClick={() => toggle(r)}
                className="rounded-sm text-zinc-500 hover:text-zinc-950"
              >
                <X className="size-3.5" aria-hidden />
              </button>
            </span>
          ))}
        </div>
      )}
    </div>
  );
}
