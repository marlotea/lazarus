"use client";

import { useSearchParams } from "next/navigation";
import { Skeleton } from "@/components/ui/skeleton";
import { ErrorState } from "@/components/error-state";
import { cn } from "@/lib/utils";
import { PANEL_PARAM, parsePanel, type Panel } from "@/lib/panel";

/** The open side panel, from the URL. Call under a Suspense boundary (it reads the URL). */
export function useActivePanel(): Panel | null {
  return parsePanel(useSearchParams().get(PANEL_PARAM));
}

/** Scrolling content of a side panel. */
export function PanelBody({ children, className }: { children: React.ReactNode; className?: string }) {
  return <div className={cn("min-h-0 flex-1 overflow-y-auto", className)}>{children}</div>;
}

/** Bottom bar of a side panel, always visible under the scrolling body. */
export function PanelFooter({ children }: { children: React.ReactNode }) {
  return (
    <footer className="flex flex-wrap items-center justify-between gap-3 border-t border-zinc-200 bg-white px-5 py-3">
      {children}
    </footer>
  );
}

export function PanelLoading() {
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

/** A centred message instead of the panel's content, e.g. when its record is gone. */
export function PanelMessage({ title, children }: { title: string; children?: React.ReactNode }) {
  return (
    <PanelBody className="px-5 py-10 text-center">
      <p className="font-medium" role="alert">
        {title}
      </p>
      {children && <div className="mt-1 text-zinc-500">{children}</div>}
    </PanelBody>
  );
}

type Loadable = { isError: boolean; error: unknown; isFetching: boolean; refetch: () => unknown };

/** Error state for the first failed query of a panel, retrying all failed ones. */
export function PanelError({ title, queries }: { title: string; queries: Loadable[] }) {
  const failed = queries.filter((q) => q.isError);
  return (
    <PanelBody>
      <ErrorState
        title={title}
        error={failed[0]?.error}
        onRetry={() => failed.forEach((q) => void q.refetch())}
        retrying={failed.some((q) => q.isFetching)}
      />
    </PanelBody>
  );
}

/** A titled block of a detail panel. */
export function PanelSection({
  title,
  children,
  action,
}: {
  title: string;
  children: React.ReactNode;
  action?: React.ReactNode;
}) {
  const id = `section-${title.toLowerCase().replace(/\W+/g, "-")}`;
  return (
    <section aria-labelledby={id} className="border-b border-zinc-200 px-5 py-4 last:border-b-0">
      <div className="mb-2 flex items-center justify-between gap-3">
        <h4 id={id} className="text-[13px] font-semibold text-zinc-500">
          {title}
        </h4>
        {action}
      </div>
      {children}
    </section>
  );
}

/** Key/value rows; values are numbers, paths and the like, so they are monospace. */
export function Pairs({ rows }: { rows: [string, React.ReactNode][] }) {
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
