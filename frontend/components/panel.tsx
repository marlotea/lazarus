"use client";

import { useSearchParams } from "next/navigation";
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
