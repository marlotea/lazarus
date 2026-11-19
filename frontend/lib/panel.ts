// The experiment page's side panel lives in the `panel` search param, so a panel survives a
// reload and has a link. Opening one replaces the current one.

export type Panel =
  | { kind: "new-comparison" }
  | { kind: "comparison"; id: string }
  | { kind: "new-run" }
  | { kind: "run"; id: string };

export type PanelKind = Panel["kind"];

export const PANEL_PARAM = "panel";

/** `new-run` -> `{kind: "new-run"}`, `run:<id>` -> `{kind: "run", id}`; null when absent or
 *  not a panel. */
export function parsePanel(value: string | null): Panel | null {
  if (value === "new-comparison" || value === "new-run") return { kind: value };
  const m = /^(comparison|run):(.+)$/.exec(value ?? "");
  if (!m) return null;
  return { kind: m[1] as "comparison" | "run", id: m[2] };
}

export function panelParam(panel: Panel): string {
  return "id" in panel ? `${panel.kind}:${panel.id}` : panel.kind;
}

/** Open `panel` (or close with null) on the current page. Next.js syncs `useSearchParams` with
 *  `history.replaceState`, so this needs no server round trip. */
export function setPanel(panel: Panel | null): void {
  const url = new URL(window.location.href);
  if (panel) url.searchParams.set(PANEL_PARAM, panelParam(panel));
  else url.searchParams.delete(PANEL_PARAM);
  window.history.replaceState(null, "", url);
}
