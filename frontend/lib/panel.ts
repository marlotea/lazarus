// The experiment page's side panel lives in the `panel` search param, so a panel survives a
// reload and has a link. Opening one replaces the current one.

export type Panel =
  | { kind: "pool" }
  | { kind: "new-dataset"; parentId?: string }
  | { kind: "dataset"; id: string }
  | { kind: "new-comparison" }
  | { kind: "comparison"; id: string }
  | { kind: "train" }
  | { kind: "model"; id: string }
  | { kind: "run"; id: string }
  | { kind: "new-analysis"; modelIds?: string[] }
  | { kind: "analysis"; id: string };

export type PanelKind = Panel["kind"];

export const PANEL_PARAM = "panel";

const BARE: readonly string[] = ["pool", "new-comparison", "train"];
const WITH_ID: readonly string[] = ["dataset", "comparison", "model", "run", "analysis"];

/** `train` -> `{kind: "train"}`, `run:<id>` -> `{kind: "run", id}`, `new-dataset:<id>` ->
 *  a new dataset under that parent, `new-analysis:<id>,<id>` -> a new analysis with those
 *  models on side A; null when absent or not a panel. */
export function parsePanel(value: string | null): Panel | null {
  const [kind, ...rest] = (value ?? "").split(":");
  const arg = rest.join(":");
  if (kind === "new-dataset") return arg ? { kind, parentId: arg } : { kind };
  if (kind === "new-analysis") return arg ? { kind, modelIds: arg.split(",") } : { kind };
  if (BARE.includes(kind) && !rest.length) return { kind } as Panel;
  if (WITH_ID.includes(kind) && arg) return { kind, id: arg } as Panel;
  return null;
}

export function panelParam(panel: Panel): string {
  const arg =
    panel.kind === "new-dataset"
      ? panel.parentId
      : panel.kind === "new-analysis"
        ? panel.modelIds?.join(",")
        : "id" in panel
          ? panel.id
          : undefined;
  return arg ? `${panel.kind}:${arg}` : panel.kind;
}

/** Open `panel` (or close with null) on the current page. Next.js syncs `useSearchParams` with
 *  `history.replaceState`, so this needs no server round trip. */
export function setPanel(panel: Panel | null): void {
  const url = new URL(window.location.href);
  if (panel) url.searchParams.set(PANEL_PARAM, panelParam(panel));
  else url.searchParams.delete(PANEL_PARAM);
  window.history.replaceState(null, "", url);
}
