import { format, parseISO } from "date-fns";

/** `2026-11-04T18:20:00+00:00` -> `Nov 4, 2026`, in the viewer's local time zone. */
export function formatDate(iso: string): string {
  return format(parseISO(iso), "MMM d, yyyy");
}

/** `2026-11-04T18:20:00+00:00` -> `Nov 4, 2026 10:20` (local time). */
export function formatDateTime(iso: string): string {
  return format(parseISO(iso), "MMM d, yyyy HH:mm");
}

/** `plural(1, "item")` -> `1 item`; `plural(3, "item")` -> `3 items`. */
export function plural(n: number, word: string): string {
  return `${n} ${word}${n === 1 ? "" : "s"}`;
}

type Counts = { dataset_count: number; model_count: number };

/** List row: `3 datasets · 8 models`. */
export function datasetsAndModels(e: Counts): string {
  return `${plural(e.dataset_count, "dataset")} · ${plural(e.model_count, "model")}`;
}

/** Experiment header: `Created Nov 4, 2026 · 3 datasets · 8 models`. */
export function experimentMeta(e: Counts & { created_at: string }): string {
  return `Created ${formatDate(e.created_at)} · ${datasetsAndModels(e)}`;
}

/** `45 s`, `3 min 05 s`, `2 h 10 min`. */
export function formatDuration(ms: number): string {
  const s = Math.max(0, Math.round(ms / 1000));
  if (s < 60) return `${s} s`;
  const pad = (n: number) => String(n).padStart(2, "0");
  if (s < 3600) return `${Math.floor(s / 60)} min ${pad(s % 60)} s`;
  return `${Math.floor(s / 3600)} h ${pad(Math.floor((s % 3600) / 60))} min`;
}
