"use client";

import { useEffect, useRef } from "react";
import { useParams } from "next/navigation";
import { X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { AnalysisDetailPanel } from "@/components/analyses/analysis-detail";
import { NewAnalysisPanel } from "@/components/analyses/new-analysis";
import { ComparisonEditor } from "@/components/comparisons/comparison-editor";
import { DatasetEditor } from "@/components/data/dataset-editor";
import { PoolEditor } from "@/components/data/pool-editor";
import { ModelDetailPanel } from "@/components/models/model-detail";
import { RunDetailPanel } from "@/components/models/run-detail";
import { TrainPanel } from "@/components/models/train-panel";
import { useActivePanel } from "@/components/panel";
import { panelParam, setPanel, type Panel, type PanelKind } from "@/lib/panel";

type PanelOf<K extends PanelKind> = Extract<Panel, { kind: K }>;
type Entry<K extends PanelKind> = {
  title: string;
  render: (experimentId: string, panel: PanelOf<K>) => React.ReactNode;
};

/** Every panel the experiment page can open. */
const PANELS: { [K in PanelKind]: Entry<K> } = {
  pool: {
    title: "Edit pool",
    render: (experimentId) => <PoolEditor experimentId={experimentId} />,
  },
  "new-dataset": {
    title: "New dataset",
    render: (experimentId, p) => (
      <DatasetEditor experimentId={experimentId} parentId={p.parentId} />
    ),
  },
  dataset: {
    title: "Edit dataset",
    render: (experimentId, p) => <DatasetEditor experimentId={experimentId} datasetId={p.id} />,
  },
  "new-comparison": {
    title: "New comparison",
    render: (experimentId) => <ComparisonEditor experimentId={experimentId} />,
  },
  comparison: {
    title: "Edit comparison",
    render: (experimentId, p) => <ComparisonEditor experimentId={experimentId} comparisonId={p.id} />,
  },
  train: {
    title: "Train models",
    render: (experimentId) => <TrainPanel experimentId={experimentId} />,
  },
  model: {
    title: "Model details",
    render: (experimentId, p) => <ModelDetailPanel experimentId={experimentId} modelId={p.id} />,
  },
  run: {
    title: "Run details",
    render: (experimentId, p) => <RunDetailPanel experimentId={experimentId} runId={p.id} />,
  },
  "new-analysis": {
    title: "New analysis",
    render: (experimentId, p) => (
      <NewAnalysisPanel experimentId={experimentId} modelIds={p.modelIds} />
    ),
  },
  analysis: {
    title: "Analysis",
    render: (experimentId, p) => (
      <AnalysisDetailPanel experimentId={experimentId} analysisId={p.id} />
    ),
  },
};

function entryOf<K extends PanelKind>(panel: PanelOf<K>): Entry<K> {
  return PANELS[panel.kind];
}

/** Docked at the right of the experiment page, next to the page (no overlay, nothing dimmed);
 *  full screen under lg. Escape closes it while focus is inside. */
export function SidePanel() {
  const { id } = useParams<{ id: string }>();
  const panel = useActivePanel();
  const key = panel && panelParam(panel);
  const ref = useRef<HTMLElement>(null);

  // Move focus into each panel as it opens, so Escape and Tab start there.
  useEffect(() => {
    if (key) ref.current?.focus({ preventScroll: true });
  }, [key]);

  if (!panel) return null;
  const entry = entryOf(panel);

  return (
    <aside
      ref={ref}
      tabIndex={-1}
      aria-labelledby="side-panel-title"
      data-testid="side-panel"
      data-panel={key}
      onKeyDown={(e) => {
        // Menus and dialogs inside handle their own Escape (and mark it handled); portaled
        // content is outside this element in the DOM.
        if (e.key === "Escape" && !e.defaultPrevented && e.currentTarget.contains(e.target as Node)) {
          setPanel(null);
        }
      }}
      className="fixed inset-0 z-40 flex flex-col bg-white outline-none lg:sticky lg:top-0 lg:z-auto lg:h-screen lg:w-[440px] lg:shrink-0 lg:border-l lg:border-zinc-200 xl:w-[520px]"
    >
      <header className="flex items-center justify-between gap-3 border-b border-zinc-200 px-5 py-3">
        <h2 id="side-panel-title" className="text-[15px] font-semibold">
          {entry.title}
        </h2>
        <Button variant="ghost" size="icon-sm" aria-label="Close panel" onClick={() => setPanel(null)}>
          <X aria-hidden />
        </Button>
      </header>
      {/* Keyed by the param, so opening another panel starts it fresh. */}
      <div key={key} className="flex min-h-0 flex-1 flex-col">
        {entry.render(id, panel)}
      </div>
    </aside>
  );
}
