import { Suspense } from "react";
import {
  ExperimentsSidebar,
  ExperimentsSidebarSkeleton,
} from "@/components/experiments/experiments-sidebar";
import { PageMain } from "@/components/page-main";
import { SidePanel } from "@/components/side-panel";

/** Experiments sidebar | the page | the side panel (when the `panel` param names one). */
export default function ExperimentLayout({ children }: LayoutProps<"/experiments/[id]">) {
  return (
    <>
      {/* Both read the URL (Cache Components), so each streams in behind its own boundary. */}
      <Suspense fallback={<ExperimentsSidebarSkeleton />}>
        <ExperimentsSidebar />
      </Suspense>
      <PageMain>{children}</PageMain>
      <Suspense>
        <SidePanel />
      </Suspense>
    </>
  );
}
