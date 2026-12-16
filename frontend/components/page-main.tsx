/** The page column next to the sidebars: shrinks when the side panel is open. */
export function PageMain({ children }: { children: React.ReactNode }) {
  return (
    <main className="min-w-0 flex-1">
      <div className="mx-auto w-full max-w-[1080px] px-4 py-7 md:px-8 xl:px-10">{children}</div>
    </main>
  );
}
