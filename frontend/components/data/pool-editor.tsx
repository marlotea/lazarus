"use client";

import { useState } from "react";
import { useForm, useWatch } from "react-hook-form";
import { useMutation } from "@tanstack/react-query";
import { Loader2 } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Form } from "@/components/ui/form";
import { SchemaField } from "@/components/cebra/SchemaField";
import { CatalogBrowser } from "@/components/data/catalog-browser";
import { PanelBody, PanelError, PanelFooter, PanelLoading } from "@/components/panel";
import {
  ApiError,
  api,
  errorMessage,
  type CatalogItem,
  type ItemRef,
  type Pool,
} from "@/lib/api";
import { plural } from "@/lib/format";
import { itemKey } from "@/lib/group-items";
import { setPanel } from "@/lib/panel";
import { useCebraSchema, useExperimentData, useRefreshExperiment } from "@/lib/queries";
import {
  binningSummary,
  errorDetails,
  fieldFromLoc,
  toSubmitObject,
  type FieldValue,
  type JsonSchema,
} from "@/lib/schema-form";

type Values = { binning: Record<string, FieldValue> };

/** Side panel: the pool's sessions x regions and its binning defaults. */
export function PoolEditor({ experimentId }: { experimentId: string }) {
  const data = useExperimentData(experimentId);
  const schema = useCebraSchema();
  if (data.isError || schema.isError) {
    return <PanelError title="Could not load the pool" queries={[data, schema]} />;
  }
  if (!data.data || !schema.data) return <PanelLoading />;
  return (
    <PoolForm
      experimentId={experimentId}
      pool={data.data.pool}
      schema={schema.data.binning as JsonSchema}
    />
  );
}

function PoolForm({
  experimentId,
  pool,
  schema,
}: {
  experimentId: string;
  pool: Pool;
  schema: JsonSchema;
}) {
  const refresh = useRefreshExperiment(experimentId);
  const props = Object.entries(schema.properties ?? {});
  const [items, setItems] = useState<ReadonlyMap<string, ItemRef>>(() => {
    const refs = pool.sources.map(({ eid, region }) => ({ eid, region }));
    return new Map(refs.map((r) => [itemKey(r), r]));
  });
  const form = useForm<Values>({
    defaultValues: {
      binning: Object.fromEntries(
        props.map(([k]) => [k, String(pool.binning[k as keyof Pool["binning"]])]),
      ),
    },
  });
  const binning = useWatch({ control: form.control, name: "binning" });
  const sessions = new Set([...items.values()].map((i) => i.eid)).size;

  function toggle(rows: CatalogItem[], checked: boolean) {
    setItems((prev) => {
      const next = new Map(prev);
      for (const { eid, region } of rows) {
        if (checked) next.set(itemKey({ eid, region }), { eid, region });
        else next.delete(itemKey({ eid, region }));
      }
      return next;
    });
  }

  const save = useMutation({
    mutationFn: (values: Values) =>
      api.experiments.savePool(experimentId, {
        items: [...items.values()],
        binning: toSubmitObject(schema, values.binning) as Pool["binning"],
      }),
    onSuccess: async () => {
      toast.success("Saved the pool");
      setPanel(null);
      await refresh();
    },
    onError: (err) => {
      if (err instanceof ApiError && err.status === 422) {
        const other: string[] = [];
        for (const d of errorDetails(err.body)) {
          const field = fieldFromLoc(d.loc);
          if (field?.startsWith("binning.")) {
            form.setError(field as `binning.${string}`, { message: d.msg ?? "Invalid value" });
          } else other.push(d.msg ?? "Invalid request");
        }
        if (other.length) toast.error(other.join(". "));
        return;
      }
      toast.error(errorMessage(err, "Could not save the pool"));
    },
  });

  return (
    <Form {...form}>
      <form
        onSubmit={form.handleSubmit((v) => save.mutate(v))}
        noValidate
        className="flex min-h-0 flex-1 flex-col"
        data-testid="pool-editor"
      >
        <PanelBody>
          <section className="border-b border-zinc-200 px-5 py-5" aria-labelledby="pool-binning">
            <h3 id="pool-binning" className="text-[15px] font-semibold">
              Binning
            </h3>
            <p className="mt-0.5 mb-3 font-mono text-xs text-zinc-500">
              {binningSummary(binning)}
            </p>
            <div className="grid gap-x-5 gap-y-4 sm:grid-cols-2">
              {props.map(([key, s]) => (
                <SchemaField key={key} name={`binning.${key}`} schema={s} control={form.control} />
              ))}
            </div>
          </section>
          <section className="px-5 py-5" aria-labelledby="pool-items">
            <h3 id="pool-items" className="mb-3 text-[15px] font-semibold">
              Sessions and regions
            </h3>
            <CatalogBrowser selected={items} onCheckedChange={toggle} />
          </section>
        </PanelBody>
        <PanelFooter>
          <p className="text-[13px] text-zinc-600" aria-live="polite" data-testid="pool-counts">
            {plural(items.size, "item")} · {plural(sessions, "session")}
          </p>
          <div className="flex gap-2">
            <Button type="button" variant="outline" onClick={() => setPanel(null)}>
              Cancel
            </Button>
            <Button type="submit" disabled={save.isPending}>
              {save.isPending && <Loader2 className="animate-spin" aria-hidden />}
              Save
            </Button>
          </div>
        </PanelFooter>
      </form>
    </Form>
  );
}
