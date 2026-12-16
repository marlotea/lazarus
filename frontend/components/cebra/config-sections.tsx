"use client";

import type { Control, FieldValues, Path } from "react-hook-form";
import { FormField, FormItem, FormMessage } from "@/components/ui/form";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { SchemaField } from "@/components/cebra/SchemaField";
import {
  MODES,
  initialValue,
  type FieldValue,
  type JsonSchema,
  type Mode,
} from "@/lib/schema-form";
import { cn } from "@/lib/utils";

/** A titled block of a form panel. */
export function FormSection({
  title,
  children,
  className,
}: {
  title: string;
  children: React.ReactNode;
  className?: string;
}) {
  const id = `section-${title.toLowerCase().replace(/\W+/g, "-")}`;
  return (
    <section aria-labelledby={id} className={cn("border-b border-zinc-200 px-5 py-5", className)}>
      <h3 id={id} className="mb-3 text-[15px] font-semibold">
        {title}
      </h3>
      {children}
    </section>
  );
}

/** Initial values of every mode's params, so a value typed in one mode survives a switch. */
export function allModeParams(modeSchemas: Record<Mode, JsonSchema>): Record<string, FieldValue> {
  const params: Record<string, FieldValue> = {};
  for (const m of MODES) {
    for (const [key, s] of Object.entries(modeSchemas[m.value].properties ?? {})) {
      if (!(key in params)) params[key] = initialValue(s);
    }
  }
  return params;
}

/** Initial values of one schema's properties. */
export function schemaDefaults(schema: JsonSchema): Record<string, FieldValue> {
  return Object.fromEntries(
    Object.entries(schema.properties ?? {}).map(([key, s]) => [key, initialValue(s)]),
  );
}

/** Mode, Behaviour labels and Model and training: a CEBRA config held under `mode` and
 *  `params.*` of the form. */
export function CebraConfigSections<T extends FieldValues>({
  control,
  modeSchemas,
  mode,
  onModeChange,
  className,
}: {
  control: Control<T>;
  modeSchemas: Record<Mode, JsonSchema>;
  mode: Mode;
  onModeChange: (mode: Mode) => void;
  /** Of the last section, Model and training. */
  className?: string;
}) {
  const modeProps = Object.entries(modeSchemas[mode].properties ?? {});
  const labelProps = modeProps.filter(([, s]) => s["x-group"] === "labels");
  const modelProps = modeProps.filter(([, s]) => s["x-group"] !== "labels");
  const modeInfo = MODES.find((m) => m.value === mode)!;
  const field = (key: string) => `params.${key}` as Path<T>;

  return (
    <>
      <FormSection title="Mode">
        <FormField
          control={control}
          name={"mode" as Path<T>}
          render={() => (
            <FormItem className="gap-0">
              <ToggleGroup
                type="single"
                variant="outline"
                spacing={0}
                value={mode}
                onValueChange={(v) => {
                  if (v) onModeChange(v as Mode);
                }}
                aria-label="Mode"
                aria-describedby="mode-hint"
              >
                {MODES.map((m) => (
                  <ToggleGroupItem key={m.value} value={m.value} className="px-4">
                    {m.label}
                  </ToggleGroupItem>
                ))}
              </ToggleGroup>
              <p id="mode-hint" className="mt-2 text-zinc-500" data-testid="mode-hint">
                {modeInfo.hint}
              </p>
              <FormMessage className="mt-1 text-xs" />
            </FormItem>
          )}
        />
      </FormSection>

      {labelProps.length > 0 && (
        <FormSection title="Behaviour labels">
          <div className="grid gap-x-5 gap-y-4 sm:grid-cols-2">
            {labelProps.map(([key, s]) => (
              <SchemaField key={key} name={field(key)} schema={s} control={control} />
            ))}
          </div>
        </FormSection>
      )}

      <FormSection title="Model and training" className={className}>
        <div className="grid gap-x-5 gap-y-4 sm:grid-cols-2">
          {modelProps.map(([key, s]) => (
            <SchemaField key={key} name={field(key)} schema={s} control={control} />
          ))}
        </div>
      </FormSection>
    </>
  );
}
