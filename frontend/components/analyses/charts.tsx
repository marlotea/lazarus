"use client";

// Hand-written SVG charts of an analysis result: the distance matrix, the MDS map of the
// embeddings and their mean distance profiles. Sides are coloured A blue, B orange (and
// always named in a legend); the matrix uses one blue ramp, light = close.

import { useState } from "react";
import type { AnalysisResult } from "@/lib/api";
import {
  BLUES,
  SIDE_COLORS,
  cloudLabels,
  extent,
  formatDistance,
  linear,
  rampColor,
} from "@/lib/analyses";

type Tip = { x: number; y: number; lines: string[] } | null;

/** The hover box, placed in the chart's own coordinates (the wrapper is `relative`). */
function Tooltip({ tip, width }: { tip: Tip; width: number }) {
  if (!tip) return null;
  const left = Math.min(tip.x + 12, width - 180);
  return (
    <div
      role="status"
      className="pointer-events-none absolute z-10 w-max max-w-[220px] rounded-md border border-zinc-200 bg-white px-2.5 py-1.5 text-xs shadow-sm"
      style={{ left: Math.max(0, left), top: Math.max(0, tip.y - 8) }}
    >
      {tip.lines.map((l, i) => (
        <p key={i} className={i === 0 ? "font-medium text-zinc-950" : "font-mono text-zinc-600"}>
          {l}
        </p>
      ))}
    </div>
  );
}

export function SideLegend({ labels }: { labels: { a: string; b: string } }) {
  return (
    <ul className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-zinc-600" role="list">
      {(["A", "B"] as const).map((s) => (
        <li key={s} className="flex items-center gap-1.5">
          <span
            className="inline-block size-2.5 rounded-full"
            style={{ background: SIDE_COLORS[s] }}
            aria-hidden
          />
          <span className="font-semibold text-zinc-950">{s}</span>
          {s === "A" ? labels.a : labels.b}
        </li>
      ))}
    </ul>
  );
}

const MATRIX_SIZE = 300;
const LABEL_W = 34;

/** Every pair's distance; A's seeds first, so a difference shows as two light diagonal blocks
 *  and darker off-diagonal ones. */
export function DistanceMatrix({ result }: { result: AnalysisResult }) {
  const [tip, setTip] = useState<Tip>(null);
  const n = result.distances.length;
  const labels = cloudLabels(result);
  const short = result.sides.map((s, i) => `${s}${result.seeds[i]}`);
  const off = result.distances.flatMap((row, i) => row.filter((_, j) => j !== i));
  const [lo, hi] = extent(off);
  const t = linear([lo, hi], [0, 1]);
  const cell = MATRIX_SIZE / n;
  const gap = n > 24 ? 1 : 2;
  const nA = result.sides.filter((s) => s === "A").length;
  const width = LABEL_W + MATRIX_SIZE;

  return (
    <figure className="grid gap-2" data-testid="distance-matrix">
      <div className="relative" style={{ width }} onMouseLeave={() => setTip(null)}>
        <svg
          width={width}
          height={LABEL_W + MATRIX_SIZE}
          role="img"
          aria-label={`Distance matrix of ${n} embeddings`}
          className="max-w-full"
        >
          {short.map((s, i) => (
            <g key={i} className="fill-zinc-500 font-mono" fontSize={n > 16 ? 8 : 10}>
              <text x={LABEL_W - 4} y={LABEL_W + (i + 0.5) * cell} textAnchor="end" dy="0.35em">
                {s}
              </text>
              <text x={LABEL_W + (i + 0.5) * cell} y={LABEL_W - 6} textAnchor="middle">
                {s}
              </text>
            </g>
          ))}
          {result.distances.map((row, i) =>
            row.map((d, j) => (
              <rect
                key={`${i}-${j}`}
                x={LABEL_W + j * cell + gap / 2}
                y={LABEL_W + i * cell + gap / 2}
                width={Math.max(1, cell - gap)}
                height={Math.max(1, cell - gap)}
                rx={Math.min(3, cell / 6)}
                fill={i === j ? "#f4f4f5" : rampColor(t(d))}
                onMouseEnter={() =>
                  setTip({
                    x: LABEL_W + (j + 1) * cell,
                    y: LABEL_W + i * cell,
                    lines: [`${labels[i]} ↔ ${labels[j]}`, `D = ${formatDistance(d)}`],
                  })
                }
              />
            )),
          )}
          {/* The A / B boundary. */}
          <g stroke="#18181b" strokeWidth={1.5}>
            <line
              x1={LABEL_W + nA * cell}
              x2={LABEL_W + nA * cell}
              y1={LABEL_W}
              y2={LABEL_W + MATRIX_SIZE}
            />
            <line
              y1={LABEL_W + nA * cell}
              y2={LABEL_W + nA * cell}
              x1={LABEL_W}
              x2={LABEL_W + MATRIX_SIZE}
            />
          </g>
        </svg>
        <Tooltip tip={tip} width={width} />
      </div>
      <figcaption className="flex items-center gap-2 text-xs text-zinc-500">
        <span className="font-mono">{formatDistance(lo)}</span>
        <span
          className="h-2.5 w-32 rounded-sm"
          style={{ background: `linear-gradient(to right, ${BLUES.join(", ")})` }}
          aria-hidden
        />
        <span className="font-mono">{formatDistance(hi)}</span>
        <span>distance between embeddings</span>
      </figcaption>
    </figure>
  );
}

const MAP_W = 340;
const MAP_H = 240;
const PAD = 16;

/** The embeddings placed so their distances on the page approximate D (classical MDS). */
export function EmbeddingMap({
  result,
  labels,
}: {
  result: AnalysisResult;
  labels: { a: string; b: string };
}) {
  const [tip, setTip] = useState<Tip>(null);
  const names = cloudLabels(result);
  const xs = result.mds.map((p) => p[0]);
  const ys = result.mds.map((p) => p[1]);
  // One scale for both axes, so distances on the page are not stretched.
  const [x0, x1] = extent(xs, 0.08);
  const [y0, y1] = extent(ys, 0.08);
  const k = Math.min((MAP_W - 2 * PAD) / (x1 - x0 || 1), (MAP_H - 2 * PAD) / (y1 - y0 || 1));
  const cx = (MAP_W - k * (x1 + x0)) / 2;
  const cy = (MAP_H + k * (y1 + y0)) / 2;
  const px = (x: number) => cx + k * x;
  const py = (y: number) => cy - k * y;

  return (
    <figure className="grid gap-2" data-testid="embedding-map">
      <SideLegend labels={labels} />
      <div className="relative" style={{ width: MAP_W }} onMouseLeave={() => setTip(null)}>
        <svg
          width={MAP_W}
          height={MAP_H}
          role="img"
          aria-label="Map of the embeddings"
          className="max-w-full rounded-md border border-zinc-200 bg-zinc-50/50"
        >
          {result.mds.map(([x, y], i) => (
            <g key={i}>
              <circle
                cx={px(x)}
                cy={py(y)}
                r={5}
                fill={SIDE_COLORS[result.sides[i]]}
                stroke="#fff"
                strokeWidth={2}
              />
              <text
                x={px(x) + 8}
                y={py(y)}
                dy="0.35em"
                fontSize={10}
                className="fill-zinc-500 font-mono"
              >
                {result.seeds[i]}
              </text>
              {/* Hit target bigger than the mark. */}
              <circle
                cx={px(x)}
                cy={py(y)}
                r={12}
                fill="transparent"
                onMouseEnter={() =>
                  setTip({
                    x: px(x),
                    y: py(y),
                    lines: [
                      names[i],
                      `${result.n_points[i]} points`,
                      `cluster ${result.clusters[i] < 0 ? "none" : result.clusters[i]}`,
                    ],
                  })
                }
              />
            </g>
          ))}
        </svg>
        <Tooltip tip={tip} width={MAP_W} />
      </div>
      <figcaption className="text-xs text-zinc-500">
        Each dot is one embedding, labelled by its seed. Distances on the page approximate the
        distances in the matrix; the axes have no units.
      </figcaption>
    </figure>
  );
}

const PROF_W = 340;
const PROF_H = 200;
const M = { top: 8, right: 8, bottom: 26, left: 44 };

/** Each embedding's mean distance profile: at quantile q, the typical q-quantile of a point's
 *  distances to the rest. Higher curves mean a more spread-out embedding. */
export function ProfileChart({
  result,
  labels,
}: {
  result: AnalysisResult;
  labels: { a: string; b: string };
}) {
  const [hover, setHover] = useState<number | null>(null);
  const q = result.mean_profiles[0]?.length ?? 0;
  const levels = Array.from({ length: q }, (_, i) => (q > 1 ? i / (q - 1) : 0));
  const [ylo, yhi] = extent(result.mean_profiles.flat());
  const x = linear([0, 1], [M.left, PROF_W - M.right]);
  const y = linear([Math.min(0, ylo), yhi], [PROF_H - M.bottom, M.top]);
  const ticks = [0, 0.5, 1].map((f) => Math.min(0, ylo) + f * (yhi - Math.min(0, ylo)));
  const path = (profile: number[]) =>
    profile.map((v, i) => `${i ? "L" : "M"}${x(levels[i]).toFixed(1)},${y(v).toFixed(1)}`).join("");

  const sideStats = (i: number, side: "A" | "B") => {
    const vals = result.mean_profiles.filter((_, c) => result.sides[c] === side).map((p) => p[i]);
    const mean = vals.reduce((s, v) => s + v, 0) / vals.length;
    const range = `${formatDistance(Math.min(...vals))}–${formatDistance(Math.max(...vals))}`;
    return `${side}: ${formatDistance(mean)} (${range})`;
  };

  return (
    <figure className="grid gap-2" data-testid="profile-chart">
      <SideLegend labels={labels} />
      <div className="relative" style={{ width: PROF_W }} onMouseLeave={() => setHover(null)}>
        <svg
          width={PROF_W}
          height={PROF_H}
          role="img"
          aria-label="Mean distance profile of each embedding"
          className="max-w-full"
          onMouseMove={(e) => {
            const box = e.currentTarget.getBoundingClientRect();
            const frac = (e.clientX - box.left - M.left) / (PROF_W - M.left - M.right);
            setHover(frac < 0 || frac > 1 ? null : Math.round(frac * (q - 1)));
          }}
        >
          {ticks.map((v) => (
            <g key={v}>
              <line
                x1={M.left}
                x2={PROF_W - M.right}
                y1={y(v)}
                y2={y(v)}
                stroke="#e4e4e7"
                strokeWidth={1}
              />
              <text
                x={M.left - 6}
                y={y(v)}
                dy="0.35em"
                textAnchor="end"
                fontSize={10}
                className="fill-zinc-500 font-mono"
              >
                {formatDistance(v)}
              </text>
            </g>
          ))}
          {[0, 0.5, 1].map((v) => (
            <text
              key={v}
              x={x(v)}
              y={PROF_H - 8}
              textAnchor="middle"
              fontSize={10}
              className="fill-zinc-500 font-mono"
            >
              {v}
            </text>
          ))}
          {result.mean_profiles.map((p, i) => (
            <path
              key={i}
              d={path(p)}
              fill="none"
              stroke={SIDE_COLORS[result.sides[i]]}
              strokeWidth={2}
              strokeOpacity={0.8}
              strokeLinejoin="round"
            />
          ))}
          {hover !== null && (
            <line
              x1={x(levels[hover])}
              x2={x(levels[hover])}
              y1={M.top}
              y2={PROF_H - M.bottom}
              stroke="#71717a"
              strokeWidth={1}
            />
          )}
        </svg>
        {hover !== null && (
          <Tooltip
            width={PROF_W}
            tip={{
              x: x(levels[hover]),
              y: M.top,
              lines: [
                `quantile ${levels[hover].toFixed(2)}`,
                sideStats(hover, "A"),
                sideStats(hover, "B"),
              ],
            }}
          />
        )}
      </div>
      <figcaption className="text-xs text-zinc-500">
        Quantile of each point&apos;s distances to the others (x), averaged over the points (y);
        one line per embedding. A curve higher up means a more spread-out embedding.
      </figcaption>
    </figure>
  );
}
