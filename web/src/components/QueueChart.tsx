import { useMemo, useRef } from "react";
import { clock, queueSeries } from "../lib/replay";
import type { Replay } from "../lib/types";

interface Series {
  replay: Replay | null;
  colour: string;
}

interface Props {
  series: Series[];
  time: number;
  duration: number;
  onSeek: (t: number) => void;
}

const W = 1000;
const H = 220;
const PAD = { left: 44, right: 12, top: 14, bottom: 26 };

function smooth(points: [number, number][], window = 30): [number, number][] {
  // Moving average over `window` frames so the line shows the trend, not signal cycles.
  const out: [number, number][] = [];
  let sum = 0;
  for (let i = 0; i < points.length; i++) {
    sum += points[i][1];
    if (i >= window) sum -= points[i - window][1];
    out.push([points[i][0], sum / Math.min(i + 1, window)]);
  }
  return out;
}

/** Vehicles queued at the four junctions over the day, with the playhead. Click to seek. */
export function QueueChart({ series, time, duration, onSeek }: Props) {
  const svg = useRef<SVGSVGElement>(null);
  const lines = useMemo(
    () => series.map((s) => (s.replay ? smooth(queueSeries(s.replay)) : [])),
    [series],
  );
  const yMax = Math.max(10, ...lines.flat().map(([, q]) => q));
  const yTop = Math.ceil(yMax / 20) * 20;
  const span = Math.max(60, duration);
  const x = (t: number) => PAD.left + (t / span) * (W - PAD.left - PAD.right);
  const y = (q: number) => H - PAD.bottom - (q / yTop) * (H - PAD.top - PAD.bottom);

  const ticksX: number[] = [];
  const stepX = span > 3600 ? 900 : 600;
  for (let t = 0; t <= span; t += stepX) ticksX.push(t);
  const ticksY = [0, yTop / 2, yTop];

  const seek = (event: React.PointerEvent<SVGSVGElement>) => {
    const rect = svg.current!.getBoundingClientRect();
    const px = ((event.clientX - rect.left) / rect.width) * W;
    const t = ((px - PAD.left) / (W - PAD.left - PAD.right)) * span;
    onSeek(Math.max(0, Math.min(span, t)));
  };

  return (
    <svg
      ref={svg}
      className="chart"
      viewBox={`0 0 ${W} ${H}`}
      onPointerDown={(e) => {
        e.currentTarget.setPointerCapture(e.pointerId);
        seek(e);
      }}
      onPointerMove={(e) => e.buttons === 1 && seek(e)}
      role="img"
      aria-label="Queued vehicles over the simulated day"
    >
      {ticksY.map((q) => (
        <g key={q}>
          <line x1={PAD.left} x2={W - PAD.right} y1={y(q)} y2={y(q)} className="grid" />
          <text x={PAD.left - 8} y={y(q) + 4} textAnchor="end" className="tick">
            {q}
          </text>
        </g>
      ))}
      {ticksX.map((t) => (
        <text key={t} x={x(t)} y={H - 6} textAnchor="middle" className="tick">
          {clock(t).slice(0, 2)} min
        </text>
      ))}
      {lines.map((pts, i) =>
        pts.length ? (
          <g key={i}>
            <path
              d={`M${x(pts[0][0])},${y(0)} ${pts.map(([t, q]) => `L${x(t)},${y(q)}`).join(" ")} L${x(pts.at(-1)![0])},${y(0)}Z`}
              fill={series[i].colour}
              opacity={0.1}
            />
            <polyline
              points={pts.map(([t, q]) => `${x(t)},${y(q)}`).join(" ")}
              fill="none"
              stroke={series[i].colour}
              strokeWidth={2.2}
              vectorEffect="non-scaling-stroke"
            />
          </g>
        ) : null,
      )}
      <line x1={x(time)} x2={x(time)} y1={PAD.top - 6} y2={H - PAD.bottom} className="playhead" />
    </svg>
  );
}
