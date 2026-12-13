import { useEffect, useMemo, useRef } from "react";
import { frameIndexAt, lightFor, vehiclesAt } from "../lib/replay";
import type { Geometry, Replay } from "../lib/types";

/** Vehicle sizes in metres, by kind index (car, motorcycle, truck). */
const SIZES: [number, number][] = [
  [4.3, 1.8],
  [2.0, 0.8],
  [9.0, 2.5],
];
const MOVING = ["#6cb6ff", "#5eead4", "#fbbf24"];
const QUEUED = "#ff5d6c";
const LIGHT = { green: "#34d399", yellow: "#ffc44d", red: "#ff5d6c" } as const;

interface Transform {
  scale: number;
  ox: number;
  oy: number;
}

function fit(geo: Geometry, w: number, h: number, pad = 10): Transform {
  const [x0, y0, x1, y1] = geo.view;
  const scale = Math.min((w - 2 * pad) / (x1 - x0), (h - 2 * pad) / (y1 - y0));
  // Centre the view; world y points north, screen y points down.
  const ox = (w - scale * (x1 - x0)) / 2 - scale * x0;
  const oy = (h - scale * (y1 - y0)) / 2 + scale * y1;
  return { scale, ox, oy };
}

function drawRoads(ctx: CanvasRenderingContext2D, geo: Geometry, tf: Transform) {
  const sx = (x: number) => tf.ox + tf.scale * x;
  const sy = (y: number) => tf.oy - tf.scale * y;
  const path = (pts: [number, number][]) => {
    ctx.beginPath();
    pts.forEach(([x, y], i) => (i ? ctx.lineTo(sx(x), sy(y)) : ctx.moveTo(sx(x), sy(y))));
  };
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  // Kerb, then asphalt, then a faint centre line on through lanes.
  for (const [colour, extra] of [
    ["#2a3242", 1.6],
    ["#1b2130", 0],
  ] as const) {
    ctx.strokeStyle = colour;
    for (const lane of geo.lanes) {
      ctx.lineWidth = Math.max(2, (lane.width + extra) * tf.scale);
      path(lane.shape);
      ctx.stroke();
    }
    ctx.fillStyle = colour;
    for (const j of geo.junctions) {
      if (j.shape.length < 3) continue;
      path(j.shape);
      ctx.closePath();
      ctx.fill();
    }
  }
  ctx.strokeStyle = "rgba(255,255,255,0.07)";
  ctx.lineWidth = 1;
  ctx.setLineDash([4, 6]);
  for (const lane of geo.lanes) {
    if (lane.internal) continue;
    path(lane.shape);
    ctx.stroke();
  }
  ctx.setLineDash([]);
}

interface Props {
  geometry: Geometry;
  replay: Replay | null;
  time: number;
  accent: string;
}

/** The four junctions with every vehicle and signal at `time`, drawn on a canvas. */
export function NetworkView({ geometry, replay, time, accent }: Props) {
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const roads = useRef<HTMLCanvasElement | null>(null);
  const size = useRef({ w: 0, h: 0, dpr: 1 });
  const draw = useRef<() => void>(() => {});

  const names = useMemo(() => geometry.junctions.map((j) => j.name), [geometry]);

  draw.current = () => {
    const el = canvas.current;
    const { w, h, dpr } = size.current;
    if (!el || !w || !h) return;
    const ctx = el.getContext("2d")!;
    const tf = fit(geometry, w, h);
    if (!roads.current || roads.current.width !== el.width || roads.current.height !== el.height) {
      const off = document.createElement("canvas");
      off.width = el.width;
      off.height = el.height;
      const octx = off.getContext("2d")!;
      octx.scale(dpr, dpr);
      drawRoads(octx, geometry, tf);
      roads.current = off;
    }
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, el.width, el.height);
    ctx.drawImage(roads.current, 0, 0);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (!replay) return;

    const sx = (x: number) => tf.ox + tf.scale * x;
    const sy = (y: number) => tf.oy - tf.scale * y;
    const frame = replay.frames[frameIndexAt(replay.frames, time)];

    // Vehicles: SUMO gives the front bumper and a compass heading.
    for (const v of vehiclesAt(replay, time)) {
      const [len, wid] = SIZES[v.kind] ?? SIZES[0];
      const rad = (v.angle * Math.PI) / 180;
      ctx.save();
      ctx.translate(sx(v.x), sy(v.y));
      ctx.rotate(Math.atan2(-Math.cos(rad), Math.sin(rad)));
      ctx.fillStyle = v.stopped ? QUEUED : MOVING[v.kind];
      const L = Math.max(3, len * tf.scale);
      const W = Math.max(1.6, wid * tf.scale);
      ctx.beginPath();
      ctx.roundRect(-L, -W / 2, L, W, Math.min(W / 2, 2));
      ctx.fill();
      ctx.restore();
    }

    // Signal heads and junction queues.
    const r = Math.max(2.5, 1.7 * tf.scale);
    geometry.junctions.forEach((j, k) => {
      for (const head of j.heads) {
        const light = lightFor(frame?.s[k], head.links);
        ctx.beginPath();
        ctx.arc(sx(head.pos[0]), sy(head.pos[1]), r, 0, Math.PI * 2);
        ctx.fillStyle = LIGHT[light];
        ctx.shadowColor = LIGHT[light];
        ctx.shadowBlur = 8;
        ctx.fill();
        ctx.shadowBlur = 0;
        ctx.lineWidth = 1.2;
        ctx.strokeStyle = "#0b0e14";
        ctx.stroke();
      }
      const q = frame?.q[k] ?? 0;
      const label = `${q}`;
      const cx = sx(j.center[0]);
      const cy = sy(j.center[1]);
      ctx.font = "600 11px ui-sans-serif, system-ui, sans-serif";
      const tw = ctx.measureText(label).width + 10;
      const bx = cx + 12;
      const by = cy - 26;
      ctx.fillStyle = q > 15 ? "rgba(255,93,108,0.92)" : "rgba(15,19,28,0.88)";
      ctx.strokeStyle = q > 15 ? "transparent" : accent;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(bx, by, tw, 17, 8);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#fff";
      ctx.fillText(label, bx + 5, by + 12.5);
    });
  };

  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect;
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      size.current = { w: width, h: height, dpr };
      if (canvas.current) {
        canvas.current.width = Math.round(width * dpr);
        canvas.current.height = Math.round(height * dpr);
      }
      roads.current = null;
      draw.current();
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    roads.current = null;
  }, [geometry]);

  useEffect(() => {
    draw.current();
  });

  return (
    <div className="network" ref={wrap}>
      <canvas ref={canvas} aria-label={`Map of ${names.join(", ")} junctions`} />
    </div>
  );
}
