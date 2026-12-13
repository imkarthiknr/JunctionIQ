/** Reading a replay at any moment: frame lookup, vehicle interpolation, signal colours. */
import type { Frame, Replay } from "./types";

export interface Vehicle {
  id: number;
  /** Front bumper, metres. */
  x: number;
  y: number;
  /** Heading in degrees, 0 = north, clockwise (SUMO's convention). */
  angle: number;
  kind: number;
  stopped: boolean;
}

export type Light = "green" | "yellow" | "red";

/** Index of the last frame at or before `t` (0 before the first frame). */
export function frameIndexAt(frames: Frame[], t: number): number {
  let lo = 0;
  let hi = frames.length - 1;
  if (hi < 0 || t <= frames[0].t) return 0;
  if (t >= frames[hi].t) return hi;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (frames[mid].t <= t) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

export function decodeVehicles(frame: Frame): Vehicle[] {
  const v = frame.v;
  const out: Vehicle[] = new Array(v.length / 5);
  for (let i = 0, k = 0; i < v.length; i += 5, k++) {
    out[k] = {
      id: v[i],
      x: v[i + 1] / 10,
      y: v[i + 2] / 10,
      angle: v[i + 3],
      kind: v[i + 4] >> 1,
      stopped: (v[i + 4] & 1) === 1,
    };
  }
  return out;
}

function lerpAngle(a: number, b: number, f: number): number {
  const d = ((((b - a) % 360) + 540) % 360) - 180; // shortest turn
  return (a + d * f + 360) % 360;
}

/**
 * Vehicles at time `t`, moving smoothly between recorded frames. A vehicle that appears
 * or leaves between two frames is shown where it was last recorded.
 */
export function vehiclesAt(replay: Replay, t: number): Vehicle[] {
  const frames = replay.frames;
  if (frames.length === 0) return [];
  const i = frameIndexAt(frames, t);
  const current = decodeVehicles(frames[i]);
  const next = frames[i + 1];
  if (!next || t <= frames[i].t) return current;
  const f = Math.min(1, (t - frames[i].t) / (next.t - frames[i].t));
  const later = new Map(decodeVehicles(next).map((v) => [v.id, v]));
  return current.map((v) => {
    const w = later.get(v.id);
    if (!w) return v;
    return {
      ...v,
      x: v.x + (w.x - v.x) * f,
      y: v.y + (w.y - v.y) * f,
      angle: lerpAngle(v.angle, w.angle, f),
      stopped: f < 0.5 ? v.stopped : w.stopped,
    };
  });
}

/** One colour for an approach lane from the junction's state string. */
export function lightFor(state: string | undefined, links: number[]): Light {
  if (!state) return "red";
  let yellow = false;
  for (const i of links) {
    const ch = state[i];
    if (ch === "G" || ch === "g") return "green";
    if (ch === "y" || ch === "Y") yellow = true;
  }
  return yellow ? "yellow" : "red";
}

export function totalQueue(frame: Frame | undefined): number {
  return frame ? frame.q.reduce((a, b) => a + b, 0) : 0;
}

/** Queued vehicles over time, as [t, queue] pairs. */
export function queueSeries(replay: Replay): [number, number][] {
  return replay.frames.map((f) => [f.t, totalQueue(f)]);
}

export function lastTime(replay: Replay | null | undefined): number {
  return replay?.frames.at(-1)?.t ?? 0;
}

export function clock(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  const m = Math.floor(s / 60);
  return `${String(m).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

/** "62% shorter" style comparison of `ours` against `theirs` (lower is better). */
export function improvement(ours: number, theirs: number): number {
  if (!theirs) return 0;
  return Math.round((1 - ours / theirs) * 100);
}
