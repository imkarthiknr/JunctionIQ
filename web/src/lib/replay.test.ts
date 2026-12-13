import { describe, expect, it } from "vitest";
import {
  clock,
  decodeVehicles,
  frameIndexAt,
  improvement,
  lightFor,
  queueSeries,
  vehiclesAt,
} from "./replay";
import type { Frame, Replay } from "./types";

const frame = (t: number, v: number[], q = [0, 0, 0, 0]): Frame => ({
  t,
  v,
  s: ["GGrr", "rrGG", "yyrr", "rrrr"],
  q,
  n: v.length / 5,
  a: 0,
  tt: 0,
});

const replay = (frames: Frame[]): Replay => ({
  format: 1,
  policy: "dqn",
  label: "Double DQN (ours)",
  seed: 1,
  scale: 1,
  every: 2,
  metrics: {} as Replay["metrics"],
  frames,
});

describe("frameIndexAt", () => {
  const frames = [frame(2, []), frame(4, []), frame(6, [])];
  it("finds the last frame at or before t", () => {
    expect(frameIndexAt(frames, 0)).toBe(0);
    expect(frameIndexAt(frames, 4)).toBe(1);
    expect(frameIndexAt(frames, 5.9)).toBe(1);
    expect(frameIndexAt(frames, 99)).toBe(2);
  });
});

describe("vehicles", () => {
  it("decodes decimetres, kind and stopped flag", () => {
    const [v] = decodeVehicles(frame(1, [7, 105, -20, 90, 3]));
    expect(v).toEqual({ id: 7, x: 10.5, y: -2, angle: 90, kind: 1, stopped: true });
  });

  it("interpolates position and takes the short way round", () => {
    const r = replay([frame(0, [1, 0, 0, 350, 0]), frame(2, [1, 100, 0, 10, 0])]);
    const [v] = vehiclesAt(r, 1);
    expect(v.x).toBeCloseTo(5);
    expect(v.angle).toBeCloseTo(0);
  });

  it("keeps a vehicle that leaves where it was last seen", () => {
    const r = replay([frame(0, [1, 0, 0, 0, 0]), frame(2, [])]);
    expect(vehiclesAt(r, 1)).toHaveLength(1);
  });
});

describe("signals and numbers", () => {
  it("colours an approach by its best signal", () => {
    expect(lightFor("rGr", [0, 1])).toBe("green");
    expect(lightFor("ryr", [0, 1])).toBe("yellow");
    expect(lightFor("rrG", [0, 1])).toBe("red");
  });

  it("sums the queue per frame", () => {
    expect(queueSeries(replay([frame(0, [], [1, 2, 3, 4])]))).toEqual([[0, 10]]);
  });

  it("formats clock and improvement", () => {
    expect(clock(125)).toBe("02:05");
    expect(improvement(140, 400)).toBe(65);
  });
});
