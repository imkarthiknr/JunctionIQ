/** Data shapes written by `junctioniq.replay` (format 1). Positions are in metres. */

export type Point = [number, number];

export interface Lane {
  id: string;
  shape: Point[];
  width: number;
  internal: boolean;
  name: string;
}

export interface SignalHead {
  lane: string;
  pos: Point;
  /** Signal indices in the junction's state string that this approach lane controls. */
  links: number[];
}

export interface Junction {
  id: string;
  name: string;
  center: Point;
  shape: Point[];
  heads: SignalHead[];
  phases: string[];
}

export interface Geometry {
  format: number;
  scenario: string;
  /** [xMin, yMin, xMax, yMax] around the junctions. */
  view: [number, number, number, number];
  lanes: Lane[];
  junctions: Junction[];
  nodes: Point[];
  vehicle_kinds: string[];
}

export interface Frame {
  /** Simulated second. */
  t: number;
  /** Flat [id, x dm, y dm, angle deg, kind * 2 + stopped] per vehicle. */
  v: number[];
  /** Signal state string per junction (SUMO's rRyYgG letters). */
  s: string[];
  /** Queued vehicles per junction. */
  q: number[];
  /** Vehicles in the network. */
  n: number;
  /** Vehicles that have arrived. */
  a: number;
  /** Mean travel time of arrived vehicles so far (s). */
  tt: number;
}

export interface DayMetrics {
  vehicles: number;
  arrived: number;
  still_in_network: number;
  teleported: number;
  mean_travel_time_s: number;
  mean_stopped_time_s: number;
  mean_junction_queue: number;
  max_junction_queue: number;
  signal_switches: number;
  simulated_s: number;
}

export interface Replay {
  format: number;
  policy: string;
  label: string;
  seed: number;
  scale: number;
  every: number;
  metrics: DayMetrics;
  frames: Frame[];
}

export interface Policy {
  id: string;
  label: string;
}

export interface Stat {
  mean: number;
  std: number;
}

export interface PublishedResult {
  label: string;
  days: number;
  mean_travel_time_s: Stat;
  mean_stopped_time_s: Stat;
  mean_junction_queue: Stat;
  max_junction_queue: Stat;
  teleported: Stat;
  still_in_network: Stat;
}

export interface Manifest {
  format: number;
  version: string;
  scenario: string;
  policies: Policy[];
  seeds: number[];
  scale: number;
  every: number;
  replays: { file: string; policy: string; label: string; seed: number; scale: number }[];
  results: string | null;
}
