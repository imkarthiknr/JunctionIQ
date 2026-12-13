"""Replays for the web dashboard: the road network's shape and a per-second record of a day.

A replay is plain JSON, small enough to serve as a static file:

- ``geometry(scenario)`` gives the lanes, junction outlines and signal heads in metres, plus
  a view box around the four junctions.
- ``record_day(...)`` simulates one day with one controller and keeps, for every second,
  each vehicle near the junctions (position, heading, type, stopped or not), every signal's
  state, the queue at each junction and the running totals.

``export_demo(...)`` writes everything the static dashboard needs into one folder.
"""

from __future__ import annotations

import csv
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from junctioniq import __version__
from junctioniq import scenario as scenarios
from junctioniq.evaluate import METRICS, PolicySpec, make_env, run_episode
from junctioniq.sim.env import JunctionEnv, read_junctions

FORMAT_VERSION = 1
VEHICLE_KINDS = ["car", "motorcycle", "truck"]
STOPPED_SPEED = 0.1  # m/s
VIEW_MARGIN_M = 140.0  # metres of road shown around the outermost junctions
RECORD_MARGIN_M = 30.0  # vehicles this far outside the view are still recorded


def _pt(xy) -> list[float]:
    return [round(float(xy[0]), 1), round(float(xy[1]), 1)]


def geometry(scenario: str | Path = "kowdenahalli") -> dict:
    """Lanes, junction outlines, signal heads and the view box, in network metres."""
    import sumolib

    sc = scenarios.load(scenario)
    net = sumolib.net.readNet(str(sc.net), withInternal=True)
    lanes = []
    for edge in net.getEdges(withInternal=True):
        internal = edge.getFunction() == "internal"
        for lane in edge.getLanes():
            lanes.append(
                {
                    "id": lane.getID(),
                    "shape": [_pt(p) for p in lane.getShape()],
                    "width": round(lane.getWidth(), 2),
                    "internal": internal,
                    "name": edge.getName() or "",
                }
            )
    lane_shapes = {lane["id"]: lane["shape"] for lane in lanes}

    junctions = []
    for j in read_junctions(sc.net, sc.junctions):
        node = net.getNode(j.id)
        heads = []
        for lane_id in j.in_lanes:
            shape = lane_shapes[lane_id]
            end, before = np.array(shape[-1]), np.array(shape[-2])
            direction = end - before
            direction /= max(1e-6, float(np.linalg.norm(direction)))
            # A little behind the stop line, so the head sits on the approach lane.
            heads.append(
                {
                    "lane": lane_id,
                    "pos": _pt(end - 2.0 * direction),
                    "links": [i for i, (inc, _) in enumerate(j.links) if inc == lane_id],
                }
            )
        junctions.append(
            {
                "id": j.id,
                "name": j.name,
                "center": _pt(node.getCoord()),
                "shape": [_pt(p) for p in node.getShape()],
                "heads": heads,
                "phases": j.greens,
            }
        )
    centers = np.array([j["center"] for j in junctions])
    points = np.array([p for lane in lanes for p in lane["shape"]])
    # Around the junctions, but no further than the roads go.
    lo = np.maximum(centers.min(axis=0) - VIEW_MARGIN_M, points.min(axis=0) - 8.0)
    hi = np.minimum(centers.max(axis=0) + VIEW_MARGIN_M, points.max(axis=0) + 8.0)
    other_nodes = [
        _pt(n.getShape()[0]) if n.getShape() else _pt(n.getCoord())
        for n in net.getNodes()
        if n.getID() not in sc.junctions
    ]
    return {
        "format": FORMAT_VERSION,
        "scenario": sc.name,
        "view": [round(float(v), 1) for v in (*lo, *hi)],
        "lanes": lanes,
        "junctions": junctions,
        "nodes": other_nodes,
        "vehicle_kinds": VEHICLE_KINDS,
    }


@dataclass
class _Recorder:
    """Collects one frame per simulated second through ``JunctionEnv.on_second``."""

    box: tuple[float, float, float, float]
    every: int = 1

    def __post_init__(self) -> None:
        self.frames: list[dict] = []

    def __call__(self, env: JunctionEnv) -> None:
        if env.sim_time % self.every:
            return
        s = env.connection
        x0, y0, x1, y1 = self.box
        vehicles: list[int] = []
        for vid in s.vehicle.getIDList():
            x, y = s.vehicle.getPosition(vid)
            if not (x0 <= x <= x1 and y0 <= y <= y1):
                continue
            kind = VEHICLE_KINDS.index(s.vehicle.getTypeID(vid))
            stopped = s.vehicle.getSpeed(vid) < STOPPED_SPEED
            vehicles += [
                int(vid.lstrip("v")),
                round(x * 10),
                round(y * 10),
                round(s.vehicle.getAngle(vid)) % 360,
                kind * 2 + int(stopped),
            ]
        m = env.metrics
        self.frames.append(
            {
                "t": env.sim_time,
                "v": vehicles,
                "s": [s.trafficlight.getRedYellowGreenState(j.id) for j in env.junctions],
                "q": [
                    sum(s.lane.getLastStepHaltingNumber(lane) for lane in j.in_lanes)
                    for j in env.junctions
                ],
                "n": m.in_network,
                "a": m.arrived,
                "tt": round(m.travel_time_sum / m.arrived, 1) if m.arrived else 0.0,
            }
        )


def record_day(
    policy: str,
    seed: int,
    scale: float = 1.0,
    model: Path | None = None,
    scenario: str = "kowdenahalli",
    every: int = 1,
    drain: int = 1800,
) -> dict:
    """Simulate one day with one controller and return its replay."""
    spec = PolicySpec.parse(policy)
    view = geometry(scenario)["view"]
    box = (
        view[0] - RECORD_MARGIN_M,
        view[1] - RECORD_MARGIN_M,
        view[2] + RECORD_MARGIN_M,
        view[3] + RECORD_MARGIN_M,
    )
    env, act = make_env(spec, scale, model, scenario, drain)
    recorder = _Recorder(box, every)
    env.on_second = recorder
    try:
        metrics = run_episode(env, act, seed)
    finally:
        env.close()
    return {
        "format": FORMAT_VERSION,
        "version": __version__,
        "policy": policy,
        "label": spec.label,
        "seed": seed,
        "scale": scale,
        "every": every,
        "metrics": metrics,
        "frames": recorder.frames,
    }


def _record_job(args: tuple) -> dict:
    return record_day(*args)


def record_many(jobs: list[tuple], workers: int = 2) -> list[dict]:
    """Record several days in parallel. Each SUMO run needs its own process (libsumo)."""
    if workers <= 1 or len(jobs) == 1:
        return [_record_job(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        return list(pool.map(_record_job, jobs))


def published_results(results_csv: Path) -> list[dict]:
    """The published evaluation (``results/results.csv``) as mean and spread per controller."""
    rows = list(csv.DictReader(results_csv.open(encoding="utf-8")))
    labels = list(dict.fromkeys(r["policy"] for r in rows))
    out = []
    for label in labels:
        mine = [r for r in rows if r["policy"] == label]
        entry: dict = {"label": label, "days": len(mine)}
        for key, _ in METRICS:
            values = np.array([float(r[key]) for r in mine])
            entry[key] = {
                "mean": round(float(values.mean()), 2),
                "std": round(float(values.std()), 2),
            }
        out.append(entry)
    return out


DEMO_POLICIES = ["fixed", "fixed:20", "actuated", "max-pressure", "dqn"]


def export_demo(
    out_dir: Path,
    model: Path,
    seeds: list[int],
    scale: float = 1.0,
    policies: list[str] | None = None,
    results_csv: Path | None = None,
    scenario: str = "kowdenahalli",
    workers: int = 2,
    every: int = 2,
    log=print,
) -> Path:
    """Write the static dashboard's data: geometry, results and one replay per controller/day."""
    policies = policies or DEMO_POLICIES
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "geometry.json").write_text(_dumps(geometry(scenario)), encoding="utf-8")
    if results_csv and results_csv.is_file():
        (out_dir / "results.json").write_text(
            _dumps(published_results(results_csv)), encoding="utf-8"
        )

    jobs = [
        (policy, seed, scale, model if policy == "dqn" else None, scenario, every)
        for seed in seeds
        for policy in policies
    ]
    replays = []
    for job, replay in zip(jobs, record_many(jobs, workers), strict=True):
        name = f"replay-{replay_name(job[0], job[1], scale)}.json"
        (out_dir / name).write_text(_dumps(replay), encoding="utf-8")
        size_kb = (out_dir / name).stat().st_size / 1024
        log(f"{replay['label']:<28} seed {job[1]}  {size_kb:,.0f} KB")
        replays.append(
            {
                "file": name,
                "policy": job[0],
                "label": replay["label"],
                "seed": job[1],
                "scale": scale,
                "metrics": replay["metrics"],
            }
        )
    manifest = {
        "format": FORMAT_VERSION,
        "version": __version__,
        "scenario": scenarios.load(scenario).name,
        "policies": [{"id": p, "label": PolicySpec.parse(p).label} for p in policies],
        "seeds": seeds,
        "scale": scale,
        "every": every,
        "replays": replays,
        "results": "results.json" if results_csv and results_csv.is_file() else None,
    }
    path = out_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path


def replay_name(policy: str, seed: int, scale: float) -> str:
    return f"{policy.replace(':', '-')}-{seed}-x{scale:g}"


def _dumps(data) -> str:
    return json.dumps(data, separators=(",", ":"))
