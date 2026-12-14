"""The RESCO benchmark scenarios (Ault and Sharon, NeurIPS 2021), run with JunctionIQ's controllers.

RESCO is the shared yardstick for learned traffic signal control: six real-world SUMO
tasks cut from the TAPAS Cologne and InTAS Ingolstadt city scenarios, each one simulated
hour of real demand. The networks and routes come from the ``sumo-rl`` package, which
ships RESCO's files unchanged (``sumo_rl/nets/RESCO``); the time windows are the ones in
RESCO's config and in sumo-rl's ``resco_envs`` helpers.

sumo-rl's own PettingZoo wrapper (1.4.5, May 2024) no longer starts with PettingZoo 1.25+,
so this module reads the scenario files from the package without importing it, and runs
them through the same signal logic as the Kowdenahalli environment: every junction has a
:class:`~junctioniq.sim.signals.SignalController` (minimum green, 3 s yellow), and an agent
only asks for a green phase.

Metrics follow RESCO's ``parse_xml_log``: SUMO's trip info for every vehicle, including
those still driving or not yet inserted when the hour ends, with

- **delay** = ``timeLoss + departDelay`` (time lost to slowing and stopping, plus time spent
  waiting to enter the network),
- **trip time** = ``duration``,
- **wait** = ``waitingTime`` (seconds spent below 0.1 m/s),

each averaged over vehicles.
"""

from __future__ import annotations

import contextlib
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Literal

import numpy as np

from junctioniq.sim.env import Junction, read_junctions
from junctioniq.sim.signals import SignalController
from junctioniq.sim.sumo import LIBSUMO_TAKEN, sumo_binary
from junctioniq.sim.sumo import start as start_sumo

Control = Literal["agent", "fixed", "actuated"]
SENSING_RANGE_M = 200.0  # RESCO's detection range (max_distance) in front of the stop line
VEHICLE_SPACE_M = 7.5


@dataclass(frozen=True)
class RescoMap:
    name: str
    city: str
    task: str  # "Single", "Corridor" or "Region"
    begin: int  # simulation seconds
    end: int

    @property
    def title(self) -> str:
        return f"{self.city} {self.task.lower()}"


# Time windows as in RESCO's config.yaml and sumo-rl's resco_envs.py.
MAPS: dict[str, RescoMap] = {
    m.name: m
    for m in [
        RescoMap("cologne1", "Cologne", "Single", 25200, 28800),
        RescoMap("cologne3", "Cologne", "Corridor", 25200, 28800),
        RescoMap("cologne8", "Cologne", "Region", 25200, 28800),
        RescoMap("ingolstadt1", "Ingolstadt", "Single", 57600, 61200),
        RescoMap("ingolstadt7", "Ingolstadt", "Corridor", 57600, 61200),
        RescoMap("ingolstadt21", "Ingolstadt", "Region", 57600, 61200),
    ]
}

# RESCO's published results: Table 1 of Ault and Sharon, "Reinforcement Learning Benchmarks
# for Traffic Signal Control", NeurIPS 2021 Datasets and Benchmarks Track. Best training
# episode, averaged over 5 seeds. Seconds per vehicle.
PUBLISHED: dict[str, dict[str, dict[str, float]]] = {
    "delay": {
        "IDQN": dict(ingolstadt1=21.48, ingolstadt7=31.19, ingolstadt21=59.64,
                     cologne1=26.05, cologne3=23.99, cologne8=22.06),
        "IPPO": dict(ingolstadt1=19.85, ingolstadt7=30.70, ingolstadt21=67.65,
                     cologne1=55.07, cologne3=22.13, cologne8=21.49),
        "MPLight": dict(ingolstadt1=28.31, ingolstadt7=48.21, ingolstadt21=78.16,
                        cologne1=28.74, cologne3=83.65, cologne8=60.42),
        "FMA2C": dict(ingolstadt1=25.36, ingolstadt7=48.99, ingolstadt21=90.42,
                      cologne1=30.12, cologne3=25.37, cologne8=33.28),
    },
    "trip_time": {
        "IDQN": dict(ingolstadt1=35.29, ingolstadt7=68.69, ingolstadt21=197.23,
                     cologne1=43.59, cologne3=59.00, cologne8=86.02),
        "IPPO": dict(ingolstadt1=34.19, ingolstadt7=68.34, ingolstadt21=205.44,
                     cologne1=67.70, cologne3=57.45, cologne8=85.54),
        "MPLight": dict(ingolstadt1=41.07, ingolstadt7=76.58, ingolstadt21=215.72,
                        cologne1=45.85, cologne3=102.30, cologne8=123.93),
        "FMA2C": dict(ingolstadt1=39.40, ingolstadt7=85.03, ingolstadt21=226.50,
                      cologne1=47.31, cologne3=61.68, cologne8=97.53),
    },
    "wait": {
        "IDQN": dict(ingolstadt1=3.93, ingolstadt7=8.71, ingolstadt21=20.19,
                     cologne1=7.98, cologne3=8.50, cologne8=5.46),
        "IPPO": dict(ingolstadt1=3.21, ingolstadt7=8.20, ingolstadt21=26.45,
                     cologne1=26.15, cologne3=7.37, cologne8=5.01),
        "MPLight": dict(ingolstadt1=8.27, ingolstadt7=15.05, ingolstadt21=34.57,
                        cologne1=8.61, cologne3=46.25, cologne8=30.34),
        "FMA2C": dict(ingolstadt1=7.27, ingolstadt7=21.90, ingolstadt21=44.16,
                      cologne1=11.23, cologne3=11.30, cologne8=14.19),
    },
}  # fmt: skip
PUBLISHED_SOURCE = (
    "Ault and Sharon, Reinforcement Learning Benchmarks for Traffic Signal Control, "
    "NeurIPS 2021 Datasets and Benchmarks Track, Table 1"
)


def scenario_dir() -> Path:
    """sumo-rl's copy of the RESCO networks, found without importing sumo-rl."""
    spec = find_spec("sumo_rl")
    if spec is None or spec.origin is None:
        raise RuntimeError(
            "The RESCO benchmark needs the sumo-rl package for its scenario files. "
            "Install it with: uv sync --extra benchmark"
        )
    return Path(spec.origin).parent / "nets" / "RESCO"


def map_files(name: str) -> tuple[Path, Path]:
    if name not in MAPS:
        raise ValueError(f"Unknown RESCO map {name!r}. Choose from: {', '.join(MAPS)}")
    folder = scenario_dir() / name
    return folder / f"{name}.net.xml", folder / f"{name}.rou.xml"


def signal_ids(net_file: Path) -> list[str]:
    return [tl.get("id") for tl in ET.parse(net_file).getroot().iter("tlLogic")]


def link_map(net_file: Path) -> dict[str, dict[int, tuple[str, str]]]:
    """Per signal: its signal index -> (incoming lane, outgoing lane)."""
    links: dict[str, dict[int, tuple[str, str]]] = {}
    for c in ET.parse(net_file).getroot().iter("connection"):
        if c.get("tl"):
            links.setdefault(c.get("tl"), {})[int(c.get("linkIndex"))] = (
                f"{c.get('from')}_{c.get('fromLane')}",
                f"{c.get('to')}_{c.get('toLane')}",
            )
    return links


def approaches(
    net_file: Path, in_lanes: list[str], reach: float = SENSING_RANGE_M
) -> dict[str, list[tuple[str, float]]]:
    """Per incoming lane: the stretch of road within ``reach`` metres of its stop line.

    Each entry is a list of ``(lane, start position)`` pieces. When the incoming lane is
    shorter than ``reach`` the stretch carries on upstream, lane by lane, through
    junctions without a signal (a queue behind another signal is that signal's). Some
    RESCO approaches are a stub of under a metre, so the queue never stands on the
    incoming lane itself; without this, no controller that counts it could see it.
    """
    root = ET.parse(net_file).getroot()
    length = {
        lane.get("id"): float(lane.get("length"))
        for edge in root.iter("edge")
        if edge.get("function") != "internal"
        for lane in edge.iter("lane")
    }
    feeds: dict[str, set[str]] = {}
    for c in root.iter("connection"):
        if c.get("tl") or c.get("from", "").startswith(":"):
            continue
        src, dst = f"{c.get('from')}_{c.get('fromLane')}", f"{c.get('to')}_{c.get('toLane')}"
        if src in length and dst in length:
            feeds.setdefault(dst, set()).add(src)
    out = {}
    for lane in in_lanes:
        seen = min(length[lane], reach)
        pieces = [(lane, length[lane] - seen)]
        stack, visited = [(lane, reach - seen)], {lane}
        while stack:
            cur, left = stack.pop()
            for up in sorted(feeds.get(cur, ())):
                if left <= 0 or up in visited:
                    continue
                visited.add(up)
                take = min(length[up], left)
                pieces.append((up, length[up] - take))
                stack.append((up, left - take))
        out[lane] = pieces
    return out


def actuated_programs(net_file: Path, path: Path) -> Path:
    """SUMO's gap-based actuated control on each signal's own phase sequence.

    Greens may run from 5 to 60 s (their planned length is kept as the default); yellows
    keep their length from the network.
    """
    out = ["<additional>"]
    for tl in ET.parse(net_file).getroot().iter("tlLogic"):
        out.append(f'  <tlLogic id="{tl.get("id")}" type="actuated" programID="actuated">')
        out.append('    <param key="max-gap" value="3.0"/>')
        out.append('    <param key="detector-gap" value="2.0"/>')
        for p in tl.iter("phase"):
            state, duration = p.get("state"), p.get("duration")
            if "y" in state.lower() or not any(c in "Gg" for c in state):
                out.append(f'    <phase duration="{duration}" state="{state}"/>')
            else:
                out.append(
                    f'    <phase duration="{duration}" minDur="5" maxDur="60" state="{state}"/>'
                )
        out.append("  </tlLogic>")
    out.append("</additional>")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path


def trip_metrics(tripinfo: Path) -> dict[str, float]:
    """RESCO's per-vehicle averages from a SUMO trip-info file (see the module docstring)."""
    totals = {"delay": 0.0, "trip_time": 0.0, "wait": 0.0}
    n = unfinished = 0
    for trip in ET.parse(tripinfo).getroot():
        if trip.tag != "tripinfo" or trip.get("id", "").startswith("ghost"):
            continue
        n += 1
        totals["delay"] += float(trip.get("timeLoss")) + float(trip.get("departDelay"))
        totals["trip_time"] += float(trip.get("duration"))
        totals["wait"] += float(trip.get("waitingTime"))
        if trip.get("arrival") in (None, "-1", "-1.00"):
            unfinished += 1
    means = {k: v / max(1, n) for k, v in totals.items()}
    return {**means, "vehicles": n, "unfinished": unfinished}


class RescoEnv:
    """One RESCO hour with one controller per signal (a parallel multi-agent interface).

    ``reset`` returns a dict of observations keyed by signal ID; ``step`` takes a dict of
    green-phase indices (or ``None`` when SUMO runs the signals) and returns observations,
    per-signal rewards, whether the hour is over and an info dict. After the hour,
    :meth:`results` gives the RESCO metrics.

    Each signal observes, for every incoming lane, the queued and the total vehicles within
    RESCO's 200 m detection range (as a fraction of what fits in it), plus its current green
    and whether it may switch, like the Kowdenahalli environment. The reward is minus the
    queued vehicles on its incoming lanes, averaged over the step and divided by 10.

    ``max_green`` (60 s by default, ``None`` turns it off) caps how long one green can be
    held while an agent keeps asking for it: past the cap the signal moves on to the next
    green in its cycle, the way a real controller's max-out timer does. Without it, a
    learned policy whose observations saturate in a jam can hold one green for the rest of
    the hour and gridlock the side streets.

    ``max_red`` (120 s by default, ``None`` turns it off) is the other half of a real
    controller's fairness: when vehicles are stopped on an incoming lane that has had no
    green for that long, the signal switches (once its minimum green is over) to the green
    that serves the lane that has waited longest. Without it, a controller that only sees
    the vehicles already on the road can starve a side road: its lane fills up, the queue
    behind it never enters the network, and nothing in the observation or the reward grows.
    ``info["forced"]`` counts the switches the two rules made.
    """

    def __init__(
        self,
        map_name: str,
        control: Control = "agent",
        delta: int = 5,
        yellow_time: int = 3,
        min_green: int = 10,
        max_green: int | None = 60,
        max_red: int | None = 120,
        duration: int | None = None,
        work_dir: Path | None = None,
        use_libsumo: bool = True,
    ) -> None:
        self.net, self.routes = map_files(map_name)
        self.use_libsumo = use_libsumo
        self.sumo_taken_over = False
        self.max_green = max_green
        self.max_red = max_red
        self.map = MAPS[map_name]
        self.end = self.map.begin + duration if duration else self.map.end
        self.control = control
        self.delta = delta
        self.yellow_time = yellow_time
        self.min_green = min_green
        self._tmp = None if work_dir else tempfile.TemporaryDirectory(prefix="junctioniq-resco-")
        self.work_dir = Path(work_dir or self._tmp.name)
        self.work_dir.mkdir(parents=True, exist_ok=True)

        ids = signal_ids(self.net)
        self.junctions: dict[str, Junction] = {
            j.id: j for j in read_junctions(self.net, {i: i for i in ids})
        }
        self.agents = list(self.junctions)
        # Signal index -> (incoming lane, outgoing lane). Some signals skip indices, so
        # this is kept by index rather than by position.
        self._links: dict[str, dict[int, tuple[str, str]]] = link_map(self.net)
        # For each signal and green: the incoming lanes it gives a green (G or g).
        self._served_cache: dict[tuple[str, str], frozenset[str]] = {}
        self._served: dict[str, list[frozenset[str]]] = {
            tl: [self._lanes_served(tl, state) for state in j.greens]
            for tl, j in self.junctions.items()
        }
        # Incoming lane -> the road within 200 m of its stop line, upstream lanes included.
        self._approach = approaches(
            self.net, [lane for j in self.junctions.values() for lane in j.in_lanes]
        )
        # Per signal: every piece of road its approaches cover, each counted once.
        self._area: dict[str, list[tuple[str, float]]] = {}
        for tl, j in self.junctions.items():
            area: dict[str, float] = {}
            for lane in j.in_lanes:
                for piece, start in self._approach[lane]:
                    area[piece] = min(start, area.get(piece, start))
            self._area[tl] = list(area.items())
        self._last_served: dict[str, int] = {}  # lane -> last second it had a green
        self.forced = {"max_green": 0, "max_red": 0}
        self._sumo = None
        self._range: dict[str, float] = {}  # incoming lane -> vehicles its approach holds
        self.controllers: dict[str, SignalController] = {}
        self.sim_time = 0
        self._episode = 0
        self.tripinfo: Path | None = None

    def _lanes_served(self, tl: str, state: str) -> frozenset[str]:
        key = (tl, state)
        lanes = self._served_cache.get(key)
        if lanes is None:
            links = self._links[tl]
            lanes = frozenset(links[i][0] for i, c in enumerate(state) if c in "Gg" and i in links)
            self._served_cache[key] = lanes
        return lanes

    def _halting(self, pieces: list[tuple[str, float]]) -> int:
        """Stopped vehicles on these pieces of road."""
        s = self._sumo
        n = 0
        for lane, start in pieces:
            if start <= 0:
                n += s.lane.getLastStepHaltingNumber(lane)
            else:
                n += sum(
                    s.vehicle.getLanePosition(v) >= start and s.vehicle.getSpeed(v) < 0.1
                    for v in s.lane.getLastStepVehicleIDs(lane)
                )
        return n

    def red_time(self, tl: str, lane: str) -> int:
        """Seconds since ``lane`` last had a green at signal ``tl`` (0 while it has one)."""
        if lane in self._lanes_served(tl, self.controllers[tl].state()):
            return 0
        return self.sim_time - self._last_served.get(lane, self.map.begin)

    def _fair_green(self, tl: str) -> int | None:
        """The green a starved lane needs, or None if no lane has waited past ``max_red``."""
        served_now = self._lanes_served(tl, self.controllers[tl].state())
        worst, worst_wait = None, -1
        for lane in self.junctions[tl].in_lanes:
            if lane in served_now or not any(lane in g for g in self._served[tl]):
                continue
            wait = self.sim_time - self._last_served.get(lane, self.map.begin)
            if wait >= self.max_red and wait > worst_wait and self._halting(self._approach[lane]):
                worst, worst_wait = lane, wait
        if worst is None:
            return None
        return next(g for g, lanes in enumerate(self._served[tl]) if worst in lanes)

    def obs_size(self, agent: str) -> int:
        j = self.junctions[agent]
        return 2 * len(j.in_lanes) + len(j.greens) + 1

    def n_actions(self, agent: str) -> int:
        return len(self.junctions[agent].greens)

    # ----- episode control -------------------------------------------------

    def reset(self, seed: int = 0) -> dict[str, np.ndarray]:
        self.close_sim()
        self._episode += 1
        self.tripinfo = self.work_dir / f"tripinfo_{self._episode}.xml"
        m = self.map
        args = [
            sumo_binary("sumo"),
            "-n", str(self.net),
            "-r", str(self.routes),
            "--begin", str(m.begin),
            "--end", str(self.end),
            "--seed", str(seed),
            "--time-to-teleport", "-1",
            "--no-step-log", "true",
            "--no-warnings", "true",
            "--duration-log.disable", "true",
            "--tripinfo-output", str(self.tripinfo),
            "--tripinfo-output.write-unfinished", "true",
            "--tripinfo-output.write-undeparted", "true",
        ]  # fmt: skip
        if self.control == "actuated":
            args += ["-a", str(actuated_programs(self.net, self.work_dir / "actuated.add.xml"))]
        self._sumo = start_sumo(args, use_libsumo=self.use_libsumo, owner=self)
        self.sumo_taken_over = False
        s = self._sumo
        if not self._range:
            for lane, pieces in self._approach.items():
                seen = sum(s.lane.getLength(p) - start for p, start in pieces)
                self._range[lane] = max(1.0, seen / VEHICLE_SPACE_M)
        if self.control == "actuated":
            for tl in self.agents:
                s.trafficlight.setProgram(tl, "actuated")
        self.controllers = {
            tl: SignalController(tl, j.greens, self.yellow_time, self.min_green)
            for tl, j in self.junctions.items()
        }
        if self.control == "agent":
            for c in self.controllers.values():
                c.time_in_green = self.min_green
                s.trafficlight.setRedYellowGreenState(c.junction_id, c.state())
        self.sim_time = m.begin
        self._last_served = {}
        self.forced = {"max_green": 0, "max_red": 0}
        return self._observe()

    def step(self, actions: dict[str, int] | None):
        if self._sumo is None:
            raise RuntimeError(
                LIBSUMO_TAKEN if self.sumo_taken_over else "Call reset() before step()"
            )
        s = self._sumo
        if self.control == "agent":
            if actions is None:
                raise ValueError("control='agent' needs actions")
            for tl, green in actions.items():
                c = self.controllers[tl]
                green = int(green)
                if self.max_red is not None and c.can_switch:
                    fair = self._fair_green(tl)
                    if fair is not None and fair != c.current:
                        green = fair  # maximum red: serve the lane that has waited longest
                        self.forced["max_red"] += 1
                if (
                    self.max_green is not None
                    and green == c.current
                    and not c.in_yellow
                    and c.time_in_green >= self.max_green
                ):
                    green = (c.current + 1) % c.n_greens  # maximum green: move on in order
                    self.forced["max_green"] += 1
                c.request(green)
        queue = dict.fromkeys(self.agents, 0.0)
        steps = 0
        while steps < self.delta and not self.done:
            if self.control == "agent":
                for c in self.controllers.values():
                    before = c.state()
                    c.tick()
                    after = c.state()
                    if after != before:
                        s.trafficlight.setRedYellowGreenState(c.junction_id, after)
                    # A switch starts (yellow) inside request(), so mark every second
                    # a lane shows green rather than only at state changes.
                    for lane in self._lanes_served(c.junction_id, after):
                        self._last_served[lane] = self.sim_time
            s.simulationStep()
            self.sim_time += 1
            steps += 1
            for tl in self.agents:
                queue[tl] += self._halting(self._area[tl])
        rewards = {tl: -q / max(1, steps) / 10.0 for tl, q in queue.items()}
        return self._observe(), rewards, self.done, {"time": self.sim_time, "forced": self.forced}

    @property
    def done(self) -> bool:
        return self.sim_time >= self.end

    def results(self) -> dict[str, float]:
        """RESCO metrics for the hour just run (closes the simulation to write trip info)."""
        self.close_sim()
        return trip_metrics(self.tripinfo)

    def close_sim(self) -> None:
        if self._sumo is not None:
            with contextlib.suppress(Exception):
                self._sumo.close()
            self._sumo = None

    def close(self) -> None:
        self.close_sim()
        if self._tmp is not None:
            self._tmp.cleanup()
            self._tmp = None

    # ----- observation and rule-based control -----------------------------

    def _observe(self) -> dict[str, np.ndarray]:
        s = self._sumo
        out = {}
        for tl, j in self.junctions.items():
            parts: list[float] = []
            for lane in j.in_lanes:
                cap = self._range[lane]
                queued = total = 0
                for piece, start in self._approach[lane]:
                    for v in s.lane.getLastStepVehicleIDs(piece):
                        if s.vehicle.getLanePosition(v) >= start:
                            total += 1
                            queued += s.vehicle.getSpeed(v) < 0.1
                parts += [queued / cap, total / cap]
            c = self.controllers.get(tl)
            phase = np.zeros(len(j.greens))
            if self.control == "agent" and c is not None:
                phase[c.current] = 1.0
            parts.extend(phase)
            parts.append(1.0 if self.control == "agent" and c and c.can_switch else 0.0)
            out[tl] = np.clip(np.asarray(parts, dtype=np.float32), 0.0, 1.0)
        return out

    def pressures(self) -> dict[str, list[float]]:
        """Per signal and green: queued vehicles the green would serve minus those downstream.

        The queue on an incoming lane counts its whole approach, upstream lanes included.
        """
        s = self._sumo
        halting: dict[str, int] = {}

        def q(lane: str) -> int:
            if lane not in halting:
                if lane in self._approach:
                    halting[lane] = self._halting(self._approach[lane])
                else:
                    halting[lane] = s.lane.getLastStepHaltingNumber(lane)
            return halting[lane]

        out = {}
        for tl, j in self.junctions.items():
            out[tl] = [
                float(
                    sum(
                        q(i) - q(o)
                        for k, ch in enumerate(state)
                        if ch in "Gg" and k in self._links[tl]
                        for i, o in [self._links[tl][k]]
                    )
                )
                for state in j.greens
            ]
        return out


def max_pressure(env: RescoEnv) -> dict[str, int]:
    """Each signal serves its green with the largest pressure; ties keep the current green."""
    actions = {}
    for tl, p in env.pressures().items():
        current = env.controllers[tl].current
        actions[tl] = current if p[current] >= max(p) else int(np.argmax(p))
    return actions
