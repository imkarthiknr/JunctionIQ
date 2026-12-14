"""PettingZoo parallel environments: one agent per traffic signal.

- :class:`RescoParallelEnv` wraps :class:`~junctioniq.benchmark.resco.RescoEnv`, so each
  of a RESCO map's 1 to 21 signals is an agent with its own observation (its incoming
  lanes within 200 m, its current green, whether it may switch), its own action (which
  green to show) and its own reward (minus its queued vehicles). This is the setting of
  RESCO's IDQN, IPPO and MPLight, and it is how the README's DQN was trained.
- :class:`KowdenahalliParallelEnv` splits the Kowdenahalli environment
  (:class:`~junctioniq.sim.env.JunctionEnv`) into its four junctions the same way.

sumo-rl ships a PettingZoo environment too, but its 1.4.5 release does not start with
PettingZoo 1.25 or later, which is why JunctionIQ has its own.

Both run SUMO through libsumo by default, which allows one simulation per process. To
run several environments side by side in one process (as PettingZoo's seed test does),
pass ``use_libsumo=False``; for speed, run them in separate processes instead.
"""

from __future__ import annotations

from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
from pettingzoo import ParallelEnv
from pettingzoo.utils.conversions import parallel_to_aec

from junctioniq.benchmark.resco import MAPS, RescoEnv
from junctioniq.sim.env import JunctionEnv
from junctioniq.sim.signals import encode_joint


class RescoParallelEnv(ParallelEnv):
    metadata: ClassVar[dict] = {
        "name": "junctioniq_resco_v0",
        "render_modes": [],
        "is_parallelizable": True,
    }

    def __init__(self, map_name: str = "cologne1", render_mode: str | None = None, **kwargs):
        """``kwargs`` go to :class:`RescoEnv` (``delta``, ``min_green``, ``max_green``,
        ``max_red``, ``duration``, ``use_libsumo`` ...). Only ``control="agent"``."""
        if render_mode is not None:
            raise ValueError("RescoParallelEnv has no render modes")
        if kwargs.get("control", "agent") != "agent":
            raise ValueError("The multi-agent environment needs control='agent'")
        self.core = RescoEnv(map_name, **kwargs)
        self.map_name = map_name
        self.render_mode = None
        self.possible_agents = list(self.core.agents)
        self.agents: list[str] = []
        self.metrics: dict[str, float] | None = None  # RESCO's metrics once the hour is over
        self.observation_spaces = {
            a: gym.spaces.Box(0.0, 1.0, shape=(self.core.obs_size(a),), dtype=np.float32)
            for a in self.possible_agents
        }
        self.action_spaces = {
            a: gym.spaces.Discrete(self.core.n_actions(a)) for a in self.possible_agents
        }
        self._rng = np.random.default_rng()

    # PettingZoo wants the same space object back on every call, so they are built once.
    def observation_space(self, agent: str) -> gym.spaces.Box:
        return self.observation_spaces[agent]

    def action_space(self, agent: str) -> gym.spaces.Discrete:
        return self.action_spaces[agent]

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        sumo_seed = int(self._rng.integers(0, 2**31 - 1)) if seed is None else int(seed)
        obs = self.core.reset(seed=sumo_seed)
        self.agents = list(self.possible_agents)
        self.metrics = None
        info = {"seed": sumo_seed, "time": self.core.sim_time}
        return obs, {a: dict(info) for a in self.agents}

    def step(self, actions: dict[str, int]):
        if not self.agents:
            raise RuntimeError("The hour is over: call reset()")
        current = {tl: self.core.controllers[tl].current for tl in self.agents}
        # A signal without an action keeps its green.
        obs, rewards, done, info = self.core.step({**current, **actions})
        infos = {a: {"time": info["time"]} for a in self.agents}
        if done:
            self.metrics = self.core.results()
            for a in self.agents:
                infos[a]["metrics"] = self.metrics
        terminations = dict.fromkeys(self.agents, False)
        truncations = dict.fromkeys(self.agents, done)
        rewards = {a: float(rewards[a]) for a in self.agents}
        obs = {a: obs[a] for a in self.agents}
        if done:
            self.agents = []
        return obs, rewards, terminations, truncations, infos

    def close(self) -> None:
        self.core.close()


class _PerJunctionQueues(JunctionEnv):
    """JunctionEnv that also adds up the queue in front of each junction every second."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.queue_sums = [0.0] * len(self.junctions)

    def _advance_one_second(self) -> None:
        super()._advance_one_second()
        s = self._sumo
        for k, j in enumerate(self.junctions):
            self.queue_sums[k] += sum(s.lane.getLastStepHaltingNumber(lane) for lane in j.in_lanes)


class KowdenahalliParallelEnv(ParallelEnv):
    """The Kowdenahalli junctions, one agent each (agents are the junctions' OSM IDs).

    Each junction observes its own lanes, picks its own green and, with the default
    ``reward="queue"``, gets minus the vehicles queued in front of it (averaged over the
    step, divided by 10); the four rewards add up to the single-agent reward. With other
    reward kinds every junction gets the shared single-agent reward. ``kwargs`` go to
    :class:`~junctioniq.sim.env.JunctionEnv`.
    """

    metadata: ClassVar[dict] = {
        "name": "junctioniq_kowdenahalli_v0",
        "render_modes": [],
        "is_parallelizable": True,
    }

    def __init__(self, render_mode: str | None = None, **kwargs):
        if render_mode is not None:
            raise ValueError("KowdenahalliParallelEnv has no render modes")
        if kwargs.get("control", "agent") != "agent":
            raise ValueError("The multi-agent environment needs control='agent'")
        kwargs.setdefault("scenario", "kowdenahalli")
        self.core = _PerJunctionQueues(**kwargs)
        self.render_mode = None
        self.possible_agents = [j.id for j in self.core.junctions]
        self.agents: list[str] = []
        sizes = [2 * len(j.in_lanes) + len(j.greens) + 1 for j in self.core.junctions]
        self._slices = {}
        start = 0
        for j, n in zip(self.core.junctions, sizes, strict=True):
            self._slices[j.id] = slice(start, start + n)
            start += n
        self.observation_spaces = {
            j.id: gym.spaces.Box(0.0, 1.0, shape=(n,), dtype=np.float32)
            for j, n in zip(self.core.junctions, sizes, strict=True)
        }
        self.action_spaces = {j.id: gym.spaces.Discrete(len(j.greens)) for j in self.core.junctions}

    def observation_space(self, agent: str) -> gym.spaces.Box:
        return self.observation_spaces[agent]

    def action_space(self, agent: str) -> gym.spaces.Discrete:
        return self.action_spaces[agent]

    def _split(self, flat: np.ndarray) -> dict[str, np.ndarray]:
        return {a: flat[self._slices[a]] for a in self.agents}

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None):
        flat, info = self.core.reset(seed=seed, options=options)
        self.agents = list(self.possible_agents)
        return self._split(flat), {a: dict(info) for a in self.agents}

    def step(self, actions: dict[str, int]):
        if not self.agents:
            raise RuntimeError("The day is over: call reset()")
        greens = [
            int(actions.get(a, self.core.controllers[k].current))
            for k, a in enumerate(self.possible_agents)
        ]
        self.core.queue_sums = [0.0] * len(self.possible_agents)
        flat, reward, terminated, truncated, info = self.core.step(
            encode_joint(greens, self.core.sizes)
        )
        steps = max(1, self.core._steps_this_call)
        if self.core.reward_kind == "queue":
            rewards = {
                a: -self.core.queue_sums[k] / steps / 10.0
                for k, a in enumerate(self.possible_agents)
            }
        else:
            rewards = dict.fromkeys(self.agents, float(reward))
        obs = self._split(flat)
        infos = {a: dict(info) for a in self.agents}
        terminations = dict.fromkeys(self.agents, bool(terminated))
        truncations = dict.fromkeys(self.agents, bool(truncated))
        if terminated or truncated:
            self.agents = []
        return obs, rewards, terminations, truncations, infos

    def close(self) -> None:
        self.core.close()


def parallel_env(name: str = "cologne1", **kwargs) -> ParallelEnv:
    """A PettingZoo parallel environment: ``"kowdenahalli"`` or a RESCO map name."""
    if name == "kowdenahalli":
        return KowdenahalliParallelEnv(**kwargs)
    if name in MAPS:
        return RescoParallelEnv(name, **kwargs)
    raise ValueError(f"Unknown network {name!r}. Choose kowdenahalli or one of: {', '.join(MAPS)}")


def env(name: str = "cologne1", **kwargs):
    """The same environment with PettingZoo's turn-based (AEC) interface."""
    return parallel_to_aec(parallel_env(name, **kwargs))
