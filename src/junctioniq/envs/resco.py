"""The RESCO maps as a single-agent Gymnasium environment.

One agent sets every signal of the map at once: the observation is all signals'
observations side by side, the action is one green per signal (``Discrete`` on the two
single-junction maps, ``MultiDiscrete`` on the others) and the reward is the sum of the
signals' rewards. The signal logic, observations and rewards are those of
:class:`~junctioniq.benchmark.resco.RescoEnv`, so results match the benchmark table.

``reset(seed=s)`` runs SUMO with seed ``s``: seed 1000 is the first evaluation hour of the
README table. The hour ends with ``truncated=True`` (a time limit, not a goal state), and
the final ``info["metrics"]`` holds RESCO's delay, trip time and wait per vehicle.
"""

from __future__ import annotations

from typing import Any, ClassVar

import gymnasium as gym
import numpy as np

from junctioniq.benchmark.resco import RescoEnv


class RescoGymEnv(gym.Env):
    metadata: ClassVar[dict] = {"render_modes": []}

    def __init__(self, map_name: str = "cologne1", render_mode: str | None = None, **kwargs):
        """``kwargs`` go to :class:`RescoEnv` (``control``, ``delta``, ``min_green``,
        ``max_green``, ``max_red``, ``duration``, ``use_libsumo`` ...)."""
        super().__init__()
        if render_mode is not None:
            raise ValueError("RescoGymEnv has no render modes")
        self.core = RescoEnv(map_name, **kwargs)
        self.map_name = map_name
        self.agents = self.core.agents
        self._sizes = [self.core.obs_size(tl) for tl in self.agents]
        self._splits = np.cumsum(self._sizes)[:-1]
        self.observation_space = gym.spaces.Box(
            0.0, 1.0, shape=(sum(self._sizes),), dtype=np.float32
        )
        n_actions = [self.core.n_actions(tl) for tl in self.agents]
        self.action_space = (
            gym.spaces.Discrete(n_actions[0])
            if len(n_actions) == 1
            else gym.spaces.MultiDiscrete(n_actions)
        )

    def _flat(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return np.concatenate([obs[tl] for tl in self.agents]).astype(np.float32)

    def split(self, observation: np.ndarray) -> dict[str, np.ndarray]:
        """The flat observation back as one array per signal (for per-signal policies)."""
        return dict(zip(self.agents, np.split(observation, self._splits), strict=True))

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        sumo_seed = int(self.np_random.integers(0, 2**31 - 1)) if seed is None else int(seed)
        obs = self.core.reset(seed=sumo_seed)
        return self._flat(obs), {"seed": sumo_seed, "time": self.core.sim_time}

    def step(self, action) -> tuple[np.ndarray, float, bool, bool, dict]:
        if self.core.control == "agent":
            greens = np.atleast_1d(np.asarray(action)).astype(int)
            actions = dict(zip(self.agents, greens.tolist(), strict=True))
        else:
            actions = None  # SUMO runs the signals; the action is ignored
        obs, rewards, done, info = self.core.step(actions)
        info = {"time": info["time"], "forced": dict(info["forced"]), "rewards": rewards}
        if done:
            info["metrics"] = self.core.results()
        return self._flat(obs), float(sum(rewards.values())), False, done, info

    def close(self) -> None:
        self.core.close()
