"""JunctionIQ's networks as standard reinforcement learning environments.

Importing this module registers the Gymnasium environments::

    import gymnasium as gym
    import junctioniq.envs

    env = gym.make("JunctionIQ/RESCO-cologne1-v0")   # one RESCO map, all signals at once
    env = gym.make("JunctionIQ/Kowdenahalli-v0")     # the Bengaluru junctions, joint action

(or, without the import, ``gym.make("junctioniq.envs:JunctionIQ/RESCO-cologne1-v0")``).

The PettingZoo environments have one agent per signal::

    from junctioniq.envs import parallel_env

    env = parallel_env("cologne3")                   # or "kowdenahalli"

The RESCO maps need the scenario files from sumo-rl: ``pip install "junctioniq[benchmark]"``.
"""

from __future__ import annotations

from gymnasium.envs.registration import register, registry

from junctioniq.benchmark.resco import MAPS

KOWDENAHALLI_ID = "JunctionIQ/Kowdenahalli-v0"
RESCO_IDS = {m: f"JunctionIQ/RESCO-{m}-v0" for m in MAPS}


def register_envs() -> None:
    """Register the Gymnasium IDs (safe to call more than once)."""
    if KOWDENAHALLI_ID not in registry:
        register(
            id=KOWDENAHALLI_ID,
            entry_point="junctioniq.sim.env:JunctionEnv",
            kwargs={"scenario": "kowdenahalli"},
        )
    for m, env_id in RESCO_IDS.items():
        if env_id not in registry:
            register(
                id=env_id,
                entry_point="junctioniq.envs.resco:RescoGymEnv",
                kwargs={"map_name": m},
            )


register_envs()


def __getattr__(name: str):
    # PettingZoo is imported only when a multi-agent environment is asked for.
    if name in {"parallel_env", "env", "RescoParallelEnv", "KowdenahalliParallelEnv"}:
        from junctioniq.envs import multi

        return getattr(multi, name)
    if name == "RescoGymEnv":
        from junctioniq.envs.resco import RescoGymEnv

        return RescoGymEnv
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "KOWDENAHALLI_ID",
    "RESCO_IDS",
    "KowdenahalliParallelEnv",
    "RescoGymEnv",
    "RescoParallelEnv",
    "env",
    "parallel_env",
    "register_envs",
]
