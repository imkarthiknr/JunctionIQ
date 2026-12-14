"""Smoke test for an installed JunctionIQ wheel (run by CI's package job).

Run it from outside the repository, so that the installed package is used, not ``src/``.
It checks the Gymnasium and PettingZoo APIs and reproduces one published RESCO hour with the
trained model, which it downloads like a user would.
"""

import importlib.metadata as md
import sys

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
from pettingzoo.test import parallel_api_test

import junctioniq
import junctioniq.envs
from junctioniq.benchmark.pretrained import TrainedPolicy
from junctioniq.envs import parallel_env

assert "site-packages" in junctioniq.__file__, f"not the installed package: {junctioniq.__file__}"
for name in ("junctioniq", "torch", "numpy", "gymnasium", "pettingzoo", "eclipse-sumo"):
    print(f"{name} {md.version(name)}")

env = gym.make(junctioniq.envs.RESCO_IDS["cologne3"], duration=60)
check_env(env.unwrapped, skip_render_check=True)
env.close()
print("Gymnasium check passed")

penv = parallel_env("cologne3", duration=120)
parallel_api_test(penv, num_cycles=20)
penv.close()
print("PettingZoo check passed")

policy = TrainedPolicy.pretrained("cologne1")
penv = parallel_env("cologne1", use_libsumo=False, **policy.env_kwargs)
obs, _ = penv.reset(seed=1000)
while penv.agents:
    obs, *_ = penv.step(policy(obs))
delay = penv.metrics["delay"]
penv.close()
print(f"cologne1 seed 1000, trained Double DQN: {delay:.3f} s (published 14.282 s)")
sys.exit(0 if abs(delay - 14.282) < 1e-3 else 1)
