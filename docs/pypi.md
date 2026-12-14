# JunctionIQ

Learned traffic signal control in the [SUMO](https://eclipse.dev/sumo/) simulator, packaged as standard reinforcement learning environments:

- **Gymnasium** environments for the four Kowdenahalli junctions in Bengaluru and for the six [RESCO](https://github.com/Pi-Star-Lab/RESCO) benchmark tasks in Cologne and Ingolstadt.
- **PettingZoo** parallel environments with one agent per traffic signal (1 to 21 signals).
- Safe signal logic built in: a 3 s yellow, a 10 s minimum green, and on RESCO a 60 s maximum green and a 120 s maximum red.
- **Trained models**: the independent Double DQN behind the project's RESCO table, which by RESCO's own measure beats the published IDQN, IPPO, MPLight and FMA2C results on all six tasks.

SUMO itself comes from PyPI, so `pip install` is all you need.

[Open the Colab notebook](https://colab.research.google.com/github/imkarthiknr/JunctionIQ/blob/main/notebooks/resco_quickstart.ipynb) to reproduce a RESCO result in the browser, or see the [repository](https://github.com/imkarthiknr/JunctionIQ) for the full results, the vision pipeline and the [web dashboard](https://imkarthiknr.github.io/JunctionIQ/).

## Install

```bash
pip install "junctioniq[benchmark]"   # the benchmark extra brings RESCO's scenario files (sumo-rl)
pip install junctioniq                # only the Kowdenahalli junctions
```

Python 3.11 or newer, on Linux, macOS or Windows.

## Gymnasium

```python
import gymnasium as gym
import junctioniq.envs  # registers the environments

env = gym.make("JunctionIQ/RESCO-cologne3-v0")  # 3 signals: MultiDiscrete([3, 4, 4])
obs, info = env.reset(seed=1000)
done = False
while not done:
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    done = terminated or truncated
print(info["metrics"])  # RESCO's delay, trip time and wait per vehicle, in seconds
```

| ID | Network | Signals |
| --- | --- | ---: |
| `JunctionIQ/Kowdenahalli-v0` | Kowdenahalli, Bengaluru (a joint action for all four) | 4 |
| `JunctionIQ/RESCO-cologne1-v0` | Cologne single | 1 |
| `JunctionIQ/RESCO-cologne3-v0` | Cologne corridor | 3 |
| `JunctionIQ/RESCO-cologne8-v0` | Cologne region | 8 |
| `JunctionIQ/RESCO-ingolstadt1-v0` | Ingolstadt single | 1 |
| `JunctionIQ/RESCO-ingolstadt7-v0` | Ingolstadt corridor | 7 |
| `JunctionIQ/RESCO-ingolstadt21-v0` | Ingolstadt region | 21 |

An action picks a green phase for each signal; the signal shows yellow first and keeps its minimum green, so no action is unsafe. Observations are the queued and the total vehicles on each incoming lane (within 200 m on RESCO) plus the current green. The reward is minus the queued vehicles. A RESCO episode is one hour of recorded demand in 5 s steps; `reset(seed=s)` uses SUMO seed `s`.

## PettingZoo

```python
from junctioniq.envs import parallel_env
from junctioniq.benchmark.pretrained import TrainedPolicy

policy = TrainedPolicy.pretrained("cologne3")  # downloads the trained model (237 kB)
env = parallel_env("cologne3", use_libsumo=False, **policy.env_kwargs)
obs, infos = env.reset(seed=1000)
while env.agents:
    obs, rewards, terminations, truncations, infos = env.step(policy(obs))
print(env.metrics["delay"])  # 16.19 s, the same hour as in the project's results
```

`parallel_env("kowdenahalli")` gives the Bengaluru junctions one agent each. `junctioniq.envs.env(...)` returns the turn-based (AEC) version.

## Notes

- SUMO runs through libsumo by default, which is fastest but allows one simulation per process. To run several environments in one process, pass `use_libsumo=False` (TraCI), or use separate processes, for example `gymnasium.vector.AsyncVectorEnv`. When reproducing a number exactly, use `use_libsumo=False`: libsumo restarted many times in one process can occasionally drift on an hour.
- The code is MIT licensed. The Kowdenahalli network is derived from OpenStreetMap (ODbL); see NOTICE.md. The RESCO networks and routes are read from the `sumo-rl` package and are not redistributed here.
