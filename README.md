# JunctionIQ: Learning Traffic Signal Control for Bengaluru Junctions

[![CI](https://github.com/imkarthiknr/JunctionIQ/actions/workflows/ci.yml/badge.svg)](https://github.com/imkarthiknr/JunctionIQ/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776ab?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Double%20DQN-ee4c2c?logo=pytorch&logoColor=white)
![SUMO](https://img.shields.io/badge/SUMO-1.29-1f6feb)
![Gymnasium](https://img.shields.io/badge/Gymnasium-env-0081a5)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-19-61dafb?logo=react&logoColor=black)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/imkarthiknr/JunctionIQ/blob/main/notebooks/resco_quickstart.ipynb)

JunctionIQ controls the traffic signals of four connected junctions in Kowdenahalli, Bengaluru. It has three parts:

1. **Vision:** counts vehicles and queues in road video with YOLOX and ByteTrack.
2. **Control:** learns when to switch the lights with a Double DQN in the SUMO traffic simulator, and is compared against the controllers a city would actually use.
3. **Dashboard:** replays any two controllers side by side on the same simulated day, in the browser.

This repository started as my 2021 college project, *Synchronous Traffic Light*. In 2026 it was rewritten from scratch as **JunctionIQ milestone 1**: one tested Python package with a command-line tool and reproducible results. Version 0.2 adds the web dashboard, a simulation API and a Docker image. Version 0.3 adds the RESCO benchmark, Gymnasium and PettingZoo environments, and a Colab notebook. See [What changed from 2021](#what-changed-from-2021).

![The dashboard: the city's fixed-time plan (left) and the learned controller (right) on the same rush hour](docs/images/dashboard-demo.gif)

## Try the demo

The quickest way is Docker. It builds the dashboard and runs the simulation API in one container:

```bash
git clone https://github.com/imkarthiknr/JunctionIQ.git
cd JunctionIQ
docker build -t junctioniq .
docker run --rm -p 8000:8000 junctioniq      # then open http://localhost:8000
```

Pick two controllers, a day and a demand level, and press **Simulate**. A full rush hour takes about 5 seconds to simulate, and each result is cached.

Without Docker, use uv and Node.js 20.19 or newer:

```bash
uv sync --all-extras                         # or scripts/install_cpu.sh without an NVIDIA GPU
(cd web && npm ci && npm run build)
uv run junctioniq serve                      # http://127.0.0.1:8000
```

The dashboard also works as a static site with pre-recorded days, which is what the GitHub Pages workflow publishes:

```bash
uv run junctioniq export-demo                # records 5 controllers × 2 days into web/public/demo
(cd web && npm run build)                    # web/dist is now a self-contained site
```

![Vehicles tracked in Bengaluru traffic: green boxes are moving, red boxes are queued](docs/images/vision-demo.gif)

## Results

All six controllers drove the same 10 simulated rush hours. That means the same vehicles, the same random seeds, and each day running until every vehicle had left. These days (seeds 1000–1009) were not used for training or for choosing the model.

| Controller | Mean travel time (s) | Mean stopped time (s) | Mean queue (veh) | Max queue (veh) | Unfinished |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed-time, default plan (42 s greens) | 388.3 ± 88.1 | 173.8 ± 66.3 | 64.4 ± 19.1 | 168.8 | 16.1 |
| Fixed-time, tuned (20 s greens) | 294.2 ± 32.0 | 79.5 ± 9.3 | 32.6 ± 3.6 | 106.0 | 0.0 |
| Actuated (SUMO, gap-based) | 203.4 ± 53.5 | 66.3 ± 28.2 | 27.7 ± 9.9 | 95.2 | 0.0 |
| Random switching | 197.4 ± 17.4 | 45.9 ± 6.2 | 20.3 ± 2.9 | 64.3 | 0.0 |
| **Max-pressure** | **128.6 ± 11.5** | **23.3 ± 5.4** | **10.4 ± 2.5** | **42.4** | 0.0 |
| **Double DQN (this project)** | **138.9 ± 18.4** | 25.8 ± 6.5 | 11.5 ± 3.0 | 47.4 | 0.0 |

Mean ± standard deviation over the 10 days. "Unfinished" counts vehicles still stuck 30 minutes after the rush hour ended. Full per-day numbers are in [`results/`](results). Re-running with SUMO 1.29 in December 2026 gave the same numbers.

- The learned controller cuts the average trip by **53%** against the best fixed-time plan and by **32%** against SUMO's vehicle-actuated control, with queues 2–3 times shorter.
- **It does not beat max-pressure.** That simple rule, which has a stability guarantee, is about 8% better here; a small network with short links is where it shines. Beating it, and scaling beyond one joint action, are the goals of [milestone 2](ROADMAP.md).
- SUMO's actuated control is slow and inconsistent on this network: each junction extends its own green, and queues spill back over the 58 m link between the two eastern junctions. Changing its maximum green from 20 s to 60 s did not help.

| Travel time per controller | Queues through one rush hour |
| --- | --- |
| ![Mean travel time by controller](results/travel_time.png) | ![Queued vehicles over one simulated day](results/queues.png) |

Reproduce the table with the committed model in about two minutes:

```bash
uv run junctioniq evaluate --policies fixed fixed:20 actuated random max-pressure dqn \
  --model models/dqn-kowdenahalli.pt --seeds 1000-1009 --out results
```

## RESCO benchmark

[RESCO](https://github.com/Pi-Star-Lab/RESCO) (Ault and Sharon, NeurIPS 2021) is the shared yardstick for learned traffic signal control: six SUMO tasks cut from real city scenarios in Cologne and Ingolstadt, from one signal up to a 21-signal region, each one hour of real demand. JunctionIQ runs them from the [`sumo-rl`](https://github.com/LucasAlegre/sumo-rl) package's copy of RESCO's files, with its own safe signal logic and one Double DQN per signal.

Average delay per vehicle in seconds (lower is better), measured the way RESCO does:

| Controller | Cologne single | Cologne corridor | Cologne region | Ingolstadt single | Ingolstadt corridor | Ingolstadt region |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed-time (each network's own plan) | 43.5 | 36.6 | 48.6 | 30.2 | 129.3 | 207.1 |
| Actuated (SUMO, gap-based) | 61.8 | 46.0 | 41.4 | 21.2 | 32.4 | 102.0 |
| Max-pressure | **16.4** | **29.8** | 21.3 | 14.4 | 31.8 | **96.3** |
| **Double DQN, one per signal (this project)** | 34.1 | 101.2 | **17.9** | **12.4** | **23.6** | 133.2 |
| *RESCO's measure: best training hour* | | | | | | |
| Double DQN, one per signal (this project) | **14.2** | **16.1** | **18.1** | **11.8** | **23.7** | **55.0** |
| IDQN (RESCO, published) | 26.1 | 24.0 | 22.1 | 21.5 | 31.2 | 59.6 |
| IPPO (RESCO, published) | 55.1 | 22.1 | 21.5 | 19.9 | 30.7 | 67.7 |
| MPLight (RESCO, published) | 28.7 | 83.7 | 60.4 | 28.3 | 48.2 | 78.2 |
| FMA2C (RESCO, published) | 30.1 | 25.4 | 33.3 | 25.4 | 49.0 | 90.4 |

The top rows are five evaluation hours (seeds 1000 to 1004) per controller; for the DQN, the policy kept by validation from each of 5 training seeds (100 training hours each), so 25 hours, averaged. The bottom rows use RESCO's own measure, the best training hour per seed averaged over 5 seeds, so they line up with the paper's Table 1. Standard deviations, trip time and waiting time are in [`results/resco/summary.md`](results/resco/summary.md).

- **By RESCO's measure the learned controller beats every published result on all six tasks**, including the Ingolstadt corridor (23.7 s against IDQN's 31.2 s) and region (55.0 s against 59.6 s).
- **The Ingolstadt corridor is now solved for every controller here.** One side road there reaches its signal through a 0.92 m stub lane, so its queue stands on the lane before it. The first version of this benchmark only looked at the stub lane, saw no queue and kept that road on red (about 210 s delay, 200 to 260 cars never entering). Detection now reaches 200 m upstream through junctions without a signal, and a maximum red of 120 s makes sure no waiting road is skipped for long.
- **The kept DQN policies are excellent most hours but not every hour.** In 7 of 150 evaluation hours a policy locked up the network: vehicles stopped inside a junction block each other, and RESCO's setup never removes stuck vehicles, so the hour is lost. One such hour moves an average a lot: the median hour is 14.2 s on the Cologne single and 16.9 s on the Cologne corridor. The Ingolstadt region is the hardest case, with a median of 59.6 s and several hours above 100 s.
- **Read the published rows as a guide.** RESCO trained with an older SUMO, its own signal logic and state, and different timing. JunctionIQ keeps its own 10 s minimum green, 3 s yellow, 60 s maximum green and 120 s maximum red, and runs SUMO 1.29. Comparisons within the top rows are like for like.

Reproduce it (about 1.5 hours on 4 CPU cores):

```bash
uv run junctioniq resco --maps all --seeds 1-5 --episodes 100 --out results/resco --jobs 4
```

## Use it as a Gymnasium or PettingZoo environment

[Open the Colab notebook](https://colab.research.google.com/github/imkarthiknr/JunctionIQ/blob/main/notebooks/resco_quickstart.ipynb) to try it without installing anything. It installs SUMO and JunctionIQ, reproduces the Cologne single-signal result with the trained model (14.28 s against 41.93 s for fixed-time and 16.77 s for max-pressure), and trains a small model of your own, all on a free CPU runtime.

```bash
pip install "junctioniq[benchmark] @ git+https://github.com/imkarthiknr/JunctionIQ"
```

Every RESCO map and the Kowdenahalli network is a Gymnasium environment. A map with several signals takes one phase per signal (`MultiDiscrete`), and the reward is the sum of the signals' rewards.

```python
import gymnasium as gym
import junctioniq.envs  # registers the environments

env = gym.make("JunctionIQ/RESCO-cologne3-v0")
obs, info = env.reset(seed=1000)
done = False
while not done:
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    done = terminated or truncated
print(info["metrics"]["delay"])  # average delay per vehicle, in seconds
```

| ID | Signals | Actions |
| --- | ---: | --- |
| `JunctionIQ/RESCO-cologne1-v0` | 1 | `Discrete(4)` |
| `JunctionIQ/RESCO-cologne3-v0` | 3 | `MultiDiscrete([3, 4, 4])` |
| `JunctionIQ/RESCO-cologne8-v0` | 8 | `MultiDiscrete` |
| `JunctionIQ/RESCO-ingolstadt1-v0` | 1 | `Discrete(3)` |
| `JunctionIQ/RESCO-ingolstadt7-v0` | 7 | `MultiDiscrete` |
| `JunctionIQ/RESCO-ingolstadt21-v0` | 21 | `MultiDiscrete` |
| `JunctionIQ/Kowdenahalli-v0` | 4 | `Discrete(16)` (joint phase) |

For multi-agent work, `junctioniq.envs.parallel_env` gives a PettingZoo `ParallelEnv` with one agent per signal, and `junctioniq.envs.env` the AEC version. Both pass PettingZoo's API tests. sumo-rl's own PettingZoo wrapper doesn't work with PettingZoo 1.28, so this one is separate. The trained models load with one line:

```python
from junctioniq.benchmark.pretrained import TrainedPolicy
from junctioniq.envs import parallel_env

policy = TrainedPolicy.pretrained("cologne3")  # downloads a small checkpoint, checked by SHA-256
env = parallel_env("cologne3", use_libsumo=False, **policy.env_kwargs)
obs, infos = env.reset(seed=1000)
while env.agents:
    obs, rewards, terminations, truncations, infos = env.step(policy(obs))
print(env.metrics["delay"])  # 16.19
```

SUMO's fast in-process interface, libsumo, runs one simulation per process. Two environments in one process need `use_libsumo=False` (TraCI, slower), or separate processes such as `gymnasium.vector.AsyncVectorEnv`; JunctionIQ raises a clear error otherwise. For exact reproduction of a published hour, TraCI is the safer choice too (see the [roadmap](ROADMAP.md)).

## How it works

<img src="docs/images/network.png" align="right" width="230" alt="The Kowdenahalli network: four signals on two parallel roads">

**Scenario.** The road network comes from OpenStreetMap: two parallel roads joined by two cross roads, with four signalised junctions. It's rebuilt for left-hand traffic. Each simulated day is a rush hour of about 1,800 vehicles. Cars, two-wheelers and trucks build up, then a peak comes in from the north, and later the flow turns round. Every seed gives a different but comparable day.

**Safe signals.** The agent can only *ask* a junction to change. A change happens after at least 10 s of green and always shows a 3 s yellow. The 2021 version set the lights directly every 2 seconds with no yellow at all.

**Learning.** Every 5 seconds the agent sees each approach lane's queue and occupancy plus each junction's current phase (38 numbers). It picks a green phase for all four junctions at once, which gives 16 joint actions. Its reward is minus the number of queued vehicles. Training ran 200 simulated hours at random demand levels (23 minutes on a 2-core CPU); the model that did best on two separate validation days was kept, from episode 80.

![Training curve](docs/images/training.png)

**Vision.** YOLOX finds vehicles in each frame and ByteTrack (from Roboflow's `trackers` library) follows them. The camera's own panning and zooming is estimated from the background and subtracted. A vehicle that stays still on the road for a second counts as queued. With a fixed camera you can draw one zone per lane and get a queue per approach, which is the same kind of number the controller uses.

**Dashboard.** `junctioniq serve` runs a FastAPI service. Each request simulates one day in a separate process, records every vehicle's position and every signal's colour, and returns them as a compact replay. The React app draws both replays on a canvas in step, with the queue over time underneath. Without the API it falls back to the replays that `export-demo` wrote.

The full details, including observation, reward and evaluation protocol, are in [DEVELOPMENT.md](DEVELOPMENT.md).

<br clear="right">

## Quick start

You need Python 3.11+ and [uv](https://docs.astral.sh/uv/). SUMO is installed from PyPI, so there's nothing else to set up.

```bash
git clone https://github.com/imkarthiknr/JunctionIQ.git
cd JunctionIQ
uv sync --all-extras            # on a machine without an NVIDIA GPU: scripts/install_cpu.sh

uv run junctioniq simulate --policy max-pressure                                   # one rush hour
uv run junctioniq simulate --policy dqn --model models/dqn-kowdenahalli.pt --gui   # watch it
uv run junctioniq train --config configs/dqn.yaml --out runs/dqn                   # ~25 min on CPU
uv run junctioniq detect data/bangalore-traffic-15s.mp4 --out outputs/vision       # vision demo
```

To use JunctionIQ as a library instead, `pip install "junctioniq[benchmark] @ git+https://github.com/imkarthiknr/JunctionIQ"` is enough (see [above](#use-it-as-a-gymnasium-or-pettingzoo-environment)).

| Command | What it does |
| --- | --- |
| `simulate` | Runs one day with one controller and prints the metrics; `--gui` opens SUMO's viewer |
| `train` | Trains the Double DQN; writes `training.csv`, `best.pt` and `last.pt` |
| `evaluate` | Compares controllers on the same days; writes a CSV, a Markdown table and plots |
| `detect` | Counts vehicles and queues in a video; writes a CSV, a summary and an annotated video |
| `build-network` | Rebuilds the SUMO network from the OSM extract |
| `serve` | Runs the simulation API and, once `web/` is built, the dashboard |
| `replay` | Records one day as a replay JSON file for the dashboard |
| `export-demo` | Records the dashboard's static demo days |
| `resco` | Trains and evaluates the controllers on the RESCO benchmark; writes tables beside the published results |

## Project structure

```
src/junctioniq/
├── scenario.py              network rebuild and seeded traffic demand
├── scenarios/kowdenahalli/  OSM extract, SUMO network, scenario.yaml
├── sim/                     SUMO access, signal state machine, Gymnasium env, metrics
├── control.py               fixed-time, actuated, max-pressure, random and DQN policies
├── rl/                      Double DQN, replay buffer, training loop
├── evaluate.py              controller comparison, tables, plots
├── benchmark/               RESCO maps, one Double DQN per signal, benchmark runner, trained models
├── envs/                    Gymnasium and PettingZoo environments and their registration
├── replay.py                day recordings and network geometry for the dashboard
├── api.py                   FastAPI service behind the dashboard
├── vision/                  YOLOX detector, camera-motion compensation, queues, pipeline
└── cli.py                   the junctioniq command
web/        React 19 + TypeScript dashboard (Vite)
configs/    training configuration          models/   the published model
results/    published results and RESCO     data/     15 s demo clip
docs/       figures                         tests/    pytest suite
notebooks/  Colab quick start
```

## Testing

```bash
uv run pytest            # 83 tests, about 30 s, real SUMO simulations
uv run pytest -m model   # the detector on the demo clip (downloads YOLOX, 35 MB)
uv run ruff check .
cd web && npm test && npm run typecheck   # dashboard logic
```

CI runs the tests on Python 3.11 and 3.13 with a CPU-only PyTorch. It also builds the package, installs the wheel with the oldest supported libraries and reproduces a published RESCO hour with it, checks that the committed network rebuilds identically from its OSM source, compares three controllers in a short simulation, runs the detector on the demo clip, type-checks, tests and builds the dashboard, and builds the Docker image and calls its API.

## What changed from 2021

| 2021 | 2026 |
| --- | --- |
| Two folders of mostly copied code: darkflow YOLO (TensorFlow 1.x) and a Keras DQN | One package with a CLI, written from scratch: YOLOX on ONNX Runtime and a PyTorch Double DQN |
| A Windows SUMO install and a Python 3.6 virtualenv committed to the repo (5,625 files, about 500 MB) | SUMO and every dependency from PyPI, locked with uv |
| Hard-coded `C:\...` paths; run by editing scripts and typing `video` at a prompt | `junctioniq` commands with options and YAML configs |
| Lights switched every 2 s by setting the phase directly, with no yellow | A per-junction state machine with a 3 s yellow and a 10 s minimum green |
| DQN without a target network, fitted one sample at a time, judged on its own training run | Double DQN with batched updates, validation days for model selection, held-out test days |
| No baseline; results quoted as percentages from one run | Fixed-time, actuated, max-pressure and random baselines on the same 10 days |
| Right-hand traffic | Left-hand traffic, as in India |
| Results only in a terminal | A web dashboard, an API and a Docker image |
| Counted cars, motorbikes and trucks per frame | Tracks each vehicle, compensates camera motion and counts queued vehicles, optionally per lane zone |
| No tests | 64 tests, Ruff and GitHub Actions |

The bundled code, SUMO and videos are still in the git history at commit `9afc6d2`.

## Credits

The 2021 version was built on two public 2018 projects: [traffic-annotation](https://github.com/muffyharsha/traffic-annotation), which used [darkflow](https://github.com/thtrieu/darkflow), and [TraffiQ-Control](https://github.com/strangest-quark/TraffiQ-Control). TraffiQ-Control is where the Kowdenahalli scenario and the queue-and-speed rewards came from. The current code shares no code with them.

Map data is © OpenStreetMap contributors (ODbL). The demo clip is from the original project team's Bengaluru footage. YOLOX is by Megvii (Apache-2.0), and SUMO is by the Eclipse Foundation (EPL-2.0). See [NOTICE.md](NOTICE.md).

## License

The code is [MIT](LICENSE) licensed. The OpenStreetMap-derived scenario files are under the ODbL, as described in [NOTICE.md](NOTICE.md).
