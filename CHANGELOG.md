# Changelog

All notable changes to this project. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- RESCO benchmark (`junctioniq resco`, `junctioniq.benchmark`): the six RESCO tasks in
  Cologne and Ingolstadt, read from the `sumo-rl` package (new `benchmark` extra) and run with
  JunctionIQ's signal logic, RESCO's delay, trip time and wait metrics, and tables beside
  RESCO's published results.
- Independent Double DQN with one network per signal, trained together in stacked tensors,
  with validation-based model selection. Results for 5 training seeds per map are in
  `results/resco/`, with the seed-1 models.
- Fairness rules in the RESCO environment: a 60 s maximum green, and a 120 s maximum red for
  an approach with stopped vehicles.
- RESCO detection covers the 200 m before each stop line, upstream lanes included, so a queue
  behind a short stub lane is seen.
- Dashboard: a RESCO benchmark table.
- Gymnasium environments for every RESCO map and for Kowdenahalli (`import junctioniq.envs`,
  then `gym.make("JunctionIQ/RESCO-cologne3-v0")` or `"JunctionIQ/Kowdenahalli-v0"`). A map
  with several signals takes one phase per signal (`MultiDiscrete`).
- PettingZoo environments with one agent per signal (`junctioniq.envs.parallel_env` and the
  AEC `junctioniq.envs.env`), for the RESCO maps and for Kowdenahalli. They pass PettingZoo's
  API and seed tests. sumo-rl's own wrapper doesn't work with PettingZoo 1.28.
- `junctioniq.benchmark.pretrained`: the trained seed-1 RESCO models, downloaded from a pinned
  commit and checked by SHA-256, and `TrainedPolicy` to run them in any of the environments.
- Colab notebook `notebooks/resco_quickstart.ipynb`: installs SUMO and JunctionIQ, reproduces
  the Cologne single-signal result for fixed-time, max-pressure and the trained Double DQN,
  tries both environment APIs and trains a small model.
- Package metadata for PyPI: a description page (`docs/pypi.md`), classifiers, project links
  and a source distribution limited to the package and its documents.

### Changed
- Dependency lower bounds are looser so the package installs beside other libraries (for
  example in Colab): Gymnasium 1.0+, NumPy 2.0+, PyTorch 2.6+, PyYAML 6.0.1+, Matplotlib 3.9+.
  CI still uses the exact versions in `uv.lock`.
- `JunctionEnv` and `RescoEnv` take `use_libsumo=False` to run through TraCI, so several
  environments can share a process. Starting a second libsumo environment now stops the first
  one with a clear error instead of corrupting it.

## [0.2.0] - 2026-12-13

A web dashboard and current library versions.

### Added
- Web dashboard (`web/`, React 19, TypeScript, Vite): two controllers side by side on the same
  simulated day, with vehicles, signal colours and queues on a map of the junctions, a queue
  chart you can scrub, and the published results table. It runs against the API, or as a
  static site with pre-recorded days.
- `junctioniq serve`: a FastAPI service that simulates days in worker processes and caches the
  replays. It also serves the built dashboard.
- `junctioniq replay` and `junctioniq export-demo` to record days for the dashboard.
- Dockerfile with CPU-only PyTorch; CI builds the image and calls its API.
- CI job for the dashboard (type check, tests, build) and a GitHub Pages workflow.

### Changed
- Upgraded to SUMO 1.29, PyTorch 2.15, NumPy 2.2+, Gymnasium 1.2 and current versions of the
  other dependencies. The evaluation gives the same numbers as before.
- Tracking uses ByteTrack from Roboflow's `trackers` library instead of Supervision's built-in
  tracker. On the demo clip it splits fewer vehicles into several tracks.
- `evaluate` is split into reusable `make_env` and `run_episode` functions, and the environment
  takes an optional per-second callback for recording.

## [0.1.0] - 2026-10-06

JunctionIQ milestone 1: the 2021 college project rewritten as one tested Python package.

### Added
- `junctioniq` command with `build-network`, `simulate`, `train`, `evaluate` and `detect`.
- Kowdenahalli scenario: network rebuilt from the OpenStreetMap extract with left-hand traffic,
  plus a seeded, time-varying demand model with cars, two-wheelers and trucks.
- Gymnasium environment for all four signals, with yellow phases, a minimum green, three reward
  options and travel-time, stop-time and queue metrics.
- Baselines: fixed-time plans, SUMO actuated control, max-pressure and random.
- Double DQN in PyTorch with replay, soft target updates, validation and checkpoints.
- Evaluation of controllers on the same held-out days, with tables and plots in `results/`.
- Vision pipeline: YOLOX (ONNX) detection, ByteTrack tracking, camera-motion compensation and
  queue counts, optionally per zone; annotated video and CSV output.
- A 15-second demo clip from the team's Bengaluru footage.
- Tests, Ruff, GitHub Actions, README, development guide, roadmap and notices.

### Changed
- Signals now switch through a 3 s yellow after at least 10 s of green. The 2021 agent set
  phases directly every 2 s with no yellow.
- The learner is a Double DQN with batched updates, replacing a Keras DQN that fitted one sample
  at a time and had no target network.
- Detection uses YOLOX through ONNX Runtime instead of darkflow on TensorFlow 1.x.
- SUMO is installed from PyPI; no hard-coded Windows paths.

### Removed
- The bundled Windows SUMO install, the committed Windows Python 3.6 virtualenv, darkflow and
  its configs, the YOLO weights links, and about 170 MB of videos (5,625 files and about 500 MB in
  total). They remain in the git history.

## [2021-12-31] - original project

"Synchronous Traffic Light": vehicle counting with darkflow YOLO (module 1) and DQN signal
control in SUMO for four Kowdenahalli junctions (module 2), built on two public 2018
repositories (see [NOTICE.md](NOTICE.md)).

[0.1.0]: https://github.com/imkarthiknr/Synchronous-Traffic-Light/compare/9afc6d2...main
