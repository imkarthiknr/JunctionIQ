# Roadmap

JunctionIQ is planned in four milestones. Milestone 1 is in this repository now.

## Milestone 1: research core (done, v0.1.0)

- [x] Kowdenahalli scenario rebuilt from OpenStreetMap, left-hand traffic, reproducible demand
- [x] Gymnasium environment with safe switching (yellow, minimum green) and a joint action
- [x] Baselines: fixed-time (default and tuned), SUMO actuated, max-pressure, random
- [x] Double DQN in PyTorch, with validation-based model selection
- [x] Same-day evaluation on held-out seeds with published results
- [x] Vision: YOLOX + ByteTrack, camera-motion compensation, queue counts per zone
- [x] CLI, tests, CI and documentation

## Milestone 2: stronger learning

- [x] RESCO benchmark (Cologne and Ingolstadt, 1 to 21 signals) beside the published results
- [x] A per-junction (multi-agent) action space: one Double DQN per signal, used on RESCO
- [x] Fairness for side roads on RESCO's Ingolstadt corridor and region (a maximum red, and
      detection that reaches past short stub lanes)
- [ ] Kept DQN policies that never lock a junction on RESCO (7 of 150 evaluation hours do;
      validate on more hours, or penalise vehicles stuck inside a junction)
- [x] Gymnasium and PettingZoo environments for every RESCO map and Kowdenahalli, with a
      Colab notebook that reproduces a published result
- [ ] PyPI release of the package (metadata and wheel are ready)
- [ ] Find why repeated libsumo runs in one process sometimes differ from a fresh run (2 of 12
      repeats of one DQN hour on the Cologne single map gave 13.95 s instead of 14.28 s;
      TraCI gave 14.28 s every time). The notebook and tests use TraCI for now.
- [ ] PPO (Stable-Baselines3)
- [ ] Pressure and waiting-time rewards compared on the same evaluation days
- [ ] Robustness: demand far outside training, a lane closure, detector noise
- [ ] Hyper-parameter sweeps (several training seeds per result: done for RESCO)

## Milestone 3: from video to control

- [ ] Fine-tune the detector on Indian traffic (for example the IDD dataset), so small
      two-wheelers and auto-rickshaws are counted properly
- [ ] Feed queue counts from the vision pipeline into the environment's observation, and test
      the agent on queues measured from video instead of read from the simulator
- [ ] Zone calibration tool for a new fixed camera

## Milestone 4: product layer

- [x] FastAPI service: run simulations and return recorded days (0.2.0)
- [ ] Stream junction state while a simulation runs, and run full evaluations from the API
- [x] React 19 dashboard: map of the junctions, queues, signal phases and controller
      comparison (0.2.0)
- [x] Docker image (0.2.0)
- [x] Hosted demo on GitHub Pages: https://imkarthiknr.github.io/JunctionIQ/
