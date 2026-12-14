### Avg. delay (s per vehicle, lower is better)

| Controller | Cologne single | Cologne corridor | Cologne region | Ingolstadt single | Ingolstadt corridor | Ingolstadt region |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed-time (network's plan) (ours) | 43.45 ± 1.03 | 36.63 ± 0.93 | 48.55 ± 0.90 | 30.24 ± 0.41 | 129.30 ± 3.59 | 207.11 ± 131.88 |
| Actuated (SUMO) (ours) | 61.83 ± 5.31 | 46.04 ± 21.51 | 41.37 ± 2.11 | 21.23 ± 1.85 | 32.41 ± 0.43 | 102.00 ± 31.28 |
| Max-pressure (ours) | 16.38 ± 0.23 | 29.84 ± 21.14 | 21.27 ± 0.55 | 14.43 ± 0.47 | 31.78 ± 2.17 | 96.30 ± 39.16 |
| **Independent Double DQN (ours), best training hour** | 14.22 ± 0.29 | 16.05 ± 0.22 | 18.11 ± 0.23 | 11.83 ± 0.25 | 23.67 ± 0.25 | 55.03 ± 0.74 |
| **Independent Double DQN (ours), final policy** | 34.06 ± 39.63 | 101.16 ± 69.34 | 17.89 ± 0.08 | 12.37 ± 0.28 | 23.58 ± 1.05 | 133.20 ± 56.62 |
| IDQN (RESCO, published) | 26.05 | 23.99 | 22.06 | 21.48 | 31.19 | 59.64 |
| IPPO (RESCO, published) | 55.07 | 22.13 | 21.49 | 19.85 | 30.70 | 67.65 |
| MPLight (RESCO, published) | 28.74 | 83.65 | 60.42 | 28.31 | 48.21 | 78.16 |
| FMA2C (RESCO, published) | 30.12 | 25.37 | 33.28 | 25.36 | 48.99 | 90.42 |

### Avg. trip time (s per vehicle, lower is better)

| Controller | Cologne single | Cologne corridor | Cologne region | Ingolstadt single | Ingolstadt corridor | Ingolstadt region |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed-time (network's plan) (ours) | 61.81 ± 0.57 | 72.09 ± 0.89 | 113.39 ± 0.94 | 48.57 ± 0.40 | 146.38 ± 4.11 | 337.52 ± 114.06 |
| Actuated (SUMO) (ours) | 76.70 ± 5.07 | 79.58 ± 17.19 | 106.60 ± 2.56 | 40.09 ± 1.48 | 73.72 ± 0.43 | 242.93 ± 35.30 |
| Max-pressure (ours) | 37.85 ± 0.18 | 65.06 ± 17.60 | 86.17 ± 0.48 | 33.44 ± 0.37 | 72.07 ± 1.34 | 238.42 ± 42.54 |
| **Independent Double DQN (ours), best training hour** | 36.08 ± 0.31 | 52.92 ± 0.25 | 83.06 ± 0.28 | 31.32 ± 0.24 | 64.71 ± 0.21 | 194.01 ± 0.85 |
| **Independent Double DQN (ours), final policy** | 42.53 ± 12.99 | 92.78 ± 32.26 | 82.80 ± 0.07 | 31.63 ± 0.24 | 64.27 ± 0.28 | 263.13 ± 43.50 |
| IDQN (RESCO, published) | 43.59 | 59.00 | 86.02 | 35.29 | 68.69 | 197.23 |
| IPPO (RESCO, published) | 67.70 | 57.45 | 85.54 | 34.19 | 68.34 | 205.44 |
| MPLight (RESCO, published) | 45.85 | 102.30 | 123.93 | 41.07 | 76.58 | 215.72 |
| FMA2C (RESCO, published) | 47.31 | 61.68 | 97.53 | 39.40 | 85.03 | 226.50 |

### Avg. wait (s per vehicle, lower is better)

| Controller | Cologne single | Cologne corridor | Cologne region | Ingolstadt single | Ingolstadt corridor | Ingolstadt region |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed-time (network's plan) (ours) | 27.15 ± 0.48 | 23.24 ± 0.72 | 30.24 ± 0.69 | 17.29 ± 0.33 | 77.05 ± 3.25 | 156.21 ± 119.18 |
| Actuated (SUMO) (ours) | 37.43 ± 3.67 | 29.62 ± 18.28 | 21.78 ± 1.54 | 10.45 ± 1.13 | 14.63 ± 0.30 | 60.68 ± 28.33 |
| Max-pressure (ours) | 5.61 ± 0.09 | 18.39 ± 18.65 | 6.91 ± 0.37 | 4.24 ± 0.29 | 12.58 ± 0.91 | 55.03 ± 36.26 |
| **Independent Double DQN (ours), best training hour** | 5.09 ± 0.26 | 6.53 ± 0.22 | 5.55 ± 0.09 | 3.69 ± 0.21 | 8.69 ± 0.15 | 21.92 ± 0.49 |
| **Independent Double DQN (ours), final policy** | 12.13 ± 14.00 | 48.75 ± 34.35 | 5.46 ± 0.06 | 3.85 ± 0.07 | 8.42 ± 0.22 | 88.95 ± 45.04 |
| IDQN (RESCO, published) | 7.98 | 8.50 | 5.46 | 3.93 | 8.71 | 20.19 |
| IPPO (RESCO, published) | 26.15 | 7.37 | 5.01 | 3.21 | 8.20 | 26.45 |
| MPLight (RESCO, published) | 8.61 | 46.25 | 30.34 | 8.27 | 15.05 | 34.57 |
| FMA2C (RESCO, published) | 11.23 | 11.30 | 14.19 | 7.27 | 21.90 | 44.16 |

Ours: mean ± standard deviation over evaluation seeds 1000 to 1004 (rule-based), or over 5 training seeds (100 training hours each) for the DQN. Published: Ault and Sharon, Reinforcement Learning Benchmarks for Traffic Signal Control, NeurIPS 2021 Datasets and Benchmarks Track, Table 1 (best training episode, mean of 5 seeds).
