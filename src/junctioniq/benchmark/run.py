"""Train and evaluate JunctionIQ's controllers on the RESCO maps, and write the results table.

Protocol, following RESCO where it is specified:

- Each map is its one recorded hour of demand. Vehicles are never teleported, and vehicles
  still driving or still waiting to enter at the end of the hour count (see
  :func:`junctioniq.benchmark.resco.trip_metrics`).
- Rule-based controllers (fixed-time, actuated, max-pressure) are run on 5 SUMO seeds.
- The learned controller is independent Double DQN: one JunctionIQ ``DQNAgent`` per signal,
  each with its own replay buffer, trained for ``episodes`` hours (RESCO trains IDQN for
  100), once per training seed.
- Two numbers are reported for it: RESCO's own measure, the best training episode
  averaged over seeds (exploration still on), and the final greedy policy on the same 5
  evaluation seeds as the rule-based controllers.
"""

from __future__ import annotations

import csv
import json
import os
import time
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from junctioniq.benchmark.resco import MAPS, PUBLISHED, PUBLISHED_SOURCE, RescoEnv, max_pressure
from junctioniq.rl.dqn import DQNConfig

POLICIES = ("fixed", "actuated", "max-pressure", "dqn")
LABELS = {
    "fixed": "Fixed-time (network's plan)",
    "actuated": "Actuated (SUMO)",
    "max-pressure": "Max-pressure",
    "dqn": "Independent Double DQN",
}
METRICS = (("delay", "Avg. delay"), ("trip_time", "Avg. trip time"), ("wait", "Avg. wait"))
EVAL_SEEDS = (1000, 1001, 1002, 1003, 1004)


@dataclass
class RescoTrainConfig:
    episodes: int = 100
    delta: int = 5
    yellow_time: int = 3
    min_green: int = 10
    max_green: int | None = 60
    max_red: int | None = 120
    # 128 hidden units instead of the Kowdenahalli model's 256: each network here picks one
    # signal's green (2-4 actions), not a joint action for four junctions, and it keeps a
    # 21-signal map trainable on a laptop CPU.
    dqn: DQNConfig = field(default_factory=lambda: DQNConfig(hidden=128))
    # Like the Kowdenahalli model: every few hours the greedy policy is tried on separate
    # validation seeds, and the best one is kept as model.pt.
    validate_from: int = 40
    validate_every: int = 5
    validation_seeds: tuple[int, ...] = (500, 501)


def _one_thread() -> None:
    import torch

    torch.set_num_threads(1)


def run_rule(map_name: str, policy: str, seed: int) -> dict:
    """One hour with a rule-based controller."""
    control = "agent" if policy == "max-pressure" else policy
    env = RescoEnv(map_name, control=control)
    try:
        env.reset(seed=seed)
        while not env.done:
            env.step(max_pressure(env) if policy == "max-pressure" else None)
        return env.results()
    finally:
        env.close()


def _env_settings(cfg: RescoTrainConfig) -> dict:
    return {
        "delta": cfg.delta,
        "yellow_time": cfg.yellow_time,
        "min_green": cfg.min_green,
        "max_green": cfg.max_green,
        "max_red": cfg.max_red,
    }


def train_dqn(
    map_name: str, seed: int, out_dir: Path, cfg: RescoTrainConfig | None = None, log=print
) -> list[dict]:
    """Independent Double DQN on one map. Writes ``training.csv`` and ``model.pt`` to out_dir."""
    import torch

    from junctioniq.benchmark.idqn import IndependentDQN

    cfg = cfg or RescoTrainConfig()
    _one_thread()
    out_dir.mkdir(parents=True, exist_ok=True)
    env = RescoEnv(map_name, **_env_settings(cfg))
    names = env.agents
    learner = IndependentDQN(
        names,
        [env.obs_size(tl) for tl in names],
        [env.n_actions(tl) for tl in names],
        cfg.dqn,
        seed=seed,
    )
    rows, step = [], 0
    best_delay, best_episode, best_agents = float("inf"), cfg.episodes, None
    try:
        for episode in range(1, cfg.episodes + 1):
            start = time.time()
            obs = learner.pad(env.reset(seed=seed * 1000 + episode))
            total_reward, losses = 0.0, []
            while not env.done:
                actions = learner.act(obs, cfg.dqn.epsilon(step))
                next_obs, rewards, _done, _ = env.step(dict(zip(names, actions, strict=True)))
                next_obs = learner.pad(next_obs)
                r = np.array([rewards[tl] for tl in names], dtype=np.float32)
                # The end of the hour is a time limit, not a terminal state.
                learner.buffer.add(obs, actions, r, next_obs, False)
                if (
                    step >= cfg.dqn.learning_starts
                    and step % cfg.dqn.train_every == 0
                    and len(learner.buffer) >= cfg.dqn.batch_size
                ):
                    losses.append(learner.learn(learner.buffer.sample(cfg.dqn.batch_size)))
                total_reward += float(r.sum())
                obs = next_obs
                step += 1
            row = {
                "episode": episode,
                "epsilon": round(cfg.dqn.epsilon(step), 4),
                "reward": round(total_reward, 2),
                "loss": round(float(np.mean(losses)), 5) if losses else "",
                **{k: round(v, 3) for k, v in env.results().items()},
                "validation_delay": "",
            }
            if episode >= cfg.validate_from and (
                episode % cfg.validate_every == 0 or episode == cfg.episodes
            ):
                hours = [_greedy_hour(env, learner, s) for s in cfg.validation_seeds]
                delay = float(np.mean(hours))
                row["validation_delay"] = round(delay, 3)
                if delay < best_delay:
                    best_delay, best_episode = delay, episode
                    best_agents = learner.export()
            row["seconds"] = round(time.time() - start, 1)
            rows.append(row)
            if episode % 10 == 0 or episode == cfg.episodes:
                log(f"{map_name} seed {seed} episode {episode}: delay {row['delay']:.1f} s")
    finally:
        env.close()
    with (out_dir / "training.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    torch.save(
        {
            "map": map_name,
            "seed": seed,
            "env": _env_settings(cfg),
            "config": asdict(cfg.dqn),
            "episode": best_episode,
            "validation_delay": best_delay,
            "agents": best_agents or learner.export(),
        },
        out_dir / "model.pt",
    )
    return rows


def _greedy_hour(env: RescoEnv, learner, seed: int) -> float:
    obs = learner.pad(env.reset(seed=seed))
    while not env.done:
        actions = learner.act(obs, 0.0)
        obs = learner.pad(env.step(dict(zip(env.agents, actions, strict=True)))[0])
    return env.results()["delay"]


def run_dqn(map_name: str, model: Path, seed: int) -> dict:
    """One hour with a trained independent Double DQN, acting greedily."""
    import torch

    from junctioniq.rl.dqn import DQNAgent

    _one_thread()
    data = torch.load(model, map_location="cpu", weights_only=True)
    cfg = DQNConfig(**data["config"])
    agents = {}
    for tl, a in data["agents"].items():
        agent = DQNAgent(a["n_obs"], a["n_actions"], cfg)
        agent.online.load_state_dict(a["online"])
        agents[tl] = agent
    env = RescoEnv(map_name, **data["env"])
    try:
        obs = env.reset(seed=seed)
        while not env.done:
            obs, _, _, _ = env.step({tl: a.act(obs[tl], 0.0) for tl, a in agents.items()})
        return env.results()
    finally:
        env.close()


def _train_job(map_name: str, seed: int, out: str, episodes: int) -> tuple[str, int, list[dict]]:
    cfg = RescoTrainConfig(episodes=episodes)
    rows = train_dqn(map_name, seed, Path(out) / "runs" / map_name / f"seed{seed}", cfg)
    return map_name, seed, rows


def _eval_job(map_name: str, policy: str, seed: int, model: str | None) -> dict:
    metrics = (
        run_dqn(map_name, Path(model), seed)
        if policy == "dqn"
        else run_rule(map_name, policy, seed)
    )
    return {"map": map_name, "policy": policy, "seed": seed, "model": model or "", **metrics}


def benchmark(
    maps: Iterable[str],
    policies: Iterable[str],
    train_seeds: Iterable[int],
    out_dir: Path,
    episodes: int = 100,
    jobs: int | None = None,
    log=print,
) -> list[dict]:
    """Train (if ``dqn`` is listed), evaluate and write ``evaluation.csv`` and ``summary.md``."""
    maps, policies, train_seeds = list(maps), list(policies), list(train_seeds)
    for p in policies:
        if p not in POLICIES:
            raise ValueError(f"Unknown policy {p!r}. Choose from: {', '.join(POLICIES)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = jobs or os.cpu_count() or 1

    with ProcessPoolExecutor(jobs) as pool:
        if "dqn" in policies:
            futures = [
                pool.submit(_train_job, m, s, str(out_dir), episodes)
                for m in sorted(maps, key=lambda m: -len(RescoEnv(m).agents))
                for s in train_seeds
            ]
            for f in as_completed(futures):
                m, s, rows = f.result()
                best = min(r["delay"] for r in rows)
                log(f"trained {m} seed {s}: best training-episode delay {best:.1f} s")

        futures = []
        for m in maps:
            for p in policies:
                if p == "dqn":
                    for s in train_seeds:
                        model = out_dir / "runs" / m / f"seed{s}" / "model.pt"
                        futures += [pool.submit(_eval_job, m, p, e, str(model)) for e in EVAL_SEEDS]
                else:
                    futures += [pool.submit(_eval_job, m, p, e, None) for e in EVAL_SEEDS]
        rows = [f.result() for f in futures]

    rows.sort(key=lambda r: (list(MAPS).index(r["map"]), POLICIES.index(r["policy"]), r["seed"]))
    with (out_dir / "evaluation.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_summary(out_dir, maps, policies, train_seeds, episodes)
    return rows


# ----- summary -------------------------------------------------------------------


def _training_best(out_dir: Path, map_name: str, seeds: list[int]) -> dict[str, tuple] | None:
    """RESCO's measure: per seed the best training episode (by delay), averaged over seeds."""
    best = []
    for s in seeds:
        path = out_dir / "runs" / map_name / f"seed{s}" / "training.csv"
        if not path.exists():
            return None
        with path.open() as fh:
            rows = list(csv.DictReader(fh))
        best.append(min(rows, key=lambda r: float(r["delay"])))
    return {
        k: (np.mean([float(b[k]) for b in best]), np.std([float(b[k]) for b in best]))
        for k, _ in METRICS
    }


def load_summary(out_dir: Path) -> dict:
    """Everything the README table and the dashboard need, from evaluation.csv."""
    meta = json.loads((out_dir / "meta.json").read_text())
    with (out_dir / "evaluation.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    result: dict = {"meta": meta, "maps": {}}
    for m in meta["maps"]:
        entry: dict = {"title": MAPS[m].title, "signals": None, "ours": {}, "published": {}}
        for p in meta["policies"]:
            mine = [r for r in rows if r["map"] == m and r["policy"] == p]
            if not mine:
                continue
            if p == "dqn":
                # mean over training seeds of each seed's mean over evaluation seeds
                per_seed = {}
                for r in mine:
                    per_seed.setdefault(r["model"], []).append(r)
                stats = {}
                for k, _ in METRICS:
                    seed_means = [np.mean([float(r[k]) for r in v]) for v in per_seed.values()]
                    stats[k] = [
                        round(float(np.mean(seed_means)), 2),
                        round(float(np.std(seed_means)), 2),
                    ]
                entry["ours"]["dqn"] = stats
                best = _training_best(out_dir, m, meta["train_seeds"])
                if best:
                    entry["ours"]["dqn-best-episode"] = {
                        k: [round(float(v[0]), 2), round(float(v[1]), 2)] for k, v in best.items()
                    }
            else:
                entry["ours"][p] = {
                    k: [
                        round(float(np.mean([float(r[k]) for r in mine])), 2),
                        round(float(np.std([float(r[k]) for r in mine])), 2),
                    ]
                    for k, _ in METRICS
                }
        for k, _ in METRICS:
            for alg, values in PUBLISHED[k].items():
                entry["published"].setdefault(alg, {})[k] = values[m]
        result["maps"][m] = entry
    return result


def write_summary(
    out_dir: Path, maps: list[str], policies: list[str], seeds: list[int], episodes: int
) -> None:
    (out_dir / "meta.json").write_text(
        json.dumps(
            {
                "maps": maps,
                "policies": policies,
                "train_seeds": seeds,
                "eval_seeds": list(EVAL_SEEDS),
                "episodes": episodes,
                "published_source": PUBLISHED_SOURCE,
            },
            indent=2,
        )
        + "\n"
    )
    data = load_summary(out_dir)
    (out_dir / "summary.json").write_text(json.dumps(data, indent=2) + "\n")
    (out_dir / "summary.md").write_text(markdown_tables(data), encoding="utf-8")


def markdown_tables(data: dict, metrics=METRICS) -> str:
    maps = data["meta"]["maps"]
    out = []
    for key, title in metrics:
        out.append(f"### {title} (s per vehicle, lower is better)\n")
        out.append("| Controller | " + " | ".join(data["maps"][m]["title"] for m in maps) + " |")
        out.append("| --- | " + " | ".join("---:" for _ in maps) + " |")
        rows = []
        for p in data["meta"]["policies"]:
            names = [p] if p != "dqn" else ["dqn-best-episode", "dqn"]
            for name in names:
                label = {
                    "dqn": "**Independent Double DQN (ours), final policy**",
                    "dqn-best-episode": "**Independent Double DQN (ours), best training hour**",
                }.get(name) or f"{LABELS[name]} (ours)"
                cells = []
                for m in maps:
                    v = data["maps"][m]["ours"].get(name)
                    cells.append(f"{v[key][0]:.2f} ± {v[key][1]:.2f}" if v else "")
                rows.append(f"| {label} | " + " | ".join(cells) + " |")
        for alg in PUBLISHED[key]:
            cells = [f"{data['maps'][m]['published'][alg][key]:.2f}" for m in maps]
            rows.append(f"| {alg} (RESCO, published) | " + " | ".join(cells) + " |")
        out += rows
        out.append("")
    meta = data["meta"]
    out.append(
        f"Ours: mean ± standard deviation over evaluation seeds {meta['eval_seeds'][0]} to "
        f"{meta['eval_seeds'][-1]} (rule-based), or over {len(meta['train_seeds'])} training "
        f"seeds ({meta['episodes']} training hours each) for the DQN. Published: "
        f"{meta['published_source']} (best training episode, mean of 5 seeds).\n"
    )
    return "\n".join(out)
