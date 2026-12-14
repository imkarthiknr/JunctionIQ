"""Trained RESCO policies: the independent Double DQN checkpoints behind the README table.

``results/resco/runs/<map>/seed1/model.pt`` in the repository holds, for each RESCO map,
the training-seed-1 model of the published benchmark run (one small Q-network per
signal, chosen on validation seeds). An installed package does not carry the
``results`` folder, so :func:`checkpoint` uses the repository copy when it is there and
otherwise downloads the file from GitHub at a pinned commit, checks its SHA-256 and
caches it under ``~/.cache/junctioniq`` (or ``$JUNCTIONIQ_CACHE``).

:class:`TrainedPolicy` turns a checkpoint into a callable that maps the observations of a
:class:`~junctioniq.benchmark.resco.RescoEnv` (or the PettingZoo environment built on it)
to one green per signal::

    policy = TrainedPolicy.pretrained("cologne1")
    env = RescoEnv("cologne1", **policy.env_kwargs)
    obs = env.reset(seed=1000)
    while not env.done:
        obs, *_ = env.step(policy(obs))
    env.results()  # delay 14.28 s, as in results/resco/evaluation.csv
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path

import numpy as np

from junctioniq.benchmark.resco import MAPS

REPOSITORY = "imkarthiknr/JunctionIQ"
# The commit that merged the RESCO benchmark (PR 3); the checkpoints below are its files.
COMMIT = "38081724482ff37fb66eeebff0decca0a9fee3e9"
SHA256 = {
    "cologne1": "b263a2863aec807f9efbea8afbed9177fb6b2a14f692b7f52505849376602f18",
    "cologne3": "04d6a49a016c94438703c116ea6423b23c3531acc12c552dcbfa1a56edad08b3",
    "cologne8": "c4d11720e267a47c20fa4972a7214df65440a45882c6d4811f51a54588bcd860",
    "ingolstadt1": "ad436a3852146f14c5fa724263b4a4956783e8014a1eabc6b00bb74acfd46225",
    "ingolstadt7": "a2355d1f0f56e6bcb6f3a4a206bdde17bcb93dd92979e88e8d1a1e5c1794778f",
    "ingolstadt21": "0022c83e7787b6b3ff6b1cd56ca9633a677254d0b25e7f31049ff9c83afd16d6",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def repo_path(map_name: str) -> str:
    """The checkpoint's path inside the repository."""
    return f"results/resco/runs/{map_name}/seed1/model.pt"


def checkpoint_url(map_name: str) -> str:
    return f"https://raw.githubusercontent.com/{REPOSITORY}/{COMMIT}/{repo_path(map_name)}"


def checkpoint(map_name: str, log=print) -> Path:
    """A local copy of the trained model for ``map_name``, downloaded if needed."""
    if map_name not in MAPS:
        raise ValueError(f"Unknown RESCO map {map_name!r}. Choose from: {', '.join(MAPS)}")
    expected = SHA256[map_name]
    home = Path(os.environ.get("JUNCTIONIQ_HOME", Path.cwd()))
    local = home / repo_path(map_name)
    if local.is_file() and _sha256(local) == expected:
        return local
    base = os.environ.get("JUNCTIONIQ_CACHE") or Path.home() / ".cache" / "junctioniq"
    path = Path(base) / "resco" / COMMIT[:7] / f"{map_name}.pt"
    if path.is_file() and _sha256(path) == expected:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    log(f"Downloading the trained {map_name} model to {path.parent} ...")
    urllib.request.urlretrieve(checkpoint_url(map_name), tmp)
    digest = _sha256(tmp)
    if digest != expected:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Checksum mismatch for the {map_name} model: got {digest}")
    tmp.replace(path)
    return path


class TrainedPolicy:
    """Greedy independent Double DQN: one JunctionIQ ``DQNAgent`` per signal."""

    def __init__(self, data: dict) -> None:
        from junctioniq.rl.dqn import DQNAgent, DQNConfig

        cfg = DQNConfig(**data["config"])
        self.map: str = data["map"]
        # The environment settings the model was trained with (minimum, maximum green ...).
        self.env_kwargs: dict = dict(data["env"])
        self.agents = {}
        for tl, a in data["agents"].items():
            agent = DQNAgent(a["n_obs"], a["n_actions"], cfg)
            agent.online.load_state_dict(a["online"])
            agent.online.eval()
            self.agents[tl] = agent

    @classmethod
    def load(cls, path: str | Path) -> TrainedPolicy:
        import torch

        return cls(torch.load(path, map_location="cpu", weights_only=True))

    @classmethod
    def pretrained(cls, map_name: str, log=print) -> TrainedPolicy:
        """The model behind the README's RESCO table (training seed 1)."""
        return cls.load(checkpoint(map_name, log=log))

    def act(self, agent: str, obs: np.ndarray) -> int:
        return int(self.agents[agent].act(np.asarray(obs, dtype=np.float32), 0.0))

    def __call__(self, observations: dict[str, np.ndarray]) -> dict[str, int]:
        return {tl: self.act(tl, o) for tl, o in observations.items() if tl in self.agents}
