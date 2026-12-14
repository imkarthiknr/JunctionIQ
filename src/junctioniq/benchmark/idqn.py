"""Independent Double DQN for many signals at once, vectorised across signals.

Each signal has its own Q-network, target network, optimiser state and replay samples,
exactly like one :class:`junctioniq.rl.dqn.DQNAgent` per signal with the same
:class:`~junctioniq.rl.dqn.DQNConfig`. The networks are only *stored* together: the
weights of all signals are stacked along a first axis and run with batched matrix
products, so a 21-signal map costs one small forward/backward pass per step instead of 21.
Nothing is shared: the loss is a sum of per-signal losses over disjoint weights, Adam works
element by element, and the gradient norm is clipped per signal.

Signals differ in how many lanes and greens they have. Observations are zero-padded to the
largest size (padded inputs are always 0, so their weights never matter) and padded actions
are masked out. :meth:`IndependentDQN.export` writes each signal's weights back in the
``DQNAgent`` layout, so a trained model is evaluated with the plain ``DQNAgent`` class.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from junctioniq.rl.dqn import DQNConfig


class StackedMLP(nn.Module):
    """A separate 2-hidden-layer MLP per signal: input [S, B, I] -> output [S, B, O]."""

    def __init__(self, in_sizes: list[int], out_sizes: list[int], hidden: int) -> None:
        super().__init__()
        n, i_max, o_max = len(in_sizes), max(in_sizes), max(out_sizes)
        shapes = [(i_max, hidden), (hidden, hidden), (hidden, o_max)]
        fan_ins = [in_sizes, [hidden] * n, [hidden] * n]
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        for (rows, cols), fans in zip(shapes, fan_ins, strict=True):
            w = torch.empty(n, rows, cols)
            b = torch.empty(n, 1, cols)
            for s, fan in enumerate(fans):  # nn.Linear's default initialisation, per signal
                bound = 1.0 / math.sqrt(fan)
                w[s].uniform_(-bound, bound)
                b[s].uniform_(-bound, bound)
            self.weights.append(nn.Parameter(w))
            self.biases.append(nn.Parameter(b))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        last = len(self.weights) - 1
        for k, (w, b) in enumerate(zip(self.weights, self.biases, strict=True)):
            x = torch.baddbmm(b, x, w)
            if k < last:
                x = torch.relu(x)
        return x


class StackedReplay:
    """One ring buffer for all signals (they all act every step); sampled per signal."""

    def __init__(self, capacity: int, n_signals: int, n_obs: int, seed: int = 0) -> None:
        self.capacity, self.n = capacity, n_signals
        self.obs = np.zeros((capacity, n_signals, n_obs), dtype=np.float32)
        self.next_obs = np.zeros((capacity, n_signals, n_obs), dtype=np.float32)
        self.actions = np.zeros((capacity, n_signals), dtype=np.int64)
        self.rewards = np.zeros((capacity, n_signals), dtype=np.float32)
        self.dones = np.zeros((capacity, n_signals), dtype=np.float32)
        self.size = 0
        self._next = 0
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.size

    def add(self, obs, actions, rewards, next_obs, terminated: bool) -> None:
        i = self._next
        self.obs[i], self.actions[i], self.rewards[i] = obs, actions, rewards
        self.next_obs[i], self.dones[i] = next_obs, float(terminated)
        self._next = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict[str, torch.Tensor]:
        idx = self._rng.integers(0, self.size, size=(self.n, batch_size))  # independent per signal
        sig = np.arange(self.n)[:, None]
        return {
            "obs": torch.from_numpy(self.obs[idx, sig]),
            "actions": torch.from_numpy(self.actions[idx, sig]),
            "rewards": torch.from_numpy(self.rewards[idx, sig]),
            "next_obs": torch.from_numpy(self.next_obs[idx, sig]),
            "dones": torch.from_numpy(self.dones[idx, sig]),
        }


class IndependentDQN:
    def __init__(
        self,
        names: list[str],
        obs_sizes: list[int],
        n_actions: list[int],
        config: DQNConfig | None = None,
        seed: int = 0,
    ) -> None:
        self.config = cfg = config or DQNConfig()
        self.names, self.obs_sizes, self.n_actions = list(names), list(obs_sizes), list(n_actions)
        self.n_obs, self.o_max = max(obs_sizes), max(n_actions)
        torch.manual_seed(seed)
        self._rng = np.random.default_rng(seed)
        self.online = StackedMLP(obs_sizes, n_actions, cfg.hidden)
        self.target = StackedMLP(obs_sizes, n_actions, cfg.hidden)
        self.target.load_state_dict(self.online.state_dict())
        self.target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=cfg.lr)
        mask = torch.zeros(len(names), 1, self.o_max)
        for s, n in enumerate(n_actions):
            mask[s, :, n:] = float("-inf")
        self.mask = mask  # added to Q-values so padded actions are never chosen
        self.buffer = StackedReplay(cfg.buffer_size, len(names), self.n_obs, seed=seed)

    def pad(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        out = np.zeros((len(self.names), self.n_obs), dtype=np.float32)
        for s, name in enumerate(self.names):
            o = obs[name]
            out[s, : len(o)] = o
        return out

    @torch.no_grad()
    def act(self, obs: np.ndarray, epsilon: float) -> np.ndarray:
        q = self.online(torch.from_numpy(obs).unsqueeze(1)) + self.mask
        greedy = q.squeeze(1).argmax(dim=1).numpy()
        explore = self._rng.random(len(self.names)) < epsilon
        random = np.array([self._rng.integers(n) for n in self.n_actions])
        return np.where(explore, random, greedy)

    def learn(self, batch: dict[str, torch.Tensor]) -> float:
        cfg = self.config
        q = self.online(batch["obs"]).gather(2, batch["actions"].unsqueeze(2)).squeeze(2)
        with torch.no_grad():
            next_action = (self.online(batch["next_obs"]) + self.mask).argmax(dim=2, keepdim=True)
            next_q = self.target(batch["next_obs"]).gather(2, next_action).squeeze(2)
            target = batch["rewards"] + cfg.gamma * (1.0 - batch["dones"]) * next_q
        per_signal = nn.functional.smooth_l1_loss(q, target, reduction="none").mean(dim=1)
        self.optimizer.zero_grad()
        per_signal.sum().backward()
        self._clip_per_signal(cfg.max_grad_norm)
        self.optimizer.step()
        with torch.no_grad():
            for t, o in zip(self.target.parameters(), self.online.parameters(), strict=True):
                t.lerp_(o, cfg.target_update_tau)
        return float(per_signal.mean().item())

    def _clip_per_signal(self, max_norm: float) -> None:
        grads = [p.grad for p in self.online.parameters()]
        sq = sum(g.pow(2).flatten(1).sum(dim=1) for g in grads)
        scale = (max_norm / (sq.sqrt() + 1e-6)).clamp(max=1.0)
        for g in grads:
            g.mul_(scale.view(-1, *([1] * (g.dim() - 1))))

    def export(self) -> dict[str, dict]:
        """Each signal's online network as a ``DQNAgent`` state dict (nn.Sequential layout)."""
        out = {}
        ws = [w.detach() for w in self.online.weights]
        bs = [b.detach() for b in self.online.biases]
        for s, name in enumerate(self.names):
            n_in, n_out = self.obs_sizes[s], self.n_actions[s]
            state = {
                "0.weight": ws[0][s, :n_in, :].T.clone(),
                "0.bias": bs[0][s, 0].clone(),
                "2.weight": ws[1][s].T.clone(),
                "2.bias": bs[1][s, 0].clone(),
                "4.weight": ws[2][s, :, :n_out].T.clone(),
                "4.bias": bs[2][s, 0, :n_out].clone(),
            }
            out[name] = {"n_obs": n_in, "n_actions": n_out, "online": state}
        return out
