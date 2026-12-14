from importlib.util import find_spec

import numpy as np
import pytest
import torch

from junctioniq.benchmark.idqn import IndependentDQN
from junctioniq.benchmark.resco import MAPS, PUBLISHED, trip_metrics
from junctioniq.rl.dqn import DQNAgent, DQNConfig

needs_sumo_rl = pytest.mark.skipif(
    find_spec("sumo_rl") is None, reason="needs the benchmark extra (sumo-rl)"
)


def test_trip_metrics_follow_resco(tmp_path):
    path = tmp_path / "tripinfo.xml"
    path.write_text(
        "<tripinfos>"
        '<tripinfo id="a" duration="40" timeLoss="10" departDelay="2" waitingTime="5"'
        ' arrival="90"/>'
        '<tripinfo id="b" duration="60" timeLoss="20" departDelay="0" waitingTime="15"'
        ' arrival="-1"/>'
        '<tripinfo id="ghost_x" duration="999" timeLoss="999" departDelay="999"'
        ' waitingTime="999" arrival="1"/>'
        "</tripinfos>"
    )
    m = trip_metrics(path)
    assert m["vehicles"] == 2 and m["unfinished"] == 1
    assert m["delay"] == pytest.approx((12 + 20) / 2)  # timeLoss + departDelay
    assert m["trip_time"] == pytest.approx(50)
    assert m["wait"] == pytest.approx(10)


def test_published_table_covers_every_map():
    for metric in PUBLISHED.values():
        for alg in metric.values():
            assert set(alg) == set(MAPS)


def _filled(learner, rng, n=40):
    for _ in range(n):
        obs = rng.random((len(learner.names), learner.n_obs)).astype(np.float32)
        nxt = rng.random((len(learner.names), learner.n_obs)).astype(np.float32)
        learner.buffer.add(obs, learner.act(obs, 0.5), rng.random(len(learner.names)), nxt, False)


def test_independent_dqn_exports_plain_dqn_agents():
    cfg = DQNConfig(hidden=16)
    learner = IndependentDQN(["a", "b"], [5, 9], [2, 4], cfg, seed=0)
    rng = np.random.default_rng(0)
    _filled(learner, rng)
    for _ in range(3):
        learner.learn(learner.buffer.sample(8))
    obs = {"a": rng.random(5).astype(np.float32), "b": rng.random(9).astype(np.float32)}
    with torch.no_grad():
        q = learner.online(torch.from_numpy(learner.pad(obs)).unsqueeze(1)).squeeze(1)
    for s, (name, exported) in enumerate(learner.export().items()):
        agent = DQNAgent(exported["n_obs"], exported["n_actions"], cfg)
        agent.online.load_state_dict(exported["online"])
        n = exported["n_actions"]
        assert np.allclose(agent.q_values(obs[name]), q[s, :n].numpy(), atol=1e-5)


def test_independent_dqn_never_picks_padded_actions():
    learner = IndependentDQN(["a", "b"], [3, 3], [2, 4], DQNConfig(hidden=8), seed=1)
    obs = np.random.default_rng(1).random((2, 3)).astype(np.float32)
    for eps in (0.0, 1.0):
        actions = np.array([learner.act(obs, eps) for _ in range(200)])
        assert actions[:, 0].max() < 2 and actions[:, 1].max() < 4


def test_signals_learn_independently():
    """A huge loss on one signal must not change another signal's update."""
    cfg = DQNConfig(hidden=8, lr=1e-2, max_grad_norm=1.0)
    batch = {
        "obs": torch.ones(2, 4, 3),
        "actions": torch.zeros(2, 4, dtype=torch.int64),
        "next_obs": torch.ones(2, 4, 3),
        "dones": torch.ones(2, 4),
    }
    after = []
    for reward_a in (0.0, 1e6):
        learner = IndependentDQN(["a", "b"], [3, 3], [2, 2], cfg, seed=3)
        learner.learn({**batch, "rewards": torch.tensor([[reward_a] * 4, [1.0] * 4])})
        after.append([w[1].detach().clone() for w in learner.online.weights])
    for w0, w1 in zip(*after, strict=True):
        assert torch.allclose(w0, w1)


@needs_sumo_rl
def test_resco_maps_load_from_sumo_rl():
    from junctioniq.benchmark.resco import RescoEnv

    sizes = {}
    for name in MAPS:
        env = RescoEnv(name, control="fixed")
        sizes[name] = len(env.agents)
        env.close()
    assert sizes == {
        "cologne1": 1,
        "cologne3": 3,
        "cologne8": 8,
        "ingolstadt1": 1,
        "ingolstadt7": 7,
        "ingolstadt21": 21,
    }


@needs_sumo_rl
@pytest.mark.parametrize("control", ["fixed", "actuated", "agent"])
def test_resco_env_runs_and_reports(control):
    from junctioniq.benchmark.resco import RescoEnv, max_pressure

    env = RescoEnv("cologne3", control=control, duration=300)
    try:
        obs = env.reset(seed=1)
        assert set(obs) == set(env.agents)
        for tl in env.agents:
            assert obs[tl].shape == (env.obs_size(tl),)
            assert obs[tl].min() >= 0.0 and obs[tl].max() <= 1.0
        steps = 0
        while not env.done:
            obs, rewards, _, _ = env.step(max_pressure(env) if control == "agent" else None)
            assert all(r <= 0 for r in rewards.values())
            steps += 1
        assert steps == 60
        m = env.results()
        assert m["vehicles"] > 0 and m["delay"] >= 0 and m["trip_time"] > 0
    finally:
        env.close()


@needs_sumo_rl
def test_maximum_green_moves_a_stuck_signal_on():
    from junctioniq.benchmark.resco import RescoEnv

    env = RescoEnv("cologne1", max_green=30, duration=200)
    try:
        env.reset(seed=1)
        tl = env.agents[0]
        while not env.done:
            env.step({tl: env.controllers[tl].current})  # always ask to keep the green
        # 200 s: each green ends after 30 s (+3 s yellow), so the signal still cycles
        assert env.controllers[tl].switches >= 5
    finally:
        env.close()


@needs_sumo_rl
def test_approaches_reach_upstream_past_a_stub_lane():
    from junctioniq.benchmark.resco import SENSING_RANGE_M, RescoEnv, approaches

    env = RescoEnv("ingolstadt7")
    lanes = [lane for j in env.junctions.values() for lane in j.in_lanes]
    found = approaches(env.net, lanes)
    for lane, pieces in found.items():
        assert pieces[0][0] == lane  # the incoming lane comes first
    # Ingolstadt's side road reaches its signal through a 0.92 m stub: the queue stands on
    # the lane before it, so that lane must be part of the approach.
    assert "10425609#0_1" in [p for p, _ in found["10425609#1_1"]]
    # never further than the detection range along any one path
    import xml.etree.ElementTree as ET

    length = {
        la.get("id"): float(la.get("length")) for la in ET.parse(env.net).getroot().iter("lane")
    }
    for pieces in found.values():
        own = length[pieces[0][0]] - pieces[0][1]
        assert own <= SENSING_RANGE_M + 1e-6


@needs_sumo_rl
@pytest.mark.parametrize("max_red", [None, 40])
def test_maximum_red_serves_a_waiting_lane(max_red):
    from junctioniq.benchmark.resco import RescoEnv

    env = RescoEnv("cologne1", max_green=None, max_red=max_red, duration=300)
    try:
        env.reset(seed=1)
        tl = env.agents[0]
        while not env.done:
            env.step({tl: 0})  # always ask for the first green
        if max_red is None:
            assert env.controllers[tl].switches == 0
        else:
            assert env.forced["max_red"] >= 1
            assert env.controllers[tl].switches >= 2
    finally:
        env.close()


@needs_sumo_rl
def test_red_time_restarts_once_a_lane_gets_green():
    """Every lane served in turn must show a short red time, not the time since the start."""
    from junctioniq.benchmark.resco import RescoEnv

    env = RescoEnv("cologne1", max_green=20, max_red=None, duration=300)
    try:
        env.reset(seed=1)
        tl = env.agents[0]
        while not env.done:
            env.step({tl: env.controllers[tl].current})  # max green moves it on in order
        lanes = {lane for green in env._served[tl] for lane in green}
        assert lanes
        assert max(env.red_time(tl, lane) for lane in lanes) <= 120
    finally:
        env.close()
