"""The Gymnasium and PettingZoo environments (junctioniq.envs)."""

import warnings
from importlib.util import find_spec

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from pettingzoo.test import api_test, parallel_api_test, parallel_seed_test

import junctioniq.envs
from junctioniq.benchmark.pretrained import SHA256, TrainedPolicy, checkpoint
from junctioniq.benchmark.resco import MAPS, RescoEnv
from junctioniq.envs import KOWDENAHALLI_ID, RESCO_IDS, env, parallel_env
from junctioniq.envs.resco import RescoGymEnv
from junctioniq.sim.env import JunctionEnv

needs_sumo_rl = pytest.mark.skipif(
    find_spec("sumo_rl") is None, reason="needs the benchmark extra (sumo-rl)"
)


def test_ids_are_registered():
    junctioniq.envs.register_envs()  # a second call is harmless
    assert KOWDENAHALLI_ID in gym.registry
    assert set(RESCO_IDS) == set(MAPS)
    assert all(i in gym.registry for i in RESCO_IDS.values())


def test_kowdenahalli_passes_gymnasium_checks():
    e = gym.make(KOWDENAHALLI_ID, horizon=60)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # check_env warns about the missing render mode
        check_env(e.unwrapped, skip_render_check=True)
    e.close()


@needs_sumo_rl
def test_resco_gym_env_passes_gymnasium_checks():
    e = RescoGymEnv("cologne3", duration=60)
    assert isinstance(e.action_space, gym.spaces.MultiDiscrete)
    assert list(e.action_space.nvec) == [e.core.n_actions(tl) for tl in e.agents]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check_env(e, skip_render_check=True)
    e.close()


@needs_sumo_rl
def test_resco_gym_env_ends_with_resco_metrics():
    e = gym.make(RESCO_IDS["ingolstadt1"], duration=60)
    assert isinstance(e.action_space, gym.spaces.Discrete)  # a single signal
    _obs, info = e.reset(seed=3)
    assert info["seed"] == 3
    steps, truncated = 0, False
    while not truncated:
        _obs, reward, terminated, truncated, info = e.step(e.action_space.sample())
        assert not terminated and reward <= 0
        assert reward == pytest.approx(sum(info["rewards"].values()))
        steps += 1
    assert steps == 12  # 60 s in 5 s steps
    assert {"delay", "trip_time", "wait", "vehicles"} <= set(info["metrics"])
    e.close()


@needs_sumo_rl
def test_resco_parallel_env_passes_pettingzoo_api_test():
    e = parallel_env("cologne3", duration=120)
    parallel_api_test(e, num_cycles=50)
    e.close()


@needs_sumo_rl
def test_resco_aec_env_passes_pettingzoo_api_test():
    e = env("cologne1", duration=60)
    api_test(e, num_cycles=20)
    e.close()


@needs_sumo_rl
def test_resco_parallel_env_is_deterministic_with_traci():
    # Two simulations at once need TraCI: libsumo holds one per process.
    parallel_seed_test(lambda: parallel_env("cologne1", duration=60, use_libsumo=False), 20)


@needs_sumo_rl
def test_resco_parallel_env_drops_agents_when_the_hour_ends():
    e = parallel_env("cologne3", duration=30)
    obs, infos = e.reset(seed=1)
    assert set(obs) == set(e.possible_agents) == set(e.agents)
    assert all(e.observation_space(a).contains(o) for a, o in obs.items())
    for _ in range(6):
        obs, _rewards, term, trunc, infos = e.step({})  # no action: every signal keeps its green
    assert e.agents == []
    assert all(trunc.values()) and not any(term.values())
    assert e.metrics is not None and infos[e.possible_agents[0]]["metrics"] == e.metrics
    with pytest.raises(RuntimeError, match="reset"):
        e.step({})
    e.close()


def test_kowdenahalli_parallel_env_passes_pettingzoo_api_test():
    e = parallel_env("kowdenahalli", horizon=60)
    parallel_api_test(e, num_cycles=30)
    e.close()


def test_kowdenahalli_per_junction_rewards_add_up_to_the_joint_reward():
    single = JunctionEnv(horizon=120, use_libsumo=False)  # two simulations at once
    multi = parallel_env("kowdenahalli", horizon=120)
    rng = np.random.default_rng(0)
    single.reset(seed=7)
    multi.reset(seed=7)
    done = False
    while not done:
        greens = {a: int(rng.integers(2)) for a in multi.possible_agents}
        joint = greens[multi.possible_agents[0]] + 2 * greens[multi.possible_agents[1]]
        joint += 4 * greens[multi.possible_agents[2]] + 8 * greens[multi.possible_agents[3]]
        obs, reward, term, trunc, _ = single.step(joint)
        m_obs, m_rewards, _, m_trunc, _ = multi.step(greens)
        assert sum(m_rewards.values()) == pytest.approx(reward)
        assert np.array_equal(np.concatenate(list(m_obs.values())), obs)
        done = term or trunc
        assert all(m_trunc.values()) == trunc
    single.close()
    multi.close()


@needs_sumo_rl
def test_second_libsumo_env_takes_over_with_a_clear_error():
    first = RescoEnv("cologne1", duration=30)
    second = RescoEnv("cologne1", duration=30)
    first.reset(seed=1)
    second.reset(seed=1)
    with pytest.raises(RuntimeError, match="one simulation per process"):
        first.step({"GS_cluster_357187_359543": 0})
    second.step({"GS_cluster_357187_359543": 0})
    first.reset(seed=1)  # a reset takes it back
    first.step({"GS_cluster_357187_359543": 0})
    first.close()
    second.close()


@needs_sumo_rl
def test_pretrained_policy_reproduces_the_evaluation_table():
    # results/resco/evaluation.csv: cologne1, DQN training seed 1, evaluation seed 1000
    assert set(SHA256) == set(MAPS)
    assert checkpoint("cologne1").is_file()  # the repository copy, no download
    policy = TrainedPolicy.pretrained("cologne1")
    # TraCI gives every hour a fresh SUMO process; libsumo, restarted many times in one
    # process, now and then drifts on this hour (see the module docs of junctioniq.envs).
    e = parallel_env("cologne1", use_libsumo=False, **policy.env_kwargs)
    obs, _ = e.reset(seed=1000)
    while e.agents:
        obs, *_ = e.step(policy(obs))
    assert e.metrics["delay"] == pytest.approx(14.2821, abs=1e-3)
    assert e.metrics["vehicles"] == 2015
    e.close()
