"""Needs the `warp` extra, but no graphics card."""

import json
import tomllib
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("mujoco_warp")
pytest.importorskip("rsl_rl")

import warp as wp
from robots_gym import SO101, PickTask, WorldConfig

from training.gpu.arm import Arms
from training.gpu.pick import Pick
from training.gpu.preflight import check
from training.gpu.scripted import pick
from training.gpu.train import make_env, runner_config

CONFIG = Path(__file__).parent.parent / "configs" / "arm-pick.toml"


@pytest.fixture(autouse=True, scope="module")
def on_the_processor() -> Iterator[None]:
    """Warp would take a graphics card if there is one."""
    with wp.ScopedDevice("cpu"):
        yield


@pytest.fixture(scope="module")
def config():
    return WorldConfig(robot=SO101, thing="block").build()


@pytest.fixture(scope="module")
def robot(config) -> dict:
    return json.loads(json.dumps(config.practice()))


def everyone(arms: Arms) -> torch.Tensor:
    return torch.ones(arms.count, dtype=torch.bool)


def test_the_scripted_rule_picks_up_blocks_in_plain_mujoco(robot: dict, config) -> None:
    tries = [pick(robot, config, seed) for seed in range(4)]
    assert all(t.placed and t.held > 0.95 and t.lifted_m > 0.08 for t in tries), tries


def test_the_hand_is_where_the_simulator_has_it(robot: dict, config) -> None:
    arms = Arms(robot, 2, device="cpu")
    qpos = arms.state(torch.tensor([[0.0, 0.02, -0.25]] * 2), torch.zeros(2))
    angles = np.array([[0.3, -0.5, 0.6, 1.0, 0.4, 0.5], [-0.6, 0.1, 0.2, 1.2, -1.0, 1.0]])
    qpos[:, arms._q] = torch.tensor(angles, dtype=torch.float32)
    arms.place(everyone(arms), qpos, 0 * arms.qvel, qpos[:, arms._q].clone())
    arms.forward()
    ours = np.array([config.arm_hand(row) for row in angles])
    np.testing.assert_allclose(torch.stack(arms.hand(), 1), ours, atol=1e-4)


def test_blocks_of_any_size_lie_still(robot: dict) -> None:
    arms = Arms(robot, 3, device="cpu")
    half = torch.tensor([[0.015, 0.015, 0.015], [0.02, 0.04, 0.02], [0.0275, 0.0275, 0.0275]])
    arms.shape(everyone(arms), half)
    at = torch.stack([torch.zeros(3), half[:, 2], torch.full((3,), -0.25)], 1)
    qpos = arms.state(at, torch.zeros(3))
    arms.place(everyone(arms), qpos, 0 * arms.qvel, arms.start.repeat(3, 1))
    for _ in range(20):
        arms.step()
    arms.forward()
    np.testing.assert_allclose(arms.block(), at, atol=1e-3)
    np.testing.assert_array_equal(arms.touches(), [[False, False, True]] * 3)
    mass = arms._mass[:, arms._block]
    np.testing.assert_allclose(mass, 8 * half.prod(1) * 600, rtol=1e-4)


def test_practice_observes_like_the_task(robot: dict, config) -> None:
    env = make_env(tomllib.loads(CONFIG.read_text()), robot, num_envs=8, scripted=1, device="cpu")
    task = PickTask()
    task.bind(config, 8)
    seen = env.get_observations()
    assert seen["policy"].shape == (8, task.observation_size)
    for _ in range(3):
        seen, rewards, done, _ = env.step(torch.randn(8, env.num_actions))
    assert all(v.isfinite().all() for v in (seen["policy"], seen["critic"], rewards))
    assert done.shape == rewards.shape == (8,)


def test_the_row_is_the_same_as_in_the_task(robot: dict, config) -> None:
    """Column by column, from the same numbers. The second arm's elbow servo is dead, the third's
    elbow is limp."""
    env = Pick(robot, 4, scripted=0, spread=False, device="cpu")
    env._dead[1:3], env._dies_at[:] = 2, 0
    env._silent = torch.tensor([False, True, False, False])
    arms = env.arms
    env._look(everyone(arms))
    hand, points, _ = arms.hand()
    angles, speeds, currents = arms.angles.clone(), arms.speeds.clone(), arms.torques * 0.857
    for values in (angles, speeds, currents):
        values[1, 2] = torch.nan
    currents[2, 2] = 0.0
    hand[1], points[1] = torch.nan, torch.nan
    signals = {
        "joint_angles_rad": angles,
        "joint_speeds_rad_s": speeds,
        "joint_currents_a": currents,
        "hand_m": hand,
        "hand_points": points,
        "goal_m": env._goal,
        "thing_seen_m": env._seen,
        "thing_seen_box": env._box,
        "true_thing_m": arms.block(),
        "time_s": torch.zeros(4, 1),
    }
    signals = {name: value.numpy() for name, value in signals.items()}
    task = PickTask()
    task.bind(config, 4)
    task.reset(signals, np.ones(4, np.bool_))
    np.testing.assert_allclose(env.get_observations()["policy"], task.observe(signals), atol=1e-4)


def test_one_round_of_learning(robot: dict, tmp_path: Path) -> None:
    from robots_gym import ArmPolicy
    from rsl_rl.runners import OnPolicyRunner

    from training.gpu.train import save_network

    settings = tomllib.loads(CONFIG.read_text()) | {"steps_per_env": 4}
    env = make_env(settings, robot, num_envs=8, scripted=0, device="cpu")
    runner = OnPolicyRunner(env, runner_config(settings), str(tmp_path), device="cpu")
    runner.learn(1)
    save_network(runner.alg.get_policy(), tmp_path / "policy.bin")
    config = WorldConfig(robot=SO101, thing="block").build()
    policy = ArmPolicy(config, tmp_path / "policy.bin")
    row = env.get_observations()
    with torch.no_grad():
        theirs = runner.get_inference_policy()(row).clamp(-1, 1)
    last = env._last
    step = 2 * env._most / (env.arms.high - env.arms.low)
    expected = (last + step * theirs).clamp(-1, 1)
    np.testing.assert_allclose(policy(row["policy"].numpy()), expected, atol=1e-4)


def test_every_term_and_success_fire_where_they_must(robot: dict) -> None:
    settings = tomllib.loads(CONFIG.read_text())
    env = make_env(settings, robot, num_envs=8, scripted=4, spread=False, device="cpu")
    assert check(env) == ([], [])
