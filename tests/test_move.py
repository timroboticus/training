"""Needs the `warp` extra, but no graphics card."""

import json
import math
import tomllib
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

pytest.importorskip("mujoco_warp")
pytest.importorskip("rsl_rl")

import warp as wp

from training.gpu.move import Move, mirrored
from training.gpu.preflight import check
from training.gpu.train import make_env, runner_config, save_network

CONFIG = Path(__file__).parent.parent / "configs" / "any-move.toml"


@pytest.fixture(autouse=True, scope="module")
def on_the_processor() -> Iterator[None]:
    with wp.ScopedDevice("cpu"):
        yield


@pytest.fixture(scope="module")
def robot() -> dict:
    """Four legs with two joints each, and a head on a third that the network doesn't move."""
    return json.loads((Path(__file__).parent / "data" / "four-legs.json").read_text())


def test_without_a_network_it_goes_the_simple_way(robot: dict) -> None:
    env = Move(robot, 1, spread=False, device="cpu")
    assert (env.num_actions, env.symmetric) == (9, True)
    rest = env.robots.at_rest[env.robots.moved]
    farthest = torch.zeros(8)
    for _ in range(120):
        env._wish[:] = torch.tensor([env.simple.goes, 0.0, 0.0])
        env.step(torch.zeros(1, 9))
        farthest = torch.maximum(farthest, (env.robots.wanted[0, env.robots.moved] - rest).abs())
    assert (farthest > 0.5).all(), "every joint of its legs swings"
    ahead = env._going[0, 0]
    assert ahead > 0.4 * env.simple.goes


def test_mirrored_robots_look_mirrored(robot: dict) -> None:
    env = Move(robot, 8, device="cpu")
    for _ in range(3):
        seen, *_ = env.step(torch.randn(8, 9))
    actions = torch.randn(8, 9)
    once, turned = mirrored(env, seen, actions)
    twice, back = mirrored(env, once[8:], turned[8:])
    for name in ("policy", "critic"):
        assert torch.allclose(twice[8:][name], seen[name])
    assert torch.allclose(back[8:], actions)


def test_a_mirrored_robot_moves_mirrored(robot: dict) -> None:
    env = Move(robot, 2, spread=False, device="cpu")
    every = torch.ones(2, dtype=torch.bool)
    env._restart(every)
    # Its left legs are half a beat before its right ones.
    env.simple.beat[:] = torch.tensor([0.2, 0.7])
    actions = 0.5 * torch.randn(1, 9)
    for _ in range(8):
        env._wish[:] = torch.tensor([[0.3, 0.1, 0.5], [0.3, -0.1, -0.5]])
        seen, *_ = env.step(mirrored(env, None, actions)[1])
    row = env.observed.critic
    ours = mirrored(env, seen[:1], None)[0][1]["critic"]
    first = 3 + 3 + 3 + 2 + 2 * 9 + 8 + 9
    assert row.width > first
    assert torch.allclose(ours[:first], seen[1]["critic"][:first], atol=0.2)


def test_a_robot_with_different_sides_has_no_mirror(robot: dict) -> None:
    other = json.loads(json.dumps(robot))
    other["walk"]["strides"][0]["ahead"] = 0.3
    assert not Move(other, 1, device="cpu").symmetric


def test_wheels_roll_as_the_order_says(robot: dict) -> None:
    """The first joint as if it were a wheel at the right, of 10 cm."""
    rolling = json.loads(json.dumps(robot))
    joint = rolling["joints"][0]
    joint |= {"by_speed": True, "limits_rad": None}
    rolling["walk"] |= {
        "strides": [],
        "wheels": [{"joint": 0, "at": [0.2, 0.0], "rolls_m": [0.0, 0.1]}],
    }
    env = Move(rolling, 1, spread=False, device="cpu")
    assert env.num_actions == 8
    speed = env.simple.step(torch.tensor([[0.1, 0.0, 0.5]]), 1.0)[0, 0]
    assert math.isclose(float(speed), (0.1 + 0.5 * 0.2) / 0.1, rel_tol=1e-4)


def test_one_round_of_learning(robot: dict, tmp_path: Path) -> None:
    from rsl_rl.runners import OnPolicyRunner

    settings = tomllib.loads(CONFIG.read_text()) | {"steps_per_env": 4}
    env = make_env(settings, robot, num_envs=8, device="cpu")
    runner = OnPolicyRunner(env, runner_config(settings), str(tmp_path), device="cpu")
    runner.learn(1)
    save_network(runner.alg.get_policy(), tmp_path / "move.bin")
    assert (tmp_path / "move.bin").stat().st_size > 4 * 138 * 128


def test_every_term_and_success_fire_where_they_must(robot: dict) -> None:
    env = make_env(tomllib.loads(CONFIG.read_text()), robot, num_envs=8, spread=False, device="cpu")
    assert check(env) == ([], [])
