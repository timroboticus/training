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

import mujoco as mj
import warp as wp
from robots_gym import OPEN_DUCK_MINI, WorldConfig

from training.gpu.duck import NM_PER_RAD_S, NM_PER_VOLT, Duck, Ducks, mirrored
from training.gpu.preflight import check
from training.gpu.train import make_env, runner_config, save_network

CONFIG = Path(__file__).parent.parent / "configs" / "duck-walk.toml"


@pytest.fixture(autouse=True, scope="module")
def on_the_processor() -> Iterator[None]:
    """Warp would take a graphics card if there is one."""
    with wp.ScopedDevice("cpu"):
        yield


@pytest.fixture(scope="module")
def robot() -> dict:
    config = WorldConfig(robot=OPEN_DUCK_MINI, obstacles=0, picture_px=None).build()
    return json.loads(json.dumps(config.practice()))


def test_it_stands_in_plain_mujoco(robot: dict) -> None:
    ducks = Ducks(robot, 1, device="cpu")
    data = mj.MjData(ducks.host)
    data.qpos[:] = ducks.standing()[0].numpy()
    data.ctrl[:] = [j["start_rad"] for j in robot["joints"]]
    for _ in range(3 * 250):
        mj.mj_step(ducks.host, data)
    assert abs(data.qpos[2] - ducks.stand_m) < 0.01
    assert data.xmat[1].reshape(3, 3)[2, 2] > 0.99


def test_servos_pull_no_more_than_their_voltage_allows(robot: dict) -> None:
    ducks = Ducks(robot, 2, device="cpu")
    everyone = torch.ones(2, dtype=torch.bool)
    qpos, qvel = ducks.standing(), torch.zeros_like(ducks.qvel)
    qpos[:, 2] = 1.0
    qvel[0, ducks._v] = 4.0
    ducks.place(everyone, qpos, qvel)
    ducks.target += 1.0
    before = ducks.speeds.clone()
    ducks.step()
    most = (NM_PER_VOLT * 7.4 - NM_PER_RAD_S * torch.minimum(before, ducks.speeds)).clamp(max=1.91)
    assert (ducks.torques <= most + 0.05).all()


def test_it_stands_and_feels_its_feet(robot: dict) -> None:
    env = Duck(robot, 2, spread=False, device="cpu")
    env._wish[:] = 0
    for _ in range(50):
        env._wish[:] = 0
        seen, _, done, _ = env.step(torch.zeros(2, 10))
    assert not done.any()
    assert (env.robots.pressed_n > 5).all()
    weight = env.robots.pressed_n.sum(1)
    np.testing.assert_allclose(weight, 9.81 * env.robots.host.body_mass.sum(), rtol=0.05)
    assert (seen["policy"][:, -4:-2] == 1).all()
    assert (env.robots.up[:, 2] > 0.99).all()


def test_mirrored_ducks_look_mirrored(robot: dict) -> None:
    env = Duck(robot, 8, device="cpu")
    for _ in range(3):
        seen, *_ = env.step(torch.randn(8, 10))
    actions = torch.randn(8, 10)
    once, turned = mirrored(env, seen, actions)
    twice, back = mirrored(env, once[8:], turned[8:])
    for name in ("policy", "critic"):
        assert torch.allclose(twice[8:][name], seen[name])
    assert torch.allclose(back[8:], actions)


def test_a_mirrored_duck_moves_mirrored(robot: dict) -> None:
    """The same push to both legs the other way round ends in the mirrored state."""
    env = Duck(robot, 2, spread=False, device="cpu")
    actions = 0.5 * torch.randn(1, 10)
    for _ in range(8):
        env._wish[:] = torch.tensor([[0.0, 0.1, 0.5], [0.0, -0.1, -0.5]])
        env.robots.zero_off[:] = 0
        seen, *_ = env.step(mirrored(env, None, actions)[1])
    ours = mirrored(env, seen[:1], None)[0][1]["critic"]
    theirs = seen[1]["critic"]
    width = 13 + 30
    # One leg sits 1.5 mm further out than the other. The rhythm starts with the left foot for both.
    np.testing.assert_allclose(ours[3 : width - 4], theirs[3 : width - 4], atol=0.12)


def test_one_round_of_learning(robot: dict, tmp_path: Path) -> None:
    from rsl_rl.runners import OnPolicyRunner

    settings = tomllib.loads(CONFIG.read_text()) | {"steps_per_env": 4}
    env = make_env(settings, robot, num_envs=8, device="cpu")
    runner = OnPolicyRunner(env, runner_config(settings), str(tmp_path), device="cpu")
    runner.learn(1)
    save_network(runner.alg.get_policy(), tmp_path / "walk.bin")
    assert (tmp_path / "walk.bin").stat().st_size > 4 * 215 * 256


def test_every_term_and_success_fire_where_they_must(robot: dict) -> None:
    env = make_env(tomllib.loads(CONFIG.read_text()), robot, num_envs=8, spread=False, device="cpu")
    assert check(env) == ([], [])
