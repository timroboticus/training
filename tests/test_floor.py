"""A thing on the floor as a start of the whole-body practice, in plain MuJoCo on the processor:
needs the `warp` extra and the humanoid's files."""

import pytest
import torch

pytest.importorskip("mujoco_warp")

from training.gpu import preflight
from training.gpu.diagnose.rollout import on_processor
from training.gpu.train import make_env
from training.gpu.whole import KINDS, LOW_M


def test_a_thing_on_the_floor_can_be_reached_held_and_won() -> None:
    from robots_gym import HUMANOID, WorldConfig

    try:
        robot = WorldConfig(robot=HUMANOID, obstacles=0, picture_px=None, hands=True)
        robot = robot.build().practice()
    except ValueError as error:
        pytest.skip(str(error))
    on_processor()
    config = {
        "task": "whole",
        "num_envs": 8,
        "env": {
            "floor": 1.0, "physics_hz": 500, "starts": dict.fromkeys(KINDS, 1.0),
            "torque_limits_nm": {"mad-m6c12-150kv": 12.0, "mad-5010-110kv": 8.0},
        },
        "reward": {"squat": 3.0},
    }  # fmt: skip
    env = make_env(config, robot, num_envs=8, spread=False)
    still = torch.zeros(8, env.num_actions)
    assert env._squats is not None, "no pose with a hand at the floor"

    env.begin("at")
    state = env._state()
    assert state["floored"].all() and not state["dropped"].any()
    assert (state["thing"][:, 2] < LOW_M).all() and (env._tables[:, 0, 3] == 0).all()
    env._tall += 0.15
    env.step(still)
    assert not env.ended["dropped"].any()
    assert float(env.parts["stoop"].abs().sum()) == 0

    env.begin("grasp")
    assert (env.robots.qpos[:, 2] < env._tall - 0.06).all()
    env.step(still)
    assert (env.parts["squat"] > 0).all()

    env.begin("gripped")
    assert env._state()["gripped"].all()

    problems, missing = preflight.check(env)
    assert not missing
    assert not [p for p in problems if p.startswith(("squat", preflight.SUCCESS))]
