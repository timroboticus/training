"""Needs the `warp` extra, but no graphics card."""

import json
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from tensordict import TensorDict

pytest.importorskip("mujoco_warp")
pytest.importorskip("rsl_rl")

import warp as wp
from rsl_rl.runners import OnPolicyRunner

from training.gpu import move_any, train
from training.gpu.move import Move
from training.gpu.move_any import JOINTS, Body, Crowd, Teacher, head_start, mirrored

CONFIGS = Path(__file__).parent.parent / "configs"


@pytest.fixture(autouse=True, scope="module")
def on_the_processor() -> Iterator[None]:
    with wp.ScopedDevice("cpu"):
        yield


@pytest.fixture(scope="module")
def robot() -> dict:
    return json.loads((Path(__file__).parent / "data" / "four-legs.json").read_text())


@pytest.fixture(scope="module")
def other(robot: dict) -> dict:
    """With a wheel in place of its first joint, and no beat."""
    rolling = json.loads(json.dumps(robot))
    rolling["joints"][0] |= {"by_speed": True, "limits_rad": None}
    wheel = {"joint": 0, "at": [0.2, 0.0], "rolls_m": [0.0, 0.1]}
    rolling["walk"] |= {"strides": [], "wheels": [wheel]}
    return rolling


def test_different_robots_learn_together_and_teach_one(
    robot: dict, other: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ROBOTS_SIM_DEVICE", "cpu")
    config = tomllib.loads((CONFIGS / "move-any.toml").read_text()) | {"steps_per_env": 4}
    everyone: Any = Crowd([robot, other], 4, processes=2)
    runner = OnPolicyRunner(everyone, move_any.runner_config(config), str(tmp_path), device="cpu")
    policy = runner.alg.get_policy()
    seen = everyone.get_observations()
    assert (policy(seen) == 0).all(), "untrained, they go their simple way"
    runner.learn(2)
    assert (policy(seen) != 0).any()

    network: Any = config["network"]
    move_any.save(policy, network, tmp_path / "teacher.pt")
    env: Any = Move(robot, 8, device="cpu")
    teacher = Teacher(tmp_path / "teacher.pt", robot, env)
    settings = tomllib.loads((CONFIGS / "any-move.toml").read_text())
    pupil = OnPolicyRunner(env, train.runner_config(settings), str(tmp_path), device="cpu")
    assert head_start(env, pupil.alg.get_policy(), teacher, seconds=1.0) < 1.0


def test_a_mirrored_robot_is_another_robot(robot: dict) -> None:
    """Seen in the mirror, it looks as its twin does whose joints are named the other way round."""
    env = Move(robot, 4, spread=False, device="cpu")
    body = Body(robot, env)
    seen = body.sees(env.get_observations()["policy"])
    truth = body.truth(env.get_observations()["critic"])
    both, _ = mirrored(None, TensorDict({"policy": seen, "truth": truth}, batch_size=4), None)
    assert both is not None
    turned = both["policy"][4:].split([move_any.WHOLE, seen.shape[1] - move_any.WHOLE], 1)[1]
    ours = seen[:, move_any.WHOLE :].unflatten(1, (JOINTS, -1))[0, :, 2:11]
    theirs = turned.unflatten(1, (JOINTS, -1))[0, :, 2:11]
    for joint in theirs[: body.every]:
        near = (ours[: body.every, :3] - joint[:3]).abs().amax(1)
        assert near.min() < 0.02, "a joint sits at the same place on the other side"
