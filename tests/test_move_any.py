"""Needs the `warp` extra, but no graphics card."""

import json
import re
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("mujoco_warp")
pytest.importorskip("rsl_rl")

import warp as wp
from rsl_rl.runners import OnPolicyRunner

from training.gpu import move_any, train
from training.gpu.move import Move
from training.gpu.move_any import JOINTS, Body, Teacher, head_start, mirrored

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


def test_one_network_copies_many_robots_and_teaches_one(
    robot: dict, other: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ROBOTS_SIM_DEVICE", "cpu")
    monkeypatch.chdir(tmp_path)
    settings = train.runner_config(tomllib.loads((CONFIGS / "any-move.toml").read_text()))
    for name, one in (("legs", robot), ("wheel", other)):
        folder = tmp_path / "robots" / name
        folder.mkdir(parents=True)
        env: Any = Move(one, 2, device="cpu")
        alone = OnPolicyRunner(env, dict(settings), str(tmp_path), device="cpu")
        train.save_network(alone.alg.get_policy(), folder / "policy.bin")
        (folder / "robot.json").write_text(json.dumps(one))
    config = (CONFIGS / "move-any.toml").read_text()
    config = re.sub(r"^(each|processes|batches) = .*", r"\1 = 2", config, flags=re.M)
    (tmp_path / "config.toml").write_text(re.sub(r"batch = .*", "batch = 32", config))
    command = "x config.toml --robots robots --name any --minutes 0.02"
    monkeypatch.setattr("sys.argv", command.split())
    move_any.main()

    env = Move(robot, 8, device="cpu")
    teacher = Teacher(tmp_path / "runs" / "any" / "teacher.pt", robot, env)
    pupil = OnPolicyRunner(env, settings, str(tmp_path), device="cpu")
    assert head_start(env, pupil.alg.get_policy(), teacher, seconds=1.0) < 1.0


def test_a_mirrored_robot_is_another_robot(robot: dict) -> None:
    """Seen in the mirror, it looks as its twin does whose joints are named the other way round."""
    env = Move(robot, 4, spread=False, device="cpu")
    body = Body(robot, env)
    seen = body.sees(env.get_observations()["policy"])
    turned = mirrored(seen).split([move_any.WHOLE, seen.shape[1] - move_any.WHOLE], 1)[1]
    ours = seen[:, move_any.WHOLE :].unflatten(1, (JOINTS, -1))[0, :, 2:11]
    theirs = turned.unflatten(1, (JOINTS, -1))[0, :, 2:11]
    for joint in theirs[: body.every]:
        near = (ours[: body.every, :3] - joint[:3]).abs().amax(1)
        assert near.min() < 0.02, "a joint sits at the same place on the other side"
