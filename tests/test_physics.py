"""Needs the `warp` extra, but no graphics card."""

import json
from collections.abc import Iterator

import pytest
import torch

pytest.importorskip("mujoco_warp")

import mujoco as mj
import warp as wp
from robots_gym import OPEN_DUCK_MINI, WorldConfig

from training.gpu.duck import Ducks


@pytest.fixture(autouse=True, scope="module")
def on_the_processor() -> Iterator[None]:
    with wp.ScopedDevice("cpu"):
        yield


@pytest.fixture(scope="module")
def robot() -> dict:
    config = WorldConfig(robot=OPEN_DUCK_MINI, obstacles=0, picture_px=None).build()
    return json.loads(json.dumps(config.practice()))


@pytest.mark.parametrize("physics", ["warp", "mujoco"])
def test_every_simulator_agrees_with_plain_mujoco(
    robot: dict, physics: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ROBOTS_PHYSICS", physics)
    try:
        ducks = Ducks(robot, 1, device="cpu")
    except NotImplementedError as later:
        pytest.skip(str(later))
    start = ducks.standing()
    ducks.place(torch.ones(1, dtype=torch.bool), start, torch.zeros_like(ducks.qvel))
    data = mj.MjData(ducks.host)
    data.qpos[:] = start[0].numpy()
    data.ctrl[:] = ducks.target[0].numpy()
    for _ in range(50):
        ducks.step()
        for _ in range(ducks.physics.substeps):
            mj.mj_step(ducks.host, data)
    assert torch.allclose(ducks.qpos[0, :3], torch.tensor(data.qpos[:3]).float(), atol=0.005)


def test_a_simulator_is_chosen_by_name(robot: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ROBOTS_PHYSICS", "bullet")
    with pytest.raises(SystemExit, match="warp or mujoco"):
        Ducks(robot, 1, device="cpu")
