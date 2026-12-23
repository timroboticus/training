"""Needs the `warp` extra, but no graphics card."""

import json
from collections.abc import Iterator

import pytest
import torch

pytest.importorskip("mujoco_warp")

import mujoco as mj
import warp as wp
from robots_gym import OPEN_DUCK_MINI, WorldConfig

from training.gpu import physics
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
    ducks = Ducks(robot, 1, device="cpu")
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


SLIDING_BOX = """
<mujoco>
  <worldbody>
    <geom type="plane" size="5 5 .1"/>
    <body pos="0 0 .1">
      <freejoint name="box"/>
      <geom type="box" size=".1 .1 .1" mass="1"/>
    </body>
  </worldbody>
  <actuator><motor joint="box" gear="1 0 0 0 0 0"/></actuator>
</mujoco>
"""


@pytest.mark.parametrize("simulator", ["warp", "mujoco"])
def test_each_robot_slides_on_its_own_friction(
    simulator: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ROBOTS_PHYSICS", simulator)
    boxes = physics.make(mj.MjModel.from_xml_string(SLIDING_BOX), 2, 10, device="cpu")
    # A contact takes the larger friction of the two.
    boxes.own("geom_friction")[..., 0] = torch.tensor([[0.1], [1.0]])
    boxes.state("qvel")[:, 0] = 2.0
    for _ in range(20):
        boxes.step()
    boxes.forward()
    slid = boxes.state("qpos")[:, 0]
    assert slid[0] > slid[1] + 0.1
    assert len(boxes.contacts().world) > 0
    warm = boxes.state("qacc_warmstart")
    warm.fill_(1.0)
    boxes.restart(torch.tensor([True, False]))
    assert (warm[0] == 0).all() and (warm[1] == 1).all()


@pytest.mark.parametrize("simulator", ["warp", "mujoco"])
def test_what_does_not_move_stays_where_it_is_put(
    simulator: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ROBOTS_PHYSICS", simulator)
    boxes = physics.make(mj.MjModel.from_xml_string(SLIDING_BOX), 2, 10, device="cpu")
    boxes.own("geom_size")
    boxes.state("geom_xpos")[0, 0, 2] = -0.5
    for _ in range(20):
        boxes.step()
    boxes.forward()
    assert boxes.state("geom_xpos")[0, 0, 2] == -0.5
    height = boxes.state("qpos")[:, 2]
    assert height[0] < height[1] - 0.3


SHELF = """
<mujoco>
  <worldbody>
    <geom type="plane" size="5 5 .1"/>
    <geom type="box" size=".3 .3 .02" pos="0 0 -9"/>
    <geom type="box" size=".3 .3 .02" pos="3 0 -9"/>
    <body pos="0 0 1.2"><freejoint/><geom type="box" size=".1 .1 .1" mass="1"/></body>
  </worldbody>
</mujoco>
"""


@pytest.mark.parametrize("simulator", ["warp", "mujoco"])
def test_a_box_that_was_moved_far_is_solid(simulator: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ROBOTS_PHYSICS", simulator)
    boxes = physics.make(mj.MjModel.from_xml_string(SHELF), 2, 10, device="cpu")
    boxes.own("geom_size")
    boxes.state("geom_xpos")[0, 1, 2] = 0.8
    for _ in range(40):
        boxes.step()
    boxes.forward()
    height = boxes.state("qpos")[:, 2]
    assert height[0] > 0.9 > height[1]


def test_plain_mujoco_gives_the_same_bits_on_any_number_of_threads(
    robot: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    from training.gpu import mujoco_physics

    monkeypatch.setenv("ROBOTS_PHYSICS", "mujoco")
    runs = []
    for threads in (1, 4):
        monkeypatch.setattr(mujoco_physics, "cpu_threads", lambda threads=threads: threads)
        ducks = Ducks(robot, 8, device="cpu")
        torch.manual_seed(0)
        for _ in range(10):
            ducks.target.add_(0.1 * torch.randn_like(ducks.target))
            ducks.step()
            ducks.forward()
        runs.append(torch.cat([ducks.qpos, ducks.physics.state("sensordata")], 1))
    assert torch.equal(*runs)
