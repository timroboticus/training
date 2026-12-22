"""Needs the `warp` extra, but no graphics card."""

import json
from collections.abc import Iterator
from dataclasses import replace

import pytest
import torch

pytest.importorskip("mujoco_warp")

import warp as wp
from robots_gym import OPEN_DUCK_MINI, SO101, WorldConfig

from training.gpu.arm import Arms
from training.gpu.duck import Ducks
from training.gpu.spread import ARM, DUCK


@pytest.fixture(autouse=True, scope="module")
def on_the_processor() -> Iterator[None]:
    with wp.ScopedDevice("cpu"):
        yield


def practice(**settings: object) -> dict:
    robot = json.loads(json.dumps(WorldConfig(obstacles=0, **settings).build().practice()))  # type: ignore[arg-type]
    if "spread" not in robot:
        pytest.skip("needs robots-gym with `spread` in practice()")
    return robot


def within(values: torch.Tensor, low: float, high: float) -> bool:
    return bool(((values >= low - 1e-5) & (values <= high + 1e-5)).all())


@pytest.mark.parametrize("which", ["duck", "arm"])
def test_parts_differ_within_their_exported_ranges(which: str) -> None:
    torch.manual_seed(0)
    if which == "duck":
        robot = practice(robot=OPEN_DUCK_MINI, picture_px=None)
        physics = Ducks(robot, 8, replace(DUCK, parts=True), device="cpu").physics
    else:
        robot = practice(robot=SO101, thing="block")
        physics = Arms(robot, 8, replace(ARM, parts=True), device="cpu").physics
    host, ranges = physics.host, robot["spread"]
    friction = physics.own("geom_friction")[..., 0]
    mass = physics.own("body_mass")
    checked = 0
    for g in range(host.ngeom):
        name = host.geom(g).name
        name = name if name in ranges["shapes"] else name.rsplit("/", 1)[0]
        if name in ranges["shapes"]:
            assert within(friction[:, g], *ranges["shapes"][name]["friction"]), name
            checked += 1
    for b in range(host.nbody):
        name = host.body(b).name
        if name in ranges["bodies"] and host.body_mass[b] > 0:
            assert within(mass[:, b], *ranges["bodies"][name]), name
            assert mass[:, b].std() > 0, name
    assert checked > 10
