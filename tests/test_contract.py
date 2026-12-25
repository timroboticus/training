"""The practices build the rows of robots-gym's networks as robots-gym does. No simulator."""

import pytest
import torch
from robots_gym._sim import SimConfig

from training.gpu.contract import HUMANOID, WRITTEN_HERE, still_row, walk_row, whole_row


def test_the_practices_build_the_rows_that_robots_gym_builds() -> None:
    torch.manual_seed(0)
    joints = 22
    wish, gyro, up = (3 * torch.randn(3) for _ in range(3))
    angles, speeds = torch.randn(joints), 10 * torch.randn(joints)
    last = 20 * torch.randn(joints)
    parts = {"gyro": gyro, "up": up, "angles": angles, "speeds": speeds, "last": last}
    numbers = {name: value.tolist() for name, value in parts.items()}

    ours = still_row(up, gyro, angles, speeds, last)
    theirs = SimConfig.observation_row("still", **numbers)
    assert ours.tolist() == theirs

    senses = torch.cat([wish, gyro, -up, angles, speeds, last])
    ours = walk_row(senses, joints)
    theirs = SimConfig.observation_row("walk", wish=wish.tolist(), **numbers)
    assert ours.tolist() == theirs


def test_a_whole_body_network_gets_here_what_robots_gym_gives_it() -> None:
    if "whole_most" not in HUMANOID:
        pytest.skip("this robots-gym knows no whole-body network")
    assert {name: HUMANOID[name] for name in WRITTEN_HERE} == WRITTEN_HERE

    torch.manual_seed(0)
    joints = 26
    places, gyro, up = 2 * torch.randn(2, 3), torch.randn(3), torch.randn(3)
    angles, speeds, told = torch.randn(joints), 10 * torch.randn(joints), torch.randn(joints)
    last = 3 * torch.randn(joints)
    ours = whole_row(places, gyro, up, angles, speeds, told, last)
    parts = {"thing": places[0], "place": places[1], "gyro": gyro, "up": up, "angles": angles}
    parts |= {"speeds": speeds, "told": told, "last": last}
    theirs = SimConfig.observation_row("whole", **{n: v.tolist() for n, v in parts.items()})
    assert torch.allclose(ours, torch.tensor(theirs), atol=1e-6)
    assert len(theirs) == HUMANOID["whole_rest"] + 4 * joints
