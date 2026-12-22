"""The practices build the rows of robots-gym's networks as robots-gym does. No simulator."""

import torch
from robots_gym._sim import SimConfig

from training.gpu.contract import still_row, walk_row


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
