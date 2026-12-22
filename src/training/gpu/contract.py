"""What the programs of robots-gym and the practices here must agree on, from robots-gym itself:
`SimConfig.CONTRACT` (ADR 0049 in the root), and the rows that its networks see, built as
`SimConfig.observation_row` builds them."""

import torch
from robots_gym._sim import SimConfig

HUMANOID = SimConfig.CONTRACT["humanoid"]
DUCK = SimConfig.CONTRACT["duck"]


def still_row(
    up: torch.Tensor,
    gyro: torch.Tensor,
    angles: torch.Tensor,
    speeds: torch.Tensor,
    last: torch.Tensor,
) -> torch.Tensor:
    """What getting up, kneeling and stepping remember of a moment; `angles` from the start."""
    h = HUMANOID
    return torch.cat([up, gyro * h["gyro_scale"], angles, speeds * h["speed_scale"], last], -1)


def walk_row(senses: torch.Tensor, joints: int) -> torch.Tensor:
    """What the networks that correct the walk and climb remember of a moment, from what the
    designers' policy gets: the wish, the gyro, down, the joints' angles from the start, their
    speeds and the last action."""
    own, speeds, last = senses.split([9 + joints, joints, joints], -1)
    most = HUMANOID["most"]
    return torch.cat([own, HUMANOID["speed_scale"] * speeds, last.clamp(-most, most)], -1)
