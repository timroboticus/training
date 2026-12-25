"""What the programs of robots-gym and the practices here must agree on, from robots-gym itself:
`SimConfig.CONTRACT` (ADR 0049 in the root), and the rows that its networks see, built as
`SimConfig.observation_row` builds them."""

import torch
from robots_gym._sim import SimConfig

HUMANOID = SimConfig.CONTRACT["humanoid"]
DUCK = SimConfig.CONTRACT["duck"]
# A whole-body network's numbers: robots-gym tells them from the release after v0.11.0, and what it
# tells counts. Until this module is pinned there they are also written here; `test_contract.py`
# fails where the two differ. Then delete these.
WHOLE: dict = {
    "whole_frames": 5,
    "whole_pictures": 2,
    "whole_rest": 12,
    "whole_step_rad": 0.1,
    "whole_most": 2.0,
    "whole_press_rad": 0.3,
    "whole_arm_press_rad": 0.4,
    "whole_told_m": 0.8,
}
WRITTEN_HERE = dict(WHOLE)
WHOLE |= {name: value for name, value in HUMANOID.items() if name.startswith("whole_")}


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


def whole_row(
    places: torch.Tensor,
    gyro: torch.Tensor,
    up: torch.Tensor,
    angles: torch.Tensor,
    speeds: torch.Tensor,
    told: torch.Tensor,
    last: torch.Tensor,
) -> torch.Tensor:
    """What a whole-body network remembers of a moment. `places` are the thing and where it should
    end, three numbers each: ahead, left and up from the trunk. `angles` and `told` are
    from the start."""
    most = WHOLE["whole_most"]
    flat = places[..., :2].norm(dim=-1, keepdim=True)
    near = (WHOLE["whole_told_m"] / flat.clamp(min=1e-6)).clamp(max=1)
    places = torch.cat([places[..., :2] * near, places[..., 2:]], -1).flatten(-2)
    speeds = speeds * HUMANOID["speed_scale"]
    return torch.cat([places, gyro, -up, angles, speeds, told, last.clamp(-most, most)], -1)
