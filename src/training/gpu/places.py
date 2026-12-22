"""What a fallen robot lies between, as in `places.rs` in robots-gym. Gaps and tables also come much
easier than there, to learn from."""

import math
from dataclasses import dataclass

import torch

PLACES = ("open", "wall", "corner", "gap", "table", "steps")
BOXES = 5
AWAY = -9.0
"""Height of a box that this room doesn't have."""
SIDE_M, HEAD_M, FEET_M = 0.3, 0.5, 0.6


@dataclass
class Things:
    """Boxes around each robot, and which place they make."""

    at: torch.Tensor
    quat: torch.Tensor
    half: torch.Tensor
    place: torch.Tensor

    def __getitem__(self, which: torch.Tensor) -> "Things":
        return Things(self.at[which], self.quat[which], self.half[which], self.place[which])

    def put(self, mask: torch.Tensor, other: "Things") -> None:
        for name in ("at", "quat", "half", "place"):
            old, new = getattr(self, name), getattr(other, name)
            rows = mask.reshape(-1, *[1] * (old.dim() - 1))
            old.copy_(torch.where(rows, new, old))

    def _over(self, points: torch.Tensor) -> torch.Tensor:
        off = (points[:, :, None, :2] - self.at[:, None, :, :2]).abs()
        return (off < self.half[:, None, :, :2]).all(-1)

    def ground(self, points: torch.Tensor) -> torch.Tensor:
        """Height of the floor or step below some points of each robot."""
        top = (self.at[..., 2] + self.half[..., 2])[:, None]
        under = self._over(points) & (self.place == PLACES.index("steps"))[:, None, None]
        return (under * top).amax(-1)

    def below_table(self, points: torch.Tensor) -> torch.Tensor:
        """How far each point is from the nearest edge of the table over it, and 0 beside it."""
        off = (points[..., :2] - self.at[:, :1, :2]).abs()
        inside = (self.half[:, :1, :2] + 0.15 - off).clamp(min=0).amin(-1)
        return inside * (self.place == PLACES.index("table"))[:, None]


def nothing(count: int, device: torch.device) -> Things:
    at = torch.zeros(count, BOXES, 3, device=device)
    at[..., 2] = AWAY
    quat = torch.zeros(count, BOXES, 4, device=device)
    quat[..., 0] = 1
    place = torch.zeros(count, dtype=torch.long, device=device)
    return Things(at, quat, torch.full_like(at, 0.1), place)


def around(place: str, n: int, device: torch.device) -> tuple[Things, torch.Tensor]:
    """The things at a place around the origin, and whether a robot drops in from above (and how
    high) or (0) lies down along y, its head towards +y."""

    def between(low: float, high: float) -> torch.Tensor:
        return low + (high - low) * torch.rand(n, device=device)

    def sign() -> torch.Tensor:
        return torch.where(torch.rand(n, device=device) < 0.5, 1.0, -1.0)

    things = nothing(n, device)
    things.place.fill_(PLACES.index(place))
    toss = torch.zeros(n, device=device)
    fixed = torch.ones(n, device=device)

    def put(i: int, x, y, z, hx, hy, hz) -> None:
        things.at[:, i] = torch.stack([v * fixed for v in (x, y, z)], -1)
        things.half[:, i] = torch.stack([v * fixed for v in (hx, hy, hz)], -1)

    if place in ("wall", "corner"):
        put(0, sign() * (SIDE_M + between(0.02, 0.2) + 0.05), 0, 0.5, 0.05, 1.5, 0.5)
    if place == "corner":
        end = torch.where(torch.rand(n, device=device) < 0.5, HEAD_M, -FEET_M)
        put(1, 0, end + (between(0.02, 0.2) + 0.05) * end.sign(), 0.5, 1.5, 0.05, 0.5)
    if place == "gap":
        low = torch.rand(n, device=device) < 0.5
        gap = torch.where(low, between(0.35, 1.1), between(0.62, 1.4))
        height = torch.where(low, between(0.03, 0.35), between(0.4, 0.8))
        for i, side in enumerate((-1, 1)):
            wide = between(0.15, 0.3)
            put(i, side * (gap / 2 + wide), 0, height / 2, wide, 0.7, height / 2)
        toss = torch.where(low, 0.7, 0.0)
    if place == "table":
        x, y, height = between(-0.1, 0.1), sign() * between(0, 0.7), between(0.5, 1.1)
        hx, hy = between(0.5, 0.7), between(0.4, 0.6)
        put(0, x, y, height - 0.015, hx, hy, 0.015)
        for i, (a, b) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)], 1):
            high = height / 2 - 0.015
            put(i, x + a * (hx - 0.03), y + b * (hy - 0.03), high, 0.025, 0.025, high)
    if place == "steps":
        start, tread, rise = between(-0.6, 0.2), between(0.25, 0.32), between(0.04, 0.12)
        for i in range(4):
            deep = tread if i < 3 else fixed
            middle = start + tread * i + deep / 2
            put(i, 0, middle, rise * (i + 1) / 2, 1.0, deep / 2, rise * (i + 1) / 2)
        toss = 0.6 + things.ground(torch.zeros(n, 1, 3, device=device))[:, 0]
    return things, toss


def drop(
    toss: torch.Tensor,
    stand: torch.Tensor,
    joints: torch.Tensor,
    low: torch.Tensor,
    high: torch.Tensor,
) -> torch.Tensor:
    """Poses in the air at such a place. `stand` is one pose, `joints` where its angles are."""
    n, device = len(toss), toss.device
    qpos = stand.repeat(n, 1)
    roll = math.tau * torch.rand(n, device=device) / 2
    half = 0.5**0.5
    # On its side, its back or its belly: first the roll, then over.
    cos, sin = torch.cos(roll), torch.sin(roll)
    lying = torch.stack([half * cos, -half * cos, half * sin, half * sin], -1)
    any_way = torch.nn.functional.normalize(torch.randn(n, 4, device=device), dim=1)
    tossed = toss > 0
    qpos[:, :2] = 0
    qpos[:, 2] = torch.where(tossed, toss, 0.3)
    qpos[:, 3:7] = torch.where(tossed[:, None], any_way, lying)
    share = torch.rand(n, len(joints), device=device)
    near = stand[joints] + 0.3 * (share - 0.5) * (high - low)
    anywhere = low + share * (high - low)
    angles = torch.where(tossed[:, None], anywhere, near)
    qpos[:, joints] = torch.minimum(torch.maximum(angles, low), high)
    return qpos
