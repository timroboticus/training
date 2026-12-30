"""Walking low, under bars: the whole robot with its head guard stays under a ceiling. The network
has no input for a height, so it always walks as low as its motors hold (see `limits.py`).

    python -m training.gpu.train configs/humanoid-crouch.toml --robot ROBOT.json \\
        --name crouch-1 --resume runs/agility-hands-1/model.pt
"""

from typing import Any

import torch

from training.gpu import preflight
from training.gpu.agility import HURDLES, WIDE_M, Agility
from training.gpu.checks import Checks
from training.gpu.curriculum import Pace
from training.gpu.layout import mirrored as mirrored
from training.gpu.places import AWAY
from training.gpu.practice import ankle
from training.gpu.practice.layouts import load
from training.gpu.robots import DECISION_HZ

GOAL_M = 0.92
"""How low its highest point should get: the trunk at about 85 % of its height, where a leg alone
still holds it for the time of a step."""
EASY_M, HARD_M = 1.08, 0.95
"""Underside of the bars at levels 0 and 1. It stands 1.00 m high."""
BARS = 3
SLOW_MPS, QUICK_MPS = 0.25, 0.6


def top(r: Any) -> torch.Tensor:
    """Height of each robot's highest point."""
    own = torch.as_tensor(r.host.geom_bodyid, device=r.device).nonzero()[:, 0]
    half = torch.as_tensor(r.host.geom_aabb[:, 3:], device=r.device, dtype=torch.float32)[own]
    reach = (r.geom_rotation(own)[..., 2, :].abs() * half).sum(-1)
    return (r.geom_pos[:, own, 2] + reach).amax(1)


class Crouch(Agility):
    """Most robots have bars across their lane, lower as they learn. The rest walk about low on a
    flat floor, turn and stand still."""

    CHECKS = Checks(fallen_up=0.5, fallen_m=0.2)
    REWARD = Agility.REWARD | {"low": 4.0}
    PACE = Pace(start=(0.0, 0.3), up=0.06, down=0.04, resumed=(0.0, 0.3), redraw_at_top=True)

    def __init__(self, *args: Any, layouts: str | None = None, **more: Any) -> None:
        """`layouts`: the file that the example exports, for its bars and tunnels with their posts
        and walls instead of bare bars."""
        self._file = layouts
        super().__init__(*args, **more)

    def _prepare(self) -> None:
        super()._prepare()
        self._drawn = load(self._file, self.device) if self._file else None
        # One kind of station; the name only shows in the log.
        self.station.fill_(HURDLES)
        self.stand_top_m = float(top(self.robots).amax())

    def practises(self) -> str:
        lane = ~self._flat
        clear = EASY_M + (HARD_M - EASY_M) * self.level.values[lane].mean()
        return (
            f"top {float(top(self.robots)[lane].mean()):.3f} m, bars at {float(clear):.3f} m, "
            + super().practises().split(", ")[HURDLES]
        )

    def _station(
        self, kind: torch.Tensor, start: torch.Tensor, count: int
    ) -> tuple[torch.Tensor, ...]:
        n, device = self.num_envs, self.device
        if self._drawn:
            return self._from_file(start, count)
        clear = EASY_M + (HARD_M - EASY_M) * self.level.values
        at = torch.zeros(n, count, 3, device=device)
        at[..., 2] = AWAY
        half = torch.full((n, count, 3), 0.01, device=device)
        # Room to get down from a normal walk.
        y = start + (0.6 if count > BARS + 1 else 0.0)
        for i in range(min(count, BARS)):
            # Thin bars, and some roofs of a tunnel.
            long = torch.where(torch.rand(n, device=device) < 0.3, 0.3, 0.02) * (
                0.5 + torch.rand(n, device=device)
            )
            at[:, i, 1], at[:, i, 2] = y + long, clear + 0.02
            half[:, i] = torch.stack(
                [torch.full_like(long, WIDE_M / 2), long, torch.full_like(long, 0.02)], 1
            )
            y = y + 2 * long + 0.4 + 0.8 * torch.rand(n, device=device)
        tilt = torch.zeros(n, count, 2, device=device)
        return at, half, tilt, y - 0.4, torch.zeros(n, 2, device=device)

    def _from_file(self, start: torch.Tensor, count: int) -> tuple[torch.Tensor, ...]:
        """Bars or a tunnel of the example's, at each robot's level. Only a tunnel has few enough
        boxes to come second."""
        n, device = self.num_envs, self.device
        assert self._drawn
        bars, tunnel = self._drawn["bars"], self._drawn["tunnel"]
        at = torch.zeros(n, count, 3, device=device)
        at[..., 2] = AWAY
        half = torch.full((n, count, 3), 0.01, device=device)
        lead = 0.6 if count > BARS + 3 else 0.0
        some = int(tunnel.count.max())
        pick = tunnel.near(self.level.values)
        at[:, :some], half[:, :some] = tunnel.at[pick, :some], tunnel.half[pick, :some]
        end = tunnel.length[pick]
        if count >= int(bars.count.max()):
            rows = bars.near(self.level.values)
            mine = (torch.rand(n, device=device) < 0.6)[:, None, None]
            most = int(bars.count.max())
            at[:, :most] = torch.where(mine, bars.at[rows, :most], at[:, :most])
            half[:, :most] = torch.where(mine, bars.half[rows, :most], half[:, :most])
            end = torch.where(mine[:, 0, 0], bars.length[rows], end)
        at[..., 1] += (start + lead)[:, None]
        tilt = torch.zeros(n, count, 2, device=device)
        return at, half, tilt, start + lead + end, torch.zeros(n, 2, device=device)

    def _restart(self, mask: torch.Tensor) -> None:
        super()._restart(mask)
        ankle.forget(self, mask)

    def height(self, points: torch.Tensor) -> torch.Tensor:
        # The bars are above it, and no ground.
        return torch.zeros(points.shape[:-1], device=self.device)

    def _wishes(self) -> torch.Tensor:
        wish = super()._wishes()
        some = torch.rand(self.num_envs, device=self.device)
        ahead = SLOW_MPS + (QUICK_MPS - SLOW_MPS) * some
        wish[:, 0] = torch.where(self._flat, wish[:, 0].clamp(-0.2, QUICK_MPS), ahead)
        still = self._flat & (torch.rand(self.num_envs, device=self.device) < 0.15)
        return torch.where(still[:, None], 0.0, wish)

    def fallen(self) -> torch.Tensor:
        """Also when any part of it touches a bar."""
        return super().fallen() | (self.robots.touches(boxes=True) > 0)

    def crouched(self) -> None:
        """Puts every robot in a crouch that `limits.py` found."""
        r = self.robots
        names = [j["name"] for j in r.joints]
        for bend, angle in enumerate((-1.15, 1.3, -0.5)):
            for name in r.roles.bends(bend):
                r.qpos[:, r._q[names.index(name)]] = angle
        r.qpos[:, 2] = 0.44
        r.forward()

    def probes(self) -> dict[str, preflight.Probe]:
        return super().probes() | {"low": self.crouched}

    def _judge(
        self, whole: torch.Tensor, correction: torch.Tensor, fallen: torch.Tensor
    ) -> tuple[torch.Tensor, dict]:
        rewards, log = super()._judge(whole, correction, fallen)
        high = top(self.robots)
        low = 1 - ((high - GOAL_M) / (self.stand_top_m - GOAL_M)).clamp(0, 1)
        self.parts["low"] = self.weights["low"] * low
        log["/reward low"] = self.parts["low"].mean()
        # Only its log: nothing here asks much of the ankles.
        ankle.cost(self, fallen, log)
        log["/top m"] = high.mean()
        log["/touched a bar"] = (
            (self.robots.touches(boxes=True) > 0).float().mean() * 60 * DECISION_HZ
        )
        return torch.where(fallen, rewards, rewards + 0.1 * self.parts["low"]), log
