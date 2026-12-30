"""Standing on one leg, and walking heel to toe on a narrow beam. With no wish ahead or to turn, the
sideways wish says which leg to stand on: left of it for the left leg, exactly 0 for both.

In 10 minutes of practice it learned the beam and not the leg: it stood on both. Lifting a foot
needs the trunk over the other one first, and no term pays for that yet.

    python -m training.gpu.train configs/humanoid-balance.toml --robot ROBOT.json \\
        --name balance-1 --resume runs/agility-hands-1/model.pt
"""

from typing import Any

import torch
from tensordict import TensorDict

from training.gpu import preflight
from training.gpu.agility import BEAM, Agility
from training.gpu.layout import mirrored as mirrored
from training.gpu.legs import KNOWN_MPS
from training.gpu.places import AWAY
from training.gpu.practice import ankle
from training.gpu.robots import DECISION_HZ

LEG_WISH = 0.3
"""The sideways wish that asks for a leg."""
WIDE_M, NARROW_M = 0.30, 0.10
"""The beam at levels 0 and 1. A foot is 0.07 m wide, and they stand 0.11 m apart."""
SLOW_MPS, QUICK_MPS = 0.2, 0.4
CLEAR_M = 0.05
"""The free foot this far off the floor is all that is asked."""
LANE_M = 1.6
DOWN_M = 0.045
"""A foot whose middle is lower than this over the ground stands, as in `agility.py`."""


class Balance(Agility):
    """On the flat floor, 7 of 10 robots stand on one leg, 1 on both and 2 walk about. The others
    have a beam ahead that gets narrower as they learn."""

    REWARD = Agility.REWARD | {"one": 4.0, "ankle": -1.0}

    def __init__(self, *args: Any, shove_mps: float = 0.3, **more: Any) -> None:
        """`shove_mps`: how hard the standing robots are shoved now and then, at most."""
        self.shove_mps = shove_mps
        super().__init__(*args, **more)

    def _prepare(self) -> None:
        super()._prepare()
        n, device = self.num_envs, self.device
        self.station.fill_(BEAM)
        kind = torch.arange(n, device=device) % 10
        self._one = self._flat & (kind < 7)
        self._both = self._flat & (kind == 7)
        self._side = torch.ones(n, device=device)
        self._held, self._longest = torch.zeros(2, n, device=device)
        self._holds = 0.0

    def practises(self) -> str:
        return (
            f"on one leg for {self._holds:.1f} s, beam "
            f"{100 * float(self._beam_m()[~self._flat].mean()):.0f} cm, "
            + super().practises().split(", ")[BEAM]
        )

    def _beam_m(self) -> torch.Tensor:
        return WIDE_M + (NARROW_M - WIDE_M) * self.level.values

    def _station(
        self, kind: torch.Tensor, start: torch.Tensor, count: int
    ) -> tuple[torch.Tensor, ...]:
        n, device = self.num_envs, self.device
        at = torch.zeros(n, count, 3, device=device)
        at[..., 2] = AWAY
        half = torch.full((n, count, 3), 0.01, device=device)
        long = 1.5 + torch.rand(n, device=device)
        wide = self._beam_m()
        spans = ((start, 0.5 + 0 * long, LANE_M + 0 * wide), (start + 0.5, long, wide))
        spans += ((start + 0.5 + long, 0.5 + 0 * long, LANE_M + 0 * wide),)
        for i, (y, length, width) in enumerate(spans):
            at[:, i] = torch.stack([0 * y, y + length / 2, 0.05 + 0 * y], 1)
            half[:, i] = torch.stack([width / 2, length / 2, 0.05 + 0 * y], 1)
        void = torch.stack([start + 0.55, start + 0.45 + long], 1)
        return at, half, torch.zeros(n, count, 2, device=device), start + 1.0 + long, void

    def _restart(self, mask: torch.Tensor) -> None:
        sign = torch.where(torch.rand(self.num_envs, device=self.device) < 0.5, -1.0, 1.0)
        self._side = torch.where(mask, sign, self._side)
        super()._restart(mask)
        ankle.forget(self, mask)
        for values in (self._held, self._longest):
            values.masked_fill_(mask, 0.0)

    def _wishes(self) -> torch.Tensor:
        wish = super()._wishes()
        some = torch.rand(self.num_envs, device=self.device)
        ahead = SLOW_MPS + (QUICK_MPS - SLOW_MPS) * some
        wish[:, 0] = torch.where(self._flat, wish[:, 0], ahead)
        stands = (self._one | self._both)[:, None]
        wish = torch.where(stands, 0.0, wish)
        wish[:, 1] = torch.where(self._one, LEG_WISH * self._side, wish[:, 1])
        return wish

    def _standing(self) -> torch.Tensor:
        """Asked to stand on one leg: the sideways wish isn't a speed then."""
        return (self._wish[:, 0] == 0) & (self._wish[:, 2] == 0) & (self._wish[:, 1] != 0)

    def get_observations(self) -> TensorDict:
        seen = super().get_observations()
        # The designers' policy would walk sideways.
        fed = torch.cat([self.seen[:, : -self.num_actions], self._fed], 1)
        fed[:, 0].clamp_(-KNOWN_MPS, KNOWN_MPS)
        fed[:, 1] = torch.where(self._standing(), 0.0, fed[:, 1])
        self._base = self.walking(fed)
        return seen

    def act(
        self, whole: torch.Tensor, correction: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        out = super().act(whole, correction)
        r = self.robots
        shoved = self._flat & (torch.rand(self.num_envs, device=r.device) < 0.004)
        hard = self.noise * self.shove_mps * torch.rand(self.num_envs, 1, device=r.device)
        r.qvel[:, :2] += shoved[:, None] * hard * torch.randn_like(r.qvel[:, :2])
        return out

    def probes(self) -> dict[str, preflight.Probe]:
        r = self.robots

        def on_the_left() -> None:
            self._side.fill_(1.0)
            self._one.fill_(True)
            self._own = self._wishes()
            names = [j["name"] for j in r.joints]
            right = r.roles.legs[1]["bends"]
            for name, angle in zip(right, (-1.0, 1.4, -0.3), strict=True):
                r.qpos[:, r._q[names.index(name)]] = angle
            r.forward()

        return super().probes() | {"one": on_the_left, "ankle": ankle.probe(self)}

    def _judge(
        self, whole: torch.Tensor, correction: torch.Tensor, fallen: torch.Tensor
    ) -> tuple[torch.Tensor, dict]:
        stands = self._standing()
        asked = self._wish.clone()
        self._wish[:, 1] = torch.where(stands, 0.0, self._wish[:, 1])
        rewards, log = super()._judge(whole, correction, fallen)
        self._wish = asked
        over = self._truth()[2]
        left = asked[:, 1] > 0
        stance = torch.where(left, over[:, 0], over[:, 1])
        free = torch.where(left, over[:, 1], over[:, 0])
        on_one = stands & (stance < DOWN_M) & (free > DOWN_M + 0.02)
        self._held = torch.where(on_one, self._held + 1 / DECISION_HZ, 0.0)
        self._longest = torch.maximum(self._longest, self._held)
        one = (
            self.weights["one"]
            * stands
            * (stance < DOWN_M)
            * ((free - DOWN_M) / CLEAR_M).clamp(0, 1)
        )
        hurt = self.weights["ankle"] * ankle.cost(self, fallen, log)
        self.parts |= {"one": one, "ankle": hurt}
        log |= {"/reward one": one.mean(), "/reward ankle": hurt.mean()}
        if stands.any():
            log["/on one leg"] = on_one[stands].float().mean()
            log["/held s"] = self._held[stands].mean()
        ends = stands & (fallen | (self.episode_length_buf >= self.max_episode_length))
        if ends.any():
            log["/longest hold s"] = self._longest[ends].mean()
            log["/stander fell"] = fallen[ends].float().mean()
            self._holds = 0.9 * self._holds + 0.1 * float(self._longest[ends].mean())
        return torch.where(fallen, rewards, rewards + 0.1 * (one + hurt)), log
