"""Leaping over gaps and off boxes with a run-up: both feet leave the ground, and it lands softly
and runs on. The motors lift it 1.5 cm from standing (`limits.py`), so there is no hop on the spot.

    python -m training.gpu.train configs/humanoid-jump.toml --robot ROBOT.json \\
        --name jump-1 --resume runs/agility-hands-1/model.pt
"""

from typing import Any

import torch

from training.gpu import preflight
from training.gpu.agility import GAPS, WIDE_M, Agility
from training.gpu.layout import mirrored as mirrored
from training.gpu.places import AWAY
from training.gpu.practice import ankle
from training.gpu.practice.layouts import load
from training.gpu.robots import DECISION_HZ

NARROW_M, WIDEST_M = 0.15, 0.55
"""Gaps at levels 0 and 1. Its foot is 0.22 m long."""
LOW_M, HIGH_M = 0.08, 0.22
"""Boxes to leap off."""
NEAR_M, FAR_M = 0.10, 0.40
"""How far from the box's edge the floor is out of bounds."""
SLOWEST_MPS, FASTEST_MPS = 0.8, 1.5
REAL_S = 0.06
"""A flight is at least this long."""
SAFE_S = 0.4
"""Still up this long after a landing, the flight counts."""
G = 9.81


class Jump(Agility):
    """Half the robots have a gap between two platforms ahead, half a box to leap off, each after a
    run-up. A few walk about on a flat floor."""

    REWARD = Agility.REWARD | {"leap": 6.0, "soft": -0.5, "ankle": -1.0}

    def __init__(self, *args: Any, layouts: str | None = None, **more: Any) -> None:
        """`layouts`: the file that the example exports, for its leaps and gaps instead."""
        self._file = layouts
        super().__init__(*args, **more)

    def _prepare(self) -> None:
        super()._prepare()
        n, device = self.num_envs, self.device
        self._drawn = load(self._file, device) if self._file else None
        self._edge = torch.zeros(n, device=device)
        self.station.fill_(GAPS)
        self._drop = torch.arange(n, device=device) % 2 == 1
        self._wide = torch.zeros(n, device=device)
        self._since, self._pending, self._wait = torch.zeros(3, n, device=device)
        self._from = torch.zeros(n, 2, device=device)
        self._vz, self._hit, self._feet, self._feet_was = torch.zeros(4, n, device=device)
        self._log = dict.fromkeys(("flight s", "feet m", "leap m", "impact N", "crossed m"), 0.0)

    def practises(self) -> str:
        measures = ", ".join(f"{k} {v:.2f}" for k, v in self._log.items())
        return f"{measures}, {super().practises().split(', ')[GAPS]}"

    def _station(
        self, kind: torch.Tensor, start: torch.Tensor, count: int
    ) -> tuple[torch.Tensor, ...]:
        n, device, hard = self.num_envs, self.device, self.level.values
        if self._drawn:
            return self._from_file(start, count)

        def between(low: float, high: float) -> torch.Tensor:
            return low + (high - low) * torch.rand(n, device=device)

        # The station behind the first is of the other kind.
        drop = self._drop if count > 6 else ~self._drop
        at = torch.zeros(n, count, 3, device=device)
        at[..., 2] = AWAY
        half = torch.full((n, count, 3), 0.01, device=device)

        def put(i: int, mine: torch.Tensor, y: torch.Tensor, long: torch.Tensor, top: torch.Tensor):
            place = torch.stack([torch.zeros_like(y), y + long / 2, top / 2], 1)
            size = torch.stack([torch.full_like(y, WIDE_M / 2), long / 2, top / 2], 1)
            at[:, i] = torch.where(mine[:, None], place, at[:, i])
            half[:, i] = torch.where(mine[:, None], size, half[:, i])

        step = torch.full_like(start, 0.35)
        gap = NARROW_M + (WIDEST_M - NARROW_M) * hard
        high = torch.full_like(start, 0.20)
        run_up, landing = between(1.4, 2.2), between(1.0, 1.4)
        put(0, ~drop, start, step, high / 2)
        put(1, ~drop, start + step, run_up, high)
        edge = start + step + run_up
        put(2, ~drop, edge + gap, landing, high)
        last = edge + gap + landing
        put(3, ~drop, last, step, high / 2)
        void = torch.stack([start + step + 0.05, last], 1)
        end = last + step

        box = LOW_M + (HIGH_M - LOW_M) * hard
        beyond = NEAR_M + (FAR_M - NEAR_M) * hard
        put(0, drop, start, step, box / 2)
        put(1, drop, start + step, run_up, box)
        void = torch.where(drop[:, None], torch.stack([edge, edge + beyond], 1), void)
        end = torch.where(drop, edge + beyond + 0.8, end)
        if count > 6:
            self._wide, self._edge = torch.where(drop, beyond, gap), edge
        return at, half, torch.zeros(n, count, 2, device=device), end, void

    def _from_file(self, start: torch.Tensor, count: int) -> tuple[torch.Tensor, ...]:
        """A leap or a row of gaps of the example's, at each robot's level."""
        n, device = self.num_envs, self.device
        assert self._drawn
        leap, gaps = self._drawn["leap"], self._drawn["gaps"]
        mine = torch.rand(n, device=device) < 0.6
        rows = torch.where(mine, leap.near(self.level.values), gaps.near(self.level.values))
        most = max(int(leap.count.max()), int(gaps.count.max()))

        def of(name: str) -> torch.Tensor:
            both = [getattr(station, name)[rows] for station in (leap, gaps)]
            pick = mine.reshape(-1, *[1] * (both[0].dim() - 1))
            return torch.where(pick, both[0], both[1])

        at = torch.zeros(n, count, 3, device=device)
        at[..., 2] = AWAY
        half = torch.full((n, count, 3), 0.01, device=device)
        at[:, :most], half[:, :most] = of("at")[:, :most], of("half")[:, :most]
        # The widest gap between two boxes that follow each other, and where it begins.
        there = at[:, :most, 2] > AWAY / 2
        low = torch.where(there, at[:, :most, 1] - half[:, :most, 1], 1e3).sort(1).values
        high = torch.where(there, at[:, :most, 1] + half[:, :most, 1], 1e3).sort(1).values
        between = torch.where(low[:, 1:] < 1e2, low[:, 1:] - high[:, :-1], 0.0)
        wide, which = between.max(1)
        at[..., 1] += start[:, None]
        if count > 6:
            self._wide = wide
            self._edge = start + high.gather(1, which[:, None])[:, 0]
        tilt = torch.zeros(n, count, 2, device=device)
        return at, half, tilt, start + of("length"), start[:, None] + of("void")[:, 0]

    def matters(self) -> torch.Tensor:
        """For a student that copies: the moments from 0.4 m before the widest gap to 0.4 m behind
        it count three times."""
        along = self.robots.qpos[:, 1] - self._edge
        near = (along > -0.4) & (along < self._wide + 0.4)
        return torch.where(near & ~self._flat, 3.0, 1.0)

    def _wishes(self) -> torch.Tensor:
        wish = super()._wishes()
        some = torch.rand(self.num_envs, device=self.device)
        ahead = SLOWEST_MPS + (FASTEST_MPS - SLOWEST_MPS) * some
        wish[:, 0] = torch.where(self._flat, wish[:, 0], ahead)
        return wish

    def _restart(self, mask: torch.Tensor) -> None:
        super()._restart(mask)
        ankle.forget(self, mask)
        for values in (self._since, self._pending, self._wait, self._hit, self._feet, self._vz):
            values.masked_fill_(mask, 0.0)

    def probes(self) -> dict[str, preflight.Probe]:
        def landed() -> None:
            self._pending.fill_(1.0)
            self._wait.fill_(1 / DECISION_HZ)

        def hard() -> None:
            self._vz.fill_(-3.0)

        return super().probes() | {"leap": landed, "soft": hard, "ankle": ankle.probe(self)}

    def _judge(
        self, whole: torch.Tensor, correction: torch.Tensor, fallen: torch.Tensor
    ) -> tuple[torch.Tensor, dict]:
        r = self.robots
        flew_s = self._flying.clone()
        rewards, log = super()._judge(whole, correction, fallen)
        step = 1 / DECISION_HZ
        flies = self._flying > 0
        took_off = flies & (flew_s == 0)
        feet = r.geom_pos[:, r.feet, 2].amin(1)
        self._from = torch.where(
            took_off[:, None], torch.stack([r.qpos[:, 1], feet], 1), self._from
        )
        self._feet = torch.where(flies, torch.maximum(self._feet, feet - self._from[:, 1]), 0.0)
        # A flight that has just ended waits until the robot has stood it.
        touched = ~flies & (flew_s >= REAL_S) & (self._wish[:, 0] > 0.5) & ~self._flat
        far = (r.qpos[:, 1] - self._from[:, 0]).clamp(0, 1)
        worth = flew_s.clamp(max=0.4) / 0.2 + far
        self._pending = torch.where(touched, self._pending + worth, self._pending)
        self._wait = torch.where(touched, SAFE_S, (self._wait - step).clamp(min=0))
        pays = (self._pending > 0) & (self._wait <= 0) & ~fallen
        # The trunk's speed down that a step takes away, in g.
        hit = ((r.qvel[:, 2] - self._vz) / step / G).clamp(min=0)
        self._vz = r.qvel[:, 2].clone()
        self._hit = torch.maximum(self._hit, hit * (self._wait > 0))
        w = self.weights
        mine = {
            "leap": w["leap"] * self._pending * pays,
            "soft": w["soft"] * (hit - 2).clamp(0, 6),
            "ankle": w["ankle"] * ankle.cost(self, fallen, log),
        }
        self.parts |= mine
        log |= {f"/reward {name}": value.mean() for name, value in mine.items()}
        if touched.any():
            measured = {
                "flight s": flew_s[touched].mean(),
                "feet m": self._feet_was[touched].mean(),
                "leap m": far[touched].mean(),
            }
            self._log |= {k: float(v) for k, v in measured.items()}
            log |= {f"/{k}": v for k, v in measured.items()}
            log["/longest flight s"] = flew_s[touched].amax()
        if pays.any():
            weight = float(r.host.body_subtreemass[1]) * G
            self._log["impact N"] = float(weight * (1 + self._hit[pays].mean()))
            log["/impact N"] = weight * (1 + self._hit[pays].mean())
        over = self.success()
        if over.any():
            self._log["crossed m"] = float(self._wide[over].mean())
            log["/crossed m"] = self._wide[over].mean()
        self._pending = torch.where(pays | fallen, 0.0, self._pending)
        self._hit = torch.where(pays, 0.0, self._hit)
        self._feet_was = self._feet.clone()
        return torch.where(fallen, rewards, rewards + 0.1 * sum(mine.values())), log
