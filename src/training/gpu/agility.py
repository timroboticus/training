"""An agility course for legs: sprints, hurdles, loose slabs, boxes, gaps, ramps and a beam. A
teacher that knows the shape of the ground goes on from the one for stairs; `copy_stairs.py` then
teaches its ways to a network that only has the robot's own senses."""

import math
from typing import Any

import torch
from tensordict import TensorDict

from training.gpu import preflight
from training.gpu.checks import Checks, broken, fallen
from training.gpu.curriculum import Pace
from training.gpu.layout import Row, picture
from training.gpu.layout import mirrored as mirrored
from training.gpu.legs import KNOWN_MPS
from training.gpu.places import AWAY
from training.gpu.robots import DECISION_HZ, rotation
from training.gpu.stairs import LOOK_RAD, MOST, WALK_RAD, Stairs, teacher_row, truth

STATIONS = ("sprint", "hurdles", "slabs", "boxes", "gaps", "ramps", "beam")
SPRINT, HURDLES, SLABS, BOXES, GAPS, RAMPS, BEAM = range(7)
"""`ninja.rs` in robots-gym builds the same ones."""
WIDE_M = 1.6
FIRST, SECOND = 15, 6
"""Boxes of the first station, and of one behind it."""
APART_M, BEYOND_M = 1.0, 0.5
FINE_M = torch.arange(-0.1, 1.2, 0.035)
FINE_LEFT_M = torch.tensor([-0.12, 0.0, 0.12])
SLOWEST_MPS, FASTEST_MPS = 0.5, 1.5
RUNS_MPS = 0.9
"""Asked for more than this, both feet may leave the ground."""


def tops(
    points: torch.Tensor, at: torch.Tensor, turn: torch.Tensor, half: torch.Tensor
) -> torch.Tensor:
    """Height of the ground at `points` (robots × points × 2) on boxes that may be tilted."""
    off = points[:, :, None] - at[:, None, :, :2]
    normal = turn[:, None, :, :, 2]
    rise = (half[:, None, :, 2] - (off * normal[..., :2]).sum(-1)) / normal[..., 2]
    whole = torch.cat([off, rise[..., None]], -1)
    inside = torch.ones_like(rise, dtype=torch.bool)
    for axis in (0, 1):
        inside &= (whole * turn[:, None, :, :, axis]).sum(-1).abs() <= half[:, None, :, axis]
    return torch.where(inside, at[:, None, :, 2] + rise, 0.0).amax(-1).clamp(min=0.0)


class Agility(Stairs):
    """Every robot practises one station, some with any other one behind it. A few walk about on a
    flat floor."""

    CHECKS = Checks(fallen_up=0.5, fallen_m=0.33)
    REWARD = Stairs.REWARD | {"fast": 4.0, "flight": 4.0, "over": 20.0}
    PACE = Pace(start=(0.0, 0.3), up=0.06, down=0.04, resumed=(0.4, 1.0), redraw_at_top=True)
    SLABS, CONTACTS = FIRST + SECOND, 70
    STATIONS = STATIONS
    """A practice with stations of its own names them here, the first as a sprint."""

    def __init__(self, *args: Any, shares: dict[str, int] | None = None, **more: Any) -> None:
        """`shares`: how many robots practise each station, 1 where it doesn't say."""
        self.shares = shares or {}
        if unknown := set(self.shares) - set(self.STATIONS):
            raise ValueError(f"no station {', '.join(sorted(unknown))}")
        super().__init__(*args, **more)

    def _more(self) -> Row:
        return Row(("fine", len(FINE_M) * len(FINE_LEFT_M), picture(len(FINE_LEFT_M))))

    def _prepare(self) -> None:
        n, device = self.num_envs, self.device
        self._down[:] = False
        each = torch.tensor([self.shares.get(name, 1) for name in self.STATIONS], device=device)
        turns = torch.arange(len(self.STATIONS), device=device).repeat_interleave(each)
        self.station = turns[torch.arange(n, device=device) % len(turns)]
        self._at = torch.zeros(n, self.SLABS, 3, device=device)
        self._half = torch.full((n, self.SLABS, 3), 0.01, device=device)
        self._turn = torch.eye(3, device=device).repeat(n, self.SLABS, 1, 1)
        self._end = torch.zeros(n, device=device)
        # Where the floor itself is out of bounds, for each of the two stations: from, to.
        self._void = torch.zeros(n, 2, 2, device=device)
        self._flying = torch.zeros(n, device=device)
        self._best_flight = torch.zeros(n, device=device)
        self._ended, self._got_over = torch.zeros(2, len(self.STATIONS), device=device)

    def practises(self) -> str:
        """How often it got over each station since the last time."""
        shares = (self._got_over / self._ended.clamp(min=1)).tolist()
        self._ended.zero_()
        self._got_over.zero_()
        return ", ".join(f"{n} {s:.0%}" for n, s in zip(self.STATIONS, shares, strict=True))

    def _station(
        self, kind: torch.Tensor, start: torch.Tensor, count: int
    ) -> tuple[torch.Tensor, ...]:
        """Boxes from `start` on: middles, half sizes, tilts ahead and aside, where the station
        ends, and where its floor is out of bounds."""
        n, device, hard = self.num_envs, self.device, self.level.values

        def between(low: float, high: float, *shape: int) -> torch.Tensor:
            return low + (high - low) * torch.rand(n, *shape, device=device)

        def by(easy: float, most: float) -> torch.Tensor:
            return easy + (most - easy) * hard

        at = torch.zeros(n, count, 3, device=device)
        at[..., 2] = AWAY
        half = torch.full((n, count, 3), 0.01, device=device)
        tilt = torch.zeros(n, count, 2, device=device)
        end, void = start + 5.0, torch.zeros(n, 2, device=device)

        def put(
            of: int,
            i: int,
            y: torch.Tensor,
            long: torch.Tensor | float,
            top: torch.Tensor | float,
            wide: torch.Tensor | float = WIDE_M,
        ) -> None:
            """A level box on the floor from y on."""
            mine = kind == of
            size = [torch.as_tensor(v, device=device).expand(n) for v in (wide, long, top)]
            place = torch.stack([torch.zeros(n, device=device), y + size[1] / 2, size[2] / 2], 1)
            at[:, i] = torch.where(mine[:, None], place, at[:, i])
            half[:, i] = torch.where(mine[:, None], torch.stack(size, 1) / 2, half[:, i])

        y = start.clone()
        for i in range(3):
            put(HURDLES, i, y, 0.04, by(0.02, 0.12))
            y = y + between(0.9, 1.3)
        end = torch.where(kind == HURDLES, y - 0.6, end)

        if count >= FIRST:
            mine = kind == SLABS
            for i in range(15):
                row, column = divmod(i, 3)
                angles = math.radians(8) * hard[:, None] * between(-1, 1, 2)
                top = 0.02 + between(0, 1) * by(0.0, 0.06)
                # Its top's middle stays where it is when it tilts.
                z = top - 0.05 * torch.cos(angles[:, 0]) * torch.cos(angles[:, 1])
                x = torch.full_like(z, (column - 1) * WIDE_M / 3)
                place = torch.stack([x, start + 0.4 * row + 0.2, z], 1)
                size = torch.tensor([WIDE_M / 6, 0.2, 0.05], device=device)
                at[:, i] = torch.where(mine[:, None], place, at[:, i])
                half[:, i] = torch.where(mine[:, None], size, half[:, i])
                tilt[:, i] = torch.where(mine[:, None], angles, tilt[:, i])
            end = torch.where(mine, start + 2.0, end)

        y = start.clone()
        for i in range(2):
            long = between(0.8, 1.2)
            put(BOXES, i, y, long, by(0.04, 0.16))
            y = y + long + 1.0
        end = torch.where(kind == BOXES, y - 1.0, end)

        put(GAPS, 0, start, 0.35, 0.10)
        y = start + 0.35
        for i in range(1, 5):
            long = between(0.7, 1.0)
            put(GAPS, i, y, long, 0.20)
            y = y + long + (by(0.05, 0.30) if i < 4 else 0.0)
        put(GAPS, 5, y, 0.35, 0.10)
        mine = kind == GAPS
        void = torch.where(mine[:, None], torch.stack([start + 0.4, y], 1), void)
        end = torch.where(mine, y + 0.35, end)

        mine, steep = kind == RAMPS, by(math.radians(3), math.radians(15))
        long, high = 1.2 * torch.cos(steep), 1.2 * torch.sin(steep)
        put(RAMPS, 1, start + long, 0.6, high)
        for i, (from_, sign) in ((0, (start, 1.0)), (2, (start + long + 0.6, -1.0))):
            # The middle of the slope, and half the thickness down from there.
            middle = torch.stack([from_ + long / 2, high / 2], 1)
            down = 0.05 * torch.stack([sign * torch.sin(steep), -torch.cos(steep)], 1)
            place = torch.cat([torch.zeros(n, 1, device=device), middle + down], 1)
            size = torch.tensor([WIDE_M / 2, 0.6, 0.05], device=device)
            at[:, i] = torch.where(mine[:, None], place, at[:, i])
            half[:, i] = torch.where(mine[:, None], size, half[:, i])
            tilt[:, i, 0] = torch.where(mine, sign * steep, tilt[:, i, 0])
        end = torch.where(mine, start + 2 * long + 0.6, end)

        put(BEAM, 0, start, 0.5, 0.10)
        put(BEAM, 1, start + 0.5, 2.0, 0.10, by(0.50, 0.22))
        put(BEAM, 2, start + 2.5, 0.5, 0.10)
        mine = kind == BEAM
        void = torch.where(mine[:, None], torch.stack([start + 0.55, start + 2.45], 1), void)
        return at, half, tilt, torch.where(mine, start + 3.0, end), void

    def _restart(self, mask: torch.Tensor) -> None:
        r, n, device = self.robots, self.num_envs, self.device

        def between(low: float, high: float) -> torch.Tensor:
            return low + (high - low) * torch.rand(n, device=device)

        if self.any_height:
            self.level.values = torch.where(mask, between(0, 1), self.level.values)
        first = self._station(self.station, between(0.5, 1.4), FIRST)
        # Loose slabs have too many boxes to come second.
        other = torch.randint(0, len(self.STATIONS), (n,), device=device)
        other = torch.where(other == SLABS, SPRINT, other)
        second = self._station(other, first[3] + APART_M, SECOND)
        two = (torch.rand(n, device=device) < 0.3) & (self.station != SPRINT)
        second[0][..., 2] = torch.where(two[:, None], second[0][..., 2], AWAY)
        at, half, tilt = (torch.cat([a, b], 1) for a, b in zip(first[:3], second[:3], strict=True))
        at[..., 2] = torch.where(self._flat[:, None], AWAY, at[..., 2])
        # First about x, which lifts what is ahead, then about y.
        ahead, aside = (tilt / 2).unbind(-1)
        quat = torch.stack(
            [
                ahead.cos() * aside.cos(),
                ahead.sin() * aside.cos(),
                ahead.cos() * aside.sin(),
                -ahead.sin() * aside.sin(),
            ],
            -1,
        )
        rows = mask[:, None, None]
        self._at = torch.where(rows, at, self._at)
        self._half = torch.where(rows, half, self._half)
        self._turn = torch.where(rows[..., None], rotation(quat), self._turn)
        void = torch.stack([first[4], torch.where(two[:, None], second[4], 0.0)], 1)
        self._void = torch.where(rows, void, self._void)
        self._end = torch.where(mask, torch.where(two, second[3], first[3]), self._end)
        r.furnish(mask, at, quat, half)

        heading = torch.where(self._flat, between(-math.pi, math.pi), between(-0.3, 0.3))
        qpos = self._stand.repeat(n, 1)
        qpos[:, 0] = between(-0.2, 0.2)
        qpos[:, 3], qpos[:, 6] = torch.cos(heading / 2), torch.sin(heading / 2)
        qpos[:, r._q] += 0.05 * torch.randn(n, self.num_actions, device=device)
        qpos[:, r.head_q[0]] = torch.where(self._flat, between(-1.5, 1.5), between(-0.1, 0.1))
        qpos[:, r.head_q[1]] = LOOK_RAD + between(-0.05, 0.05)
        r.place(mask, qpos, 0.1 * torch.randn_like(r.qvel), qpos[:, r._q].clone())
        self._own = torch.where(mask[:, None], self._wishes(), self._own)
        for values in (self._last, self._before, self._fed, self._air):
            values.masked_fill_(mask[:, None], 0.0)
        for values in (self._flying, self._best_flight, self.episode_length_buf):
            values.masked_fill_(mask, 0)

    def _wishes(self) -> torch.Tensor:
        wish = super()._wishes()
        some = torch.rand(self.num_envs, device=self.device)
        most = SLOWEST_MPS + (FASTEST_MPS - SLOWEST_MPS) * self.level.values
        ahead = torch.where(self.station == SPRINT, (0.8 + 0.2 * some) * most, 0.5 + 0.5 * some)
        wish[:, 0] = torch.where(self._flat, wish[:, 0], ahead)
        return wish

    def height(self, points: torch.Tensor) -> torch.Tensor:
        return tops(points, self._at, self._turn, self._half)

    def _truth(self) -> tuple[torch.Tensor, ...]:
        return truth(self.robots, self.height)

    def get_observations(self) -> TensorDict:
        r = self.robots
        self._aim()
        self.seen = self.senses(self.noise)
        fed = torch.cat([self.seen[:, : -self.num_actions], self._fed], 1)
        # The designers' policy falls if asked for more than it knows.
        fed[:, 0].clamp_(-KNOWN_MPS, KNOWN_MPS)
        self._base = self.walking(fed)
        mine = teacher_row(r, self.seen, self.stand_m, self.height)
        forward = self._truth()[0]
        left = torch.stack([-forward[:, 1], forward[:, 0]], 1)
        ahead_m, left_m = torch.meshgrid(FINE_M, FINE_LEFT_M, indexing="ij")
        around = torch.stack([ahead_m.flatten(), left_m.flatten()], -1).to(self.device)
        points = r.qpos[:, None, :2] + around @ torch.stack([forward, left], 1)
        fine = 5 * (r.qpos[:, 2:3] - self.stand_m - self.height(points)).clamp(-0.5, 0.5)
        groups = {
            "policy": torch.cat([mine, fine], 1),
            "critic": torch.cat([mine, 0.1 * r.torques, fine], 1),
        }
        return TensorDict(groups, batch_size=self.num_envs, device=self.device)

    def act(
        self, whole: torch.Tensor, correction: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        r = self.robots
        r.target.copy_(r.start + WALK_RAD * whole)
        r.step()
        r.forward()
        self.episode_length_buf += 1
        fell = self.fallen()
        rewards, log = self._judge(whole, correction, fell)
        self._before, self._last = self._last, whole.clone()
        self._fed = torch.where(self._raw.abs() >= MOST, self._raw, whole)

        over = self.success()
        late = self.episode_length_buf >= self.max_episode_length
        done = fell | late | over
        took_s = self.episode_length_buf / DECISION_HZ
        quick = r.qpos[:, 1] > 0.8 * self._own[:, 0] * (took_s - 0.6)
        won = over & (quick | (self.station != SPRINT))
        self.level.update(done, won, ~self._flat)
        one = ~self._flat
        self._ended += torch.bincount(self.station[done & one], minlength=len(self.STATIONS))
        self._got_over += torch.bincount(self.station[over & one], minlength=len(self.STATIONS))
        for i, name in enumerate(self.STATIONS):
            mine = (self.station == i) & ~self._flat
            log[f"/level {name}"] = self.level.values[mine].mean()
            if ended := (done & mine).sum():
                log[f"/over {name}"] = (over & mine).sum() / ended
        runs = (self.station == SPRINT) & ~self._flat & (self._own[:, 0] > RUNS_MPS)
        if runs.any():
            log["/runs at"] = r.qvel[runs, 1].mean()
            log["/runs asked for"] = self._own[runs, 0].mean()
        log["/longest flight"] = self._best_flight[done].mean() if done.any() else 0.0 * took_s[0]
        log["/falls per minute"] = fell.float().mean() * 60 * DECISION_HZ
        log |= self.level.log()
        self._restart(done)
        if self.noise:
            shoved = torch.rand(self.num_envs, 1, device=r.device) < 0.005
            r.qvel[:, :2] += shoved * 0.3 * torch.randn_like(r.qvel[:, :2])
        again = self._flat & (torch.rand(self.num_envs, device=r.device) < 0.008)
        self._own = torch.where(again[:, None], self._wishes(), self._own)
        r.forward()
        extras = {"time_outs": (late | over) & ~fell, "log": log}
        self.fell, self.over = fell, over
        return self.get_observations(), rewards, done, extras

    def fallen(self) -> torch.Tensor:
        """Also with a foot on the floor where that is out of bounds, or beside the course."""
        r = self.robots
        feet = r.geom_pos[:, r.feet]
        here = self.height(torch.cat([feet[..., :2], r.qpos[:, None, :2]], 1))
        fell = fallen(r, self.checks, here.amin(1))
        along = feet[..., 1, None]
        out = ((along > self._void[:, None, :, 0]) & (along < self._void[:, None, :, 1])).any(-1)
        missed = (out & (feet[..., 2] < 0.06)).any(1)
        aside = r.qpos[:, 0].abs() > WIDE_M / 2
        return fell | (~self._flat & (missed | aside)) | broken(r)

    def success(self) -> torch.Tensor:
        return ~self._flat & (self.robots.qpos[:, 1] > self._end + BEYOND_M)

    def probes(self) -> dict[str, preflight.Probe]:
        r = self.robots

        def quick() -> None:
            self._own[:, 0] = 1.3
            preflight.ahead(r, 1.2)

        def flying() -> None:
            quick()
            preflight.lift(r, 0.2)

        def astride() -> None:
            """A foot's middle just before a box, with its toe over it. Only the reward knows of the
            box: the real one would push the foot away."""
            foot = r.geom_pos[:, r.feet[0], :2]
            at, half = self._at.clone(), self._half.clone()
            half[:, 0] = 0.1
            at[:, 0, :2], at[:, 0, 2] = foot, -0.04
            at[:, 0, 1] += 0.1 + 0.3 * float(r.host.geom_size[r.feet[0].item()].max())
            quat = torch.zeros(self.num_envs, self.SLABS, 4, device=self.device)
            quat[..., 0] = 1
            self._at, self._half = at, half
            self._turn = rotation(quat)

        def over() -> None:
            r.qpos[:, 1] = self._end + BEYOND_M + 0.1
            r.forward()

        return super().probes() | {
            "fast": quick,
            "flight": flying,
            "hanging": astride,
            "over": over,
            preflight.SUCCESS: over,
        }

    def _judge(
        self, whole: torch.Tensor, correction: torch.Tensor, fallen: torch.Tensor
    ) -> tuple[torch.Tensor, dict]:
        r = self.robots
        forward, _, over, place = self._truth()
        left = torch.stack([-forward[:, 1], forward[:, 0]], 1)
        going = torch.stack([(r.qvel[:, :2] * v).sum(1) for v in (forward, left)], 1)
        asked = self._wish[:, 0]
        off = (going - self._wish[:, :2]).square().sum(1)
        progress = (going[:, 0] / asked.clamp(min=0.1)).clamp(-1, 1)
        spin = (r.gyro[:, 2] - self._wish[:, 2]).square()

        size = r.host.geom_size[r.feet[0].item()]
        axis = int(size.argmax())
        reach = 0.8 * float(size.max()) * r.geom_rotation(r.feet)[..., :2, axis]
        middle = r.geom_pos[:, r.feet, :2]
        tips = self.height(torch.cat([middle + reach, middle - reach], 1)).unflatten(1, (2, 2))
        down = over < 0.045
        hanging = (down * ((tips[:, 0] - tips[:, 1]).abs() > 0.05)).float().sum(1)
        landed = down & (self._air > 0)
        moving = self._wish.abs().sum(1) > 0.1
        strides = (landed * (self._air - 0.2).clamp(max=0.2)).sum(1) * moving
        self._air = torch.where(down, 0.0, self._air + 1 / DECISION_HZ)
        flies = ~down.any(1)
        self._flying = torch.where(flies, self._flying + 1 / DECISION_HZ, 0.0)
        self._best_flight = torch.maximum(self._best_flight, self._flying)
        runs = flies & (asked > RUNS_MPS) & (going[:, 0] > 0.7 * asked) & (self._flying < 0.25)
        beyond = (r.low + 0.02 - r.angles).clamp(0) + (r.angles - r.high + 0.02).clamp(0)
        apart = (place[:, 0] - place[:, 1]).norm(dim=1)
        arms = torch.tensor([j["name"] in r.roles.arm_joints for j in r.joints], device=r.device)
        w = self.weights
        parts = {
            "speed": w["speed"] * torch.exp(-off / (0.04 + 0.06 * asked.square())),
            "progress": w["progress"] * progress * ~self._flat,
            "fast": w["fast"]
            * (torch.minimum(going[:, 0], asked) - KNOWN_MPS).clamp(min=-0.5)
            * (asked > KNOWN_MPS),
            "flight": w["flight"] * runs,
            "over": w["over"] * self.success(),
            "turning": w["turning"] * torch.exp(-spin / 0.25),
            "upright": w["upright"] * (1 - r.up[:, 2]),
            "wobble": w["wobble"] * r.gyro[:, :2].square().sum(1),
            "strides": w["strides"] * strides,
            "hanging": w["hanging"] * hanging,
            "jerk": w["jerk"] * (whole - self._last).square().sum(1),
            "smooth": w["smooth"] * (whole - 2 * self._last + self._before).square().sum(1),
            "torque": w["torque"] * (r.torques / r.limits).square().sum(1),
            "limits": w["limits"] * beyond.sum(1),
            "itself": w["itself"] * r.touches(boxes=False).clamp(max=5),
            "narrow": w["narrow"] * (0.12 - apart).clamp(min=0),
            "arms": w["arms"] * correction[:, arms].square().sum(1),
        }
        total = sum(parts.values())
        assert isinstance(total, torch.Tensor)
        self.parts = parts
        log = {f"/reward {name}": value.nan_to_num().mean() for name, value in parts.items()}
        return torch.where(fallen, -10.0, 0.1 * total).nan_to_num(), log
