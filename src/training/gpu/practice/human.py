"""Walking and running as a human does: the agility course, with a reward for joints that follow a
human's over each stride (`gait.py`), a straight knee under the trunk, heels that land first, arms
that swing against the legs and steps that are alike left and right.

Each robot has a clock for its stride, which goes as fast as a human of its size would step at the
speed asked for. Only the teacher knows it: a student has to find the rhythm in its own joints.

    python -m training.gpu.train configs/humanoid-human.toml --robot ROBOT.json \\
        --name human-1 --resume runs/agility-2/model.pt
"""

import math
from typing import Any

import torch
from tensordict import TensorDict

from training.gpu import preflight
from training.gpu.agility import Agility
from training.gpu.contract import HUMANOID
from training.gpu.layout import Row, negated
from training.gpu.layout import mirrored as mirrored
from training.gpu.practice import ankle, gait
from training.gpu.robots import DECISION_HZ, rotation
from training.gpu.stairs import MOST, Ground

ROUGH = 0.2
"""What the look counts for where the ground ahead isn't level."""
ROUGH_M = 0.015
DOWN_M = 0.012
"""A sole this near the ground stands on it."""
SWUNG_S = 0.12
"""In the air for so long before it lands, a foot has made a step."""
MID_M = 0.08
"""A foot this near below the hips carries the trunk."""
STRAIGHT_RAD = (0.25, 0.75)
"""How far the knee may be bent then, walking and running."""
HEEL_M = 0.03
"""Toes this much higher than the heel at landing count in full."""
WALKS_MPS = 0.15
LANDS_RAD = (0.2, 0.45)
"""How far the knee may be bent when the foot lands, walking and running."""
BENT_RAD = 0.45
"""An ankle bent further, toes up, costs: a human's goes to 0.2 walking and 0.45 running."""
FAST_MPS = (1.0, 1.8)
CHANGE = 0.04
"""Share of a stride around a foot's landing and leaving in which it may be up or down."""
WIDE = (0.1, 0.15, 0.05)
"""How far off its curve a hip, knee or ankle may be, rad squared: the ankle moves least."""
PULL = 0.4
"""What a radian off the curves costs besides, so that a joint far off is still drawn to it."""
REST = 0.5
"""Share of an ankle servo's limit that costs nothing."""


class Feet:
    """Where the soles of a robot's feet are."""

    def __init__(self, r: Any) -> None:
        self.r = r
        foot = r.roles.legs[0]["foot"][0]
        self.axis, self.sign = gait.toe_axis(r.host, foot)
        size = r.host.geom(foot).size
        self.long, self.thick = float(size.max()), float(size.min())

    def soles(self, height: Ground) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Of each foot: how far its sole is over the ground, how much higher its toes are than its
        heel, and how far ahead of the trunk it is."""
        r = self.r
        middle = r.geom_pos[:, r.feet]
        long = r.geom_rotation(r.feet)[..., self.axis] * self.sign * self.long
        ends = torch.stack([middle + long, middle - long], 1)
        over = ends[..., 2] - height(ends[..., :2].flatten(1, 2)).unflatten(1, (2, -1))
        forward = torch.nn.functional.normalize(rotation(r.qpos[:, 3:7])[:, :2, 1], dim=1)
        ahead = ((middle[..., :2] - r.qpos[:, None, :2]) * forward[:, None]).sum(-1)
        return over.amin(1) - self.thick, over[:, 0] - over[:, 1], ahead

    def lowest(self) -> tuple[torch.Tensor, torch.Tensor]:
        """How high the lowest point of each foot is, and where its toes are on the plane."""
        r = self.r
        middle = r.geom_pos[:, r.feet]
        long = r.geom_rotation(r.feet)[..., self.axis] * self.sign * self.long
        low = middle[..., 2] - long[..., 2].abs() - self.thick
        return low, (middle + long)[..., :2]


class Human(Agility):
    """Many more robots walk and sprint on level ground than in `Agility`."""

    REWARD = Agility.REWARD | {
        "human": 4.0, "arms_swing": 1.0, "heel_first": 3.0, "straight": -2.0, "even": -0.5,
        "hop": -1.0, "quiet": -0.5, "ankle": -1.0, "ankle_rest": -1.5, "landing": -4.0,
        "ankle_bent": -2.0,
    }  # fmt: skip

    def __init__(self, *args: Any, fast: float = 0.0, follows: bool = False, **more: Any) -> None:
        """`fast`: the share of those that walk ahead on the flat floor which are asked for
        `FAST_MPS`. `follows`: the clock starts again whenever a foot lands on even ground. For
        a student that copies: it can't see the clock, but it can feel its feet."""
        self._fast, self._follows = fast, follows
        super().__init__(*args, **more)

    def _more(self) -> Row:
        if not hasattr(self, "_freed"):
            self._free_elbows()
        # In a mirror the other leg leads: half a stride on.
        return super()._more() + Row(
            ("clock", 2, negated), ("freed", 2 * len(self._freed), self._swap)
        )

    def _swap(self, values: torch.Tensor) -> torch.Tensor:
        """Angles and speeds of the freed joints in a mirror."""
        r, freed = self.robots, self._freed
        other = torch.tensor([freed.index(r.mirror[i]) for i in freed], device=values.device)
        both = values.unflatten(-1, (2, len(freed)))
        return (both[..., other] * r.mirror_sign[freed]).flatten(-2)

    def _prepare(self) -> None:
        super()._prepare()
        r, n, device = self.robots, self.num_envs, self.device
        self.gait = gait.of(r)
        self.feet = Feet(r)
        self._wide = torch.tensor(WIDE, device=device)
        legs = len(r.roles.legs)
        self._phase = torch.rand(n, device=device)
        self._rough = torch.zeros(n, dtype=torch.bool, device=device)
        self._swing, self._foot_z = torch.zeros(2, n, legs, device=device)
        self.off_rad = torch.zeros(n, device=device)

    def _free_elbows(self) -> None:
        """The policy that walks presses some arm joints against their stops with actions that no
        correction gets past. Those joints are the teacher's alone. The policy and the inputs that
        the teacher had before are told that the joints are where they were held, as they have
        never seen anything else; the teacher gets where they really are as new inputs."""
        r, count = self.robots, len(self.robots.joints)
        inner = self.walking
        # What it does standing still: nothing turns, and down is down.
        still = torch.zeros(1, 9 + 3 * count, device=self.device)
        still[0, 8] = -1.0
        rest = inner(still)[0]
        names = [j["name"] for j in r.joints]
        arm = torch.tensor([n in r.roles.arm_joints for n in names], device=self.device)
        pressed = arm & (rest.abs() >= MOST)
        self._pressed = pressed | pressed[r.mirror]
        self._freed = torch.nonzero(self._pressed)[:, 0].tolist()
        stop = (torch.where(rest > 0, r.high, r.low) - r.start)[self._freed]
        held = torch.cat([stop, torch.zeros_like(stop), MOST * rest.sign()[self._freed]])
        at = torch.tensor(self._freed, device=self.device)
        self._held_at, self._held = torch.cat([9 + at, 9 + count + at, 9 + 2 * count + at]), held

        def walking(fed: torch.Tensor) -> torch.Tensor:
            fed = fed.clone()
            fed[:, self._held_at[: 2 * len(at)]] = held[: 2 * len(at)]
            return inner(fed)

        self.walking = walking

    def _restart(self, mask: torch.Tensor) -> None:
        super()._restart(mask)
        self._begin(mask)

    def _begin(self, mask: torch.Tensor) -> None:
        """What a stride needs at a start."""
        ankle.forget(self, mask)
        self._phase = torch.where(mask, torch.rand_like(self._phase), self._phase)
        self._swing.masked_fill_(mask[:, None], 0.0)

    def _wishes(self) -> torch.Tensor:
        """On the flat floor most walk ahead at any speed up to a sprint, some in a curve."""
        wish = super()._wishes()
        some = torch.rand(self.num_envs, 4, device=self.device)
        ahead = 0.2 + 1.3 * some[:, 0]
        low, high = FAST_MPS
        quick = torch.rand(self.num_envs, device=self.device) < self._fast
        ahead = torch.where(quick, low + (high - low) * some[:, 0], ahead)
        turn = torch.where(some[:, 1] < 0.4, 1.2 * some[:, 2] - 0.6, 0.0)
        walk = torch.stack([ahead, torch.zeros_like(ahead), turn], 1)
        return torch.where((self._flat & (some[:, 3] < 0.6))[:, None], walk, wish)

    def _asked(self) -> torch.Tensor:
        return self._own[:, 0].clamp(min=0)

    def _paced(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Which robots are asked to walk ahead, and which of them or to stand: the curves are
        for those, not for steps aside, back or on the spot."""
        still = self._own.abs().sum(1) < 0.1
        walks = (self._own[:, 0] > WALKS_MPS) & (self._own[:, 1].abs() < 0.1)
        return walks, walks | still

    def get_observations(self) -> TensorDict:
        obs = super().get_observations()
        fine = obs["policy"][:, -super()._more().width :]
        self._rough = fine.amax(1) - fine.amin(1) > 5 * ROUGH_M
        turn = 2 * math.pi * self._phase
        clock = torch.stack([turn.sin(), turn.cos()], 1) * (self._asked() > WALKS_MPS)[:, None]
        r = self.robots
        freed = [
            (r.angles - r.start)[:, self._freed],
            HUMANOID["speed_scale"] * r.speeds[:, self._freed],
        ]
        for group in ("policy", "critic"):
            obs[group][:, self._held_at] = self._held
            obs[group] = torch.cat([obs[group], clock, *freed], 1)
        return obs

    def total(self, correction: torch.Tensor) -> torch.Tensor:
        whole = super().total(correction)
        return torch.where(self._pressed, correction.clamp(-MOST, MOST), whole)

    def act(
        self, whole: torch.Tensor, correction: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        rate = self.gait.rate_hz(self._asked()) * (self._asked() > WALKS_MPS)
        self._phase = (self._phase + rate / DECISION_HZ) % 1
        return super().act(whole, correction)

    def _soles(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.feet.soles(self.height)

    def _judge(
        self, whole: torch.Tensor, correction: torch.Tensor, fallen: torch.Tensor
    ) -> tuple[torch.Tensor, dict]:
        reward, log = super()._judge(whole, correction, fallen)
        r, g, w = self.robots, self.gait, self.weights
        asked = self._asked()
        walks, paced = self._paced()
        runs = g.runs(asked)
        level = torch.where(self._rough, ROUGH, 1.0)

        legs = r.angles[:, g.leg_q]
        off = legs - g.legs_rad(self._phase, asked)
        arms = r.angles[:, g.arm_q] - g.arms_rad(self._phase, asked)
        self.off_rad = off.square().mean((1, 2)).sqrt()

        clear, toes_up, ahead = self._soles()
        down = clear < DOWN_M
        landed = down & (self._swing > SWUNG_S)
        sank = ((self._foot_z - r.geom_pos[:, r.feet, 2]) * DECISION_HZ).clamp(0, 1)
        if self._follows:
            for leg in range(landed.shape[1]):
                again = landed[:, leg] & ~self._rough
                self._phase = torch.where(again, (-g.shift[leg]) % 1, self._phase)
        # Feet that are down when a human's would be: this is what keeps the steps even and as slow
        # as a human's. Not near the moments when a foot lands or leaves.
        each = (self._phase[:, None] + g.shift) % 1
        share = g.stance_share(asked)[:, None]
        sure = ((each - share).abs() > CHANGE) & (each > CHANGE) & (each < 1 - CHANGE)
        offbeat = (sure & (down != (each < share))).float().sum(1)
        knee = (g.leg_sign * (legs - g.leg_zero))[..., 1]
        low, high = STRAIGHT_RAD
        bent = (knee - (low + (high - low) * runs)[:, None]).clamp(min=0)
        carries = down & (ahead.abs() < MID_M)
        lland, hland = LANDS_RAD
        toes_in = (g.leg_sign * (legs - g.leg_zero))[..., 2]
        self._swing = torch.where(down, 0.0, self._swing + 1 / DECISION_HZ)
        self._foot_z = r.geom_pos[:, r.feet, 2].clone()

        parts = {
            "human": w["human"]
            * (
                torch.exp(-off.square() / self._wide).mean((1, 2))
                - PULL * off.abs().clamp(max=1).mean((1, 2))
            )
            * paced
            * level,
            "arms_swing": w["arms_swing"] * torch.exp(-arms.square() / 0.03).mean((1, 2)) * paced,
            "heel_first": w["heel_first"]
            * (landed * (toes_up / HEEL_M).clamp(-1, 1)).sum(1)
            * walks
            * (1 - runs)
            * level,
            "straight": w["straight"] * (carries * bent).sum(1) * paced * level,
            "even": w["even"] * offbeat * walks * level,
            "hop": w["hop"] * ~down.any(1) * paced * (runs == 0),
            "quiet": w["quiet"] * (landed * sank).sum(1),
            # A human lands on a nearly straight leg, and not on ankles bent as far as they go.
            "landing": w["landing"]
            * (landed * (knee - (lland + (hland - lland) * runs)[:, None]).clamp(min=0)).sum(1)
            * walks
            * level,
            "ankle_bent": w["ankle_bent"]
            * (toes_in - BENT_RAD).clamp(min=0).sum(1)
            * paced
            * level,
            "ankle": w["ankle"] * ankle.cost(self, fallen, log),
            # A human's ankle rests between its pushes: the servo's doesn't if the legs stay bent.
            "ankle_rest": w["ankle_rest"]
            * ((r.torques / r.limits)[:, g.leg_q[:, 2]].abs() - REST).clamp(min=0).sum(1),
        }
        extra = sum(parts.values())
        assert isinstance(extra, torch.Tensor)
        self.parts |= parts
        log |= {f"/reward {name}": value.nan_to_num().mean() for name, value in parts.items()}
        if walks.any():
            log["/off the curves rad"] = self.off_rad[walks].mean()
            log["/knee under the trunk rad"] = (carries * knee).sum() / carries.sum().clamp(min=1)
        steps = (landed & walks[:, None]).sum()
        if steps:
            first = landed & walks[:, None] & (toes_up > 0.005)
            log["/heel first"] = first.sum() / steps
            log["/knee at landing rad"] = (landed * walks[:, None] * knee).sum() / steps
        return torch.where(fallen, reward, reward + 0.1 * extra.nan_to_num()), log

    def probes(self) -> dict[str, preflight.Probe]:
        r, g = self.robots, self.gait

        def walking() -> None:
            self._own[:] = torch.tensor([0.7, 0.0, 0.0], device=self.device)

        def on_the_curves() -> None:
            walking()
            asked = self._asked()
            r.qpos[:, r._q[g.leg_q]] = g.legs_rad(self._phase, asked)
            r.qpos[:, r._q[g.arm_q]] = g.arms_rad(self._phase, asked)
            preflight.lift(r, 0.3)

        def heel_lands() -> None:
            """Both feet with their toes up, the heels just over the floor."""
            walking()
            ankle = r._q[g.leg_q[:, 2]]
            r.qpos[:, ankle] += 0.3 * g.leg_sign[:, 2]
            r.forward()
            r.qpos[:, 2] -= self._soles()[0].amin(1) - 0.005
            r.forward()
            self._swing.fill_(0.3)

        def standing_bent() -> None:
            self._own.zero_()

        def offbeat() -> None:
            """Both feet down in the middle of the first leg's swing."""
            walking()
            self._phase.fill_(0.8)

        def in_the_air() -> None:
            self._own[:] = torch.tensor([0.5, 0.0, 0.0], device=self.device)
            preflight.lift(r, 0.2)

        def dropped() -> None:
            walking()
            preflight.lift(r, 0.03)
            r.qvel[:, 2] = -1.0
            self._foot_z = r.geom_pos[:, r.feet, 2].clone()
            self._swing.fill_(0.3)

        def stubbed() -> None:
            # From a little higher than the probe's own drop, which doesn't always reach the ankles
            # within one step.
            ankle.probe(self)()
            preflight.lift(r, 0.05)

        def ankles_bent() -> None:
            walking()
            r.qpos[:, r._q[g.leg_q[:, 2]]] = (g.leg_zero + 0.7 * g.leg_sign)[:, 2]
            preflight.lift(r, 0.1)

        return super().probes() | {
            "human": on_the_curves,
            "arms_swing": on_the_curves,
            "heel_first": heel_lands,
            "straight": standing_bent,
            "even": offbeat,
            "hop": in_the_air,
            "quiet": dropped,
            "landing": heel_lands,
            "ankle_bent": ankles_bent,
            "ankle": stubbed,
            "ankle_rest": lambda: torch.full(
                (self.num_envs, self.num_actions), MOST, device=self.device
            ),
        }
