"""Walking up and down stairs. A teacher that knows the shape of the ground corrects the policy that
walks; `copy_stairs.py` then teaches its ways to a network that only has the robot's own senses."""

import math
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from tensordict import TensorDict

from training.gpu import preflight
from training.gpu.checks import Checks, fallen, weights
from training.gpu.curriculum import Level, Pace
from training.gpu.getup import standing
from training.gpu.robots import (
    DECISION_HZ,
    Network,
    Robots,
    ahead_left_up,
    body_joints,
    rotation,
)
from training.gpu.spread import ROBOTS

WALK_RAD = 0.25
MOST = 8.0
"""The walking policy holds its elbows against their stops with actions of hundreds, and has to get
those back as its last action. Everything else sees and does no more than this."""
LOOK_RAD = -0.785
"""Any lower, and its own chest is in the way."""
FLIGHT = 3
"""Steps below the landing, on each side."""
BOXES = 2 * FLIGHT + 1
RAILS = 2
AWAY = -9.0
LOWEST_M, HIGHEST_M = 0.02, 0.14
AHEAD_M = torch.arange(-0.3, 0.75, 0.1)
LEFT_M = torch.arange(-0.2, 0.25, 0.1)


Ground = Callable[[torch.Tensor], torch.Tensor]
"""Height of the ground at some places (x, y) of each robot."""


def truth(r: Robots, ground: Ground) -> tuple[torch.Tensor, ...]:
    """Which way it faces, its speed, and its feet: above the ground, and in its own frame."""
    turn = rotation(r.qpos[:, 3:7])
    forward = torch.nn.functional.normalize(turn[:, :2, 1], dim=1)
    speed = ahead_left_up((r.qvel[:, None, :3] @ turn)[:, 0])
    feet = r.geom_pos[:, r.feet]
    over = feet[..., 2] - ground(feet[..., :2])
    place = torch.einsum("nfi,nij->nfj", feet - r.qpos[:, None, :3], turn)
    return forward, speed, over, place


def teacher_row(r: Robots, seen: torch.Tensor, stand_m: float, ground: Ground) -> torch.Tensor:
    """What the teacher gets: what the walking policy gets, and the truth about the ground."""
    joints = len(r.joints)
    own, speeds, last = seen.split([9 + joints, joints, joints], 1)
    forward, speed, over, place = truth(r, ground)
    left = torch.stack([-forward[:, 1], forward[:, 0]], 1)
    ahead_m, left_m = torch.meshgrid(AHEAD_M, LEFT_M, indexing="ij")
    around = torch.stack([ahead_m.flatten(), left_m.flatten()], -1).to(r.device)
    points = r.qpos[:, None, :2] + around @ torch.stack([forward, left], 1)
    scan = (r.qpos[:, 2:3] - stand_m - ground(points)).clamp(-0.5, 0.5)
    parts = [own, 0.05 * speeds, last.clamp(-MOST, MOST), 5 * scan, speed, 5 * over]
    return torch.cat([*parts, 2 * place.flatten(1)], 1)


class Stairs:
    """An environment for rsl-rl. Most robots have a flight up and down again ahead of them, the
    rest walk about on a flat floor."""

    CHECKS = Checks(fallen_up=0.5, fallen_m=0.33)
    REWARD = {
        "speed": 2.0, "progress": 1.5, "turning": 0.75, "upright": -2.0, "wobble": -0.05,
        "strides": 3.0, "hanging": -0.3, "jerk": -0.006, "smooth": -0.003, "torque": -0.03,
        "limits": -1.0, "itself": -0.2, "narrow": -2.0, "arms": -0.02,
    }  # fmt: skip
    PACE = Pace(start=(0.0, 0.2), up=0.05, down=0.04, redraw_at_top=True)
    """Getting over makes the next stairs steeper. Falling and standing still make them lower."""

    def __init__(
        self,
        robot: dict[str, Any],
        num_envs: int,
        torque_limits_nm: dict[str, float],
        episode_s: float = 20.0,
        flat: float = 0.25,
        spread: bool = True,
        seed: int = 0,
        checks: dict[str, Any] | None = None,
        reward: dict[str, float] | None = None,
        curriculum: dict[str, Any] | None = None,
    ) -> None:
        torch.manual_seed(seed)
        self.checks = self.CHECKS.changed(checks)
        self.weights = weights(self.REWARD, reward)
        limits = [torque_limits_nm[j["motor"]] for j in body_joints(robot)]
        spread_by = replace(ROBOTS, friction=(0.45, 1.0)) if spread else None
        self.robots = r = Robots(robot, num_envs, limits, spread_by, BOXES + RAILS, contacts=60)
        self.num_envs, self.num_actions = num_envs, len(r.joints)
        self.device, self.cfg = r.device, {}
        self.max_episode_length = int(episode_s * DECISION_HZ)
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=r.device)
        self.noise = 1.0 if spread else 0.0
        self.walking = Network(Path(robot["walking"]), r.device)
        self.stand_m, self._foot_up = standing(r)

        def per_env(*shape: int) -> torch.Tensor:
            return torch.zeros(num_envs, *shape, device=r.device)

        self._last, self._before = per_env(self.num_actions), per_env(self.num_actions)
        self._fed, self._raw = per_env(self.num_actions), per_env(self.num_actions)
        self._wish, self._own = per_env(3), per_env(3)
        self._ends, self._heights = per_env(BOXES + 1), per_env(BOXES)
        self._air = per_env(2)
        self._flat = torch.arange(num_envs, device=r.device) < flat * num_envs
        # Each robot always goes the same way, or going down would make the way up too steep.
        self._down = torch.arange(num_envs, device=r.device) >= (1 - 0.2) * num_envs
        self.level = Level(num_envs, r.device, self.PACE.changed(curriculum))
        self.any_height = False
        self._stand = r.qpos[0].clone()
        self._stand[:3] = torch.tensor([0.0, 0.0, self.stand_m + 0.005], device=r.device)
        self._stand[r._q] = r.start
        self._restart(torch.ones(num_envs, dtype=torch.bool, device=r.device))
        r.forward()

    @property
    def rise(self) -> torch.Tensor:
        return LOWEST_M + (HIGHEST_M - LOWEST_M) * self.level.values

    def ground(self, along: torch.Tensor) -> torch.Tensor:
        """Height of the ground at some places of each robot, given by their y."""
        inside = (along[..., None] >= self._ends[:, None, :-1]) & (
            along[..., None] < self._ends[:, None, 1:]
        )
        return (inside * self._heights[:, None]).amax(-1)

    def _restart(self, mask: torch.Tensor) -> None:
        r, n, device = self.robots, self.num_envs, self.device

        def between(low: float, high: float, *shape: int) -> torch.Tensor:
            return low + (high - low) * torch.rand(n, *shape, device=device)

        if self.any_height:
            self.level.values = torch.where(mask, between(0, 1), self.level.values)
        tread, landing, first = between(0.25, 0.34), between(0.8, 1.2), between(0.4, 1.2)
        deep = tread[:, None].repeat(1, BOXES)
        deep[:, FLIGHT] = landing
        ends = torch.cat([first[:, None], first[:, None] + deep.cumsum(1)], 1)
        count = torch.tensor([*range(1, FLIGHT + 2), *range(FLIGHT, 0, -1)], device=device)
        heights = self.rise[:, None] * count
        heights = torch.where(self._flat[:, None], 0.0, heights)
        rows = mask[:, None]
        self._ends = torch.where(rows, ends, self._ends)
        self._heights = torch.where(rows, heights, self._heights)

        at = torch.zeros(n, BOXES + RAILS, 3, device=device)
        at[:, :BOXES, 1] = (ends[:, 1:] + ends[:, :-1]) / 2
        at[:, :BOXES, 2] = torch.where(self._flat[:, None], AWAY, heights / 2)
        wide = between(0.6, 1.0)
        wide = torch.where(torch.rand(n, device=device) < 0.3, 2.0, wide)
        half = torch.zeros_like(at)
        half[:, :BOXES, 0] = wide[:, None]
        half[:, :BOXES, 1:] = torch.stack([deep / 2, (heights / 2).clamp(0.005)], -1)
        railed = (torch.rand(n, device=device) < 0.4) & ~self._flat
        length, high_m = ends[:, -1] - first, heights[:, FLIGHT] + 0.6
        for i, side in enumerate((-1, 1), BOXES):
            at[:, i, 0], at[:, i, 1] = side * (wide + 0.02), first + length / 2
            at[:, i, 2] = torch.where(railed, high_m / 2, AWAY)
            half[:, i] = torch.stack([torch.full_like(wide, 0.02), length / 2, high_m / 2], -1)
        quat = torch.zeros(n, BOXES + RAILS, 4, device=device)
        quat[..., 0] = 1
        r.furnish(mask, at, quat, half)

        # Some begin on the landing.
        high = self._down & ~self._flat
        heading = between(-0.4, 0.4)
        heading = torch.where(self._flat, between(-math.pi, math.pi), heading)
        qpos = self._stand.repeat(n, 1)
        qpos[:, 0] = between(-0.2, 0.2)
        qpos[:, 1] = torch.where(high, ends[:, FLIGHT] + 0.3, 0.0)
        qpos[:, 2] += torch.where(high, heights[:, FLIGHT], 0.0)
        qpos[:, 3], qpos[:, 6] = torch.cos(heading / 2), torch.sin(heading / 2)
        qpos[:, r._q] += 0.05 * torch.randn(n, self.num_actions, device=device)
        # On stairs the head looks down at LOOK_RAD, and anywhere on flat floors.
        qpos[:, r.head_q[0]] = torch.where(self._flat, between(-1.5, 1.5), between(-0.1, 0.1))
        qpos[:, r.head_q[1]] = torch.where(
            self._flat, between(-1.0, 0.5), LOOK_RAD + between(-0.05, 0.05)
        )
        qvel = 0.1 * torch.randn_like(r.qvel)
        r.place(mask, qpos, qvel, qpos[:, r._q].clone())
        # Some only notice the stairs now, and their head is on its way down.
        late = mask & ~high & ~self._flat & (torch.rand(n, device=device) < 0.5)
        r.qpos[:, r.head_q] = torch.where(late[:, None], r.head_start, r.qpos[:, r.head_q])
        self._own = torch.where(rows, self._wishes(), self._own)
        for values in (self._last, self._before, self._fed, self._air):
            values.masked_fill_(rows, 0.0)
        self.episode_length_buf.masked_fill_(mask, 0)

    def _wishes(self) -> torch.Tensor:
        """Speed ahead and to the left, and turning left. On stairs, turning follows the way."""
        n, device = self.num_envs, self.device
        ahead = 0.3 + 0.2 * torch.rand(n, device=device)
        some = torch.rand(n, 3, device=device)
        wish = torch.zeros(n, 3, device=device)
        wish[:, 0] = torch.where(self._flat, 0.8 * some[:, 0] - 0.3, ahead)
        wish[:, 1] = torch.where(self._flat & (some[:, 2] > 0.6), some[:, 1] - 0.5, 0.0)
        wish[:, 2] = torch.where(self._flat & (some[:, 2] < 0.5), 3 * some[:, 1] - 1.5, 0.0)
        still = torch.rand(n, device=device) < 0.1
        return torch.where((still & self._flat)[:, None], 0.0, wish)

    def _heading(self) -> torch.Tensor:
        """Turned to the left from the way of the stairs."""
        turn = rotation(self.robots.qpos[:, 3:7])
        return torch.atan2(-turn[:, 0, 1], turn[:, 1, 1])

    def _aim(self) -> None:
        # Back to the middle of the stairs.
        wanted = self.robots.qpos[:, 0].clamp(-0.4, 0.4)
        follow = (1.5 * (wanted - self._heading())).clamp(-0.75, 0.75)
        self._wish = self._own.clone()
        self._wish[:, 2] = torch.where(self._flat, self._own[:, 2], follow)

    def senses(self, noise: float) -> torch.Tensor:
        """The wish, and what the robot measures of itself."""
        r = self.robots

        def rough(values: torch.Tensor, size: float) -> torch.Tensor:
            return values + noise * size * torch.randn_like(values)

        seen = [
            self._wish,
            rough(r.gyro, 0.05),
            -rough(r.up, 0.02),
            rough(r.angles, 0.01) - r.start,
            rough(r.speeds, 0.2),
            self._last,
        ]
        return torch.cat(seen, 1)

    def _truth(self) -> tuple[torch.Tensor, ...]:
        return truth(self.robots, lambda points: self.ground(points[..., 1]))

    def get_observations(self) -> TensorDict:
        r = self.robots
        self._aim()
        self.seen = self.senses(self.noise)
        fed = torch.cat([self.seen[:, : -self.num_actions], self._fed], 1)
        self._base = self.walking(fed)
        mine = teacher_row(r, self.seen, self.stand_m, lambda p: self.ground(p[..., 1]))
        groups = {"policy": mine, "critic": torch.cat([mine, 0.1 * r.torques], 1)}
        return TensorDict(groups, batch_size=self.num_envs, device=self.device)

    def total(self, correction: torch.Tensor) -> torch.Tensor:
        """The whole action that goes with the last observations."""
        self._raw = self._base + correction
        return self._raw.clamp(-MOST, MOST)

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        return self.act(self.total(actions), actions)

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
        # Also when a student moves the robot: with any other number back, the teacher falls.
        self._fed = torch.where(self._raw.abs() >= MOST, self._raw, whole)

        over = self.success()
        late = self.episode_length_buf >= self.max_episode_length
        failed = (fell | late) & ~over & ~self._flat
        done = fell | late | over
        self.level.update(done, over, ~self._flat)
        for name, ones in (("up", ~self._down & ~self._flat), ("down", self._down)):
            log[f"/rise cm {name}"] = 100 * self.rise[ones].mean()
            ended = ((over | failed) & ones).sum()
            if ended:
                log[f"/over {name}"] = (over & ones).sum() / ended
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
        r = self.robots
        here = self.ground(r.qpos[:, 1:2])[:, 0]
        # Its trunk may be over the next step while it still stands on the last one.
        low = self.checks.fallen_m - 0.6 * here.gt(0) * self.rise
        return fallen(r, self.checks, here, low)

    def success(self) -> torch.Tensor:
        """Over the stairs."""
        return ~self._flat & (self.robots.qpos[:, 1] > self._ends[:, -1] + 0.4)

    def probes(self) -> dict[str, preflight.Probe]:
        r = self.robots

        def at_the_edge() -> None:
            # A foot's middle a little before the first step, its toe over it.
            long = float(r.host.geom_size[r.feet[0].item()].max())
            foot = r.geom_pos[:, r.feet[0], 1]
            r.qpos[:, 1] += self._ends[:, 0] - foot - 0.3 * long
            r.forward()

        def landing() -> None:
            self._air.fill_(0.4)

        def over() -> None:
            r.qpos[:, 1] = self._ends[:, -1] + 0.5
            r.forward()

        return preflight.walking(self) | {
            "progress": lambda: preflight.ahead(r, 0.4),
            "turning": preflight.as_is,
            "strides": landing,
            "hanging": at_the_edge,
            preflight.SUCCESS: over,
        }

    def _judge(
        self, whole: torch.Tensor, correction: torch.Tensor, fallen: torch.Tensor
    ) -> tuple[torch.Tensor, dict]:
        r = self.robots
        forward, _, over, place = self._truth()
        left = torch.stack([-forward[:, 1], forward[:, 0]], 1)
        going = torch.stack([(r.qvel[:, :2] * v).sum(1) for v in (forward, left)], 1)
        off = (going - self._wish[:, :2]).square().sum(1)
        progress = (going[:, 0] / self._wish[:, 0].clamp(min=0.1)).clamp(-1, 1)
        spin = (r.gyro[:, 2] - self._wish[:, 2]).square()

        # A foot that hangs over an edge slips: compare the ground below its toe and heel.
        turn = r.geom_rotation(r.feet)
        long = r.host.geom_size[r.feet[0].item()].max()
        axis = int(r.host.geom_size[r.feet[0].item()].argmax())
        reach = 0.8 * float(long) * turn[..., 1, axis]
        along = r.geom_pos[:, r.feet, 1]
        toe, heel = self.ground(along + reach), self.ground(along - reach)
        down = over < 0.045
        hanging = (down * ((toe - heel).abs() > 0.01)).float().sum(1)
        landed = down & (self._air > 0)
        moving = self._wish.abs().sum(1) > 0.1
        strides = (landed * (self._air - 0.25).clamp(max=0.15)).sum(1) * moving
        self._air = torch.where(down, 0.0, self._air + 1 / DECISION_HZ)
        beyond = (r.low + 0.02 - r.angles).clamp(0) + (r.angles - r.high + 0.02).clamp(0)
        apart = (place[:, 0] - place[:, 1]).norm(dim=1)
        arms = torch.tensor([j["name"] in r.roles.arm_joints for j in r.joints], device=r.device)
        w = self.weights
        parts = {
            "speed": w["speed"] * torch.exp(-off / 0.04),
            "progress": w["progress"] * progress * ~self._flat,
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


def mirrored_senses(env: Any, values: torch.Tensor) -> torch.Tensor:
    r, joints = env.robots, env.num_actions
    wish, gyro, down, *rest = values.split([3, 3, 3, joints, joints, joints], -1)
    signs = torch.tensor([[1.0, -1, -1], [-1.0, 1, -1], [1.0, -1, 1]], device=env.device)
    rest = [v[..., r.mirror] * r.mirror_sign for v in rest]
    return torch.cat([wish * signs[0], gyro * signs[1], down * signs[2], *rest], -1)


def mirrored(
    env: Stairs, obs: TensorDict | None, actions: torch.Tensor | None
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """Everything again as seen in a mirror."""
    r, joints = env.robots, env.num_actions

    def swap(values: torch.Tensor) -> torch.Tensor:
        return values[..., r.mirror] * r.mirror_sign

    if obs is not None:
        width, (rows, columns) = 9 + 3 * joints, (len(AHEAD_M), len(LEFT_M))

        def whole(values: torch.Tensor) -> torch.Tensor:
            sizes = [width, rows * columns, 3, 2, 6, values.shape[1] - width - rows * columns - 11]
            own, scan, speed, over, feet, torques = values.split(sizes, 1)
            scan = scan.unflatten(1, (rows, columns)).flip(-1).flatten(1)
            speed = speed * torch.tensor([1.0, -1, 1], device=env.device)
            across = torch.tensor([-1.0, 1, 1], device=env.device)
            feet = (feet.reshape(-1, 2, 3).flip(1) * across).flatten(1)
            torques = swap(torques) if torques.shape[1] else torques
            return torch.cat(
                [mirrored_senses(env, own), scan, speed, over.flip(1), feet, torques], 1
            )

        both = {name: whole(obs[name]) for name in ("policy", "critic")}
        obs = TensorDict.cat([obs, TensorDict(both, obs.batch_size).to(obs.device)], 0)
    if actions is not None:
        actions = torch.cat([actions, swap(actions)], 0)
    return obs, actions
