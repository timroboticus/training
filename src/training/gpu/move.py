"""Any robot with joints learns to go where it is told: ahead, aside and turning, on legs or on
wheels. It starts from a simple way that its builder knows, a walk to a beat or wheels that roll as
the order says, and learns what to change about it. An untrained network goes the simple way.

The robot's file has what `Duck` and `Legs` get from `practice()`, `mjcf` and `joints`, and:

- of each joint `by_speed` (a wheel), `limits_rad`, `fastest_rad_s`, `hurry_rad_s2`, `free_rad_s`,
  and `moves`: whether the network moves it. The others go anywhere, as whoever drives it likes.
- `walk`: the simple way. `strides` swing a joint with the beat, `wheels` roll.
- `fastest`: orders go up to this.

The program that runs the network on the robot has to do the same as `Movers` with its answers."""

import math
from typing import Any

import mujoco as mj
import numpy as np
import torch
from tensordict import TensorDict

from training.gpu import physics, preflight
from training.gpu.batch import Batch, remembered
from training.gpu.checks import Checks, fallen, weights
from training.gpu.curriculum import Level, Pace
from training.gpu.layout import Mirror, Observed, Row, negated, same, signs
from training.gpu.layout import mirrored as mirrored
from training.gpu.robots import ahead_left_up, host_model, rotation
from training.gpu.spread import Spread, apply

FOLLOWS_HZ = 120
"""How often the program brings the drives nearer to what was decided."""
FOLLOWS = 3
"""So often in each decision."""
KINDS = (
    (0.3, (1.0, 0.0, 0.0)),
    (0.45, (0.0, 0.0, 1.0)),
    (0.55, (0.0, 1.0, 0.0)),
    (0.65, (0.0, 0.0, 0.0)),
    (0.85, (1.0, 0.0, 1.0)),
    (1.0, (1.0, 1.0, 1.0)),
)
"""Which of ahead, aside and turning an order asks for, and up to which share of all orders."""
SUBSTEPS = 2
DECISION_HZ = FOLLOWS_HZ // FOLLOWS
FRAMES = 3
CHANGES_RAD, CHANGES_SPEED, MOST = 0.4, 0.2, 4.0
"""What an answer of 1 changes: an angle, or the share of a wheel's most speed. And the most."""
LEAST_MPS = 0.15
CHANGES_BEAT, BEATS = 0.25, (0.4, 1.8)
"""The last answer of a robot that steps makes its beat quicker or slower."""
KEEN, OTHERS_KEEN = 50.0, 25.0
"""How much of what is left a joint wants to go in a second."""

SPREAD = Spread(
    mass=(0.93, 1.07), trunk_off_m=0.01, armature=(0.8, 1.3), joint_friction=(0.5, 1.6),
    stiffness=(0.8, 1.15), volts=(0.85, 1.05), slope_rad=0.03, zero_off_rad=0.01, tilt_off=0.01,
    delay_steps=1,
)  # fmt: skip
FRICTION = (0.65, 1.1)
"""Factor on what each shape has."""


class Movers(Batch):
    def __init__(
        self,
        robot: dict[str, Any],
        count: int,
        spread: Spread | None = None,
        contacts: int = 32,
        device: str | None = None,
    ) -> None:
        self.count, self.spread, self.joints = count, spread, robot["joints"]
        joints = self.joints
        limits = [j["torque_limit_nm"] for j in joints]
        self.host = host_model(robot["mjcf"], joints, limits)
        self.host.opt.timestep = 1 / (FOLLOWS_HZ * SUBSTEPS)
        for i, joint in enumerate(joints):
            if joint["by_speed"]:
                # What its stiffness adds is worked out in `step`.
                gain = joint["damping_nm_s_per_rad"]
                self.host.actuator_gainprm[i, 0] = gain
                self.host.actuator_biasprm[i, 1:3] = 0, -gain
        lost = [j["torque_limit_nm"] / j["free_rad_s"] for j in joints]
        self.physics = p = physics.make(
            self.host, count, SUBSTEPS, device=device, contacts=contacts,
            constraints=self.host.nv + 20 + 4 * contacts, servo=physics.Servo(limits, lost, limits),
        )  # fmt: skip
        self.physics.volts.fill_(1.0)
        self.device = d = p.device

        def ids(values: Any) -> torch.Tensor:
            return torch.tensor(np.array(values, np.int64), device=d)

        def numbers(values: Any) -> torch.Tensor:
            return torch.tensor(np.array(values, np.float32), device=d)

        names = [j["name"] for j in joints]
        self._q = ids([self.host.joint(n).qposadr[0] for n in names])
        self._v = ids([self.host.joint(n).dofadr[0] for n in names])
        self.start = numbers([j["start_rad"] for j in joints])
        ends = [j["limits_rad"] or (-1e6, 1e6) for j in joints]
        self.low, self.high = numbers(ends).T
        self.limits = numbers(limits)
        self.fastest = numbers([j["fastest_rad_s"] for j in joints])
        self.hurry = numbers([j["hurry_rad_s2"] for j in joints])
        self.by_speed = torch.tensor([j["by_speed"] for j in joints], device=d)
        moves = [bool(j["moves"]) for j in joints]
        self.moved = ids(np.flatnonzero(moves))
        self.others = ids(np.flatnonzero(~np.array(moves)))
        self.keen = numbers([KEEN if m else OTHERS_KEEN for m in moves])
        self.stand_m = float(self.host.qpos0[2])
        self.at_rest = torch.where(self.by_speed, 0.0, self.start)

        self.qpos, self.qvel, self.target = p.state("qpos"), p.state("qvel"), p.target
        self.target.copy_(self.at_rest.expand_as(self.target))
        self.wanted = self.target.clone()
        """What was decided. The drives' targets follow."""
        self._told, self._told_speed = self.target.clone(), torch.zeros_like(self.target)
        self._lag = torch.zeros_like(self.target)
        """How far a wheel is behind where it would be without a load."""
        stiffness = numbers([j["stiffness_nm_per_rad"] for j in joints])
        damping = numbers([j["damping_nm_s_per_rad"] for j in joints]).clamp(min=1e-6)
        self._most_lag, self._makes_up = self.limits / stiffness, stiffness / damping
        self._gravity = p.own("opt.gravity")
        self.zero_off = torch.zeros(count, len(joints), device=d)
        self.tilt_off = torch.zeros(count, 3, device=d)
        self.friction = torch.ones(count, 1, device=d)
        if spread:
            drawn = apply(spread, p, robot, names)
            if drawn.zero_off is not None and drawn.tilt_off is not None:
                self.zero_off, self.tilt_off = drawn.zero_off, drawn.tilt_off
            low, high = FRICTION
            self.friction = low + (high - low) * torch.rand(count, 1, device=d)
            p.own("geom_friction")[..., 0] *= self.friction
            # A stronger wheel doesn't turn faster.
            rolls = [i for i, j in enumerate(joints) if j["by_speed"]]
            if rolls:
                p.own("actuator_biasprm")[:, rolls, 2] = -p.own("actuator_gainprm")[:, rolls, 0]

    def step(self) -> None:
        step_s = 1 / FOLLOWS_HZ
        for _ in range(FOLLOWS):
            left = self.wanted - self._told
            hurry = self.hurry * step_s
            rolls = self._told + left.clamp(-hurry, hurry)
            more = self.keen * self.fastest * step_s
            wanted = (left * self.keen).clamp(-self.fastest, self.fastest)
            speed = self._told_speed + (wanted - self._told_speed).clamp(-more, more)
            self._told_speed = torch.where(self.by_speed, 0.0, speed)
            self._told = torch.where(self.by_speed, rolls, self._told + speed * step_s)
            lag = self._lag + (self._told - self.speeds) * step_s
            self._lag = lag.clamp(-self._most_lag, self._most_lag)
            off = torch.where(self.by_speed, self._makes_up * self._lag, self.zero_off)
            self.target.copy_(self._told + off)
            super().step()

    def restart(self, mask: torch.Tensor, qpos: torch.Tensor, qvel: torch.Tensor) -> None:
        rest = torch.where(self.by_speed, 0.0, qpos[:, self._q])
        rows = mask[:, None]
        self._told = torch.where(rows, rest, self._told)
        self._told_speed = torch.where(rows, 0.0, self._told_speed)
        self._lag = torch.where(rows, 0.0, self._lag)
        self.wanted = torch.where(rows, rest, self.wanted)
        self.place(mask, qpos, qvel, rest)

    @property
    def turn(self) -> torch.Tensor:
        return rotation(self.qpos[:, 3:7])

    @property
    def up(self) -> torch.Tensor:
        up = -torch.nn.functional.normalize(self._gravity, dim=1)
        return ahead_left_up((up[:, None] @ self.turn)[:, 0])


class Simple:
    """The way that it goes without a network: `Walk` and `BuiltRobot::drive` in the game."""

    def __init__(self, robot: dict[str, Any], r: Movers) -> None:
        self.r, walk = r, robot["walk"]
        d = r.device
        self.beats_per_s = walk["beats_per_s"]
        self.goes = max(walk["goes_mps"], LEAST_MPS)
        self.turns = walk["turns_rad_s"]
        strides, wheels = walk["strides"], walk["wheels"]

        def column(rows: list[dict[str, Any]], name: str) -> torch.Tensor:
            values = np.array([row[name] for row in rows], np.float32)
            return torch.tensor(values, device=d)

        self.at = torch.tensor([s["joint"] for s in strides], device=d, dtype=torch.long)
        self.middle, self.strides, self.lifts, self.before, self.side = (
            column(strides, n) for n in ("middle", "strides", "lifts", "ahead", "side")
        )
        self.wheels = torch.tensor([w["joint"] for w in wheels], device=d, dtype=torch.long)
        self.wheel_at = column(wheels, "at").reshape(-1, 2)
        self.rolls = column(wheels, "rolls_m").reshape(-1, 2)
        self.beat, self.ahead, self.turn = torch.zeros(3, r.count, device=d)

    def restart(self, mask: torch.Tensor) -> None:
        # Anywhere in its beat: the robot in the game never begins, it only goes on.
        self.beat = torch.where(mask, torch.rand_like(self.beat), self.beat)
        self.ahead, self.turn = (torch.where(mask, 0.0, v) for v in (self.ahead, self.turn))

    def hand(self) -> torch.Tensor:
        much = torch.maximum(self.ahead.abs(), self.turn.abs())[:, None]
        angle = 2 * math.pi * self.beat
        return much * torch.stack([torch.sin(angle), torch.cos(angle)], 1)

    def step(self, wish: torch.Tensor, quicker: torch.Tensor | float) -> torch.Tensor:
        """What every joint should do now, after one decision more."""
        goes, turns = wish[:, 0] / self.goes, wish[:, 2] / self.turns
        dt = 1 / DECISION_HZ
        for name, to in (("ahead", goes), ("turn", turns)):
            now = getattr(self, name)
            setattr(self, name, now + (to.clamp(-1, 1) - now).clamp(-3 * dt, 3 * dt))
        self.beat = (self.beat + self.beats_per_s * quicker * dt) % 1.0
        out = self.r.at_rest.expand(self.r.count, -1).clone()
        if len(self.at):
            much = torch.maximum(self.ahead.abs(), self.turn.abs())[:, None]
            ahead = (self.ahead[:, None] + self.turn[:, None] * self.side).clamp(-1, 1)
            beat = 2 * math.pi * (self.beat[:, None] + self.before)
            out[:, self.at] = (
                self.middle
                + self.strides * ahead * torch.sin(beat)
                + self.lifts * much * torch.cos(beat)
            )
        if len(self.wheels):
            # Turning left moves what is at the right ahead.
            there = torch.stack([-wish[:, 1], wish[:, 0]], 1)[:, None] + wish[:, None, 2:] * (
                torch.stack([-self.wheel_at[:, 1], self.wheel_at[:, 0]], 1)
            )
            speed = (there * self.rolls).sum(-1) / self.rolls.square().sum(-1).clamp(min=1e-6)
            most = self.r.fastest[self.wheels]
            out[:, self.wheels] = speed.clamp(-most, most)
        return out


def twins(host: mj.MjModel, names: list[str]) -> tuple[list[int], list[float]] | None:
    """For each joint, the one on the other side and the sign that its angle has there, or None for
    a robot whose sides differ."""
    data = mj.MjData(host)
    mj.mj_forward(host, data)
    middle = data.qpos[0]
    across = np.array([-1.0, 1, 1])

    def there(at: np.ndarray) -> np.ndarray:
        return (at - [middle, 0, 0]) * across + [middle, 0, 0]

    for g in range(host.ngeom):
        if host.geom_bodyid[g] == 0:
            continue
        near = np.abs(data.geom_xpos - there(data.geom_xpos[g])).max(1) < 2e-3
        alike = np.abs(host.geom_size - host.geom_size[g]).max(1) < 1e-4
        if not (near & alike).any():
            return None
    ids = [host.joint(n).id for n in names]
    at, axes = data.xanchor[ids], data.xaxis[ids]
    other, sign = [], []
    for i in range(len(ids)):
        # A turn seen in a mirror across x keeps its x part and reverses the rest.
        along = (axes * (axes[i] * [1, -1, -1])).sum(1)
        found = (np.abs(at - there(at[i])).max(1) < 2e-3) & (np.abs(along) > 0.999)
        if not found.any():
            return None
        other.append(int(np.flatnonzero(found)[0]))
        sign.append(float(np.sign(along[other[-1]])))
    return other, sign


def mean_of(values: torch.Tensor, some: torch.Tensor, before: torch.Tensor) -> torch.Tensor:
    """Or `before` if there are none, without asking the card, which would have to finish first."""
    count = some.sum()
    mean = torch.where(some, values, 0.0).sum() / count.clamp(min=1)
    return torch.where(count > 0, mean, before)


class Move:
    """An environment for rsl-rl: orders that change, shoves, and robots that differ."""

    CHECKS = Checks(fallen_up=0.5, fallen_share=0.35)
    REWARD = {
        "alive": 0.5, "speed": 1.5, "turning": 1.0, "upright": -3.0, "wobble": -0.05,
        "bounces": -0.5, "still": -0.5, "jerk": -0.02, "smooth": -0.01, "change": -0.01,
        "effort": -0.1, "limits": -1.0,
    }  # fmt: skip
    PACE = Pace(start=(0.2, 0.6), up=0.1, down=0.05, resumed=(0.3, 1.0))
    """Faster orders and harder shoves as it follows them well."""

    def __init__(
        self,
        robot: dict[str, Any],
        num_envs: int,
        episode_s: float = 12.0,
        spread: bool = True,
        seed: int = 0,
        device: str | None = None,
        checks: dict[str, Any] | None = None,
        reward: dict[str, float] | None = None,
        curriculum: dict[str, Any] | None = None,
    ) -> None:
        torch.manual_seed(seed)
        self.checks = self.CHECKS.changed(checks)
        self.weights = weights(self.REWARD, reward)
        self.robots = r = Movers(robot, num_envs, SPREAD if spread else None, device=device)
        self.simple = Simple(robot, r)
        self.device = d = r.device
        every, own = len(r.joints), len(r.moved)
        self._steps = len(self.simple.at) > 0
        answers = own + self._steps
        self.num_envs, self.num_actions, self.cfg = num_envs, answers, {}
        mirror = self._mirrors()
        self.symmetric = mirror is not None
        each, moved, answered, rhythm = mirror or (same, same, same, same)
        row = Row(
            ("wish", 3, signs(d, 1, -1, -1)),
            ("gyro", 3, signs(d, -1, 1, -1)),
            ("up", 3, signs(d, 1, -1, 1)),
            ("rhythm", 2, rhythm),
            ("angles", every, each),
            ("speeds", every, each),
            ("simply", own, moved),
            ("last", answers, answered),
        )
        critic = row + Row(
            ("speed", 3, signs(d, 1, -1, -1)),
            ("going", 3, signs(d, 1, -1, -1)),
            ("torques", every, each),
            ("height and friction", 2, same),
        )
        self.observed = Observed(Row(row.times(FRAMES)), critic, answered)
        self.max_episode_length = int(episode_s * DECISION_HZ)
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=d)
        self.noise = 1.0 if spread else 0.0
        self.fastest = torch.tensor(robot["fastest"], device=d)
        self._scale = self.fastest.clamp(min=0.1)
        # As shares of what it can at most, aside as ahead.
        self._by = self.fastest[[0, 0, 2]]
        self._stand = torch.tensor(r.host.qpos0, device=d, dtype=torch.float32)
        self._stand[:7] = torch.tensor([0, 0, r.stand_m + 0.002, 0, 0, 0, 0], device=d)
        self._kinds = torch.tensor([it[1] for it in KINDS], device=d)
        self._until = torch.tensor([it[0] for it in KINDS[:-1]], device=d)
        self._seen_fast, self._seen_off = torch.zeros(2, device=d)
        self._thrift = torch.where(r.by_speed, 0.2, 1.0)
        self._changes = torch.where(r.by_speed, CHANGES_SPEED * r.fastest, CHANGES_RAD)[r.moved]
        self._low = torch.where(r.by_speed, -r.fastest, r.low)[r.moved]
        self._high = torch.where(r.by_speed, r.fastest, r.high)[r.moved]
        self._turns = [r.fastest[r.moved], r.start[r.moved], r.by_speed[r.moved]]

        def per_env(*shape: int) -> torch.Tensor:
            return torch.zeros(num_envs, *shape, device=d)

        self._last, self._before = per_env(answers), per_env(answers)
        self._wish, self._going, self._off = per_env(3), per_env(3), per_env()
        self.level = Level(num_envs, d, self.PACE.changed(curriculum))
        self._restart(torch.ones(num_envs, dtype=torch.bool, device=d))
        r.forward()
        self._frames = self._row()[:, None].repeat(1, FRAMES, 1)

    def _mirrors(self) -> tuple[Mirror, Mirror, Mirror, Mirror] | None:
        """How all joints, those that move here, the answers and the rhythm look in a mirror."""
        r, s = self.robots, self.simple
        found = twins(r.host, [j["name"] for j in r.joints])
        if not found:
            return None
        other, sign = found
        moved = r.moved.tolist()
        if any(other[i] not in moved for i in moved):
            return None
        turns = set()
        at = s.at.tolist()
        for i, joint in enumerate(at):
            if other[joint] not in at:
                return None
            off = float(s.before[i] - s.before[at.index(other[joint])]) % 1.0
            turns.add(round(2 * off) % 2 if abs(off * 2 - round(2 * off)) < 0.02 else 9)
        if len(turns) > 1 or 9 in turns:
            return None

        def swapped(places: list[int], signs: list[float]) -> Mirror:
            which = torch.tensor(places, device=r.device)
            factors = torch.tensor(signs, device=r.device)
            return lambda v: v[..., which] * factors

        # Of the wheels only the speeds are seen, which have the same signs as angles.
        each = swapped(other, sign)
        own = swapped([moved.index(other[i]) for i in moved], [sign[i] for i in moved])
        beat = [len(moved)] if self._steps else []
        places = [moved.index(other[i]) for i in moved] + beat
        answers = swapped(places, [sign[i] for i in moved] + [1.0] * len(beat))
        return each, own, answers, negated if turns == {1} else same

    def _restart(self, mask: torch.Tensor, change: torch.Tensor | None = None) -> None:
        """Those in `change` only get another order."""
        r, n = self.robots, self.num_envs
        heading = 2 * math.pi * torch.rand(n, device=self.device)
        qpos = self._stand.repeat(n, 1)
        qpos[:, 3], qpos[:, 6] = torch.cos(heading / 2), torch.sin(heading / 2)
        angles = r.start + 0.05 * self.noise * torch.randn(n, len(r.start), device=self.device)
        qpos[:, r._q] = torch.minimum(torch.maximum(angles, r.low), r.high)
        r.restart(mask, qpos, 0.1 * self.noise * torch.randn_like(r.qvel))
        self.simple.restart(mask)
        for values in (self._last, self._before, self._going, self._off):
            values.masked_fill_(mask.reshape(-1, *[1] * (values.dim() - 1)), 0.0)
        ordered = mask if change is None else mask | change
        self._wish = torch.where(ordered[:, None], self._wishes(), self._wish)
        self.episode_length_buf.masked_fill_(mask, 0)

    def _wishes(self) -> torch.Tensor:
        n, device = self.num_envs, self.device
        u = 2 * torch.rand(n, 3, device=device) - 1
        kind = torch.rand(n, device=device)
        keep = self._kinds[torch.bucketize(kind, self._until, right=True)]
        # Ahead is asked for most, and going as fast as it can.
        u[:, 0] = torch.where(u[:, 0] < -0.4, (u[:, 0] + 0.4) / 0.6, (u[:, 0] + 0.4) / 1.4)
        fast = torch.rand(n, 3, device=device) < 0.25
        u = torch.where(fast, u.sign(), u)
        share = 0.4 + 0.6 * self.level.values
        return u * keep * self.fastest * share[:, None]

    def _row(self) -> torch.Tensor:
        """What it remembers of each moment. Its simple way goes on by one decision."""
        r = self.robots
        quicker = 1 + CHANGES_BEAT * self._last[:, -1] if self._steps else 1.0
        if isinstance(quicker, torch.Tensor):
            quicker = quicker.clamp(*BEATS)
        self._simply = self.simple.step(self._wish, quicker)[:, r.moved]
        fastest, start, by_speed = self._turns
        simply = torch.where(by_speed, self._simply / fastest, self._simply - start)

        def rough(values: torch.Tensor, size: float) -> torch.Tensor:
            return values + self.noise * size * torch.randn_like(values)

        angles = rough(r.angles - r.zero_off, 0.005) - r.start
        angles = (angles + math.pi) % (2 * math.pi) - math.pi
        return torch.cat(
            [
                self._wish / self._scale,
                rough(r.gyro, 0.05),
                rough(r.up + r.tilt_off, 0.01),
                self.simple.hand(),
                torch.where(r.by_speed, 0.0, angles),
                0.1 * rough(r.speeds, 0.2),
                simply,
                self._last,
            ],
            1,
        )

    def _speed(self) -> torch.Tensor:
        """Ahead and to the left over the floor, and turning left."""
        r = self.robots
        front = torch.nn.functional.normalize(r.turn[:, :2, 1], dim=1)
        left = torch.stack([-front[:, 1], front[:, 0]], 1)
        speed = [(r.qvel[:, :2] * v).sum(1) for v in (front, left)]
        return torch.stack([*speed, r.gyro[:, 2]], 1)

    def get_observations(self) -> TensorDict:
        r = self.robots
        truth = [
            self._frames[:, -1],
            self._speed(),
            self._going,
            r.torques / r.limits,
            r.qpos[:, 2:3] - r.stand_m,
            r.friction,
        ]
        groups = {"policy": self._frames.flatten(1).clone(), "critic": torch.cat(truth, 1)}
        return TensorDict(groups, batch_size=self.num_envs, device=self.device)

    def _others(self) -> None:
        """Arms and heads go anywhere, now and then."""
        r = self.robots
        if not len(r.others) or not self.noise:
            return
        now = torch.rand(self.num_envs, len(r.others), device=self.device) < 0.4 / DECISION_HZ
        u = 2 * torch.rand_like(now, dtype=torch.float32) - 1
        low = torch.maximum(r.low, r.start - 1.5)[r.others]
        high = torch.minimum(r.high, r.start + 1.5)[r.others]
        to = r.start[r.others] + u.clamp(min=0) * (high - r.start[r.others])
        to = to + u.clamp(max=0) * (r.start[r.others] - low)
        r.wanted[:, r.others] = torch.where(now, to, r.wanted[:, r.others])

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        r = self.robots
        whole = actions.clamp(-MOST, MOST)
        target = self._simply + self._changes * whole[:, : len(r.moved)]
        r.wanted[:, r.moved] = torch.minimum(torch.maximum(target, self._low), self._high)
        self._others()
        r.step()
        r.forward()
        self.episode_length_buf += 1
        # It sways as it steps, so what counts is its speed over about one round of the rhythm.
        self._going += (self._speed() - self._going) * min(1, 3.0 / DECISION_HZ)

        fell = fallen(r, self.checks, stand_m=r.stand_m)
        rewards, off, log = self._judge(whole, fell)
        self._before, self._last = self._last, whole.clone()
        self._off += off / self.max_episode_length

        late = self.episode_length_buf >= self.max_episode_length
        done = fell | late
        self.level.update(done, late & self.success())
        log["/falls per minute"] = fell.float().mean() * 60 * DECISION_HZ
        log |= self.level.log()
        fast = self._wish[:, 0] > 0.6 * self.fastest[0]
        share = self._going[:, 0] / self._wish[:, 0].clamp(min=1e-6)
        self._seen_fast = mean_of(share, fast, self._seen_fast)
        self._seen_off = mean_of(self._off, late, self._seen_off)
        log |= {"/share of a fast wish": self._seen_fast, "/off from the wish": self._seen_off}
        self._restart(done, torch.rand(self.num_envs, device=r.device) < 0.25 / DECISION_HZ)
        if self.noise:
            shoved = torch.rand(self.num_envs, 1, device=r.device) < 0.2 / DECISION_HZ
            push = (0.1 + 0.6 * self.level.values[:, None]) * torch.randn_like(r.qvel[:, :2])
            r.qvel[:, :2] += shoved * push
        r.forward()
        self._frames = remembered(self._frames, self._row(), done)
        log = {name: value.detach() for name, value in log.items()}
        return self.get_observations(), rewards, done, {"time_outs": late & ~fell, "log": log}

    def success(self) -> torch.Tensor:
        """Standing, and near the wishes so far."""
        r = self.robots
        return ~fallen(r, self.checks, stand_m=r.stand_m) & (self._off < 0.35)

    def probes(self) -> dict[str, preflight.Probe]:
        r = self.robots
        low = torch.where(r.by_speed, 0.0, r.low.clamp(min=-3))

        def bouncing() -> None:
            r.qvel[:, 2] = 0.5

        def standing() -> torch.Tensor:
            self._wish[:] = 0
            return torch.ones(self.num_envs, self.num_actions, device=self.device)

        shaken = preflight.shaken(self)
        return {
            "alive": preflight.as_is,
            "speed": preflight.as_is,
            "turning": preflight.as_is,
            "upright": lambda: preflight.tilt(r),
            "wobble": lambda: preflight.spin(r),
            "bounces": bouncing,
            "still": standing,
            "jerk": shaken,
            "smooth": shaken,
            "change": shaken,
            "effort": shaken,
            "limits": lambda: preflight.at_limits(r, r._q, low),
            preflight.SUCCESS: preflight.as_is,
        }

    def _judge(
        self, whole: torch.Tensor, fell: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        r = self.robots
        by = self._by
        off = (self._going - self._wish) / by
        walks, spins = off[:, :2].norm(dim=1), off[:, 2].abs()
        stands = (self._wish.abs() < 0.05 * by).all(1)
        speeds = torch.where(r.by_speed, 0.3 * r.speeds, r.speeds)[:, r.moved]
        turning = ~r.by_speed[r.moved]
        angles = r.angles[:, r.moved]
        beyond = (self._low + 0.05 - angles).clamp(0) + (angles - self._high + 0.05).clamp(0)
        w = self.weights
        parts = {
            "alive": w["alive"] * torch.ones_like(walks),
            "speed": w["speed"] * (2 * torch.exp(-walks.square() / 0.04) - walks),
            "turning": w["turning"] * (1.5 * torch.exp(-spins.square() / 0.04) - 0.5 * spins),
            "upright": w["upright"] * (1 - r.up[:, 2]),
            "wobble": w["wobble"] * r.gyro[:, :2].square().sum(1),
            "bounces": w["bounces"] * r.qvel[:, 2].square(),
            "still": w["still"] * 0.1 * speeds.square().mean(1).clamp(max=20) * stands,
            "jerk": w["jerk"] * (whole - self._last).square().sum(1),
            "smooth": w["smooth"] * (whole - 2 * self._last + self._before).square().sum(1),
            "change": w["change"] * whole.square().sum(1),
            # Wheels that scrape sideways as a robot turns need all of their torque.
            "effort": w["effort"] * ((r.torques / r.limits).square() * self._thrift).sum(1),
            "limits": w["limits"] * (beyond * turning).sum(1),
        }
        total = sum(parts.values())
        assert isinstance(total, torch.Tensor)
        self.parts = parts
        log = {f"/reward {name}": value.nan_to_num().mean() for name, value in parts.items()}
        reward = torch.where(fell, -5.0, 0.05 * total).nan_to_num()
        return reward, (walks + 0.3 * spins).nan_to_num(), log
