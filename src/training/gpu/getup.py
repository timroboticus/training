"""Getting up from any fall, in the open or between things, until the robot stands as its walking
policy starts. It knows several ways, and is told which one to use."""

import json
import math
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np
import torch
from tensordict import TensorDict

from training.gpu import preflight
from training.gpu.checks import broken, weights
from training.gpu.curriculum import Draws, StartBank
from training.gpu.places import BOXES, PLACES, Things, around, drop, nothing
from training.gpu.robots import DECISION_HZ, Robots, body_joints, cast, rotation
from training.gpu.spread import ROBOTS

FRAMES = 5
ACTION_RAD = 0.5
HEAD_M = 0.28
"""Top of the trunk, above its origin."""
SIT_M = 0.1
"""Height of the trunk's origin when it sits."""
KINDS = ("back", "belly", "side", "tumble", "roll", "rise", "crouch", *PLACES[1:])
WAYS = ("open", "beside", "table", "steps")
"""Each is practised mostly where it belongs."""
WAY_OF = [0, 1, 1, 1, 2, 3]
"""For each of `PLACES`."""


def observe(robots: Robots, last: torch.Tensor, noise: float = 1.0) -> torch.Tensor:
    """What the real robot can measure. `walker.rs` in robots-gym builds the same row."""

    def rough(values: torch.Tensor, size: float) -> torch.Tensor:
        return values + noise * size * torch.randn_like(values)

    return torch.cat(
        [
            rough(robots.up, 0.02),
            rough(robots.gyro, 0.05) * 0.25,
            rough(robots.angles, 0.01) - robots.start,
            rough(robots.speeds, 0.2) * 0.05,
            last,
        ],
        1,
    )


Group = tuple[str, torch.Tensor, torch.Tensor, Things | None]
"""A kind of start, its poses and speeds, and what is around the robot."""


def starts(groups: list[Group], draws: Draws) -> StartBank:
    """Practice moves from standing towards lying as the robot learns: the groups are in order, and
    each place has its own. Crouches can be learned from the start."""
    device = groups[0][1].device

    def rows(group: Group) -> dict[str, torch.Tensor]:
        _, qpos, qvel, things = group
        things = things or nothing(len(qpos), device)
        return {"qpos": qpos, "qvel": qvel, **vars(things)}

    named = [(g[0], rows(g)) for g in groups]
    return StartBank(named, draws, hopes={"crouch": 0.5}, families=PLACES[1:])


def standing(robots: Robots) -> tuple[float, torch.Tensor]:
    """Height of the trunk's origin, and the direction of the feet that points up then."""
    r = robots
    data = mj.MjData(r.host)
    mj.mj_forward(r.host, data)
    feet = r.feet.cpu().numpy()
    up = torch.tensor(data.geom_xmat[feet].reshape(-1, 3, 3)[:, 2], device=r.device)
    data.qpos[r._q.cpu().numpy()] = r.start.cpu().numpy()
    mj.mj_forward(r.host, data)
    reach = (np.abs(data.geom_xmat[feet].reshape(-1, 3, 3)[:, 2]) * r.host.geom_size[feet]).sum(1)
    return float(data.qpos[2] - (data.geom_xpos[feet, 2] - reach).min()), up.float()


def lying(robots: Robots, on_back: bool) -> torch.Tensor:
    """Poses at rest after falling, in which the robot waits until it gets up."""
    r = robots
    qpos = torch.zeros_like(r.qpos)
    qpos[:, 2] = 0.2
    qpos[:, 3], qpos[:, 4] = 0.5**0.5, 0.5**0.5 * (1 if on_back else -1)
    qpos[:, r._q] = r.start
    qpos[:, r.head_q], qpos[:, r.hand_q] = r.head_start, r.hand_shut
    everyone = torch.ones(r.count, dtype=torch.bool, device=r.device)
    r.place(everyone, qpos, 0 * r.qvel, r.start.repeat(r.count, 1))
    for _ in range(40):
        r.step()
    return r.qpos.clone()


def feet_under(
    robots: Robots, foot_up: torch.Tensor, ground: torch.Tensor | float = 0.0
) -> torch.Tensor:
    """1 with both feet flat on the floor below the body."""
    r = robots
    flat = torch.einsum("nfij,fj->nfi", r.geom_rotation(r.feet), foot_up)[..., 2]
    foot = r.geom_pos[:, r.feet]
    flat = flat.clamp(0, 1).mean(1) * (foot[..., 2] - ground < 0.06).float().mean(1)
    away = (foot[..., :2].mean(1) - r.qpos[:, :2]).square().sum(1)
    return flat * torch.exp(-away / 0.12)


def balanced(robots: Robots, count: int = 2048) -> torch.Tensor:
    """Balanced poses on flat feet, from standing (the first) to a deep squat."""
    r, rng = robots, np.random.default_rng(0)
    data, start = mj.MjData(r.host), r.start.cpu().numpy()
    names = [j["name"] for j in r.joints]
    low, high = r.low.cpu().numpy(), r.high.cpu().numpy()
    foot = int(r.feet[0])
    mj.mj_forward(r.host, data)
    flat = data.geom_xmat[foot].reshape(3, 3).copy()
    size = r.host.geom_size[foot]
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * size
    poses = []
    while len(poses) < count:
        angles = start.copy()
        if poses:
            bend = rng.uniform(0, 1)
            # At the hip, the knee and the ankle.
            legs = (
                -0.2 - 1.6 * bend + rng.normal(0, 0.2),
                0.4 + 1.9 * bend,
                -0.3 - 0.45 * bend + rng.normal(0, 0.1),
            )
            for i, name in enumerate(names):
                if name in r.roles.arm_joints:
                    angles[i] = rng.uniform(low[i], high[i]) * rng.uniform()
                for at, angle in enumerate(legs):
                    if name in r.roles.bends(at):
                        angles[i] = angle
            angles = np.clip(angles, low, high)
        data.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
        data.qpos[r._q.cpu().numpy()] = angles
        data.qpos[r.head_q.cpu().numpy()] = r.head_start.cpu().numpy()
        data.qpos[r.hand_q.cpu().numpy()] = r.hand_shut.cpu().numpy()
        mj.mj_forward(r.host, data)
        # Turn the robot until its foot is flat.
        turn = flat @ data.geom_xmat[foot].reshape(3, 3).T
        middle = (data.geom_xpos[r.feet.cpu().numpy()] @ turn.T).mean(0)
        ahead = (turn @ data.subtree_com[1])[1] - middle[1]
        if poses and not -0.04 < ahead < 0.05:
            continue
        bottom = (corners @ flat.T)[:, 2].min() + middle[2]
        quat = np.empty(4)
        mj.mju_mat2Quat(quat, turn.flatten())
        pose = data.qpos.copy()
        pose[:7] = [0, 0, 0.002 - bottom, *quat]
        poses.append(pose)
    return torch.tensor(np.array(poses), device=r.device, dtype=torch.float32)


class GetUp:
    """An environment for rsl-rl."""

    REWARD = {
        "head": 0.3, "below": -2.0, "upright": 0.1, "under": 0.5, "hips": 1.5, "stance": 2.0,
        "calm": 1.0, "jerk": -0.002, "torque": -0.02, "speed": -0.0005, "limits": -0.5,
        "itself": -0.05, "hands": 0.0,
    }  # fmt: skip
    DRAWS = Draws()
    PREFLIGHT = {"bank": 256}
    """Fewer starts to begin from, for the few robots of the preflight."""

    def __init__(
        self,
        robot: dict[str, Any],
        num_envs: int,
        torque_limits_nm: dict[str, float],
        movements: str = "",
        episode_s: float = 8.0,
        spread: bool = True,
        seed: int = 0,
        hand_price: float = 0.0,
        bank: int = 8192,
        reward: dict[str, float] | None = None,
        curriculum: dict[str, Any] | None = None,
    ) -> None:
        """`hand_price` is the reward's weight for "hands", as a price; `bank` how many falls it
        begins from, and half as many between things."""
        torch.manual_seed(seed)
        self.weights = weights(self.REWARD | {"hands": -hand_price}, reward)
        self.bank = bank
        body = body_joints(robot)
        limits = [torque_limits_nm[j["motor"]] for j in body]
        spread_by = ROBOTS if spread else None
        self.robots = r = Robots(robot, num_envs, limits, spread_by, BOXES, contacts=60)
        self.num_envs, self.num_actions = num_envs, len(r.joints)
        self.device, self.cfg = r.device, {}
        self.max_episode_length = int(episode_s * DECISION_HZ)
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=r.device)
        self.noise = 1.0 if spread else 0.0
        self._last = torch.zeros(num_envs, self.num_actions, device=r.device)
        self._group = torch.zeros(num_envs, dtype=torch.long, device=r.device)
        self._still = torch.zeros(num_envs, device=r.device)
        self.things = nothing(num_envs, r.device)
        self.way = torch.zeros(num_envs, dtype=torch.long, device=r.device)
        sides = torch.tensor([-1.0, 0, 1], device=r.device)
        around_it = torch.cartesian_prod(sides, sides, sides)
        around_it = around_it[around_it.abs().sum(1) > 0]
        self._feelers = torch.nn.functional.normalize(around_it, dim=1)
        flipped = self._feelers * torch.tensor([-1.0, 1, 1], device=r.device)
        self.feeler_mirror = (flipped @ self._feelers.T).argmax(1)
        # Reaches a little past the joint's end, to push against it with full torque.
        reach = r.limits / r.stiffness
        self._low, self._high = r.low - reach, r.high + reach

        self.stand_m, self._foot_up = standing(r)
        crouches = balanced(r)
        rise, roll = [], []
        if movements:
            found = json.loads(Path(movements).read_text())
            assert found["joints"] == [j["name"] for j in r.joints]
            rise = self._along("rise", found["rise"], on_back=False)
            roll = self._along("roll", found["roll"], on_back=True)
        back, belly, side = self._fall()
        tumble = self._tumble(crouches)
        places = [g for p in ("wall", "corner", "steps", "gap", "table") for g in self._fall_at(p)]
        self._starts = starts(
            [*self._squats(crouches), *rise, belly, *roll, back, *tumble, side, *places],
            self.DRAWS.changed(curriculum),
        )
        self._restart(torch.ones(num_envs, dtype=torch.bool, device=r.device))
        self._frames = self._row()[:, None].repeat(1, FRAMES, 1)

    def _squats(self, crouches: torch.Tensor) -> list[Group]:
        ordered = crouches[crouches[:, 2].argsort(descending=True)]
        return [("crouch", part, 0 * part[:, 1:], None) for part in ordered.chunk(4)]

    def _fall(self) -> list[Group]:
        """Robots that were dropped and lie still."""
        r = self.robots
        poses, kinds = [], []
        for _ in range(max(1, math.ceil(self.bank / r.count))):
            n = r.count
            qpos = torch.zeros_like(r.qpos)
            qpos[:, 2] = 0.6
            quat = torch.randn(n, 4, device=r.device)
            qpos[:, 3:7] = quat / quat.norm(dim=1, keepdim=True)
            qpos[:, r.head_q], qpos[:, r.hand_q] = r.head_start, r.hand_shut
            span = r.high - r.low
            qpos[:, r._q] = r.low + span * torch.rand(n, self.num_actions, device=r.device)
            # It goes for its stance while it waits until it lies still.
            target = r.start.repeat(n, 1)
            r.place(torch.ones(n, dtype=torch.bool, device=r.device), qpos, 0 * r.qvel, target)
            for _ in range(3 * DECISION_HZ):
                r.step()
            poses.append(r.qpos.clone())
            ahead = r.up[:, 0]
            kind = torch.where(ahead > 0.6, 0, torch.where(ahead < -0.6, 1, 2))
            kinds.append(kind)
        qpos, kind = torch.cat(poses), torch.cat(kinds)
        fine = torch.isfinite(qpos).all(1) & (qpos[:, 2] < 0.6)
        groups = [(name, qpos[fine & (kind == i)]) for i, name in enumerate(KINDS[:3])]
        return [(name, poses, 0 * poses[:, 1:], None) for name, poses in groups]

    def _fall_at(self, place: str) -> list[Group]:
        """Robots that were dropped between things and lie still, the easiest first."""
        r = self.robots
        everyone = torch.ones(r.count, dtype=torch.bool, device=r.device)
        stand = r.qpos[0].clone()
        stand[r._q], stand[r.head_q] = r.start, r.head_start
        stand[r.hand_q] = r.hand_shut
        poses, things = [], []
        for _ in range(max(1, math.ceil(self.bank / 2 / r.count))):
            near, toss = around(place, r.count, r.device)
            r.furnish(everyone, near.at, near.quat, near.half)
            qpos = drop(toss, stand, r._q, r.low, r.high)
            r.place(everyone, qpos, 0 * r.qvel, r.start.repeat(r.count, 1))
            for _ in range(3 * DECISION_HZ):
                r.step()
            height = r.qpos[:, 2] - near.ground(r.qpos[:, None, :2])[:, 0]
            # Some end up on top of a thing instead, or were thrown out of one.
            fine = torch.isfinite(r.qpos).all(1) & (height > 0) & (height < 0.35)
            fine &= r.qpos[:, :2].norm(dim=1) < 0.8
            poses.append(r.qpos[fine].clone())
            things.append(near[fine])
        none = nothing(r.count, r.device)
        r.furnish(everyone, none.at, none.quat, none.half)
        joined = [
            torch.cat([getattr(t, k) for t in things]) for k in ("at", "quat", "half", "place")
        ]
        qpos = torch.cat(poses)
        near = Things(*joined)
        if place == "gap":
            height = 2 * near.half[:, 1, 2]
            hard = height.clamp(max=0.5) - 2 * (near.at[:, 1, 0] - near.half[:, 1, 0])
        elif place == "table":
            hard = near.below_table(qpos[:, None, :2])[:, 0] - 0.5 * near.at[:, 0, 2]
        else:
            return [(place, qpos, 0 * qpos[:, 1:], near)]
        return [(place, qpos[i], 0 * qpos[i, 1:], near[i]) for i in hard.argsort().chunk(8)]

    def _along(self, kind: str, movement: dict[str, Any], on_back: bool) -> list[Group]:
        """Moments of a movement that `search.py` found, the last ones first: from there the end is
        near, and each group leads to the one before it."""
        r, n = self.robots, self.num_envs
        everyone = torch.ones(n, dtype=torch.bool, device=r.device)
        r.place(everyone, lying(r, on_back), 0 * r.qvel, r.start.repeat(n, 1))
        knots = torch.tensor(movement["targets_rad"], device=r.device)
        knots = knots + 0.08 * torch.randn(n, *knots.shape, device=r.device)
        steps = int(movement["seconds"] * DECISION_HZ)
        groups = []
        for step, at in enumerate(np.linspace(0, knots.shape[1] - 1.001, steps)):
            part = at - int(at)
            r.target.copy_(knots[:, int(at)] * (1 - part) + knots[:, int(at) + 1] * part)
            r.step()
            if step % 5 == 4:
                fine = torch.isfinite(r.qpos).all(1) & torch.isfinite(r.qvel).all(1)
                groups.append((kind, r.qpos[fine].clone(), r.qvel[fine].clone(), None))
        return groups[::-1]

    def _tumble(self, crouches: torch.Tensor) -> list[Group]:
        """Moments of falling over from a crouch: every stage between squatting and lying."""
        r, n = self.robots, self.num_envs
        everyone = torch.ones(n, dtype=torch.bool, device=r.device)
        qpos = crouches[torch.randint(len(crouches), (n,), device=r.device)]
        qvel = torch.zeros_like(r.qvel)
        qvel[:, :2] = 0.5 * torch.randn(n, 2, device=r.device)
        qvel[:, 3:6] = 2.0 * torch.randn(n, 3, device=r.device)
        r.place(everyone, qpos, qvel, qpos[:, r._q].clone())
        groups = []
        for moment in range(2 * DECISION_HZ):
            r.step()
            if moment % 4 == 0:
                fine = torch.isfinite(r.qpos).all(1) & torch.isfinite(r.qvel).all(1)
                groups.append(("tumble", r.qpos[fine].clone(), r.qvel[fine].clone(), None))
        return groups

    def _restart(self, mask: torch.Tensor, only: str | None = None) -> None:
        """`only` names the group to start from, if not any."""
        r, n = self.robots, self.num_envs
        group, rows = self._starts.draw(n, only)
        qpos, qvel = rows["qpos"], rows["qvel"]
        things = Things(rows["at"], rows["quat"], rows["half"], rows["place"])
        self.things.put(mask, things)
        r.furnish(mask, things.at, things.quat, things.half)
        own = torch.tensor(WAY_OF, device=r.device)[things.place]
        other = torch.randint(len(WAYS), (n,), device=r.device)
        way = torch.where(torch.rand(n, device=r.device) < 0.75, own, other)
        self.way = torch.where(mask, way, self.way)
        qvel = qvel + 0.05 * torch.randn_like(qvel)
        r.place(mask, qpos, qvel, qpos[:, r._q].clone())
        self._group = torch.where(mask, group, self._group)
        self._last.masked_fill_(mask[:, None], 0.0)
        self._still.masked_fill_(mask, 0.0)
        self.episode_length_buf.masked_fill_(mask, 0)

    def _row(self) -> torch.Tensor:
        return observe(self.robots, self._last, self.noise)

    def get_observations(self) -> TensorDict:
        r = self.robots
        feet = r.geom_pos[:, r.feet] - r.qpos[:, None, :3]
        height = r.qpos[:, 2:3] - self.things.ground(r.qpos[:, None, :2])
        truth = [height, r.qvel[:, :3], feet.flatten(1), r.torques * 0.1]
        way = torch.nn.functional.one_hot(self.way, len(WAYS)).float()
        row = observe(r, self._last, 0.0)
        left = (self.episode_length_buf / self.max_episode_length)[:, None]
        groups = {
            "policy": torch.cat([self._frames.flatten(1), way], 1),
            "critic": torch.cat([row, *truth, left, way, self._feel()], 1),
        }
        return TensorDict(groups, batch_size=self.num_envs, device=self.device)

    def _feel(self) -> torch.Tensor:
        """For the critic only: how near things are, in every direction of its trunk."""
        r = self.robots
        rays = self._feelers @ rotation(r.qpos[:, 3:7]).transpose(1, 2)
        boxes = r.geom_rotation(r.boxes)
        far = cast(r.qpos[:, :3], rays, r.geom_pos[:, r.boxes], boxes, r.box_half())
        return 1 - far.clamp(0, 1)

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        r = self.robots
        actions = actions.clamp(-6.0, 6.0)
        r.target.copy_((r.start + ACTION_RAD * actions).clamp(self._low, self._high))
        r.step()
        self.episode_length_buf += 1
        wrong = broken(r)
        rewards, log = self._judge(actions, wrong)
        self._last = actions.clone()
        late = self.episode_length_buf >= self.max_episode_length
        done = wrong | late
        self._starts.learn(self._group[late], self.success()[late].float())
        log |= self._starts.log("/up from ")
        self._restart(done)
        if self.noise:
            # A shove now and then.
            shoved = torch.rand(self.num_envs, 1, device=r.device) < 0.01
            r.qvel[:, :2] += shoved * 0.3 * torch.randn_like(r.qvel[:, :2])
        r.forward()
        row = self._row()
        frames = torch.cat([self._frames[:, 1:], row[:, None]], 1)
        self._frames = torch.where(done[:, None, None], row[:, None], frames)
        extras = {"time_outs": late & ~wrong, "log": log}
        return self.get_observations(), rewards, done, extras

    def success(self) -> torch.Tensor:
        """Has stood still for a second."""
        return self._still > 1.0

    def probes(self) -> dict[str, preflight.Probe]:
        r, every = self.robots, preflight.everyone(self)

        def crouching() -> None:
            self._restart(every, only="crouch")
            r.forward()

        def under_a_table() -> None:
            self._restart(every, only="table")
            r.forward()

        def stood() -> None:
            crouching()
            self._still.fill_(1.5)

        return preflight.walking(self) | {
            "head": crouching,
            "below": under_a_table,
            "upright": crouching,
            "under": crouching,
            "hips": crouching,
            "stance": crouching,
            "calm": crouching,
            # A robot without grippers can't pay for them, and the preflight says so.
            "hands": lambda: preflight.boxed(r, r.hand_geoms[0]) if len(r.hand_geoms) else None,
            preflight.SUCCESS: stood,
        }

    def _judge(self, actions: torch.Tensor, wrong: torch.Tensor) -> tuple[torch.Tensor, dict]:
        r = self.robots
        up = r.up[:, 2]
        feet = r.geom_pos[:, r.feet]
        ground = self.things.ground(torch.cat([r.qpos[:, None, :2], feet[..., :2]], 1))
        # On steps it stands as high as the lower of its feet.
        height = r.qpos[:, 2] - ground[:, 1:].amin(1)
        head = ((height + HEAD_M * up) / (self.stand_m + HEAD_M)).clamp(0, 1.02)
        off = (r.angles - r.start).square().mean(1)
        # Sitting up is easy and leads nowhere: what counts is feet under the body, then hips.
        under = feet_under(r, self._foot_up, ground[:, 1:])
        hips = ((height - SIT_M) / (self.stand_m - SIT_M)).clamp(0, 1.02)
        stance = hips.square() * under * torch.exp(-off / 0.1) * up.clamp(0, 1)
        calm = torch.exp(-(r.qvel[:, :6].square().sum(1) + 0.05 * r.speeds.square().sum(1)))

        beyond = (r.low + 0.02 - r.angles).clamp(0) + (r.angles - r.high + 0.02).clamp(0)
        w = self.weights
        parts = {
            "head": w["head"] * head,
            "below": w["below"] * self.things.below_table(r.qpos[:, None, :2])[:, 0],
            "upright": w["upright"] * up,
            "under": w["under"] * under,
            "hips": w["hips"] * hips * (0.2 + 0.8 * under),
            "stance": w["stance"] * stance,
            "calm": w["calm"] * stance * calm,
            "jerk": w["jerk"] * (actions - self._last).square().sum(1),
            "torque": w["torque"] * (r.torques / r.limits).square().sum(1),
            "speed": w["speed"] * r.speeds.square().sum(1),
            "limits": w["limits"] * beyond.sum(1),
            "itself": w["itself"] * r.touches(boxes=False).clamp(max=5),
            # Landing on the grippers breaks their jaws.
            "hands": w["hands"] * r.hand_touches().clamp(max=5),
        }
        total = sum(parts.values())
        assert isinstance(total, torch.Tensor)
        standing = (up > 0.95) & (height > 0.9 * self.stand_m) & (off < 0.04)
        self._still = torch.where(standing, self._still + 1 / DECISION_HZ, 0.0)
        self.parts = parts
        log = {f"/reward {name}": value.nan_to_num().mean() for name, value in parts.items()}
        return torch.where(wrong, -10.0, 0.1 * total).nan_to_num(), log


def mirrored(
    env: GetUp, obs: TensorDict | None, actions: torch.Tensor | None
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """Everything again as seen in a mirror: left and right are worth the same."""
    r = env.robots
    joints = env.num_actions

    def swap(values: torch.Tensor) -> torch.Tensor:
        return values[..., r.mirror] * r.mirror_sign

    def row(values: torch.Tensor) -> torch.Tensor:
        up, gyro, *rest = values.split([3, 3, joints, joints, joints], -1)
        up = up * torch.tensor([1.0, -1, 1], device=env.device)
        gyro = gyro * torch.tensor([-1.0, 1, -1], device=env.device)
        return torch.cat([up, gyro, *map(swap, rest)], -1)

    if obs is not None:
        policy, critic = obs["policy"], obs["critic"]
        own, way = policy[:, : -len(WAYS)], policy[:, -len(WAYS) :]
        frames = row(own.reshape(len(policy), FRAMES, -1)).flatten(1)
        width = 6 + 3 * joints
        sizes = [1, 3, 6, joints, 1, len(WAYS), len(env.feeler_mirror)]
        height, speed, feet, torques, left, _, felt = critic[:, width:].split(sizes, 1)
        across = torch.tensor([-1.0, 1, 1], device=env.device)
        feet = (feet.reshape(-1, 2, 3).flip(1) * across).flatten(1)
        truth = [row(critic[:, :width]), height, speed * across, feet, swap(torques), left]
        truth += [way, felt[:, env.feeler_mirror]]
        other = TensorDict(
            {"policy": torch.cat([frames, way], 1), "critic": torch.cat(truth, 1)}, obs.batch_size
        )
        obs = TensorDict.cat([obs, other.to(obs.device)], 0)
    if actions is not None:
        actions = torch.cat([actions, swap(actions)], 0)
    return obs, actions
