"""Getting up from any fall, until the robot stands as its walking policy starts."""

import json
import math
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np
import torch
from tensordict import TensorDict

from training.gpu.robots import DECISION_HZ, Robots, Spread

FRAMES = 5
ACTION_RAD = 0.5
HEAD_M = 0.28
"""Top of the trunk, above its origin."""
SIT_M = 0.1
"""Height of the trunk's origin when it sits."""
KINDS = ("back", "belly", "side", "tumble", "roll", "rise", "crouch")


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


Group = tuple[str, torch.Tensor, torch.Tensor]
"""A kind of start, its poses and speeds."""


class Starts:
    """Draws mostly from the groups that go well only sometimes, so that practice moves from
    standing towards lying as the robot learns."""

    def __init__(self, groups: list[Group]) -> None:
        self.names = [g[0] for g in groups]
        self.poses, self.speeds = (
            torch.cat([g[1] for g in groups]),
            torch.cat([g[2] for g in groups]),
        )
        device = self.poses.device
        self.sizes = torch.tensor([len(g[1]) for g in groups], device=device)
        self.first = self.sizes.cumsum(0) - self.sizes
        # Crouches can be learned from the start.
        hopes = [0.5 if name == "crouch" else 0.0 for name in self.names]
        self.success = torch.tensor(hopes, device=device)

    def draw(self, count: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        odds = self.success * (1 - self.success) + 0.3 / len(self.names)
        # The groups are in order, so the first that mostly fails is the next to learn.
        odds[(self.success < 0.5).int().argmax()] += 0.5
        group = torch.multinomial(odds, count, replacement=True)
        within = torch.rand(count, device=group.device) * self.sizes[group]
        pick = self.first[group] + within.long().clamp(max=self.sizes[group] - 1)
        return group, self.poses[pick], self.speeds[pick]

    def learn(self, group: torch.Tensor, success: torch.Tensor) -> None:
        ended = torch.bincount(group, minlength=len(self.names))
        wins = torch.bincount(group, success, minlength=len(self.names))
        # Forgets over about 200 episodes.
        keep = 0.995**ended
        self.success = keep * self.success + (1 - keep) * wins / ended.clamp(min=1)

    def log(self) -> dict[str, torch.Tensor]:
        kinds = {kind: [i for i, n in enumerate(self.names) if n == kind] for kind in KINDS}
        return {f"/up from {kind}": self.success[i].mean() for kind, i in kinds.items() if i}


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
    everyone = torch.ones(r.count, dtype=torch.bool, device=r.device)
    r.place(everyone, qpos, 0 * r.qvel, r.start.repeat(r.count, 1))
    for _ in range(40):
        r.step()
    return r.qpos.clone()


def feet_under(robots: Robots, foot_up: torch.Tensor) -> torch.Tensor:
    """1 with both feet flat on the floor below the body."""
    r = robots
    flat = torch.einsum("nfij,fj->nfi", r.geom_rotation(r.feet), foot_up)[..., 2]
    foot = r.geom_pos[:, r.feet]
    flat = flat.clamp(0, 1).mean(1) * (foot[..., 2] < 0.06).float().mean(1)
    away = (foot[..., :2].mean(1) - r.qpos[:, :2]).square().sum(1)
    return flat * torch.exp(-away / 0.12)


class GetUp:
    """An environment for rsl-rl."""

    def __init__(
        self,
        robot: dict[str, Any],
        num_envs: int,
        torque_limits_nm: dict[str, float],
        movements: str = "",
        episode_s: float = 8.0,
        spread: bool = True,
        seed: int = 0,
    ) -> None:
        torch.manual_seed(seed)
        limits = [torque_limits_nm[j["motor"]] for j in robot["joints"]]
        self.robots = r = Robots(robot, num_envs, limits, Spread() if spread else None)
        self.num_envs, self.num_actions = num_envs, len(r.joints)
        self.device, self.cfg = r.device, {}
        self.max_episode_length = int(episode_s * DECISION_HZ)
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=r.device)
        self.noise = 1.0 if spread else 0.0
        self._last = torch.zeros(num_envs, self.num_actions, device=r.device)
        self._group = torch.zeros(num_envs, dtype=torch.long, device=r.device)
        self._still = torch.zeros(num_envs, device=r.device)
        # Reaches a little past the joint's end, to push against it with full torque.
        reach = r.limits / r.stiffness
        self._low, self._high = r.low - reach, r.high + reach

        self.stand_m, self._foot_up = standing(r)
        crouches = self._crouches()
        rise, roll = [], []
        if movements:
            found = json.loads(Path(movements).read_text())
            assert found["joints"] == [j["name"] for j in r.joints]
            rise = self._along("rise", found["rise"], on_back=False)
            roll = self._along("roll", found["roll"], on_back=True)
        back, belly, side = self._fall()
        tumble = self._tumble(crouches)
        self._starts = Starts([*self._squats(crouches), *rise, belly, *roll, back, *tumble, side])
        self._restart(torch.ones(num_envs, dtype=torch.bool, device=r.device))
        self._frames = self._row()[:, None].repeat(1, FRAMES, 1)

    def _crouches(self, count: int = 2048) -> torch.Tensor:
        """Balanced poses on flat feet, from standing (the first) to a deep squat."""
        r, rng = self.robots, np.random.default_rng(0)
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
                legs = {
                    "knee": 0.4 + 1.9 * bend,
                    "hip_pitch": -0.2 - 1.6 * bend + rng.normal(0, 0.2),
                    "ankle_pitch": -0.3 - 0.45 * bend + rng.normal(0, 0.1),
                }
                for i, name in enumerate(names):
                    if name.startswith("arm"):
                        angles[i] = rng.uniform(low[i], high[i]) * rng.uniform()
                    for part, angle in legs.items():
                        if part in name:
                            angles[i] = angle
                angles = np.clip(angles, low, high)
            data.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
            data.qpos[r._q.cpu().numpy()] = angles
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

    def _squats(self, crouches: torch.Tensor) -> list[Group]:
        ordered = crouches[crouches[:, 2].argsort(descending=True)]
        return [("crouch", part, 0 * part[:, 1:]) for part in ordered.chunk(4)]

    def _fall(self) -> list[Group]:
        """Robots that were dropped and lie still."""
        r = self.robots
        poses, kinds = [], []
        for _ in range(max(1, math.ceil(8192 / r.count))):
            n = r.count
            qpos = torch.zeros_like(r.qpos)
            qpos[:, 2] = 0.6
            quat = torch.randn(n, 4, device=r.device)
            qpos[:, 3:7] = quat / quat.norm(dim=1, keepdim=True)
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
        return [(name, poses, 0 * poses[:, 1:]) for name, poses in groups]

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
                groups.append((kind, r.qpos[fine].clone(), r.qvel[fine].clone()))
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
                groups.append(("tumble", r.qpos[fine].clone(), r.qvel[fine].clone()))
        return groups

    def _restart(self, mask: torch.Tensor) -> None:
        r, n = self.robots, self.num_envs
        group, qpos, qvel = self._starts.draw(n)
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
        truth = [r.qpos[:, 2:3], r.qvel[:, :3], feet.flatten(1), r.torques * 0.1]
        row = observe(r, self._last, 0.0)
        left = (self.episode_length_buf / self.max_episode_length)[:, None]
        groups = {
            "policy": self._frames.flatten(1).clone(),
            "critic": torch.cat([row, *truth, left], 1),
        }
        return TensorDict(groups, batch_size=self.num_envs, device=self.device)

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        r = self.robots
        actions = actions.clamp(-6.0, 6.0)
        r.target.copy_((r.start + ACTION_RAD * actions).clamp(self._low, self._high))
        r.step()
        self.episode_length_buf += 1
        broken = ~(torch.isfinite(r.qpos).all(1) & (r.qvel.abs().amax(1) < 200))
        rewards, log = self._judge(actions, broken)
        self._last = actions.clone()
        late = self.episode_length_buf >= self.max_episode_length
        done = broken | late
        self._starts.learn(self._group[late], (self._still[late] > 1.0).float())
        log |= self._starts.log()
        self._restart(done)
        if self.noise:
            # A shove now and then.
            shoved = torch.rand(self.num_envs, 1, device=r.device) < 0.01
            r.qvel[:, :2] += shoved * 0.3 * torch.randn_like(r.qvel[:, :2])
        r.forward()
        row = self._row()
        frames = torch.cat([self._frames[:, 1:], row[:, None]], 1)
        self._frames = torch.where(done[:, None, None], row[:, None], frames)
        extras = {"time_outs": late & ~broken, "log": log}
        return self.get_observations(), rewards, done, extras

    def _judge(self, actions: torch.Tensor, broken: torch.Tensor) -> tuple[torch.Tensor, dict]:
        r = self.robots
        up = r.up[:, 2]
        head = ((r.qpos[:, 2] + HEAD_M * up) / (self.stand_m + HEAD_M)).clamp(0, 1.02)
        off = (r.angles - r.start).square().mean(1)
        # Sitting up is easy and leads nowhere: what counts is feet under the body, then hips.
        under = feet_under(r, self._foot_up)
        hips = ((r.qpos[:, 2] - SIT_M) / (self.stand_m - SIT_M)).clamp(0, 1.02)
        stance = hips.square() * under * torch.exp(-off / 0.1) * up.clamp(0, 1)
        calm = torch.exp(-(r.qvel[:, :6].square().sum(1) + 0.05 * r.speeds.square().sum(1)))

        beyond = (r.low + 0.02 - r.angles).clamp(0) + (r.angles - r.high + 0.02).clamp(0)
        parts = {
            "head": 0.3 * head,
            "upright": 0.1 * up,
            "under": 0.5 * under,
            "hips": 1.5 * hips * (0.2 + 0.8 * under),
            "stance": 2.0 * stance,
            "calm": 1.0 * stance * calm,
            "jerk": -0.002 * (actions - self._last).square().sum(1),
            "torque": -0.02 * (r.torques / r.limits).square().sum(1),
            "speed": -0.0005 * r.speeds.square().sum(1),
            "limits": -0.5 * beyond.sum(1),
            "itself": -0.05 * r.touches(boxes=False).clamp(max=5),
        }
        total = sum(parts.values())
        assert isinstance(total, torch.Tensor)
        standing = (up > 0.95) & (r.qpos[:, 2] > 0.9 * self.stand_m) & (off < 0.04)
        self._still = torch.where(standing, self._still + 1 / DECISION_HZ, 0.0)
        log = {f"/reward {name}": value.nan_to_num().mean() for name, value in parts.items()}
        return torch.where(broken, -10.0, 0.1 * total).nan_to_num(), log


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
        frames = row(policy.reshape(len(policy), FRAMES, -1)).flatten(1)
        width = 6 + 3 * joints
        height, speed, feet, torques, left = critic[:, width:].split([1, 3, 6, joints, 1], 1)
        across = torch.tensor([-1.0, 1, 1], device=env.device)
        feet = (feet.reshape(-1, 2, 3).flip(1) * across).flatten(1)
        truth = [row(critic[:, :width]), height, speed * across, feet, swap(torques), left]
        other = TensorDict({"policy": frames, "critic": torch.cat(truth, 1)}, obs.batch_size)
        obs = TensorDict.cat([obs, other.to(obs.device)], 0)
    if actions is not None:
        actions = torch.cat([actions, swap(actions)], 0)
    return obs, actions
