"""Walking faster, turning on the spot and stopping: corrections on top of the policy that walks,
from the robot's own senses."""

import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from tensordict import TensorDict

from training.gpu.getup import standing
from training.gpu.robots import DECISION_HZ, Network, Robots, ahead_left_up, rotation
from training.gpu.spread import ROBOTS
from training.gpu.stairs import FALLEN_M, FALLEN_UP, MOST, WALK_RAD, mirrored_senses

FRAMES = 5
AHEAD_MPS, BACK_MPS, SIDE_MPS, TURN_RAD_S = 1.0, 0.5, 0.5, 1.5
"""What an action of 1 asks for, as in `walker.rs` in robots-gym."""
KNOWN_MPS = 0.5
EASY = 0.5
"""Share of these that it starts with."""
CHANGES_PER_S = (0.4, 1.5)
"""How often the pilot changes its wish, from robot to robot: a turn of a second must stick too."""
HOLDING = [0.333, -0.667, 0.0, 0.783, -0.331, -0.333, 0.667, 0.0, -0.783, 0.331]
"""`walker::HOLDING` in robots-gym: holding things in front, -1 to 1 over each joint's range."""
ARM_RAD_S = 2.0
"""How fast the program of `walker.rs` turns the arms where the operator wants them."""
GRAVITY = 9.81


class Legs:
    """An environment for rsl-rl: an empty floor, and wishes that change all the time."""

    def __init__(
        self,
        robot: dict[str, Any],
        num_envs: int,
        episode_s: float = 20.0,
        spread: bool = True,
        seed: int = 0,
        arms_moved: float = 0.0,
        load_kg: float = 0.0,
        boxes: int = 0,
        things: int = 0,
        contacts: int = 40,
    ) -> None:
        """`arms_moved` is the share of robots whose arms someone else moves, as an operator does
        with hands, to poses that change now and then, carrying up to `load_kg` in each hand."""
        torch.manual_seed(seed)
        spread_by = replace(ROBOTS, friction=(0.45, 1.0)) if spread else None
        self.robots = r = Robots(robot, num_envs, None, spread_by, boxes, contacts, things)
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
        self._raw, self._wish = per_env(self.num_actions), per_env(3)
        self._air, self._off, self._head = per_env(2), per_env(), per_env(2)
        # How far it is off from where the wish since it was made would have taken it:
        # ahead, left and turned.
        self._drift = per_env(3)
        low, high = CHANGES_PER_S
        share = torch.rand(num_envs, 1, device=r.device)
        self._changes = (low + (high - low) * share) / DECISION_HZ
        self.level = torch.rand(num_envs, device=r.device) * 0.2
        self._stand = r.qpos[0].clone()
        self._stand[:3] = torch.tensor([0.0, 0.0, self.stand_m + 0.005], device=r.device)
        self._stand[r._q] = r.start
        names = [j["name"] for j in r.joints]
        self._arms = torch.tensor([n in r.roles.arm_joints for n in names], device=r.device)
        self.arms = OthersArms(r, num_envs, arms_moved, load_kg)
        everyone = torch.ones(num_envs, dtype=torch.bool, device=r.device)
        self._restart(everyone)
        r.forward()
        self._frames = self._row()[:, None].repeat(1, FRAMES, 1)

    def resumed(self) -> None:
        self.level = 0.2 + 0.5 * torch.rand_like(self.level)

    def _restart(self, mask: torch.Tensor) -> None:
        r, n = self.robots, self.num_envs
        heading = 2 * math.pi * torch.rand(n, device=self.device)
        qpos = self._stand.repeat(n, 1)
        qpos[:, 3], qpos[:, 6] = torch.cos(heading / 2), torch.sin(heading / 2)
        qpos[:, r._q] += 0.05 * torch.randn(n, len(r.joints), device=self.device)
        r.place(mask, qpos, 0.1 * torch.randn_like(r.qvel), qpos[:, r._q].clone())
        for values in (self._last, self._before, self._raw, self._air, self._off, self._drift):
            values.masked_fill_(mask.reshape(-1, *[1] * (values.dim() - 1)), 0.0)
        self._wish = torch.where(mask[:, None], self._wishes(), self._wish)
        self.episode_length_buf.masked_fill_(mask, 0)
        self.arms.restart(mask)

    def _wishes(self) -> torch.Tensor:
        """Speed ahead and to the left, and turning left."""
        n, device = self.num_envs, self.device
        share = EASY + (1 - EASY) * self.level
        u = 2 * torch.rand(n, 3, device=device) - 1
        ahead = torch.where(u[:, 0] > -0.3, (u[:, 0] + 0.3) / 1.3 * AHEAD_MPS, 0.0)
        ahead = torch.where(u[:, 0] < -0.6, (u[:, 0] + 0.6) / 0.4 * BACK_MPS, ahead)
        side, turn = u[:, 1] * SIDE_MPS, u[:, 2] * TURN_RAD_S
        kind = torch.rand(n, device=device)
        straight, spot = kind < 0.35, (kind >= 0.35) & (kind < 0.5)
        aside, still = (kind >= 0.5) & (kind < 0.6), (kind >= 0.6) & (kind < 0.7)
        # The pilot walks ahead and turns, which is the rest.
        side = torch.where(aside, side, 0.0)
        ahead = torch.where(straight, ahead.abs().clamp(min=0.1), ahead)
        ahead = torch.where(spot | aside | still, 0.0, ahead)
        turn = torch.where(straight | aside | still, 0.0, turn)
        return torch.stack([ahead, side, turn], 1) * share[:, None]

    def _senses(self, noise: float) -> torch.Tensor:
        r = self.robots

        def rough(values: torch.Tensor, size: float) -> torch.Tensor:
            return values + noise * size * torch.randn_like(values)

        seen = [
            self._wish,
            rough(r.gyro, 0.05),
            -rough(r.up, 0.02),
            rough(r.angles, 0.01) - r.start,
            rough(r.speeds, 0.2),
            self._raw,
        ]
        return torch.cat(seen, 1)

    def _row(self) -> torch.Tensor:
        """What it remembers of each moment. `walker.rs` in robots-gym builds the same row."""
        joints = len(self.robots.joints)
        self._seen = self._senses(self.noise)
        # The designers' policy falls if asked for more than it knows.
        known = self._seen.clone()
        known[:, 0].clamp_(-KNOWN_MPS, KNOWN_MPS)
        self._base = self.walking(known)
        own, speeds, last = self._seen.split([9 + joints, joints, joints], 1)
        return torch.cat([own, 0.05 * speeds, last.clamp(-MOST, MOST)], 1)

    def _going(self) -> torch.Tensor:
        """Speed ahead and to the left over the floor, and turning left."""
        r = self.robots
        front = rotation(r.qpos[:, 3:7])[:, :2, 1]
        front = torch.nn.functional.normalize(front, dim=1)
        left = torch.stack([-front[:, 1], front[:, 0]], 1)
        speed = [(r.qvel[:, :2] * v).sum(1) for v in (front, left)]
        return torch.stack([*speed, r.gyro[:, 2]], 1)

    def get_observations(self) -> TensorDict:
        r = self.robots
        turn = rotation(r.qpos[:, 3:7])
        speed = ahead_left_up((r.qvel[:, None, :3] @ turn)[:, 0])
        place = torch.einsum("nfi,nij->nfj", r.geom_pos[:, r.feet] - r.qpos[:, None, :3], turn)
        truth = [self._frames[:, -1], speed, place.flatten(1), 0.1 * r.torques]
        groups = {"policy": self._frames.flatten(1).clone(), "critic": torch.cat(truth, 1)}
        return TensorDict(groups, batch_size=self.num_envs, device=self.device)

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        r = self.robots
        self._raw = self._base + actions
        whole = self._raw.clamp(-MOST, MOST)
        r.target.copy_(r.start + WALK_RAD * whole)
        self.arms.drive(r.target)
        # Its head looks around all the time.
        aim = torch.rand(self.num_envs, 2, device=self.device)
        aim = torch.stack([3.0 * aim[:, 0] - 1.5, 1.5 * aim[:, 1] - 1.0], 1)
        new = torch.rand(self.num_envs, 1, device=self.device) < 1 / DECISION_HZ
        self._head = torch.where(new, aim, self._head)
        r.head_target.copy_(self._head)
        r.step()
        r.forward()
        self.episode_length_buf += 1

        broken = ~(torch.isfinite(r.qpos).all(1) & (r.qvel.abs().amax(1) < 200))
        fallen = broken | (r.up[:, 2] < FALLEN_UP) | (r.qpos[:, 2] < FALLEN_M)
        rewards, off, log = self._judge(whole, actions, fallen)
        self._before, self._last = self._last, whole.clone()
        self._off += off / self.max_episode_length

        late = self.episode_length_buf >= self.max_episode_length
        done = fallen | late
        good = late & ~fallen & (self._off < 0.25)
        self.level = (self.level + 0.1 * good - 0.05 * (done & ~good)).clamp(0, 1)
        log["/falls per minute"] = fallen.float().mean() * 60 * DECISION_HZ
        log["/level"] = self.level.mean()
        fast = self._wish[:, 0] > 0.7
        if fast.any():
            log["/goes when asked for over 0.7"] = self._going()[fast, 0].mean()
        if late.any():
            log["/off from the wish"] = self._off[late].mean()
        self._restart(done)
        if self.noise:
            shoved = torch.rand(self.num_envs, 1, device=r.device) < 0.005
            r.qvel[:, :2] += shoved * 0.4 * torch.randn_like(r.qvel[:, :2])
        # The pilot decides 5 times per second, mostly for little changes.
        changed = torch.rand(self.num_envs, 1, device=r.device) < self._changes
        self._wish = torch.where(changed, self._wishes(), self._wish)
        self._drift = torch.where(changed, 0.0, self._drift)
        self.arms.now_and_then()
        r.forward()
        row = self._row()
        frames = torch.cat([self._frames[:, 1:], row[:, None]], 1)
        self._frames = torch.where(done[:, None, None], row[:, None], frames)
        return (
            self.get_observations(),
            rewards,
            done,
            {"time_outs": late & ~fallen, "log": log},
        )

    def _judge(
        self, whole: torch.Tensor, correction: torch.Tensor, fallen: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        r = self.robots
        going = self._going()
        off = going - self._wish
        wanted = self._wish[:, 0]
        walks, spins = off[:, :2].norm(dim=1), off[:, 2].abs()
        self._drift += off / DECISION_HZ
        drift_m, drift_rad = self._drift[:, :2].norm(dim=1), self._drift[:, 2].abs()
        feet = r.geom_pos[:, r.feet]
        place = torch.einsum("nfi,nij->nfj", feet - r.qpos[:, None, :3], rotation(r.qpos[:, 3:7]))
        moving = self._wish.abs().sum(1) > 0.1
        down = feet[..., 2] < 0.045
        landed = down & (self._air > 0)
        strides = (landed * (self._air - 0.2).clamp(max=0.15)).sum(1) * moving
        lifted = (~down).float().sum(1) * ~moving
        self._air = torch.where(down, 0.0, self._air + 1 / DECISION_HZ)
        beyond = (r.low + 0.02 - r.angles).clamp(0) + (r.angles - r.high + 0.02).clamp(0)
        apart = (place[:, 0] - place[:, 1]).norm(dim=1)
        parts = {
            "speed": 2.0 * torch.exp(-walks.square() / 0.06) - 1.0 * walks,
            # Without this it stays at the speed that the designers' policy knows.
            "fast": 5.0 * (torch.minimum(going[:, 0], wanted) - KNOWN_MPS) * (wanted > KNOWN_MPS),
            "turning": 1.5 * torch.exp(-spins.square() / 0.25) - 0.3 * spins,
            # Slow walks and short turns, and not turning back after a turn.
            "precise": torch.exp(-walks.square() / 0.01) + torch.exp(-spins.square() / 0.04),
            "drift": -3.0 * drift_m.clamp(max=0.5) - 1.5 * drift_rad.clamp(max=1.0),
            "upright": -2.0 * (1 - r.up[:, 2]),
            "wobble": -0.05 * r.gyro[:, :2].square().sum(1),
            "strides": 3.0 * strides,
            "lifted": -0.3 * lifted,
            "jerk": -0.006 * (whole - self._last).square().sum(1),
            "smooth": -0.003 * (whole - 2 * self._last + self._before).square().sum(1),
            "torque": -0.03 * (r.torques / r.limits).square().sum(1),
            "limits": -1.0 * beyond.sum(1),
            "itself": -0.2 * r.touches(boxes=False).clamp(max=5),
            "narrow": -2.0 * (0.12 - apart).clamp(min=0),
            # Its arms are what hits things beside it.
            "arms": -0.02 * correction[:, self._arms].square().sum(1) * ~self.arms.others,
        }
        total = sum(parts.values())
        assert isinstance(total, torch.Tensor)
        log = {f"/reward {name}": value.nan_to_num().mean() for name, value in parts.items()}
        reward = torch.where(fallen, -10.0, 0.1 * total).nan_to_num()
        return reward, (walks + 0.3 * spins).nan_to_num(), log


def mirrored(
    env: Legs, obs: TensorDict | None, actions: torch.Tensor | None
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """Everything again as seen in a mirror."""
    r, joints = env.robots, env.num_actions
    width = 9 + 3 * joints
    if obs is not None:
        policy = obs["policy"].unflatten(1, (FRAMES, width))
        seen, speed, feet, torques = obs["critic"].split([width, 3, 6, joints], 1)
        across = torch.tensor([-1.0, 1, 1], device=env.device)
        critic = [
            mirrored_senses(env, seen),
            speed * torch.tensor([1.0, -1, 1], device=env.device),
            (feet.unflatten(1, (2, 3)).flip(1) * across).flatten(1),
            torques[:, r.mirror] * r.mirror_sign,
        ]
        both = {"policy": mirrored_senses(env, policy).flatten(1), "critic": torch.cat(critic, 1)}
        obs = TensorDict.cat([obs, TensorDict(both, obs.batch_size).to(obs.device)], 0)
    if actions is not None:
        actions = torch.cat([actions, actions[:, r.mirror] * r.mirror_sign], 0)
    return obs, actions


class OthersArms:
    """Arms that someone else moves, as an operator does with hands, through the program of
    `walker.rs`: for a `share` of the robots, to poses that change now and then, hanging, holding
    in front or anywhere, carrying up to `load_kg` in each hand."""

    def __init__(self, r: Robots, count: int, share: float, load_kg: float) -> None:
        self.r, self.count, self.share, self.load_kg = r, count, share, load_kg
        names = [j["name"] for j in r.joints]
        self.arm = torch.tensor(
            [i for i, n in enumerate(names) if n in r.roles.arm_joints], device=r.device
        )
        self.low, self.high = r.low[self.arm], r.high[self.arm]
        holding = torch.tensor(HOLDING, device=r.device)
        self.holding = self.low + (holding + 1) / 2 * (self.high - self.low)
        self.others = torch.zeros(count, dtype=torch.bool, device=r.device)
        self.goal = r.start[self.arm].repeat(count, 1)
        self.at = self.goal.clone()
        hands = r.pads if share and load_kg else []
        # Each hand's fixed finger.
        palms = [int(r.host.geom_bodyid[int(pads[0])]) for pads in hands]
        self.palms = torch.tensor(palms, dtype=torch.long, device=r.device)
        self.loads = torch.zeros(count, len(palms), device=r.device)
        self.pushes = r.physics.state("xfrc_applied")

    def restart(self, mask: torch.Tensor) -> None:
        others = torch.rand(self.count, device=self.r.device) < self.share
        self.others = torch.where(mask, others, self.others)
        self.at = torch.where(mask[:, None], self.r.start[self.arm], self.at)
        self.new(mask)

    def new(self, mask: torch.Tensor) -> None:
        n, device, start = self.count, self.r.device, self.r.start[self.arm]
        far = torch.rand(n, 1, device=device)
        held = start + far * (self.holding - start)
        anywhere = self.low + torch.rand(n, len(self.arm), device=device) * (self.high - self.low)
        anywhere = start + 0.7 * far * (anywhere - start)
        kind = torch.rand(n, 1, device=device)
        goal = torch.where(kind < 0.25, start, torch.where(kind < 0.7, held, anywhere))
        self.goal = torch.where(mask[:, None], goal, self.goal)
        if len(self.palms):
            loads = self.load_kg * torch.rand(n, len(self.palms), device=device)
            loads *= torch.rand(n, 1, device=device) < 0.6
            self.loads = torch.where(mask[:, None], loads, self.loads)
            pushes = self.pushes[:, self.palms]
            pushes[..., 2] = -GRAVITY * self.loads * self.others[:, None]
            self.pushes[:, self.palms] = pushes

    def now_and_then(self) -> None:
        """About every 4 s a new pose."""
        if self.share:
            self.new(torch.rand(self.count, device=self.r.device) < 1 / (4 * DECISION_HZ))

    def drive(self, target: torch.Tensor) -> None:
        if not self.share:
            return
        most = ARM_RAD_S / DECISION_HZ
        self.at = self.at + (self.goal - self.at).clamp(-most, most)
        arms = torch.where(self.others[:, None], self.at, target[:, self.arm])
        target[:, self.arm] = arms
