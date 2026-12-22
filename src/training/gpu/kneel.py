"""Kneeling to pick a thing off the floor: from standing in front of it to a hand at it, held still
while the gripper closes, and standing up again when told. The body with hands and knee pads."""

from typing import Any

import torch
from tensordict import TensorDict

from training.gpu import checks as check
from training.gpu import preflight
from training.gpu.getup import FRAMES, WAYS, balanced, feet_under, observe, standing
from training.gpu.robots import DECISION_HZ, Robots, body_joints, rotation
from training.gpu.spread import ROBOTS

ACTION_RAD = 0.5
TARGET = 4
"""Inputs after those of getting up: where the hand should go from the trunk's origin (ahead and
left as the trunk is turned, and up), and whether to be down there (1) or to stand (0)."""
SAFE_KNEE_MPS = 0.3
"""Below this a knee may touch down. A first guess, until the physicist measures the pad."""
HEAD_M = 0.28
LUNGE = ((-0.4, 0.3), (0.8, 0.5), (-0.3, 0.0))
"""The physicist's top of the lunge, at the hip, the knee and the ankle: the front leg's angles and
the rear's."""
SIT_M = 0.1


class Kneel:
    """An environment for rsl-rl."""

    CHECKS = check.Checks(fallen_up=0.3, fallen_m=0.3, head_m=HEAD_M)
    REWARD = {
        "lower": 2.0, "kneels": 2.0, "near": 2.0, "precise": 4.0, "still": 2.0, "upright": 0.2,
        "knees": -20.0, "hips": 0.5, "stance": 1.0, "calm": 0.5, "jerk": -0.002, "torque": -0.05,
        "hip heat": 0.0, "speed": -0.0005, "limits": -0.5, "itself": -0.05,
    }  # fmt: skip

    def __init__(
        self,
        robot: dict[str, Any],
        num_envs: int,
        torque_limits_nm: dict[str, float],
        episode_s: float = 9.0,
        down_s: tuple[float, float] = (4.0, 6.5),
        ahead_m: tuple[float, float] = (0.3, 0.5),
        aside_m: float | tuple[float, float] = 0.2,
        high_m: tuple[float, float] = (0.02, 0.08),
        kneeling_share: float = 0.4,
        crouching_share: float = 0.3,
        spread: bool = True,
        seed: int = 0,
        safe_knee_mps: float = SAFE_KNEE_MPS,
        hip_price: float = 0.0,
        knee_first: bool = False,
        lunge_share: float = 0.0,
        checks: dict[str, Any] | None = None,
        reward: dict[str, float] | None = None,
    ) -> None:
        """The price of the hips' heat is the weight of its reward term, negated."""
        torch.manual_seed(seed)
        self.checks = self.CHECKS.changed(checks)
        self.weights = check.weights(self.REWARD | {"hip heat": -hip_price}, reward)
        self.safe_knee_mps, self.hip_price, self.knee_first = safe_knee_mps, hip_price, knee_first
        body = body_joints(robot)
        limits = [torque_limits_nm[j["motor"]] for j in body]
        self.robots = r = Robots(robot, num_envs, limits, ROBOTS if spread else None, contacts=60)
        self.num_envs, self.num_actions = num_envs, len(r.joints)
        self.device, self.cfg = r.device, {}
        self.max_episode_length = int(episode_s * DECISION_HZ)
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=r.device)
        self.noise = 1.0 if spread else 0.0
        self.down_s, self.ahead_m, self.aside_m, self.high_m = down_s, ahead_m, aside_m, high_m
        self.kneeling_share, self.crouching_share = kneeling_share, crouching_share
        self._hips = torch.tensor(
            [i for i, j in enumerate(r.joints) if j["name"] in r.roles.bends(0)], device=r.device
        )
        # Jaws open, parallel, as the higher rule holds them until it closes them.
        r.hand_target.zero_()
        r.qpos[:, r.hand_q] = 0.0
        self._pads = check.pads(r)
        self._knees = check.knees(r)
        reach = r.limits / r.stiffness
        self._low, self._high = r.low - reach, r.high + reach
        self.stand_m, self._foot_up = standing(r)

        n = num_envs
        self._last = torch.zeros(n, self.num_actions, device=r.device)
        self.target = torch.zeros(n, 3, device=r.device)
        self.left_hand = torch.ones(n, dtype=torch.bool, device=r.device)
        self.up_at = torch.zeros(n, dtype=torch.long, device=r.device)
        self._hand_was = torch.zeros(n, 3, device=r.device)
        self._knee_was = torch.zeros(n, 2, device=r.device)
        self._still = torch.zeros(n, device=r.device)
        self.reached = torch.zeros(n, device=r.device)
        self.knee_mps = torch.zeros(n, device=r.device)
        self._crouches = balanced(r, 1024)
        self._crouches[:, r.hand_q] = 0.0
        self._stand = self._crouches[0]
        self._kneeling = self._kneel_poses()
        self.lunge_share = lunge_share
        self._lunges = self._lunge_poses() if lunge_share else self._crouches
        self._restart(torch.ones(n, dtype=torch.bool, device=r.device))
        self._frames = self._row()[:, None].repeat(1, FRAMES, 1)

    def _kneel_poses(self) -> torch.Tensor:
        """Robots that were let down onto their knees in many poses and rest there upright."""
        r, n = self.robots, self.num_envs
        names = [j["name"] for j in r.joints]
        target = r.start.repeat(n, 1)

        def between(low: float, high: float) -> torch.Tensor:
            return low + (high - low) * torch.rand(n, device=r.device)

        legs = (between(-1.4, 0.2), between(1.3, 2.3), between(-0.78, 0.6))
        for i, name in enumerate(names):
            for at, angle in enumerate(legs):
                if name in r.roles.bends(at):
                    target[:, i] = angle
            if name in r.roles.arm_joints:
                target[:, i] = (
                    r.low[i] + (r.high[i] - r.low[i]) * torch.rand(n, device=r.device) * 0.5
                )
        qpos = self._stand.repeat(n, 1)
        qpos[:, r._q] = target
        qpos[:, r.hand_q] = 0.0
        qpos[:, 2] = 0.42
        r.place(torch.ones(n, dtype=torch.bool, device=r.device), qpos, 0 * r.qvel, target)
        for _ in range(3 * DECISION_HZ):
            r.step()
        knelt = check.knelt(r, self.checks, r.geom_pos[:, self._knees, 2])
        fine = torch.isfinite(r.qpos).all(1) & (r.up[:, 2] > 0.7) & knelt.any(1)
        return r.qpos[fine].clone()

    def _lunge_poses(self) -> torch.Tensor:
        """Robots let down into the physicist's lunge, one foot ahead and the other back, the start
        of his way down onto a knee (`rust/src/kneel.rs` in robots-gym), that rest there upright."""
        r, n = self.robots, self.num_envs
        names = [j["name"] for j in r.joints]
        target = r.start.repeat(n, 1)
        front = torch.rand(n, device=r.device) < 0.5
        share = 0.5 + 0.5 * torch.rand(n, device=r.device)
        for i, name in enumerate(names):
            for at, (ahead, back) in enumerate(LUNGE):
                if name in r.roles.bends(at):
                    left = name in r.roles.legs[0]["joints"]
                    angle = torch.where(front == left, ahead, back)
                    target[:, i] = r.start[i] + share * (angle - r.start[i])
        target += 0.05 * torch.randn_like(target)
        qpos = self._stand.repeat(n, 1)
        qpos[:, r._q] = target
        qpos[:, r.hand_q] = 0.0
        qpos[:, 2] = self.stand_m - 0.03
        r.place(torch.ones(n, dtype=torch.bool, device=r.device), qpos, 0 * r.qvel, target)
        # Not balanced by themselves: taken while still upright, on their way.
        for _ in range(DECISION_HZ // 2):
            r.step()
        fine = torch.isfinite(r.qpos).all(1) & (r.up[:, 2] > 0.8)
        return r.qpos[fine].clone()

    def _restart(self, mask: torch.Tensor) -> None:
        r, n = self.robots, self.num_envs
        qpos = self._stand.repeat(n, 1)
        qpos[:, r.hand_q] = 0.0
        qpos[:, r._q] += 0.03 * torch.randn(n, self.num_actions, device=r.device)
        # Some begin on the way down, in a squat or already on their knees.
        start = torch.rand(n, device=r.device)
        kneeling = start < self.kneeling_share
        crouching = ~kneeling & (start < self.kneeling_share + self.crouching_share)
        lunging = start > 1 - self.lunge_share
        pick = torch.randint(len(self._lunges), (n,), device=r.device)
        qpos = torch.where(lunging[:, None], self._lunges[pick], qpos)
        pick = torch.randint(len(self._kneeling), (n,), device=r.device)
        qpos = torch.where(kneeling[:, None], self._kneeling[pick], qpos)
        pick = torch.randint(len(self._crouches), (n,), device=r.device)
        qpos = torch.where(crouching[:, None], self._crouches[pick], qpos)
        # Everything is relative to where the robot stands, turned as it is.
        turn = torch.rand(n, device=r.device) * 6.2832
        half = turn / 2
        spin = torch.stack([half.cos(), 0 * half, 0 * half, half.sin()], 1)
        qpos[:, 3:7] = quat_mul(spin, qpos[:, 3:7])
        qpos[:, :2] = 0.0
        ahead = self.ahead_m[0] + (self.ahead_m[1] - self.ahead_m[0]) * torch.rand(
            n, device=r.device
        )
        # A number is the farthest to either side; two are the nearest and the farthest.
        near_m, far_m = (
            (0.0, self.aside_m) if isinstance(self.aside_m, (int, float)) else self.aside_m
        )
        side = torch.where(torch.rand(n, device=r.device) < 0.5, -1.0, 1.0)
        left = side * (near_m + (far_m - near_m) * torch.rand(n, device=r.device))
        high = self.high_m[0] + (self.high_m[1] - self.high_m[0]) * torch.rand(n, device=r.device)
        # The model's x is to the right and y ahead.
        forward = torch.stack([-turn.sin(), turn.cos()], 1)
        rightward = torch.stack([turn.cos(), turn.sin()], 1)
        place = forward * ahead[:, None] - rightward * left[:, None]
        target = torch.cat([place, high[:, None]], 1)
        self.target = torch.where(mask[:, None], target, self.target)
        self.left_hand = torch.where(mask, left > 0, self.left_hand)
        low, high_s = self.down_s
        up_at = (low + (high_s - low) * torch.rand(n, device=r.device)) * DECISION_HZ
        # Now and then it is told to stand at once, or soon after kneeling.
        up_at = torch.where(torch.rand(n, device=r.device) < 0.1, 0.0, up_at)
        self.up_at = torch.where(mask, up_at.long(), self.up_at)
        r.place(mask, qpos, 0 * r.qvel, qpos[:, r._q].clone())
        self._last.masked_fill_(mask[:, None], 0.0)
        self._still.masked_fill_(mask, 0.0)
        self.reached.masked_fill_(mask, 0.0)
        self.knee_mps.masked_fill_(mask, 0.0)
        self.episode_length_buf.masked_fill_(mask, 0)
        r.forward()
        self._hand_was = torch.where(mask[:, None], self.hand(), self._hand_was)
        self._knee_was = torch.where(mask[:, None], r.geom_pos[:, self._knees, 2], self._knee_was)

    def hand(self) -> torch.Tensor:
        """Between the pads of the hand that picks."""
        r = self.robots
        pads = self._pads[torch.where(self.left_hand, 0, 1)]
        at = r.geom_pos.gather(1, pads[..., None].expand(-1, -1, 3))
        return at.mean(1)

    def down(self) -> torch.Tensor:
        return (self.episode_length_buf < self.up_at).float()

    def _wish(self) -> torch.Tensor:
        """Ahead and left as the trunk is turned, and up, as `walker.rs` gets it."""
        r = self.robots
        off = self.target - r.qpos[:, :3]
        ahead = torch.nn.functional.normalize(rotation(r.qpos[:, 3:7])[:, :2, 1], dim=1)
        left = torch.stack([-ahead[:, 1], ahead[:, 0]], 1)
        seen = [(off[:, :2] * ahead).sum(1), (off[:, :2] * left).sum(1), off[:, 2]]
        return torch.stack([*seen, self.down()], 1)

    def _row(self) -> torch.Tensor:
        return observe(self.robots, self._last, self.noise)

    def get_observations(self) -> TensorDict:
        r = self.robots
        feet = r.geom_pos[:, r.feet] - r.qpos[:, None, :3]
        way = torch.zeros(self.num_envs, len(WAYS), device=r.device)
        way[:, 0] = 1
        wish = self._wish()
        noisy = wish.clone()
        noisy[:, :3] += self.noise * 0.01 * torch.randn_like(noisy[:, :3])
        left = (self.episode_length_buf / self.max_episode_length)[:, None]
        truth = [r.qpos[:, 2:3], r.qvel[:, :3], feet.flatten(1), r.torques * 0.1, left]
        groups = {
            "policy": torch.cat([self._frames.flatten(1), way, noisy], 1),
            "critic": torch.cat([observe(r, self._last, 0.0), *truth, way, wish], 1),
        }
        return TensorDict(groups, batch_size=self.num_envs, device=self.device)

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        r = self.robots
        actions = actions.clamp(-6.0, 6.0)
        r.target.copy_((r.start + ACTION_RAD * actions).clamp(self._low, self._high))
        r.step()
        self.episode_length_buf += 1
        fell = check.fallen(r, self.checks)
        rewards, log = self._judge(actions, fell)
        self._last = actions.clone()
        late = self.episode_length_buf >= self.max_episode_length
        done = fell | late
        log["/fell"] = fell.float().mean()
        if late.any():
            log["/reached"] = (self.reached[late] > 0.5).float().mean()
            log["/stood again"] = (self._still[late] > 1.0).float().mean()
            log["/knee m/s"] = self.knee_mps[late].mean()
        self._restart(done)
        r.forward()
        row = self._row()
        frames = torch.cat([self._frames[:, 1:], row[:, None]], 1)
        self._frames = torch.where(done[:, None, None], row[:, None], frames)
        extras = {"time_outs": late & ~fell, "log": log}
        return self.get_observations(), rewards, done, extras

    def success(self) -> torch.Tensor:
        """Has held the hand still at the place, on a knee, for half a second."""
        return self.reached > 0.5

    def probes(self) -> dict[str, preflight.Probe]:
        r, every = self.robots, preflight.everyone(self)

        def kneeling() -> None:
            """On a knee, with the hand where it should be, and staying down."""
            poses = self._kneeling[
                torch.arange(self.num_envs, device=self.device) % len(self._kneeling)
            ]
            r.place(every, poses, 0 * r.qvel, poses[:, r._q].clone())
            r.forward()
            self.target = self.hand()
            self._hand_was = self.target.clone()
            self._knee_was = r.geom_pos[:, self._knees, 2]
            self.up_at.fill_(self.max_episode_length)

        def landing() -> None:
            kneeling()
            self._knee_was += 0.05

        def standing() -> None:
            self.up_at.zero_()

        def reached() -> None:
            kneeling()
            self.reached.fill_(0.6)

        return preflight.walking(self) | {
            "lower": kneeling,
            "kneels": kneeling,
            "near": kneeling,
            "precise": kneeling,
            "still": kneeling,
            "knees": landing,
            "hips": standing,
            "stance": standing,
            "calm": standing,
            "hip heat": preflight.as_is,
            preflight.SUCCESS: reached,
        }

    def _judge(self, actions: torch.Tensor, over: torch.Tensor) -> tuple[torch.Tensor, dict]:
        r = self.robots
        down = self.down()
        hand = self.hand()
        far = (hand - self.target).norm(dim=1)
        hand_mps = (hand - self._hand_was).norm(dim=1) * DECISION_HZ
        self._hand_was = hand
        knee = r.geom_pos[:, self._knees, 2]
        sink = ((self._knee_was - knee) * DECISION_HZ).clamp(min=0)
        knelt = check.knelt(r, self.checks, knee)
        landing = knelt & ~check.knelt(r, self.checks, self._knee_was)
        self._knee_was = knee
        self.knee_mps = torch.maximum(self.knee_mps, (sink * landing).amax(1))
        near = (knee - self.checks.knee_pad_m < 0.03).float()
        hard = ((sink - self.safe_knee_mps).clamp(min=0) * near).square().sum(1)
        precise = torch.exp(-((far / 0.03) ** 2))
        kneels = knelt.float().mean(1)
        # Bowing reaches the floor too, at the hips' peak torque: precision counts on a knee.
        precise = precise * (kneels > 0)
        self.reached = torch.where(
            (far < 0.03) & (hand_mps < 0.05) & (down > 0) & (kneels > 0),
            self.reached + 1 / DECISION_HZ,
            self.reached,
        )

        up = r.up[:, 2]
        height = r.qpos[:, 2]
        off = (r.angles - r.start).square().mean(1)
        under = feet_under(r, self._foot_up)
        hips = ((height - SIT_M) / (self.stand_m - SIT_M)).clamp(0, 1.02)
        stance = hips.square() * under * torch.exp(-off / 0.1) * up.clamp(0, 1)
        calm = torch.exp(-(r.qvel[:, :6].square().sum(1) + 0.05 * r.speeds.square().sum(1)))
        beyond = (r.low + 0.02 - r.angles).clamp(0) + (r.angles - r.high + 0.02).clamp(0)
        # Bringing the hand nearer counts mostly on a knee, so that bowing doesn't pay.
        first = 0.2 + 0.8 * (kneels > 0).float() if self.knee_first else 1.0
        w = self.weights
        parts = {
            "lower": w["lower"] * down * (1 - far / 0.8).clamp(0, 1) * first,
            "kneels": w["kneels"] * down * kneels,
            "near": w["near"] * down * torch.exp(-((far / 0.15) ** 2)) * first,
            "precise": w["precise"] * down * precise,
            "still": w["still"] * down * precise * torch.exp(-((hand_mps / 0.05) ** 2)),
            "upright": w["upright"] * up,
            "knees": w["knees"] * hard,
            "hips": w["hips"] * (1 - down) * hips * (0.2 + 0.8 * under),
            "stance": w["stance"] * (1 - down) * stance,
            "calm": w["calm"] * (1 - down) * stance * calm,
            "jerk": w["jerk"] * (actions - self._last).square().sum(1),
            "torque": w["torque"] * (r.torques / r.limits).square().sum(1),
            # A motor warms with the square of its current: the hips held the bow and got hot.
            "hip heat": w["hip heat"] * (r.torques / r.limits)[:, self._hips].square().sum(1),
            "speed": w["speed"] * r.speeds.square().sum(1),
            "limits": w["limits"] * beyond.sum(1),
            "itself": w["itself"] * r.touches(boxes=False).clamp(max=5),
        }
        total = sum(parts.values())
        assert isinstance(total, torch.Tensor)
        standing = (up > 0.95) & (height > 0.9 * self.stand_m) & (off < 0.04) & (down == 0)
        self._still = torch.where(standing, self._still + 1 / DECISION_HZ, 0.0)
        self.parts = parts
        log = {f"/reward {name}": value.nan_to_num().mean() for name, value in parts.items()}
        return torch.where(over, -10.0, 0.1 * total).nan_to_num(), log


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        -1,
    )


def mirrored(
    env: Kneel, obs: TensorDict | None, actions: torch.Tensor | None
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """As getting up, with the target on the other side."""
    across = torch.tensor(getattr(env, "ACROSS", (1.0, -1.0, 1.0, 1.0)), device=env.device)
    if obs is not None:
        policy, critic = obs["policy"], obs["critic"]
        own, wish = policy[:, :-TARGET], policy[:, -TARGET:] * across
        joints = env.num_actions
        width = 6 + 3 * joints
        head, truth, wished = (
            critic[:, :width],
            critic[:, width : -TARGET - len(WAYS)],
            critic[:, -TARGET:],
        )
        height, speed, feet, torques, left = truth.split([1, 3, 6, joints, 1], 1)
        flip = torch.tensor([-1.0, 1, 1], device=env.device)
        feet = (feet.reshape(-1, 2, 3).flip(1) * flip).flatten(1)
        r = env.robots
        torques = torques[:, r.mirror] * r.mirror_sign
        swapped, _ = getup_mirrored_row(env, head)
        way = critic[:, -TARGET - len(WAYS) : -TARGET]
        other = TensorDict(
            {
                "policy": torch.cat([getup_frames(env, own), wish], 1),
                "critic": torch.cat(
                    [swapped, height, speed * flip, feet, torques, left, way, wished * across], 1
                ),
            },
            obs.batch_size,
        )
        obs = TensorDict.cat([obs, other.to(obs.device)], 0)
    if actions is not None:
        r = env.robots
        actions = torch.cat([actions, actions[..., r.mirror] * r.mirror_sign], 0)
    return obs, actions


def getup_mirrored_row(env: Kneel, row: torch.Tensor) -> tuple[torch.Tensor, None]:
    r, joints = env.robots, env.num_actions
    up, gyro, *rest = row.split([3, 3, joints, joints, joints], -1)
    up = up * torch.tensor([1.0, -1, 1], device=env.device)
    gyro = gyro * torch.tensor([-1.0, 1, -1], device=env.device)
    rest = [v[..., r.mirror] * r.mirror_sign for v in rest]
    return torch.cat([up, gyro, *rest], -1), None


def getup_frames(env: Kneel, own: torch.Tensor) -> torch.Tensor:
    """The frames and the way, mirrored."""
    frames, way = own[:, : -len(WAYS)], own[:, -len(WAYS) :]
    row = getup_mirrored_row(env, frames.reshape(len(frames), FRAMES, -1))[0]
    return torch.cat([row.flatten(1), way], 1)
