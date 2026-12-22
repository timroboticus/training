"""Picking a block up from a table (ADR 0034), the teacher: it knows where the block and the
table are.

It says what an operator of the humanoid with hands says in robots-gym: how to walk (the walking
network and our frozen `legs.bin` walk), the angles of the arms (turned there at 2 rad/s, as
`walker.rs` does) and how wide each gripper is. Where it stands and how it reaches, it finds itself.
"""

import math
from pathlib import Path
from typing import Any

import torch
from tensordict import TensorDict

from training.gpu import checks as check
from training.gpu import preflight
from training.gpu.contract import HUMANOID
from training.gpu.curriculum import Pace
from training.gpu.legs import ARM_RAD_S, FRAMES, Legs
from training.gpu.robots import DECISION_HZ, Network, rotation
from training.gpu.stairs import MOST, WALK_RAD

WALK = tuple(HUMANOID["legs_full"][i] for i in (0, 2, 1))
"""What an action of 1 asks of the walk: ahead (m/s), to the left (m/s), turning left (rad/s)."""
ARM_REACH_RAD = 1.5
"""The arms' actions count from where walking holds them, this far for 1, within their ends."""
SQUEEZE_M = HUMANOID["squeeze_m"]
JAW_RAD_S = 6.0
TOP_M = (0.45, 0.85)
TABLE_HALF_M = ((0.2, 0.6), (0.2, 0.4))
"""Across and deep."""
BLOCK_HALF_M = ((0.015, 0.04), (0.015, 0.04), (0.025, 0.06))
IN_M = (0.05, 0.25)
"""From the table's near edge to the block's middle."""


def grippers(hands: list[dict[str, Any]], device: Any) -> torch.Tensor:
    """For each hand, its `width` in its roles: `pad_m` (along and across) and `face_m`."""
    return torch.tensor([[*h["pad_m"], h["face_m"]] for h in hands], device=device)


def width_m(gripper: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Between the pads, as the `width` of a hand's roles has it."""
    along, across, face = gripper.unbind(-1)
    return along * torch.sin(angle) + across * torch.cos(angle) + face


def jaw_angle(
    gripper: torch.Tensor, share: torch.Tensor, low: torch.Tensor, high: torch.Tensor
) -> torch.Tensor:
    """The jaw's angle for a gripper's action as `walker.rs` turns it: 0 presses shut, 1 is open."""
    widest = width_m(gripper, high - 0.03)
    narrowest = width_m(gripper, low) - SQUEEZE_M
    wanted = narrowest + share * (widest - narrowest)
    lo, hi = low - 0.5 + 0 * share, high + 0 * share
    for _ in range(20):
        middle = (lo + hi) / 2
        below = width_m(gripper, middle) < wanted
        lo, hi = torch.where(below, middle, lo), torch.where(below, hi, middle)
    return (lo + hi) / 2


def yaw_quat(yaw: torch.Tensor) -> torch.Tensor:
    zero = torch.zeros_like(yaw)
    return torch.stack([torch.cos(yaw / 2), zero, zero, torch.sin(yaw / 2)], -1)


class TablePick(Legs):
    """An environment for rsl-rl."""

    REWARD = {
        "near": 1.0, "open": 0.3, "shut": 1.0, "facing": 0.3, "touch": 0.5, "grip": 2.0,
        "lift": 30.0, "held": 3.0, "pushed": -2.0, "bumps": -0.2, "change": -0.05, "beyond": -0.5,
    }  # fmt: skip
    PACE = Pace(start=(0.0, 0.0), up=0.05, down=0.02)
    """Tables further away and turned more."""

    def __init__(
        self,
        robot: dict[str, Any],
        num_envs: int,
        legs: str | None = None,
        episode_s: float = 15.0,
        spread: bool = True,
        seed: int = 0,
        checks: dict[str, Any] | None = None,
        reward: dict[str, float] | None = None,
        curriculum: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            robot, num_envs, episode_s, spread, seed, boxes=1, things=1, contacts=80,
            checks=checks, reward=reward, curriculum=curriculum,
        )  # fmt: skip
        r, n, device = self.robots, num_envs, self.device
        self.legs = Network(Path(legs), device) if legs else None
        names = [j["name"] for j in r.joints]
        self._arm = torch.tensor(
            [i for i, m in enumerate(names) if m in r.roles.arm_joints], device=device
        )
        self._arm_low, self._arm_high = r.low[self._arm], r.high[self._arm]
        jaws = r.host.jnt_range[[r.host.joint(h["joint"]).id for h in r.roles.hands]]
        self._jaw_low, self._jaw_high = torch.tensor(jaws.T, device=device, dtype=torch.float32)
        self._pads = check.pads(r)
        self._grippers = grippers(r.roles.hands, device)
        self.num_actions = 3 + len(self._arm) + 2
        # Random steps near a table knock it over; random arms only miss.
        self.noise_shares = (0.3, 0.3, 0.3) + (1.0,) * (self.num_actions - 3)
        self._act = torch.zeros(n, self.num_actions, device=device)
        self._arm_at = r.start[self._arm].repeat(n, 1)
        self._jaw_at = torch.zeros(n, 2, device=device)
        self._table = torch.zeros(n, 6, device=device)
        """Middle on the floor plan, yaw, top, half across and deep."""
        self._block_half = torch.zeros(n, 3, device=device)
        self._rest = torch.zeros(n, 3, device=device)
        self._held_s = torch.zeros(n, device=device)
        self._ready = True
        self._restart(torch.ones(n, dtype=torch.bool, device=device))
        r.forward()
        self._frames = self._row()[:, None].repeat(1, FRAMES, 1)

    def _restart(self, mask: torch.Tensor) -> None:
        super()._restart(mask)
        if not getattr(self, "_ready", False):
            return
        r, n, device = self.robots, self.num_envs, self.device
        u = lambda *shape: torch.rand(*shape, device=device)  # noqa: E731
        heading = 2 * torch.atan2(r.qpos[:, 6], r.qpos[:, 3])
        front = torch.stack([-torch.sin(heading), torch.cos(heading)], 1)
        level = self.level.values
        turn = (2 * u(n) - 1) * (0.3 + 1.2 * level)
        way = torch.stack(
            [front[:, 0] * torch.cos(turn) - front[:, 1] * torch.sin(turn),
             front[:, 0] * torch.sin(turn) + front[:, 1] * torch.cos(turn)], 1,
        )  # fmt: skip
        # Within reach at first, further as it gets better.
        far = 0.25 + (0.35 + 1.4 * level) * u(n)
        across = TABLE_HALF_M[0][0] + (TABLE_HALF_M[0][1] - TABLE_HALF_M[0][0]) * u(n)
        deep = TABLE_HALF_M[1][0] + (TABLE_HALF_M[1][1] - TABLE_HALF_M[1][0]) * u(n)
        top = TOP_M[0] + (TOP_M[1] - TOP_M[0]) * u(n)
        middle = r.qpos[:, :2] + way * (far + deep)[:, None]
        # Its deep axis points at the robot, give or take.
        yaw = torch.atan2(-way[:, 0], way[:, 1]) + 0.3 * (2 * u(n) - 1)
        table = torch.stack([middle[:, 0], middle[:, 1], yaw, top, across, deep], 1)
        self._table = torch.where(mask[:, None], table, self._table)
        at = torch.cat([middle, (top / 2)[:, None]], 1)[:, None]
        half = torch.stack([across, deep, top / 2], 1)[:, None]
        r.furnish(mask, at, yaw_quat(yaw)[:, None], half)

        block = torch.stack([lo + (hi - lo) * u(n) for lo, hi in BLOCK_HALF_M], 1)
        self._block_half = torch.where(mask[:, None], block, self._block_half)
        r.shape_things(mask, block[:, None])
        # Near the edge that faces the robot: along the table's deep axis, toward it.
        deep_axis = torch.stack([-torch.sin(yaw), torch.cos(yaw)], 1)
        side_axis = torch.stack([torch.cos(yaw), torch.sin(yaw)], 1)
        sign = -torch.sign((deep_axis * way).sum(1))
        inward = IN_M[0] + (IN_M[1] - IN_M[0]) * u(n)
        along = (2 * u(n) - 1) * (across - 0.06).clamp(min=0)
        spot = middle + deep_axis * (sign * (deep - inward))[:, None] + side_axis * along[:, None]
        rest = torch.cat([spot, (top + block[:, 2] + 0.002)[:, None]], 1)
        self._rest = torch.where(mask[:, None], rest, self._rest)
        q = r.thing_q[0]
        place = torch.cat([rest, yaw_quat(2 * math.pi * u(n))], 1)
        r.qpos[:, q : q + 7] = torch.where(mask[:, None], place, r.qpos[:, q : q + 7])
        v = r.thing_v[0]
        r.qvel[:, v : v + 6] = torch.where(mask[:, None], 0.0, r.qvel[:, v : v + 6])
        self._arm_at = torch.where(mask[:, None], r.start[self._arm], self._arm_at)
        self._jaw_at = torch.where(mask[:, None], 0.0, self._jaw_at)
        r.hand_target.copy_(self._jaw_at)
        self._act = torch.where(mask[:, None], 0.0, self._act)
        self._held_s = torch.where(mask, 0.0, self._held_s)

    # What it knows

    def _frame(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The trunk's place, and its ahead and left on the floor plan."""
        r = self.robots
        front = torch.nn.functional.normalize(rotation(r.qpos[:, 3:7])[:, :2, 1], dim=1)
        left = torch.stack([-front[:, 1], front[:, 0]], 1)
        return r.qpos[:, :3], front, left

    def _local(self, points: torch.Tensor) -> torch.Tensor:
        """Ahead, left and up of the trunk's origin, as the trunk is turned (not tilted)."""
        at, front, left = self._frame()
        off = points - at.reshape(len(at), *[1] * (points.dim() - 2), 3)
        shape = [len(at)] + [1] * (points.dim() - 2) + [2]
        return torch.stack(
            [(off[..., :2] * front.reshape(shape)).sum(-1),
             (off[..., :2] * left.reshape(shape)).sum(-1), off[..., 2]], -1,
        )  # fmt: skip

    def _hands(self) -> torch.Tensor:
        return self.robots.geom_pos[:, self._pads].mean(2)

    def _block(self) -> tuple[torch.Tensor, torch.Tensor]:
        r, q = self.robots, self.robots.thing_q[0]
        return r.qpos[:, q : q + 3], r.qpos[:, q + 3 : q + 7]

    def _between(self, block: torch.Tensor) -> torch.Tensor:
        """For each hand, whether the thing's middle is between its two pads."""
        pads = self.robots.geom_pos[:, self._pads]
        fixed, moving = pads[:, :, 0], pads[:, :, 1]
        across = moving - fixed
        off = block[:, None] - fixed
        t = (off * across).sum(-1) / across.square().sum(-1).clamp(min=1e-6)
        aside = (off - t[..., None] * across).norm(dim=-1)
        return (t > 0.1) & (t < 0.9) & (aside < 0.03)

    def gripped(self) -> torch.Tensor:
        """Whether a hand holds the thing between both its pads."""
        return check.gripped(self._touching())

    def _touching(self) -> torch.Tensor:
        """Which pads of each hand touch the block."""
        return check.pads_touching(self.robots, self.robots.things)

    def success(self) -> torch.Tensor:
        """Held up for a second."""
        return self._held_s > 1.0

    def probes(self) -> dict[str, preflight.Probe]:
        r, q = self.robots, self.robots.thing_q[0]
        squeeze = torch.zeros(self.num_envs, self.num_actions, device=self.device)
        squeeze[:, 13:15] = -1.0

        def grip() -> torch.Tensor:
            """A cube as wide as the first hand's jaws are apart, and a little more, between its
            pads, as `width_m` has the gripper."""
            width = width_m(self._grippers[0], r.qpos[:, r.hand_q[0]])
            half = (width / 2 + 0.002)[:, None, None].expand(-1, 1, 3)
            r.shape_things(preflight.everyone(self), half)
            r.qpos[:, q : q + 3] = r.geom_pos[:, self._pads[0]].mean(1)
            r.qpos[:, q + 3 : q + 7] = torch.tensor([1.0, 0, 0, 0], device=self.device)
            r.forward()
            self._jaw_at = r.qpos[:, r.hand_q].clone()
            return squeeze

        def lifted() -> torch.Tensor:
            grip()
            self._rest[:, 2] = r.qpos[:, q + 2] - 0.1
            return squeeze

        def coming() -> torch.Tensor:
            r.qpos[:, r.hand_q] = self._jaw_high
            self._jaw_at = self._jaw_high.repeat(self.num_envs, 1)
            r.qpos[:, q : q + 3] = r.geom_pos[:, self._pads[0]].mean(1)
            r.qpos[:, q + 2] += 0.1
            r.forward()
            return -squeeze

        def pushed() -> None:
            self._rest[:, :2] += 0.1

        def held() -> torch.Tensor:
            lifted()
            self._held_s.fill_(1.5)
            return squeeze

        return {
            "near": preflight.as_is,
            "open": coming,
            "shut": grip,
            "facing": preflight.as_is,
            "touch": grip,
            "grip": grip,
            "lift": lifted,
            "held": lifted,
            "pushed": pushed,
            "bumps": lambda: preflight.boxed(r, r.feet[0]),
            "change": preflight.shaken(self),
            "beyond": lambda: 2 * squeeze,
            preflight.SUCCESS: held,
        }

    def _known(self) -> torch.Tensor:
        r = self.robots
        at, front, _ = self._frame()
        block, block_quat = self._block()
        facing = torch.atan2(front[:, 1], front[:, 0]) - math.pi / 2
        block_yaw = 2 * torch.atan2(block_quat[:, 3], block_quat[:, 0]) - facing
        table_yaw = self._table[:, 2] - facing
        table_at = torch.cat([self._table[:, :2], self._table[:, 3:4]], 1)
        hands = self._local(self._hands())
        thing = self._local(block)
        arms = (r.angles[:, self._arm] - self._arm_low) / (self._arm_high - self._arm_low) * 2 - 1
        columns = [
            thing, torch.sin(2 * block_yaw)[:, None], torch.cos(2 * block_yaw)[:, None],
            self._block_half * 10, self._local(table_at), torch.sin(table_yaw)[:, None],
            torch.cos(table_yaw)[:, None], self._table[:, 4:] * 2, hands.flatten(1),
            (thing[:, None] - hands).flatten(1) * 3, r.qpos[:, r.hand_q], arms,
            r.speeds[:, self._arm] * 0.1, r.gyro * 0.3, r.up, at[:, 2:3],
            self._touching().flatten(1).float(), ((block[:, 2] - self._rest[:, 2]) * 10)[:, None],
            self._act, (self.episode_length_buf / self.max_episode_length)[:, None],
        ]  # fmt: skip
        return torch.cat(columns, 1)

    def get_observations(self) -> TensorDict:
        r = self.robots
        known = self._known().nan_to_num()
        v = r.thing_v[0]
        critic = torch.cat([known, r.qvel[:, v : v + 6] * 0.3, self._frames[:, -1]], 1)
        groups = {"policy": known, "critic": critic.nan_to_num()}
        return TensorDict(groups, batch_size=self.num_envs, device=self.device)

    # What it does

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        r = self.robots
        a = actions.clamp(-1.0, 1.0)
        # Beyond its end an action changes nothing, so trying a little less would teach nothing.
        beyond = (actions.abs() - 1.0).clamp(min=0).square().sum(1)
        change = (a - self._act).square().sum(1)
        self._act = a
        self._wish = a[:, :3] * torch.tensor(WALK, device=self.device)
        row = self._row()
        self._frames = torch.cat([self._frames[:, :-1], row[:, None]], 1)
        corrections = self.legs(self._frames.flatten(1)) if self.legs else 0.0
        self._raw = self._base + corrections
        whole = self._raw.clamp(-MOST, MOST)
        r.target.copy_(r.start + WALK_RAD * whole)
        goal = (r.start[self._arm] + ARM_REACH_RAD * a[:, 3:13]).clamp(
            self._arm_low, self._arm_high
        )
        most = ARM_RAD_S / DECISION_HZ
        self._arm_at = self._arm_at + (goal - self._arm_at).clamp(-most, most)
        r.target[:, self._arm] = self._arm_at
        jaws = jaw_angle(self._grippers, (a[:, 13:15] + 1) / 2, self._jaw_low, self._jaw_high)
        most = JAW_RAD_S / DECISION_HZ
        self._jaw_at = self._jaw_at + (jaws - self._jaw_at).clamp(-most, most)
        r.hand_target.copy_(self._jaw_at)
        r.step()
        r.forward()
        self.episode_length_buf += 1

        block, _ = self._block()
        fell = check.fallen(r, self.checks)
        dropped = block[:, 2] < self._table[:, 3] - 0.05
        touching = self._touching()
        gripped = check.gripped(touching)
        lift = (block[:, 2] - self._rest[:, 2]).clamp(0.0, 0.15)
        held = check.lifted(lift, gripped, self.checks)
        self._held_s = torch.where(held, self._held_s + 1 / DECISION_HZ, 0.0)
        apart = (self._hands() - block[:, None]).norm(dim=-1)
        near = apart.amin(1)
        jaws = (r.qpos[:, r.hand_q] - self._jaw_low) / (self._jaw_high - self._jaw_low)
        # Open on the way to the thing, to go round it, and shut once it is between the pads.
        between = self._between(block)
        coming = (apart < 0.15) & ~between
        opening = (jaws * coming).amax(1) * ~gripped
        closing = ((1 - jaws) * between).amax(1)
        thing = self._local(block)
        facing = thing[:, 0] / thing[:, :2].norm(dim=1).clamp(min=1e-3)
        moved = (block[:, :2] - self._rest[:, :2]).norm(dim=1) * ~gripped
        w = self.weights
        parts = {
            "near": w["near"]
            * (-0.5 * near.clamp(max=3.0) + torch.exp(-near / 0.1) + torch.exp(-near / 0.03)),
            "open": w["open"] * opening,
            "shut": w["shut"] * closing,
            "facing": w["facing"] * facing,
            "touch": w["touch"] * touching.flatten(1).float().sum(1),
            "grip": w["grip"] * gripped,
            "lift": w["lift"] * lift * gripped,
            "held": w["held"] * held,
            "pushed": w["pushed"] * moved.clamp(max=0.3),
            "bumps": w["bumps"] * r.touches(boxes=True).clamp(max=5),
            "change": w["change"] * change,
            "beyond": w["beyond"] * beyond,
        }
        total = sum(parts.values())
        assert isinstance(total, torch.Tensor)
        reward = 0.1 * total
        reward = torch.where(fell, -5.0, torch.where(dropped, -3.0, reward)).nan_to_num()
        self.parts = parts
        log = {f"/reward {k}": v.float().nan_to_num().mean() for k, v in parts.items()}

        late = self.episode_length_buf >= self.max_episode_length
        done = fell | dropped | late
        self.level.update(done, self.success())
        log["/falls per minute"] = fell.float().mean() * 60 * DECISION_HZ
        log["/gripped"] = gripped.float().mean()
        log["/between"] = between.any(1).float().mean()
        log["/held"] = held.float().mean()
        if late.any():
            log["/held at the end"] = (self._held_s[late] > 0.5).float().mean()
        log |= self.level.log()
        self._restart(done)
        r.forward()
        row = self._row()
        self._frames = torch.where(done[:, None, None], row[:, None], self._frames)
        return self.get_observations(), reward, done, {"time_outs": late & ~fell, "log": log}
