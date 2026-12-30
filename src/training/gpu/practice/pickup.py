"""Picking a block up from a table and holding it up: `TablePick` of the training module (ADR 0034),
with tries that begin with the block already between the pads of a hand, so that lifting is learnt
before reaching (a reverse curriculum).

The teacher knows where the block and the table are from the simulator, not from the camera.

Not trained yet: a scripted lift from these starts does not raise the block in the practice (the
hand ends on the table when the robot settles), so no reward can teach it. The warehouse of the
example uses a script instead (`src/carry.rs`).

task = "training.gpu.practice.pickup:Pickup"
"""

from typing import Any

import torch

from training.gpu import preflight
from training.gpu.table import IN_M, TablePick, width_m, yaw_quat

BELOW_M = 0.05
"""In a try that begins gripped, the top of the table is this far below the pads, or more."""
LOWER_M = 0.03
AHEAD_M = (0.27, 0.6)
"""How far ahead of the trunk a hand may hold the block at the start."""
CLEAR_M = 0.2
"""From the trunk to the table's near edge, at least."""
TALLEST_M = 0.045
"""Half the height of a block that begins gripped: taller ones would stand in the table."""
LOWEST_M = 0.3
"""The lowest top of a table under a block that begins gripped."""
LEVEL = 0.2
"""How far the jaws' closing direction may be from level."""


class Pickup(TablePick):
    """`gripped` is the share of tries that begin with the block in a hand, just above the table.
    With `arms_peak`, the arms may give their peak torque, as they do in robots-gym while an
    operator holds them."""

    def __init__(
        self,
        robot: dict[str, Any],
        num_envs: int,
        gripped: float = 0.5,
        arms_peak: bool = True,
        **settings: Any,
    ) -> None:
        self._share, self._bank = 0.0, None
        super().__init__(robot, num_envs, **settings)
        r = self.robots
        if arms_peak:
            most = r.physics.own("actuator_forcerange")
            for i in self._arm.tolist():
                joint = r.joints[i]
                peak = joint.get("peak_torque_nm") or joint["torque_limit_nm"]
                peak *= joint["gear_efficiency"]
                most[:, i, 0], most[:, i, 1] = -peak, peak
            r._most = most.clone()
        self._bank = self._holds()
        self._share = gripped
        self._restart(preflight.everyone(self))
        r.forward()
        self._frames = self._row()[:, None].repeat(1, self._frames.shape[1], 1)

    def _arms_out(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Random poses with one forearm held ahead, near the body, and which hand that is. Farther
        out, the walk falls: with a random arm out 55 % fell in 3 s, with the forearm ahead 16 %."""
        r, device = self.robots, self.device
        u = torch.rand(n, 5, device=device)
        left = torch.stack(
            [0.3 - 0.9 * u[:, 0], 0.3 * u[:, 1], 0.3 * (2 * u[:, 2] - 1),
             1.1 + 0.47 * u[:, 3], -0.5 * u[:, 4]], 1,
        )  # fmt: skip
        side = torch.randint(0, 2, (n,), device=device)
        ours = self._arm[:5]
        theirs = torch.as_tensor(r.mirror, device=device)[ours]
        mirrored = left * r.mirror_sign[ours]
        pose = r.start[self._arm].repeat(n, 1)
        # The right arm's joints come after the left's, in the same order.
        assert theirs.tolist() == self._arm[5:].tolist()
        pose[:, :5] = torch.where(side[:, None] == 0, left, pose[:, :5])
        pose[:, 5:] = torch.where(side[:, None] == 1, mirrored, pose[:, 5:])
        return pose.clamp(self._arm_low, self._arm_high), side

    def _gap(self, side: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The middle between the pads of each robot's hand `side`, and the way from the fixed pad
        to the one that moves, as the simulator has them after `forward`."""
        r = self.robots
        which = torch.arange(self.num_envs, device=self.device)
        pads = r.geom_pos[:, self._pads][which, side]
        across = pads[:, 1] - pads[:, 0]
        return pads.mean(1), torch.nn.functional.normalize(across, dim=1)

    def _holds(self, rounds: int = 6) -> dict[str, torch.Tensor]:
        """Poses in which a hand can hold a block that stands upright over a table without the
        robot touching the table: tried here, with a wide table."""
        r, n = self.robots, self.num_envs
        everyone = preflight.everyone(self)
        found: dict[str, list[torch.Tensor]] = {}
        for _ in range(rounds):
            pose, side = self._arms_out(n)
            qpos = self._stand.repeat(n, 1)
            qpos[:, r._q[self._arm]] = pose
            qpos[:, r.hand_q] = (self._jaw_low + self._jaw_high) / 2
            r.place(everyone, qpos, 0 * r.qvel, qpos[:, r._q].clone())
            r.forward()
            middle, normal = self._gap(side)
            ahead = middle[:, 1]
            top = middle[:, 2] - BELOW_M
            near = (ahead - IN_M[1]).clamp(min=CLEAR_M)
            deep = 0.4
            at = torch.stack([0 * top, near + deep, top / 2], 1)[:, None]
            half = torch.stack([0 * top + 0.6, 0 * top + deep, top / 2], 1)[:, None]
            r.furnish(everyone, at, yaw_quat(0 * top)[:, None], half)
            r.forward()
            good = (
                (normal[:, 2].abs() < LEVEL)
                & (ahead > AHEAD_M[0])
                & (ahead < AHEAD_M[1])
                & (top > LOWEST_M + LOWER_M)
                & (r.touches(boxes=True) == 0)
            )
            for name, value in (("pose", pose), ("side", side)):
                found.setdefault(name, []).append(value[good])
        bank = {name: torch.cat(values) for name, values in found.items()}
        if not len(bank["pose"]):
            raise ValueError("no pose holds a block over a table")
        return bank

    def _restart(self, mask: torch.Tensor) -> None:
        super()._restart(mask)
        if not self._bank or not self._share:
            return
        chosen = mask & (torch.rand(self.num_envs, device=self.device) < self._share)
        if chosen.any():
            self._begin_gripped(chosen)

    def _begin_gripped(self, mask: torch.Tensor) -> None:
        """The robots in `mask` begin with the block between the pads of a hand, over a table that
        stands straight in front of them."""
        r, n, device = self.robots, self.num_envs, self.device
        bank = self._bank
        assert bank is not None
        u = lambda: torch.rand(n, device=device)  # noqa: E731
        pick = torch.randint(0, len(bank["pose"]), (n,), device=device)
        pose, side = bank["pose"][pick], bank["side"][pick]
        chosen = mask[:, None]
        heading = 2 * torch.atan2(r.qpos[:, 6], r.qpos[:, 3])
        front = torch.stack([-torch.sin(heading), torch.cos(heading)], 1)
        half = self._block_half.clone()
        half[:, 2].clamp_(max=TALLEST_M)

        which = torch.arange(n, device=device)
        gripper = self._grippers[side]
        lo, hi = self._jaw_low[side].clone(), self._jaw_high[side].clone()
        for _ in range(20):
            jaw = (lo + hi) / 2
            below = width_m(gripper, jaw) < 2 * half[:, 0] - 0.001
            lo, hi = torch.where(below, jaw, lo), torch.where(below, hi, jaw)
        jaws = torch.zeros(n, 2, device=device)
        jaws[which, side] = (lo + hi) / 2

        # The arm and the jaw first: the block goes where the simulator then has the pads.
        arm_q = r._q[self._arm]
        r.qpos[:, arm_q] = torch.where(chosen, pose, r.qpos[:, arm_q])
        r.qvel[:, r._v[self._arm]] = torch.where(chosen, 0.0, r.qvel[:, r._v[self._arm]])
        r.qpos[:, r.hand_q] = torch.where(chosen, jaws, r.qpos[:, r.hand_q])
        r.forward()
        block, normal = self._gap(side)
        middle = block[:, :2]
        block_yaw = torch.atan2(normal[:, 1], normal[:, 0])

        ahead = ((middle - r.qpos[:, :2]) * front).sum(1)
        inward = IN_M[0] + (IN_M[1] - IN_M[0]) * u()
        inward = torch.minimum(inward, ahead - CLEAR_M)
        top = block[:, 2] - BELOW_M - LOWER_M * u()
        across, deep = self._table[:, 4], self._table[:, 5]
        table_at = middle + front * (deep - inward)[:, None]
        table = torch.stack([table_at[:, 0], table_at[:, 1], heading, top, across, deep], 1)
        chosen = mask[:, None]
        self._table = torch.where(chosen, table, self._table)
        self._block_half = torch.where(chosen, half, self._block_half)
        r.shape_things(mask, half[:, None])
        at = torch.cat([table_at, (top / 2)[:, None]], 1)[:, None]
        size = torch.stack([across, deep, top / 2], 1)[:, None]
        r.furnish(mask, at, yaw_quat(heading)[:, None], size)
        rest = torch.cat([middle, (top + half[:, 2] + 0.002)[:, None]], 1)
        self._rest = torch.where(chosen, rest, self._rest)

        q = r.thing_q[0]
        place = torch.cat([block, yaw_quat(block_yaw)], 1)
        r.qpos[:, q : q + 7] = torch.where(chosen, place, r.qpos[:, q : q + 7])
        self._arm_at = torch.where(chosen, pose, self._arm_at)
        r.target[:, self._arm] = self._arm_at
        self._jaw_at = torch.where(chosen, jaws, self._jaw_at)
        r.hand_target.copy_(self._jaw_at)
        # What it said last holds the block: zeros would open the hand at once.
        act = torch.zeros_like(self._act)
        act[:, 3:13] = ((pose - r.start[self._arm]) / self.ARM_REACH).clamp(-1, 1)
        act[which, 13 + side] = -1.0
        self._act = torch.where(chosen, act, self._act)
        r.physics.restart(mask)

    ARM_REACH = 1.5
    """`table.ARM_REACH_RAD`."""
