"""Picking up a block from a table, bringing it to a goal and letting go of it, with only what a
robot arm can measure and what its camera saw."""

from typing import Any

import numpy as np
import torch
from robots_gym import SO101, PickRule, WorldConfig
from tensordict import TensorDict

from training.gpu import preflight
from training.gpu.arm import DECISION_HZ, Arms, ours
from training.gpu.checks import Checks, broken, gripped, lifted, placed, weights
from training.gpu.scripted import ASIDE_RAD, pick
from training.gpu.spread import ARM

STEP_RAD = (0.08, 0.08, 0.08, 0.08, 0.08, 0.15)
"""Most that a decision changes the last target. `ArmPolicy` in robots-gym does the same."""
CAMERA_M = (0.0, 0.49, -0.542)
"""As in `so101.ron`, from the first joint."""
LOOK_STEPS = DECISION_HZ // 5
"""Between two pictures."""
SIDE_M = (0.03, 0.055)
OPEN_RAD = 0.9
PLACE_ERROR_M = 0.003
"""Standard deviation of where the camera sees a block, along each axis. 2.1 mm in the middle and
4.9 mm at most over 50 tables in robots-gym's simulator, with a little more for a camera
that isn't exactly where it should be."""
SIZE_ERROR_M = 0.002
TURN_ERROR_RAD = 0.06
CURRENT_A_PER_NM = 0.857
"""Of the STS3215 at 12 V: (2.7 - 0.18) A for 2.94 N·m."""


def observe(
    angles: torch.Tensor,
    speeds: torch.Tensor,
    currents: torch.Tensor,
    hand: torch.Tensor,
    points: torch.Tensor,
    goal: torch.Tensor,
    last: torch.Tensor,
    seen: torch.Tensor,
    box: torch.Tensor,
) -> torch.Tensor:
    """The same row as robots-gym's `PickTask.observe`. `seen` is a place and how long ago, NaN
    before the first time."""
    age = seen[:, 3:]
    sizes = torch.tensor([1.0, 1, 10, 10, 10], device=box.device)
    columns = [
        angles / 2, speeds / 3, currents, hand * 4, points, (goal - hand) * 5, last,
        (seen[:, :3] - hand) * 5, age.isfinite().float(), (age / 5).clamp(0, 1), box * sizes,
    ]  # fmt: skip
    return torch.cat(columns, 1).nan_to_num()


def box_of(half: torch.Tensor, turn: torch.Tensor) -> torch.Tensor:
    """What `thing_seen_box` says of a block, from its size and its own axes in the arm's frame."""
    narrow, other = half[:, :2].min(1), half[:, :2].amax(1)
    side = turn[torch.arange(len(half), device=half.device), narrow.indices][:, [0, 2]]
    side = side / side.norm(dim=1, keepdim=True).clamp(min=1e-6)
    side = torch.where(side[:, :1] < 0, -side, side)
    sizes = [2 * narrow.values, 2 * other, 2 * half[:, 2]]
    return torch.cat([side, torch.stack(sizes, 1)], 1)


class Pick:
    """An environment for rsl-rl."""

    CHECKS = Checks(placed_m=0.03, flat_m=0.005, calm_mps=0.02, lifted_m=0.0)
    """`placed_m` from the goal is the same as in robots-gym's `PickTask`."""
    REWARD = {
        "near": 0.5, "down": 0.1, "held": 0.5, "lifted": 0.5, "carried": 2.0, "lowered": 1.0,
        "there": 1.0, "open": 2.0, "leaves": 3.0, "placed": 4.0, "effort": -0.02, "torque": -0.02,
    }  # fmt: skip
    PREFLIGHT = {"scripted": 8}
    """Fewer tries of the scripted rule, for the few robots of the preflight."""

    def __init__(
        self,
        robot: dict[str, Any],
        num_envs: int,
        episode_s: float = 10.0,
        held_share: float = 0.3,
        scripted: int = 48,
        spread: bool = True,
        fails: float = 0.0,
        seed: int = 0,
        device: str | None = None,
        checks: dict[str, Any] | None = None,
        reward: dict[str, float] | None = None,
    ) -> None:
        torch.manual_seed(seed)
        self.checks = self.CHECKS.changed(checks)
        self.weights = weights(self.REWARD, reward)
        self.arms = a = Arms(robot, num_envs, ARM if spread else None, device=device)
        self.num_envs, self.num_actions = num_envs, len(a.joints)
        self.device, self.cfg = a.device, {}
        self.max_episode_length = int(episode_s * DECISION_HZ)
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=a.device)
        self.noise = 1.0 if spread else 0.0
        self.reach_m = robot["reach_m"]
        self._most = torch.tensor(STEP_RAD, device=a.device)
        self._eye = torch.tensor(CAMERA_M, device=a.device)
        self._goal = torch.zeros(num_envs, 3, device=a.device)
        self._still = torch.zeros(num_envs, device=a.device)
        self._held_start = torch.zeros(num_envs, dtype=torch.bool, device=a.device)
        self._last = torch.zeros(num_envs, self.num_actions, device=a.device)
        self._seen = torch.full((num_envs, 4), torch.nan, device=a.device)
        self._box = torch.full((num_envs, 5), torch.nan, device=a.device)
        self._error = torch.zeros(num_envs, 3, device=a.device)
        self._fails = fails
        self._dead = torch.full((num_envs,), -1, device=a.device)
        self._silent = torch.zeros(num_envs, dtype=torch.bool, device=a.device)
        self._dies_at = torch.zeros(num_envs, dtype=torch.long, device=a.device)
        self._held_share = held_share if scripted else 0.0
        if scripted:
            self._bank(robot, scripted, seed)
        self._restart(torch.ones(num_envs, dtype=torch.bool, device=a.device))
        a.forward()
        self._look(torch.ones(num_envs, dtype=torch.bool, device=a.device))

    def _bank(self, robot: dict[str, Any], count: int, seed: int) -> None:
        """Moments at which the scripted rule holds blocks of many sizes, so that what comes after
        grasping is practised from the beginning."""
        config = WorldConfig(robot=SO101, thing="block").build()
        rng = np.random.default_rng(seed)
        rows = []
        for i in range(count):
            found = pick(robot, config, seed + i, float(rng.uniform(*SIDE_M)))
            if found.placed:
                moments = [s for s in found.states if s[0] in ("lift", "carry", "lower")]
                rows += [np.concatenate([*s[1:], found.half_m]) for s in moments]
        if not rows:
            raise RuntimeError("the scripted rule holds nothing in MuJoCo")
        bank = torch.tensor(np.array(rows), device=self.device, dtype=torch.float32)
        host, joints = self.arms.host, self.num_actions
        self._held = bank.split([host.nq, host.nv, joints, 3], 1)

    def _anywhere(self, height: torch.Tensor) -> torch.Tensor:
        near, far = self.reach_m
        side = ASIDE_RAD * (2 * torch.rand(self.num_envs, device=self.device) - 1)
        out = near + (far - near) * torch.rand(self.num_envs, device=self.device)
        return torch.stack([out * side.sin(), height, -out * side.cos()], 1)

    def _restart(self, mask: torch.Tensor) -> None:
        a, n = self.arms, self.num_envs

        def rand(*shape: int) -> torch.Tensor:
            return torch.rand(n, *shape, device=self.device)

        # Most blocks are cubes, some are longer.
        side = SIDE_M[0] + (SIDE_M[1] - SIDE_M[0]) * rand(1)
        half = side.repeat(1, 3) / 2
        half[:, 1] *= torch.where(rand() < 0.3, 1 + rand(), 1.0)
        at = self._anywhere(half[:, 2])
        qpos = a.state(at, 2 * torch.pi * rand())
        qpos[:, a._q] += self.noise * 0.1 * (2 * rand(self.num_actions) - 1)
        qvel = torch.zeros_like(a.qvel)
        target = qpos[:, a._q].clone()
        held = rand() < self._held_share
        if self._held_share:
            row = torch.randint(len(self._held[0]), (n,), device=self.device)
            own = [values[row] for values in self._held]
            pairs = zip(own, (qpos, qvel, target, half), strict=True)
            qpos, qvel, target, half = (torch.where(held[:, None], x, y) for x, y in pairs)
        goal = self._anywhere(half[:, 2])
        b = a._block_q
        at = ours(qpos[:, b : b + 3] - a.base)
        for _ in range(5):
            close = (goal - at)[:, [0, 2]].norm(dim=1) < 0.08
            goal = torch.where((close & ~held)[:, None], self._anywhere(half[:, 2]), goal)
        a.shape(mask, half)
        a.place(mask, qpos, qvel, target)
        self._goal = torch.where(mask[:, None], goal, self._goal)
        self._held_start = torch.where(mask, held, self._held_start)
        self._still.masked_fill_(mask, 0.0)
        self._last = torch.where(mask[:, None], self._scaled(a.target), self._last)
        self._seen.masked_fill_(mask[:, None], torch.nan)
        self._box.masked_fill_(mask[:, None], torch.nan)
        # The same thing in the same light is seen wrong in the same way every time.
        error = self.noise * PLACE_ERROR_M * torch.randn(n, 3, device=self.device)
        self._error = torch.where(mask[:, None], error, self._error)
        # What it holds was seen where it took it from, some time ago.
        before = (mask & held)[:, None]
        old = torch.cat([self._anywhere(half[:, 2]), 1 + 4 * rand(1)], 1)
        self._seen = torch.where(before, old, self._seen)
        turn = 2 * torch.pi * rand()
        axes = torch.zeros(n, 3, 3, device=self.device)
        axes[:, 0, 0], axes[:, 0, 2] = turn.cos(), turn.sin()
        axes[:, 1, 0], axes[:, 1, 2] = -turn.sin(), turn.cos()
        self._box = torch.where(before, box_of(half, axes), self._box)
        self.episode_length_buf.masked_fill_(mask, 0)
        # In some, a joint fails, before or on the way: with its servo, which then says nothing,
        # or a link that it turns, as robots-gym's simulator does with `damage`.
        joint = torch.randint(self.num_actions, (n,), device=self.device)
        dead = torch.where(rand() < self._fails, joint, -1)
        later = (rand() < 0.5) * torch.randint(self.max_episode_length, (n,), device=self.device)
        self._dead = torch.where(mask, dead, self._dead)
        self._silent = torch.where(mask, rand() < 0.5, self._silent)
        self._dies_at = torch.where(mask, later, self._dies_at)

    def _failed(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Joints that have failed by now, and those of them that say nothing."""
        joints = torch.arange(self.num_actions, device=self.device)
        dead = (joints == self._dead[:, None]) & (self.episode_length_buf >= self._dies_at)[:, None]
        return dead, dead & self._silent[:, None]

    def _scaled(self, angles: torch.Tensor) -> torch.Tensor:
        """As an action of robots-gym."""
        a = self.arms
        return (2 * (angles - a.low) / (a.high - a.low) - 1).clamp(-1, 1)

    def _look(self, where: torch.Tensor) -> None:
        """Updates what the camera saw, unless the arm hides a part of it."""
        a = self.arms
        at = a.block()
        # It needs every angle to tell the arm from the thing.
        clear = where & ~a.hides(self._eye, at) & ~self._failed()[1].any(1)
        now = torch.cat([at + self._error, torch.zeros_like(at[:, :1])], 1)
        self._seen = torch.where(clear[:, None], now, self._seen)
        box = box_of(a.half, a.block_turn())
        turn = self.noise * TURN_ERROR_RAD * torch.randn(self.num_envs, device=self.device)
        cos, sin = turn.cos(), turn.sin()
        x, z = box[:, 0], box[:, 1]
        rough = box + self.noise * SIZE_ERROR_M * torch.randn_like(box)
        rough[:, 0], rough[:, 1] = cos * x - sin * z, sin * x + cos * z
        self._box = torch.where(clear[:, None], rough, self._box)

    def get_observations(self) -> TensorDict:
        a = self.arms
        hand, points, across = a.hand()

        def rough(values: torch.Tensor, size: float) -> torch.Tensor:
            return values + self.noise * size * torch.randn_like(values)

        dead, silent = self._failed()
        lost = silent.any(1, keepdim=True)
        currents = rough(a.torques * CURRENT_A_PER_NM, 0.05).masked_fill(dead, 0.0)
        angles = rough(a.angles, 0.003).masked_fill(silent, 0.0)
        speeds = rough(a.speeds, 0.05).masked_fill(silent, 0.0)
        own = (angles, speeds, currents, rough(hand, 0.002).masked_fill(lost, 0.0))
        policy = observe(
            *own, points.masked_fill(lost, 0.0), self._goal, self._last, self._seen, self._box
        )
        block, touched = a.block(), a.touches().float()
        left = (self.episode_length_buf / self.max_episode_length)[:, None]
        critic = [
            policy, (block - hand) * 5, (self._goal - block) * 5, a.block_turn().flatten(1),
            a.block_speed(), across, touched, a.half * 20, left, dead.float(), silent.float(),
        ]  # fmt: skip
        groups = {"policy": policy, "critic": torch.cat(critic, 1)}
        return TensorDict(groups, batch_size=self.num_envs, device=self.device)

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        a = self.arms
        change = actions.clamp(-1, 1)
        a.limp(self._failed()[0])
        a.target.copy_((a.target + self._most * change).clamp(a.low, a.high))
        a.step()
        a.forward()
        self.episode_length_buf += 1
        self._seen[:, 3] += 1 / DECISION_HZ
        wrong = broken(a)
        dropped = a.block()[:, 1] < -0.02
        rewards, log = self._judge(change, wrong | dropped)
        self._last = self._scaled(a.target)
        late = self.episode_length_buf >= self.max_episode_length
        done = wrong | dropped | late
        for name, mine in (("", ~self._held_start), (" held block", self._held_start)):
            ended = done & mine
            share = (ended & self.success()).sum() / ended.sum().clamp(min=1)
            log[f"/placed{name}"] = share
        self._restart(done)
        # What follows from the new states.
        a.forward()
        self._look(done | (self.episode_length_buf % LOOK_STEPS == 0))
        extras = {"time_outs": late & ~(wrong | dropped), "log": log}
        return self.get_observations(), rewards, done, extras

    def success(self) -> torch.Tensor:
        """Has placed the block at the goal for half a second."""
        return self._still > 0.5

    def probes(self) -> dict[str, preflight.Probe]:
        a, every = self.arms, preflight.everyone(self)

        def held() -> None:
            """As the scripted rule held blocks."""
            row = torch.arange(self.num_envs, device=self.device) % len(self._held[0])
            qpos, qvel, target, half = (values[row] for values in self._held)
            a.shape(every, half)
            a.place(every, qpos, qvel, target)
            a.forward()

        def let_go() -> None:
            """At the goal, lying, with the hand open."""
            self._goal = a.block().clone()
            a.qpos[:, a._q[-1]] = a.high[-1]
            a.target[:, -1] = a.high[-1]
            a.forward()

        def placed() -> None:
            let_go()
            self._still.fill_(0.6)

        return {
            "near": preflight.as_is,
            "down": held,
            "held": held,
            "lifted": held,
            "carried": held,
            "lowered": let_go,
            "there": let_go,
            "open": let_go,
            "leaves": let_go,
            "placed": let_go,
            "effort": preflight.shaken(self),
            "torque": preflight.as_is,
            preflight.SUCCESS: placed,
        }

    def scripted(self) -> preflight.Probe:
        """robots-gym's scripted rule, as `scripted.py` has it in plain MuJoCo, in our actions."""
        config = WorldConfig(robot=SO101, thing="block").build()
        rule = PickRule(config)
        a = self.arms

        def act() -> torch.Tensor:
            angles = a.angles.cpu().numpy()
            signals = {
                "time_s": (self.episode_length_buf / DECISION_HZ).cpu().numpy()[:, None],
                "joint_angles_rad": angles,
                "hand_m": a.hand()[0].cpu().numpy(),
                "goal_m": self._goal.cpu().numpy(),
                "thing_seen_m": self._seen.cpu().numpy(),
                "thing_seen_box": self._box.cpu().numpy(),
            }
            first = (self.episode_length_buf == 0).cpu().numpy()
            wanted = [config.arm_angles(row) for row in rule(signals, first)]
            target = torch.tensor(np.array(wanted), device=self.device, dtype=torch.float32)
            return ((target - a.target) / self._most).clamp(-1, 1)

        return act

    def _judge(self, change: torch.Tensor, failed: torch.Tensor) -> tuple[torch.Tensor, dict]:
        a = self.arms
        hand, points, _ = a.hand()
        block, touched = a.block(), a.touches()
        half = a.half[:, 2]
        by_hand = touched[:, :2].any(1)
        held = gripped(touched[:, None, :2])
        away = (block - self._goal)[:, [0, 2]].norm(dim=1)
        lies = (block[:, 1] - half).abs() < self.checks.flat_m
        there = away < self.checks.placed_m
        speed = a.block_speed()[:, :3].norm(dim=1)
        down = placed(away, block[:, 1] - half, by_hand, speed, self.checks)
        self._still = torch.where(down, self._still + 1 / DECISION_HZ, 0.0)
        up = lifted(block[:, 1] - half, held, self.checks)
        lifting = ((block[:, 1] - half) / 0.05).clamp(0, 1) * up
        # At the goal it gets everything that holding is worth, so that letting go costs nothing.
        done = (there & lies).float()
        # Nor does lowering it there, which is the way to get there.
        over = there & held
        lowered = over * (1 - (block[:, 1] - half) / 0.1).clamp(0, 1)
        carried = torch.maximum(torch.maximum(lifting, done), over.float())
        opened = ((a.angles[:, -1] - a.low[-1]) / OPEN_RAD).clamp(0, 1)
        w = self.weights
        parts = {
            "near": w["near"]
            * torch.maximum(1 - torch.tanh((block - hand).norm(dim=1) / 0.08), done),
            "down": w["down"] * (-points[:, 1]).clamp(0, 1),
            "held": w["held"] * torch.maximum(held.float(), done),
            "lifted": w["lifted"] * carried,
            "carried": w["carried"] * carried * (1 - torch.tanh(away / 0.1)),
            "lowered": w["lowered"] * torch.maximum(lowered, done),
            "there": w["there"] * done,
            # By chance it would hardly ever open its hand far enough, or take it away.
            "open": w["open"] * done * opened,
            "leaves": w["leaves"] * done * opened * ((block - hand).norm(dim=1) / 0.1).clamp(0, 1),
            "placed": w["placed"] * down,
            "effort": w["effort"] * change.square().sum(1),
            "torque": w["torque"] * (a.torques / a.limits).square().sum(1),
        }
        total = torch.stack(list(parts.values())).sum(0)
        self.parts = parts
        log = {f"/reward {name}": value.nan_to_num().mean() for name, value in parts.items()}
        return torch.where(failed, -5.0, 0.1 * total).nan_to_num(), log
