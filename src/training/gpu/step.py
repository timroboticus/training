"""Stepping to a place: from standing, the middle of the feet to a place 5 to 20 cm away, turned
by up to 0.5 rad, within 1 to 2 cm, and standing still there, while an operator moves the arms
and the hands carry things. The body with hands."""

import math
from typing import Any

import torch
from tensordict import TensorDict

from training.gpu import preflight
from training.gpu.checks import Checks, fallen, weights
from training.gpu.getup import FRAMES, WAYS, observe, standing
from training.gpu.kneel import HEAD_M
from training.gpu.kneel import mirrored as kneel_mirrored
from training.gpu.legs import OthersArms
from training.gpu.robots import DECISION_HZ, Robots, body_joints, rotation
from training.gpu.spread import ROBOTS

ACTION_RAD = 0.5
ACROSS = (1.0, -1.0, -1.0, 1.0)
"""How the wish looks in a mirror: ahead, left, turn and whether to step."""
DOWN_M = 0.045
"""A sole this low is on the floor."""


def wrapped(angle: torch.Tensor) -> torch.Tensor:
    return (angle + math.pi) % (2 * math.pi) - math.pi


class Step:
    """An environment for rsl-rl. The wish is where the middle of the feet should go from the
    trunk's origin, ahead and left as the trunk is turned, how far it should turn to the right, and
    1: what `walker.rs` gets from the operator, who measures it again every step."""

    CHECKS = Checks(fallen_up=0.5, fallen_m=0.5, head_m=HEAD_M)
    REWARD = {
        "near": 1.0, "precise": 3.0, "still": 1.0, "upright": 1.0, "lifts": -0.3, "apart": 1.0,
        "jerk": -0.002, "torque": -0.05, "speed": -0.0005, "limits": -0.5, "itself": -0.05,
    }  # fmt: skip

    def __init__(
        self,
        robot: dict[str, Any],
        num_envs: int,
        torque_limits_nm: dict[str, float],
        episode_s: float = 8.0,
        reach_m: tuple[float, float] = (0.05, 0.2),
        turn_rad: float = 0.5,
        arms_moved: float = 0.7,
        load_kg: float = 0.5,
        push_mps: float = 0.0,
        spread: bool = True,
        seed: int = 0,
        checks: dict[str, Any] | None = None,
        reward: dict[str, float] | None = None,
    ) -> None:
        torch.manual_seed(seed)
        self.checks = self.CHECKS.changed(checks)
        self.weights = weights(self.REWARD, reward)
        body = body_joints(robot)
        limits = [torque_limits_nm[j["motor"]] for j in body]
        self.robots = r = Robots(robot, num_envs, limits, ROBOTS if spread else None)
        self.num_envs, self.num_actions = num_envs, len(r.joints)
        self.device, self.cfg = r.device, {}
        self.max_episode_length = int(episode_s * DECISION_HZ)
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=r.device)
        self.noise = 1.0 if spread else 0.0
        self.reach_m, self.turn_rad, self.push_mps = reach_m, turn_rad, push_mps
        self.arms = OthersArms(r, num_envs, arms_moved, load_kg)
        self.ACROSS = ACROSS
        self.stand_m, _ = standing(r)
        self._stand = r.qpos[0].clone()
        self._stand[:3] = torch.tensor([0.0, 0.0, self.stand_m + 0.005], device=r.device)
        self._stand[r._q] = r.start
        reach = r.limits / r.stiffness
        self._low, self._high = r.low - reach, r.high + reach

        def per_env(*shape: int) -> torch.Tensor:
            return torch.zeros(num_envs, *shape, device=r.device)

        self._last = per_env(self.num_actions)
        self.goal, self.goal_turn = per_env(2), per_env()
        self._air, self.lifts = per_env(2), per_env()
        self.miss_m, self.miss_rad = per_env(), per_env()
        everyone = torch.ones(num_envs, dtype=torch.bool, device=r.device)
        self._restart(everyone)
        r.forward()
        self.apart_m = float(self._feet()[0].norm(dim=1)[0])
        self._frames = self._row()[:, None].repeat(1, FRAMES, 1)

    def _feet(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """From the right foot to the left, their middle, and where they face (left of ahead)."""
        r = self.robots
        feet = r.geom_pos[:, r.feet, :2]
        across = feet[:, 0] - feet[:, 1]
        across = across * self._left_first[:, None]
        facing = torch.atan2(-across[:, 0], across[:, 1])
        return across, feet.mean(1), facing

    def _restart(self, mask: torch.Tensor) -> None:
        r, n = self.robots, self.num_envs
        heading = 2 * math.pi * torch.rand(n, device=self.device)
        qpos = self._stand.repeat(n, 1)
        qpos[:, 3], qpos[:, 6] = torch.cos(heading / 2), torch.sin(heading / 2)
        qpos[:, r._q] += 0.03 * torch.randn(n, self.num_actions, device=self.device)
        # It may begin swaying, as after being told to stand while it settles.
        speed = 0 * r.qvel
        speed[:, :2] = self.push_mps * torch.randn(n, 2, device=self.device)
        r.place(mask, qpos, speed, qpos[:, r._q].clone())
        r.forward()
        if not hasattr(self, "_left_first"):
            feet = r.geom_pos[:, r.feet, :2]
            ahead = rotation(r.qpos[:, 3:7])[:, :2, 1]
            left = torch.stack([-ahead[:, 1], ahead[:, 0]], 1)
            self._left_first = torch.sign(((feet[:, 0] - feet[:, 1]) * left).sum(1))
        self.arms.restart(mask)
        self._last.masked_fill_(mask[:, None], 0.0)
        self._air.masked_fill_(mask[:, None], 0.0)
        self.lifts.masked_fill_(mask, 0.0)
        self.episode_length_buf.masked_fill_(mask, 0)
        self._new_goal(mask)

    def _new_goal(self, mask: torch.Tensor) -> None:
        """From where the feet are, a place 5 to 20 cm away anywhere, or none, and a turn."""
        n, device = self.num_envs, self.device
        _, middle, facing = self._feet()
        low, high = self.reach_m
        far = low + (high - low) * torch.rand(n, device=device)
        far = torch.where(torch.rand(n, device=device) < 0.15, 0.0, far)
        way = 2 * math.pi * torch.rand(n, device=device)
        goal = middle + far[:, None] * torch.stack([way.cos(), way.sin()], 1)
        turn = self.turn_rad * (2 * torch.rand(n, device=device) - 1)
        turn = torch.where(torch.rand(n, device=device) < 0.4, 0.0, turn)
        self.goal = torch.where(mask[:, None], goal, self.goal)
        self.goal_turn = torch.where(mask, wrapped(facing + turn), self.goal_turn)
        self.lifts.masked_fill_(mask, 0.0)

    def _wish(self) -> torch.Tensor:
        r = self.robots
        off = self.goal - r.qpos[:, :2]
        ahead = torch.nn.functional.normalize(rotation(r.qpos[:, 3:7])[:, :2, 1], dim=1)
        left = torch.stack([-ahead[:, 1], ahead[:, 0]], 1)
        _, _, facing = self._feet()
        right_turn = -wrapped(self.goal_turn - facing)
        seen = [(off * ahead).sum(1), (off * left).sum(1), right_turn, torch.ones_like(right_turn)]
        return torch.stack(seen, 1)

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
        self.arms.drive(r.target)
        r.step()
        r.forward()
        self.episode_length_buf += 1
        fell = fallen(r, self.checks)
        rewards, log = self._judge(actions, fell)
        self._last = actions.clone()
        late = self.episode_length_buf >= self.max_episode_length
        done = fell | late
        log["/fell"] = fell.float().mean()
        if late.any():
            log["/miss cm at the end"] = 100 * self.miss_m[late].mean()
            log["/within 2 cm at the end"] = (self.miss_m[late] < 0.02).float().mean()
            log["/miss rad at the end"] = self.miss_rad[late].mean()
        self._restart(done)
        # Now and then the operator wants it somewhere else before the end.
        again = (self.episode_length_buf == self.max_episode_length // 2) & (
            torch.rand(self.num_envs, device=r.device) < 0.5
        )
        self._new_goal(again)
        self.arms.now_and_then()
        r.forward()
        row = self._row()
        frames = torch.cat([self._frames[:, 1:], row[:, None]], 1)
        self._frames = torch.where(done[:, None, None], row[:, None], frames)
        extras = {"time_outs": late & ~fell, "log": log}
        return self.get_observations(), rewards, done, extras

    def success(self) -> torch.Tensor:
        """Standing within 2 cm of the place, turned as wished."""
        _, middle, facing = self._feet()
        miss = (middle - self.goal).norm(dim=1)
        turned = wrapped(facing - self.goal_turn).abs()
        return ~fallen(self.robots, self.checks) & (miss < 0.02) & (turned < 0.05)

    def probes(self) -> dict[str, preflight.Probe]:
        r = self.robots

        def there() -> None:
            _, middle, facing = self._feet()
            self.goal, self.goal_turn = middle, facing

        def lifting() -> None:
            preflight.lift(r, 0.2)
            self.lifts.fill_(5.0)

        def apart() -> torch.Tensor:
            return (self._feet()[0].norm(dim=1) - self.apart_m).abs() > 0.05

        return preflight.walking(self) | {
            "near": there,
            "precise": there,
            "still": there,
            "lifts": lifting,
            "apart": lambda: preflight.posed(r, r._q, r.low, r.high, apart),
            preflight.SUCCESS: there,
        }

    def _judge(self, actions: torch.Tensor, over: torch.Tensor) -> tuple[torch.Tensor, dict]:
        r = self.robots
        across, middle, facing = self._feet()
        miss = (middle - self.goal).norm(dim=1)
        turned = wrapped(facing - self.goal_turn).abs()
        self.miss_m, self.miss_rad = miss, turned
        down = r.geom_pos[:, r.feet, 2] < DOWN_M
        lifted = ~down & (self._air == 0)
        self.lifts += lifted.float().sum(1)
        self._air = torch.where(down, 0.0, self._air + 1 / DECISION_HZ)
        both = down.all(1).float()
        calm = torch.exp(-(r.qvel[:, :6].square().sum(1) + 0.02 * r.speeds.square().sum(1)))
        over_feet = torch.exp(-(r.qpos[:, :2] - middle).square().sum(1) / 0.003)
        precise = torch.exp(-((miss / 0.015) ** 2)) * torch.exp(-((turned / 0.05) ** 2))
        apart = across.norm(dim=1)
        beyond = (r.low + 0.02 - r.angles).clamp(0) + (r.angles - r.high + 0.02).clamp(0)
        legs = torch.ones(self.num_actions, device=r.device)
        legs[self.arms.arm] = 0.0
        w = self.weights
        parts = {
            "near": w["near"]
            * torch.exp(-((miss / 0.08) ** 2))
            * torch.exp(-((turned / 0.3) ** 2)),
            "precise": w["precise"] * precise * both * (0.5 + 0.5 * calm),
            "still": w["still"] * both * calm * over_feet * torch.exp(-((miss / 0.03) ** 2)),
            "upright": w["upright"] * (r.up[:, 2] - 1),
            "lifts": w["lifts"] * lifted.float().sum(1) * (self.lifts > 4),
            "apart": w["apart"] * (-3.0 * (apart - self.apart_m).abs().clamp(min=0.03) + 0.09),
            "jerk": w["jerk"] * ((actions - self._last).square() * legs).sum(1),
            "torque": w["torque"] * (r.torques / r.limits).square().sum(1),
            "speed": w["speed"] * r.speeds.square().sum(1),
            "limits": w["limits"] * beyond.sum(1),
            "itself": w["itself"] * r.touches(boxes=False).clamp(max=5),
        }
        total = sum(parts.values())
        assert isinstance(total, torch.Tensor)
        self.parts = parts
        log = {f"/reward {name}": value.nan_to_num().mean() for name, value in parts.items()}
        return torch.where(over, -10.0, 0.1 * total).nan_to_num(), log


def mirrored(
    env: Step, obs: TensorDict | None, actions: torch.Tensor | None
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """As kneeling, with the turn the other way too."""
    return kneel_mirrored(env, obs, actions)  # pyright: ignore[reportArgumentType]
