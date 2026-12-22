"""Finding a way through rooms with a depth camera on a head that turns, on top of the policy that
walks. The teacher of `stairs.py` takes the robot over steps."""

from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np
import torch
from tensordict import TensorDict

from training.gpu import preflight
from training.gpu.checks import Checks, fallen, weights
from training.gpu.robots import (
    DECISION_HZ,
    Network,
    Robots,
    ahead_left_up,
    body_joints,
    camera_rays,
    rotation,
)
from training.gpu.spread import ROBOTS
from training.gpu.stairs import LOOK_RAD, MOST, teacher_row

PILOT_HZ = 5
FRAMES = 3
WIDTH, HEIGHT = 16, 9
FOV_DEG = (87.0, 58.0)
NEAR_M, FAR_M = 0.3, 3.0
REST = 10
"""Beside the picture: up, turning, the last wish with that of the head, and the head's angles."""
ROW = WIDTH * HEIGHT + REST

# How `walker.rs` in robots-gym turns a wish into what the walking policy gets.
AHEAD_MPS, TURN_RAD_S, TURNING_MPS = 0.5, 1.5, 0.35
WALK_RAD = 0.25
PAN_RAD, TILT_RAD = 1.5708, (-1.0472, 0.5236)
CLIMB_S = 2.0
"""It goes on climbing for this long after the last step."""

CELL_M = 0.2
CELLS = 40
BODY_M = 0.3
WALLS, TABLES, BLOCKS, THINGS = 4, 4, 6, 14
STEPS, RAILS = 4, 2
FURNITURE = WALLS + 5 * TABLES + BLOCKS + THINGS
BOXES = FURNITURE + STEPS + RAILS
STEPS_CLEAR_M = 0.9
AWAY = -9.0
"""Height of a box that this room doesn't have."""
MAP = 9


class Roam:
    """An environment for rsl-rl. An action is a wish, from -1 to 1: ahead, turning right, and the
    head to the right and up."""

    CHECKS = Checks(fallen_up=0.6)
    REWARD = {"new floor": 1.0, "touching": -4.0, "steering": -0.3, "head": -0.05, "fallen": -40.0}

    def __init__(
        self,
        robot: dict[str, Any],
        num_envs: int,
        climber: str = "",
        torque_limits_nm: dict[str, float] | None = None,
        platforms: float = 0.5,
        episode_s: float = 40.0,
        room_m: tuple[float, float] = (4.0, 7.0),
        spread: bool = True,
        seed: int = 0,
        checks: dict[str, Any] | None = None,
        reward: dict[str, float] | None = None,
    ) -> None:
        torch.manual_seed(seed)
        self.checks = self.CHECKS.changed(checks)
        self.weights = weights(self.REWARD, reward)
        strong = torque_limits_nm or {}
        body = body_joints(robot)
        limits = [strong.get(j["motor"], j["torque_limit_nm"]) for j in body]
        spread_by = ROBOTS if spread else None
        self.robots = r = Robots(robot, num_envs, limits, spread_by, BOXES, contacts=60)
        usual = torch.tensor([j["torque_limit_nm"] for j in body], device=r.device)
        self._usual = (usual / r.limits).clamp(max=1.0)
        r.bumps = torch.cat([r.boxes[:FURNITURE], r.boxes[-RAILS:]])
        self.num_envs, self.num_actions = num_envs, 4
        self.device, self.cfg = r.device, {}
        self.max_episode_length = int(episode_s * PILOT_HZ)
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=r.device)
        self.noise = 1.0 if spread else 0.0
        self.room_m = room_m
        self.walking = Network(Path(robot["walking"]), r.device)
        self.climber = Network(Path(climber), r.device) if climber else None
        self.platforms = platforms if climber else 0.0

        def per_env(*shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
            return torch.zeros(num_envs, *shape, device=r.device, dtype=dtype)

        self._last_joints = per_env(len(r.joints))
        self._wish = per_env(4)
        self._been_high = per_env(dtype=torch.bool)
        self._platform, self._climbs_s = per_env(7), per_env()
        self._box_at, self._box_half = per_env(BOXES, 3), per_env(BOXES, 3)
        self._box_yaw, self._half_room = per_env(BOXES), per_env()
        self._seen_floor = per_env(CELLS, CELLS, dtype=torch.bool)
        steps = range(FURNITURE, FURNITURE + STEPS)
        self._solid = [i for i in range(BOXES) if i not in steps]
        self._near = per_env(WIDTH * HEIGHT)

        self._rays = camera_rays(WIDTH, HEIGHT, FOV_DEG, r.device)
        centres = (torch.arange(CELLS, device=r.device) + 0.5 - CELLS / 2) * CELL_M
        self._cells = torch.stack(torch.meshgrid(centres, centres, indexing="ij"), -1)
        self._stand = r.qpos[0].clone()
        self._stand_m = self._standing_height()
        self._stand[:3] = torch.tensor([0.0, 0.0, self._stand_m], device=r.device)
        self._stand[r._q] = r.start

        everyone = torch.ones(num_envs, dtype=torch.bool, device=r.device)
        self._restart(everyone)
        r.forward()
        self._look(everyone)
        self._frames = self._row()[:, None].repeat(1, FRAMES, 1)

    def _standing_height(self) -> float:
        r = self.robots
        data = mj.MjData(r.host)
        data.qpos[r._q.cpu().numpy()] = r.start.cpu().numpy()
        mj.mj_forward(r.host, data)
        lowest = 0.0
        for foot in r.feet.tolist():
            turn = data.geom_xmat[foot].reshape(3, 3)
            reach = np.abs(turn[2]) @ r.host.geom_size[foot]
            lowest = min(lowest, data.geom_xpos[foot][2] - reach - data.qpos[2])
        return 0.002 - lowest

    def _rooms(self, n: int) -> tuple[torch.Tensor, ...]:
        """Walls, tables, blocks along them or anywhere, and things on the floor: places, half
        sizes and turns of the boxes, half the width of the rooms, and the platforms."""
        device = self.device

        def between(low: float, high: float, *shape: int) -> torch.Tensor:
            return low + (high - low) * torch.rand(n, *shape, device=device)

        room = between(self.room_m[0] / 2, self.room_m[1] / 2)
        at, half = torch.zeros(n, BOXES, 3, device=device), torch.zeros(n, BOXES, 3, device=device)
        yaw = torch.zeros(n, BOXES, device=device)

        for i, (x, y) in enumerate([(1, 0), (-1, 0), (0, 1), (0, -1)]):
            at[:, i, 0], at[:, i, 1], at[:, i, 2] = x * (room + 0.1), y * (room + 0.1), 1.0
            half[:, i] = torch.tensor([0.1 if x else 4.0, 0.1 if y else 4.0, 1.0], device=device)

        for table in range(TABLES):
            first = WALLS + 5 * table
            size = torch.stack([between(0.3, 0.8), between(0.3, 0.5)], -1)
            # Half of them are chairs.
            chair = table >= TABLES // 2
            if chair:
                size = between(0.18, 0.25, 2)
            middle = between(-1, 1, 2) * (room[:, None] - 0.5)
            turn, height, leg = (
                between(-torch.pi, torch.pi),
                between(0.4, 0.5) if chair else between(0.4, 0.8),
                between(0.015, 0.02) if chair else between(0.015, 0.04),
            )
            here = torch.rand(n, device=device) < 0.5
            yaw[:, first : first + 5] = turn[:, None]
            at[:, first, :2] = middle
            at[:, first, 2] = height - 0.02
            half[:, first] = torch.cat([size, torch.full((n, 1), 0.02, device=device)], 1)
            for corner, (x, y) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)], first + 1):
                sign = torch.tensor([x, y], device=device)
                out = _turned(sign * (size - leg[:, None]), turn)
                at[:, corner, :2], at[:, corner, 2] = middle + out, height / 2 - 0.02
                half[:, corner] = torch.stack([leg, leg, height / 2 - 0.02], -1)
            at[:, first : first + 5, 2].masked_fill_(~here[:, None], AWAY)

        first = WALLS + 5 * TABLES
        for i in range(first, FURNITURE):
            if i < first + BLOCKS:
                size, height = between(0.15, 0.6, 2), between(0.15, 0.7)
                at_wall, here = torch.rand(2, n, device=device) < 0.75
            else:
                # Mostly as small as a mug or a ball, which is what it trips over.
                size = 0.02 + 0.16 * between(0, 1, 2).square()
                height = 0.015 + 0.2 * between(0, 1).square()
                at_wall = torch.zeros(n, dtype=torch.bool, device=device)
                here = torch.rand(n, device=device) < 0.95
            place = between(-1, 1, 2) * room[:, None]
            axis = torch.rand(n, device=device) < 0.5
            against = place.sign() * (room[:, None] - size)
            along = torch.stack([axis, ~axis], -1) & at_wall[:, None]
            at[:, i, :2] = torch.where(along, against, place)
            at[:, i, 2] = torch.where(here, height, AWAY)
            half[:, i] = torch.cat([size, height[:, None]], 1)
            yaw[:, i] = torch.where(at_wall, 0.0, between(-torch.pi, torch.pi))
        return at, half, yaw, room, self._put_platforms(at, half, yaw, room)

    def _put_platforms(
        self, at: torch.Tensor, half: torch.Tensor, yaw: torch.Tensor, room: torch.Tensor
    ) -> torch.Tensor:
        """Steps up to a platform against a wall, as in `room.rs` in objects, with no furniture in
        front of them. Returns turn, side, front, width, depth of a step, length and rise: in a
        frame that is turned so that the steps go up along y."""
        n, device = len(room), self.device

        def between(low: float, high: float) -> torch.Tensor:
            return low + (high - low) * torch.rand(n, device=device)

        here = torch.rand(n, device=device) < self.platforms
        turn = torch.randint(4, (n,), device=device) * torch.pi / 2
        tread, width = between(0.26, 0.32), between(1.2, 1.5)
        rise = between(0.04, 0.12)
        length = (STEPS - 1) * tread + between(1.0, 1.3)
        side = between(-1, 1) * (room - width / 2 - 0.08)
        front = room - length

        def put(i: int, x: torch.Tensor, y: torch.Tensor, *sizes: torch.Tensor) -> None:
            at[:, i, :2] = _turned(torch.stack([x, y], -1), turn)
            at[:, i, 2] = torch.where(here, sizes[2], AWAY)
            half[:, i], yaw[:, i] = torch.stack(sizes, -1), turn

        clear = torch.stack([side, front + (length - STEPS_CLEAR_M) / 2], -1)
        reach = torch.stack([width / 2 + 0.04, (length + STEPS_CLEAR_M) / 2], -1)
        off = _turned(at[:, WALLS:FURNITURE, :2] - _turned(clear, turn)[:, None], -turn[:, None])
        gap = (off.abs() - reach[:, None]).clamp(0).norm(dim=-1)
        blocks = gap < half[:, WALLS:FURNITURE, :2].norm(dim=-1)
        # A table goes as a whole.
        tables = blocks[:, : 5 * TABLES].unflatten(1, (TABLES, 5))
        blocks[:, : 5 * TABLES] = tables.any(2, keepdim=True).expand(-1, -1, 5).flatten(1)
        at[:, WALLS:FURNITURE, 2].masked_fill_(blocks & here[:, None], AWAY)

        for i in range(STEPS):
            start = front + i * tread
            deep = (tread if i < STEPS - 1 else room - start) / 2
            put(FURNITURE + i, side, start + deep, width / 2, deep, rise * (i + 1) / 2)
        thin = torch.full_like(side, 0.02)
        for i, way in enumerate((-1, 1), FURNITURE + STEPS):
            x = side + way * (width / 2 + 0.02)
            put(i, x, front + length / 2, thin, length / 2, (STEPS * rise + 0.6) / 2)
        return torch.stack([turn, side, front, width, tread, length, rise * here], -1)

    def _ground(self, points: torch.Tensor) -> torch.Tensor:
        """Height of the floor or step at some places of each robot."""
        turn, side, front, width, tread, length, rise = self._platform[:, :, None].unbind(1)
        own = _turned(points, -turn.expand(points.shape[:2]))
        along = own[..., 1] - front
        on = ((own[..., 0] - side).abs() < width / 2) & (along >= 0) & (along < length)
        return on * rise * ((along / tread).floor().clamp(0, STEPS - 1) + 1)

    def _restart(self, mask: torch.Tensor) -> None:
        r, n = self.robots, self.num_envs
        at, half, yaw, room, platform = self._rooms(n)
        # The freest of some places, where half a metre around it is enough.
        places = (2 * torch.rand(n, 48, 2, device=self.device) - 1) * (room[:, None, None] - 0.4)
        space = _distance(places, at, half, yaw).amin(-1).clamp(max=0.5)
        best = (space + 1e-3 * torch.rand_like(space)).argmax(1)
        start = places[torch.arange(n, device=self.device), best]
        heading = 2 * torch.pi * torch.rand(n, device=self.device)
        # It would hardly ever come across the steps by chance: some start in front of them, or up.
        turn, side, front, _, _, length, rise = platform.unbind(1)
        pick = torch.rand(n, device=self.device)
        before, above = (rise > 0) & (pick < 0.4), (rise > 0) & (pick > 0.9)
        out = -0.4 - 0.5 * torch.rand(n, device=self.device)
        along = front + torch.where(above, length - 0.5, out)
        sideways = side + 0.4 * torch.rand(n, device=self.device) - 0.2
        there = _turned(torch.stack([sideways, along], -1), turn)
        start = torch.where((before | above)[:, None], there, start)
        heading = torch.where(before, turn + torch.rand_like(turn) - 0.5, heading)

        qpos = self._stand.repeat(n, 1)
        qpos[:, :2] = start
        qpos[:, 2] += above * STEPS * rise
        qpos[:, 3], qpos[:, 6] = torch.cos(heading / 2), torch.sin(heading / 2)
        quat = torch.zeros(n, BOXES, 4, device=self.device)
        quat[..., 0], quat[..., 3] = torch.cos(yaw / 2), torch.sin(yaw / 2)
        r.furnish(mask, at, quat, half)
        r.place(mask, qpos, torch.zeros_like(r.qvel), qpos[:, r._q].clone())

        def replace(old: torch.Tensor, new: torch.Tensor | float) -> None:
            shaped = mask.reshape(-1, *[1] * (old.dim() - 1))
            old.copy_(torch.where(shaped, new, old))

        replace(self._box_at, at)
        replace(self._box_half, half)
        replace(self._box_yaw, yaw)
        replace(self._half_room, room)
        replace(self._platform, platform)
        replace(self._climbs_s, 0.0)
        replace(self._last_joints, 0.0)
        replace(self._wish, 0.0)
        self._seen_floor &= ~mask[:, None, None]
        self._seen_floor |= self._under() & mask[:, None, None]
        self.episode_length_buf.masked_fill_(mask, 0)

    def _under(self) -> torch.Tensor:
        """The cells of the floor that each robot stands over."""
        off = self._cells - self.robots.qpos[:, None, None, :2]
        return off.square().sum(-1) < BODY_M**2

    def _look(self, fresh: torch.Tensor) -> None:
        """Takes a picture. The camera and the robot's own body have to be from the same moment."""
        r = self.robots
        depth = r.sight(*r.camera, self._rays)
        noisy = depth * (1 + self.noise * 0.01 * depth * torch.randn_like(depth))
        near = torch.where((depth >= NEAR_M) & (depth <= FAR_M), 1 - noisy / FAR_M, 0.0)
        self._near = torch.where(fresh[:, None], near, self._near)

    def _row(self) -> torch.Tensor:
        """What the pilot gets. `walker.rs` in robots-gym builds the same row."""
        r = self.robots
        up = r.up + self.noise * 0.02 * torch.randn_like(r.up)
        turning = r.gyro[:, 2:] + self.noise * 0.05 * torch.randn_like(r.gyro[:, 2:])
        head = r.qpos[:, r.head_q]
        return torch.cat([self._near, up, turning, self._wish, head], 1)

    def _around(self) -> torch.Tensor:
        """For the critic only: where around it the floor is done, and where things stand."""
        r = self.robots
        steps = (torch.arange(MAP, device=self.device) - MAP // 2) * 0.5
        ahead, left = torch.meshgrid(steps, steps, indexing="ij")
        turn = rotation(r.qpos[:, 3:7])
        front = torch.nn.functional.normalize(turn[:, :2, 1], dim=1)
        side = torch.stack([-front[:, 1], front[:, 0]], 1)
        points = (
            r.qpos[:, None, :2]
            + ahead.flatten()[:, None] * front[:, None]
            + left.flatten()[:, None] * side[:, None]
        )
        cell = ((points / CELL_M) + CELLS / 2).long().clamp(0, CELLS - 1)
        env = torch.arange(self.num_envs, device=self.device)[:, None]
        done = self._seen_floor[env, cell[..., 0], cell[..., 1]]
        outside = points.abs().amax(-1) > self._half_room[:, None]
        space = _distance(points, self._box_at, self._box_half, self._box_yaw)
        space = space[..., self._solid].amin(-1)
        high = 2 * self._ground(points)
        return torch.cat([(done | outside).float(), space.clamp(0, 1), high], 1)

    def get_observations(self) -> TensorDict:
        r = self.robots
        turn = rotation(r.qpos[:, 3:7])
        speed = ahead_left_up((r.qvel[:, None, :3] @ turn)[:, 0])
        left = (self.episode_length_buf / self.max_episode_length)[:, None]
        groups = {
            "policy": self._frames.flatten(1).clone(),
            "critic": torch.cat([self._frames[:, -1], speed, left, self._around()], 1),
        }
        return TensorDict(groups, batch_size=self.num_envs, device=self.device)

    def _walk(self, wish: torch.Tensor) -> None:
        r = self.robots
        ahead, right_turn = AHEAD_MPS * wish[:, 0], TURN_RAD_S * wish[:, 1]
        slow = (right_turn.abs() > 0.1) & (ahead.abs() < TURNING_MPS)
        ahead = torch.where(slow, torch.full_like(ahead, TURNING_MPS).copysign(ahead), ahead)

        def rough(values: torch.Tensor, size: float) -> torch.Tensor:
            return values + self.noise * size * torch.randn_like(values)

        seen = [
            torch.stack([ahead, torch.zeros_like(ahead), -right_turn], 1),
            rough(r.gyro, 0.05),
            -rough(r.up, 0.02),
            rough(r.angles, 0.01) - r.start,
            rough(r.speeds, 0.2),
            self._last_joints,
        ]
        own = torch.cat(seen, 1)
        with torch.no_grad():
            raw = self.walking(own)
            whole, pan, tilt = raw, -PAN_RAD * wish[:, 2], self._tilt(wish[:, 3])
            if self.climber:
                climbs = self._climbs()
                truth = teacher_row(r, own, self._stand_m, self._ground)
                raw = torch.where(climbs[:, None], raw + self.climber(truth), raw)
                whole = torch.where(climbs[:, None], raw.clamp(-MOST, MOST), raw)
                pan = torch.where(climbs, 0.0, pan)
                tilt = torch.where(climbs, LOOK_RAD, tilt)
                r.use(torch.where(climbs[:, None], 1.0, self._usual))
        self._last_joints = raw
        r.target.copy_(r.start + WALK_RAD * whole)
        r.head_target.copy_(torch.stack([pan, tilt], 1))
        r.step()

    def _tilt(self, up: torch.Tensor) -> torch.Tensor:
        rest = self.robots.head_start[1]
        return rest + torch.where(up > 0, up * (TILT_RAD[1] - rest), up * (rest - TILT_RAD[0]))

    def _climbs(self) -> torch.Tensor:
        """As the real one, which looks out for steps up or down a little ahead of it."""
        r = self.robots
        front = torch.nn.functional.normalize(rotation(r.qpos[:, 3:7])[:, :2, 1], dim=1)
        out = torch.linspace(0, 0.7, 8, device=self.device)[:, None]
        high = self._ground(r.qpos[:, None, :2] + out * front[:, None])
        step = high.amax(1) - high.amin(1) > 0.02
        self._climbs_s = torch.where(step, CLIMB_S, self._climbs_s - 1 / DECISION_HZ)
        return self._climbs_s > 0

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        r = self.robots
        low = torch.tensor([-0.5, -1.0, -1.0, -1.0], device=self.device)
        wish = torch.maximum(actions, low).clamp(max=1.0)
        touching = torch.zeros(self.num_envs, device=self.device)
        steps = DECISION_HZ // PILOT_HZ
        # It gets a picture from a moment ago.
        ago = int(torch.randint(1, 4, ()))
        everyone = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        for step in range(steps):
            self._walk(wish)
            if step == steps - ago:
                r.forward()
                self._look(everyone)
            touching += (r.touches(boxes=True) > 0) / steps
        self.episode_length_buf += 1

        fell = fallen(r, self.checks)
        under = self._under()
        new = (under & ~self._seen_floor).flatten(1).sum(1) * CELL_M**2
        high = self._ground(r.qpos[:, None, :2])[:, 0] > 0
        self._seen_floor |= under
        swath = 2 * BODY_M * AHEAD_MPS / PILOT_HZ
        w = self.weights
        parts = {
            # A platform takes longer to get to.
            "new floor": w["new floor"] * (new / swath * (1 + 2 * high)),
            "touching": w["touching"] * touching,
            "steering": w["steering"] * (wish - self._wish)[:, :2].square().sum(1),
            "head": w["head"] * (wish - self._wish)[:, 2:].square().sum(1),
            "fallen": w["fallen"] * fell,
        }
        rewards = sum(parts.values())
        assert isinstance(rewards, torch.Tensor)
        self.parts = parts
        log = {f"/reward {name}": value.nan_to_num().mean() for name, value in parts.items()}
        log["/touching"] = touching.mean()
        self._been_high |= high
        log["/falls per minute"] = fell.float().mean() * 60 * PILOT_HZ
        self._wish = wish.clone()

        late = self.episode_length_buf >= self.max_episode_length
        done = fell | late
        if late.any():
            floor = self._seen_floor[late].flatten(1).sum(1) * CELL_M**2
            log["/floor m2 at the end"] = floor.float().mean()
            with_platform = late & (self._platform[:, 6] > 0)
            high_share = self._been_high[with_platform].float().mean()
            log["/been on the platform"] = high_share.nan_to_num()
        self._been_high &= ~done
        self._restart(done)
        r.forward()
        self._look(done)
        row = self._row()
        frames = torch.cat([self._frames[:, 1:], row[:, None]], 1)
        self._frames = torch.where(done[:, None, None], row[:, None], frames)
        return (
            self.get_observations(),
            (0.1 * rewards).nan_to_num(),
            done,
            {"time_outs": late & ~fell, "log": log},
        )

    def success(self) -> torch.Tensor:
        """Standing, and has been over four square metres of floor."""
        floor = self._seen_floor.flatten(1).sum(1) * CELL_M**2
        return ~fallen(self.robots, self.checks) & (floor > 4.0)

    def probes(self) -> dict[str, preflight.Probe]:
        r = self.robots

        def everywhere() -> None:
            self._seen_floor.fill_(True)

        def nowhere() -> None:
            self._seen_floor.fill_(False)

        return {
            "new floor": nowhere,
            "touching": lambda: preflight.boxed(r, r.feet[0]),
            "steering": preflight.shaken(self),
            "head": preflight.shaken(self),
            "fallen": lambda: preflight.lie(r),
            preflight.SUCCESS: everywhere,
        }


def _turned(v: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    cos, sin = torch.cos(yaw), torch.sin(yaw)
    x, y = v.unbind(-1)
    return torch.stack([cos * x - sin * y, sin * x + cos * y], -1)


def _distance(
    points: torch.Tensor, at: torch.Tensor, half: torch.Tensor, yaw: torch.Tensor
) -> torch.Tensor:
    """From each of a room's points to each of its boxes, on the floor."""
    off = points[:, :, None] - at[:, None, :, :2]
    off = _turned(off, -yaw[:, None].expand(-1, points.shape[1], -1))
    gap = (off.abs() - half[:, None, :, :2]).clamp(0).norm(dim=-1)
    return torch.where(at[:, None, :, 2] < 0, torch.inf, gap)


def mirrored(
    env: Roam, obs: TensorDict | None, actions: torch.Tensor | None
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """Everything again as seen in a mirror."""
    signs = torch.tensor([1.0, -1, 1, -1, 1, -1, -1, 1, -1, 1], device=env.device)

    def row(values: torch.Tensor) -> torch.Tensor:
        picture, rest = values.split([WIDTH * HEIGHT, REST], -1)
        picture = picture.unflatten(-1, (HEIGHT, WIDTH)).flip(-1).flatten(-2)
        return torch.cat([picture, rest * signs], -1)

    if obs is not None:
        policy, critic = obs["policy"], obs["critic"]
        frames = row(policy.reshape(len(policy), FRAMES, ROW)).flatten(1)
        seen, speed, left, around = critic.split([ROW, 3, 1, 3 * MAP * MAP], 1)
        speed = speed * torch.tensor([1.0, -1, 1], device=env.device)
        around = around.unflatten(1, (3, MAP, MAP)).flip(-1).flatten(1)
        both = {"policy": frames, "critic": torch.cat([row(seen), speed, left, around], 1)}
        obs = TensorDict.cat([obs, TensorDict(both, obs.batch_size).to(obs.device)], 0)
    if actions is not None:
        turn = torch.tensor([1.0, -1, -1, 1], device=env.device)
        actions = torch.cat([actions, actions * turn], 0)
    return obs, actions
