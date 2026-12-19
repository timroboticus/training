"""Finding a way through rooms with a depth camera, on top of the policy that walks."""

import struct
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np
import torch
from tensordict import TensorDict

from training.gpu.robots import DECISION_HZ, Robots, Spread, ahead_left_up, rotation

PILOT_HZ = 5
FRAMES = 3
WIDTH, HEIGHT = 16, 9
FOV_DEG = (87.0, 58.0)
NEAR_M, FAR_M = 0.3, 3.0
ROW = WIDTH * HEIGHT + 6

# How `walker.rs` in robots-gym turns a wish into what the walking policy gets.
AHEAD_MPS, TURN_RAD_S, TURNING_MPS = 0.5, 1.5, 0.35
WALK_RAD = 0.25

CELL_M = 0.2
CELLS = 40
BODY_M = 0.3
WALLS, TABLES, BLOCKS, THINGS = 4, 2, 6, 6
BOXES = WALLS + 5 * TABLES + BLOCKS + THINGS
AWAY = -9.0
"""Height of a box that this room doesn't have."""
MAP = 9
FALLEN_UP = 0.6


class Network(torch.nn.Module):
    """Reads what `train.save_network` and `robots_gym.get` write."""

    def __init__(self, file: Path, device: torch.device) -> None:
        super().__init__()
        data, at = file.read_bytes(), 4
        self.layers = []
        for _ in range(struct.unpack_from("<I", data)[0]):
            rows, columns = struct.unpack_from("<II", data, at)
            values = np.frombuffer(data, "<f4", rows * (columns + 1), at + 8).copy()
            values = torch.tensor(values, device=device)
            self.layers.append((values[: rows * columns].view(rows, columns), values[-rows:]))
            at += 8 + 4 * len(values)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, (weights, biases) in enumerate(self.layers):
            x = (torch.nn.functional.elu(x) if i else x) @ weights.T + biases
        return x


class Roam:
    """An environment for rsl-rl. An action is a wish: ahead and turning right, from -1 to 1."""

    def __init__(
        self,
        robot: dict[str, Any],
        num_envs: int,
        episode_s: float = 40.0,
        room_m: tuple[float, float] = (4.0, 7.0),
        spread: bool = True,
        seed: int = 0,
    ) -> None:
        torch.manual_seed(seed)
        self.robots = r = Robots(robot, num_envs, None, Spread() if spread else None, BOXES)
        self.num_envs, self.num_actions = num_envs, 2
        self.device, self.cfg = r.device, {}
        self.max_episode_length = int(episode_s * PILOT_HZ)
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=r.device)
        self.noise = 1.0 if spread else 0.0
        self.room_m = room_m
        self.walking = Network(Path(robot["walking"]), r.device)

        def per_env(*shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
            return torch.zeros(num_envs, *shape, device=r.device, dtype=dtype)

        self._last_joints = per_env(len(r.joints))
        self._wish = per_env(2)
        self._box_at, self._box_half = per_env(BOXES, 3), per_env(BOXES, 3)
        self._box_yaw, self._half_room = per_env(BOXES), per_env()
        self._seen_floor = per_env(CELLS, CELLS, dtype=torch.bool)
        self._poses = per_env(DECISION_HZ // PILOT_HZ, 7)

        camera = r.host.body("camera")
        self._camera_at = torch.tensor(camera.pos, device=r.device, dtype=torch.float32)
        self._camera_turn = rotation(
            torch.tensor(camera.quat, device=r.device, dtype=torch.float32)
        )
        wide, high = np.tan(np.radians(FOV_DEG) / 2)
        x = (2 * torch.arange(WIDTH, device=r.device) + 1) / WIDTH - 1
        y = (2 * torch.arange(HEIGHT, device=r.device) + 1) / HEIGHT - 1
        rows, columns = torch.meshgrid(y, x, indexing="ij")
        # One metre along the camera's axis; the model's y is ahead.
        rays = [columns * wide, torch.ones_like(rows), -rows * high]
        self._rays = torch.stack(rays, -1).reshape(-1, 3)
        centres = (torch.arange(CELLS, device=r.device) + 0.5 - CELLS / 2) * CELL_M
        self._cells = torch.stack(torch.meshgrid(centres, centres, indexing="ij"), -1)
        self._stand = r.qpos[0].clone()
        self._stand[:3] = torch.tensor([0.0, 0.0, self._standing_height()], device=r.device)
        self._stand[r._q] = r.start

        self._restart(torch.ones(num_envs, dtype=torch.bool, device=r.device))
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

    def _rooms(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Walls, tables, blocks along them or anywhere, and things on the floor: places, half
        sizes and turns of the boxes, and half the width of the rooms."""
        n, device = self.num_envs, self.device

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
            middle = between(-1, 1, 2) * (room[:, None] - 0.5)
            turn, height, leg = (
                between(-torch.pi, torch.pi),
                between(0.4, 0.8),
                between(0.015, 0.04),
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
        for i in range(first, BOXES):
            if i < first + BLOCKS:
                size, height = between(0.15, 0.6, 2), between(0.15, 0.7)
                at_wall, here = torch.rand(2, n, device=device) < 0.75
            else:
                size, height = between(0.03, 0.2, 2), between(0.03, 0.25)
                at_wall = torch.zeros(n, dtype=torch.bool, device=device)
                here = torch.rand(n, device=device) < 0.7
            place = between(-1, 1, 2) * room[:, None]
            axis = torch.rand(n, device=device) < 0.5
            against = place.sign() * (room[:, None] - size)
            along = torch.stack([axis, ~axis], -1) & at_wall[:, None]
            at[:, i, :2] = torch.where(along, against, place)
            at[:, i, 2] = torch.where(here, height, AWAY)
            half[:, i] = torch.cat([size, height[:, None]], 1)
            yaw[:, i] = torch.where(at_wall, 0.0, between(-torch.pi, torch.pi))
        return at, half, yaw, room

    def _restart(self, mask: torch.Tensor) -> None:
        r, n = self.robots, self.num_envs
        at, half, yaw, room = self._rooms()
        # The freest of some places, where half a metre around it is enough.
        places = (2 * torch.rand(n, 48, 2, device=self.device) - 1) * (room[:, None, None] - 0.4)
        space = _distance(places, at, half, yaw).amin(-1).clamp(max=0.5)
        best = (space + 1e-3 * torch.rand_like(space)).argmax(1)
        start = places[torch.arange(n, device=self.device), best]
        heading = 2 * torch.pi * torch.rand(n, device=self.device)

        qpos = self._stand.repeat(n, 1)
        qpos[:, :2] = start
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
        replace(self._last_joints, 0.0)
        replace(self._wish, 0.0)
        replace(self._poses, qpos[:, None, :7])
        self._seen_floor &= ~mask[:, None, None]
        self._seen_floor |= self._under() & mask[:, None, None]
        self.episode_length_buf.masked_fill_(mask, 0)

    def _under(self) -> torch.Tensor:
        """The cells of the floor that each robot stands over."""
        off = self._cells - self.robots.qpos[:, None, None, :2]
        return off.square().sum(-1) < BODY_M**2

    def _depth(self) -> torch.Tensor:
        """Distances along the camera's axis, from a moment ago, as in the engine's sensor."""
        n = self.num_envs
        ago = torch.randint(1, 4, (n,), device=self.device)
        pose = self._poses[torch.arange(n, device=self.device), -ago]
        turn = rotation(pose[:, 3:7])
        eye = pose[:, :3] + turn @ self._camera_at
        rays = self._rays @ (turn @ self._camera_turn).transpose(1, 2)

        floor = torch.where(rays[..., 2] < -1e-4, -eye[:, None, 2] / rays[..., 2], torch.inf)
        # Into each box's own frame, where it is a slab per axis.
        off = eye[:, None] - self._box_at
        off = torch.cat([_turned(off[..., :2], -self._box_yaw), off[..., 2:]], -1)[:, None]
        yaw = -self._box_yaw[:, None].expand(-1, rays.shape[1], -1)
        way = rays[:, :, None].expand(-1, -1, BOXES, -1)
        way = torch.cat([_turned(way[..., :2], yaw), way[..., 2:]], -1)
        way = torch.where(way.abs() < 1e-6, 1e-6, way)
        half = self._box_half[:, None]
        one, other = (-half - off) / way, (half - off) / way
        enter = torch.minimum(one, other).amax(-1)
        leave = torch.maximum(one, other).amin(-1)
        hit = torch.where((leave > enter) & (enter > 0), enter, torch.inf).amin(-1)
        depth = torch.minimum(floor, hit)
        noisy = depth * (1 + self.noise * 0.01 * depth * torch.randn_like(depth))
        return torch.where((depth >= NEAR_M) & (depth <= FAR_M), noisy, torch.nan)

    def _row(self) -> torch.Tensor:
        """What the pilot gets. `walker.rs` in robots-gym builds the same row."""
        r = self.robots
        near = (1 - self._depth() / FAR_M).nan_to_num(0.0)
        up = r.up + self.noise * 0.02 * torch.randn_like(r.up)
        turning = r.gyro[:, 2:] + self.noise * 0.05 * torch.randn_like(r.gyro[:, 2:])
        return torch.cat([near, up, turning, self._wish], 1)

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
        space = _distance(points, self._box_at, self._box_half, self._box_yaw).amin(-1)
        return torch.cat([(done | outside).float(), space.clamp(0, 1)], 1)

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
        with torch.no_grad():
            self._last_joints = self.walking(torch.cat(seen, 1))
        r.target.copy_(r.start + WALK_RAD * self._last_joints)
        r.step()
        self._poses = torch.cat([self._poses[:, 1:], r.qpos[:, None, :7]], 1)

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        r = self.robots
        low = torch.tensor([-0.5, -1.0], device=self.device)
        wish = torch.maximum(actions, low).clamp(max=1.0)
        touching = torch.zeros(self.num_envs, device=self.device)
        steps = DECISION_HZ // PILOT_HZ
        for _ in range(steps):
            self._walk(wish)
            touching += (r.touches(boxes=True) > 0) / steps
        self.episode_length_buf += 1

        broken = ~(torch.isfinite(r.qpos).all(1) & (r.qvel.abs().amax(1) < 200))
        fallen = broken | (r.up[:, 2] < FALLEN_UP)
        under = self._under()
        new = (under & ~self._seen_floor).flatten(1).sum(1) * CELL_M**2
        self._seen_floor |= under
        swath = 2 * BODY_M * AHEAD_MPS / PILOT_HZ
        parts = {
            "new floor": new / swath,
            "touching": -4.0 * touching,
            "steering": -0.3 * (wish - self._wish).square().sum(1),
            "fallen": -40.0 * fallen,
        }
        rewards = sum(parts.values())
        assert isinstance(rewards, torch.Tensor)
        log = {f"/reward {name}": value.nan_to_num().mean() for name, value in parts.items()}
        log["/touching"] = touching.mean()
        log["/falls per minute"] = fallen.float().mean() * 60 * PILOT_HZ
        self._wish = wish.clone()

        late = self.episode_length_buf >= self.max_episode_length
        done = fallen | late
        if late.any():
            floor = self._seen_floor[late].flatten(1).sum(1) * CELL_M**2
            log["/floor m2 at the end"] = floor.float().mean()
        self._restart(done)
        r.forward()
        row = self._row()
        frames = torch.cat([self._frames[:, 1:], row[:, None]], 1)
        self._frames = torch.where(done[:, None, None], row[:, None], frames)
        return (
            self.get_observations(),
            (0.1 * rewards).nan_to_num(),
            done,
            {"time_outs": late & ~fallen, "log": log},
        )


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
    signs = torch.tensor([1.0, -1, 1, -1, 1, -1], device=env.device)

    def row(values: torch.Tensor) -> torch.Tensor:
        picture, rest = values.split([WIDTH * HEIGHT, 6], -1)
        picture = picture.unflatten(-1, (HEIGHT, WIDTH)).flip(-1).flatten(-2)
        return torch.cat([picture, rest * signs], -1)

    if obs is not None:
        policy, critic = obs["policy"], obs["critic"]
        frames = row(policy.reshape(len(policy), FRAMES, ROW)).flatten(1)
        seen, speed, left, around = critic.split([ROW, 3, 1, 2 * MAP * MAP], 1)
        speed = speed * torch.tensor([1.0, -1, 1], device=env.device)
        around = around.unflatten(1, (2, MAP, MAP)).flip(-1).flatten(1)
        both = {"policy": frames, "critic": torch.cat([row(seen), speed, left, around], 1)}
        obs = TensorDict.cat([obs, TensorDict(both, obs.batch_size).to(obs.device)], 0)
    if actions is not None:
        turn = torch.tensor([1.0, -1], device=env.device)
        actions = torch.cat([actions, actions * turn], 0)
    return obs, actions
