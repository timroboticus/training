"""An agility course: finding a post with tags by camera, and getting there fast without touching
anything. The pilot of `roam.py`, on the legs of `legs.py`."""

import math
from pathlib import Path
from typing import Any

import torch
from tensordict import TensorDict

from training.gpu import preflight
from training.gpu.checks import fallen
from training.gpu.curriculum import Level, Pace
from training.gpu.legs import FRAMES as LEG_FRAMES
from training.gpu.legs import KNOWN_MPS
from training.gpu.physics import sim_device
from training.gpu.roam import (
    AWAY,
    BOXES,
    FOV_DEG,
    FRAMES,
    FURNITURE,
    HEIGHT,
    NEAR_M,
    PAN_RAD,
    PILOT_HZ,
    REST,
    TABLES,
    WALLS,
    WIDTH,
    Roam,
    _distance,
    _turned,
)
from training.gpu.roam import FAR_M as MOST_M
from training.gpu.roam import ROW as ROAM_ROW
from training.gpu.robots import (
    DECISION_HZ,
    Network,
    ahead_left_up,
    camera_rays,
    cast,
    rotation,
)
from training.gpu.stairs import MOST, WALK_RAD

POST = FURNITURE
"""Its box is one that rooms with a platform use for steps."""
POST_M, THERE_M = (0.1, 0.1, 0.5), 0.6
SEEN = 5
"""Where the post is: sine and cosine to the right, distance, time since, and whether it knows."""
ROW = ROAM_ROW + SEEN
FAR_M, AGO_S = 5.0, 5.0
PIXELS = WIDTH * HEIGHT
PART, CAMERA = 6, (96, 54)
"""The camera's own picture, and how many of its rows and columns make one pixel of the pilot's."""
EYE_M, TALL_M = 0.82, 0.1
FLOOR_M = (0.12, 0.03)
AHEAD_MPS, TURN_RAD_S = 1.0, 1.5

# How the engine reads tags, and `course.rs` in robots-gym builds slaloms.
TAG_M, TAG_AT_M = 0.16, 0.8
VIEW_DEG = (69.4, 42.5)
FOCAL_PX = 1280 / (2 * math.tan(math.radians(VIEW_DEG[0] / 2)))
MIN_PX, EXPOSURE_S, EDGE_PX = 25.0, 0.01, 0.5
LANE_M, ROWS, ACROSS = 3.2, 3, 4
GAP_M = (0.8, 1.2)

ROBOT_M = 0.32
CELL_M, CELLS = 0.1, 90
BLOCKED = 20.0
"""A metre where it doesn't fit counts as this many."""
AROUND, AROUND_M = 9, 0.4


class Course(Roam):
    """An environment for rsl-rl, with the actions of `Roam`. Half of the robots have a slalom, the
    rest a room with furniture."""

    noise_shares = (1.0, 1.0, 0.2, 0.2)
    """More would shake its head so much that it can't read a tag."""
    REWARD = {
        "nearer": 10.0, "there": 1.0, "time": -0.3, "bumped": -20.0, "touching": -5.0,
        "fallen": -60.0, "sees": 0.3, "steering": -0.3, "head": -0.05,
    }  # fmt: skip
    PACE = Pace(start=(0.0, 0.3), up=0.04, down=0.03, resumed=(0.6, 1.0))
    """More in the way, slaloms with narrower gaps, as it gets there cleanly."""

    def __init__(
        self,
        robot: dict[str, Any],
        num_envs: int,
        legs: str,
        episode_s: float = 40.0,
        room_m: tuple[float, float] = (4.5, 7.0),
        spread: bool = True,
        seed: int = 0,
        checks: dict[str, Any] | None = None,
        reward: dict[str, float] | None = None,
        curriculum: dict[str, Any] | None = None,
    ) -> None:
        device = sim_device()

        def per_env(*shape: int) -> torch.Tensor:
            return torch.zeros(num_envs, *shape, device=device)

        self.legs = Network(Path(legs), device)
        self._leg_frames = per_env(LEG_FRAMES, 9 + 3 * 22)
        self._fresh_legs = torch.ones(num_envs, dtype=torch.bool, device=device)
        self.level = Level(num_envs, device, self.PACE.changed(curriculum))
        self._slalom = torch.arange(num_envs, device=device) % 2 == 0
        self._post, self._field = per_env(2), per_env(CELLS, CELLS)
        self._track, self._left = per_env(2), per_env()
        self._thinks, self._age, self._knows = per_env(2), per_env(), per_env()
        self._way, self._touched = per_env(), per_env()
        centres = (torch.arange(CELLS, device=device) + 0.5 - CELLS / 2) * CELL_M
        self._grid = torch.stack(torch.meshgrid(centres, centres, indexing="ij"), -1)
        self._tall, self._talls = per_env(PIXELS), per_env(FRAMES, PIXELS)
        # Every other row and column, the same from the left as from the right.
        half_way = CAMERA[0] // 2
        columns = [c + (c < half_way) for c in range(0, CAMERA[0], 2)]
        fine = camera_rays(*CAMERA, FOV_DEG, device).unflatten(0, (CAMERA[1], CAMERA[0]))
        self._fine = fine[1::2][:, columns].flatten(0, 1)
        # Those that the smaller picture has.
        own = torch.zeros(CAMERA[1] // 2, len(columns), dtype=torch.bool, device=device)
        own[::3, : len(columns) // 2 : 3] = own[::3, len(columns) // 2 + 2 :: 3] = True
        self._own = own.flatten()
        super().__init__(robot, num_envs, platforms=0.0, episode_s=episode_s, room_m=room_m,
                         spread=spread, seed=seed, checks=checks, reward=reward)  # fmt: skip
        self.robots.bumps = self.robots.boxes[: POST + 1]

    def _slaloms(
        self, at: torch.Tensor, half: torch.Tensor, yaw: torch.Tensor, level: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """As in `course.rs`, along y, with wider gaps where it is easy: starts and posts."""
        n, device = len(at), self.device

        def between(low: Any, high: Any, *shape: int) -> torch.Tensor:
            return low + (high - low) * torch.rand(n, *shape, device=device)

        at[:], half[:], yaw[:] = 0.0, 0.1, 0.0
        at[..., 2] = AWAY
        easier = 0.5 * (1 - level)
        y = between(1.3, 1.6)
        for row in range(ROWS):
            gap = between(GAP_M[0], GAP_M[1]) + easier
            height = between(0.3, 1.2) / 2
            here = torch.rand(n, device=device) < 0.4 + 0.6 * level
            fence = torch.rand(n, device=device) < 0.6
            middle = between(-1, 1) * (LANE_M - gap) / 2
            deep = between(0.1, 0.4) / 2
            first = between(0, 1) * gap - LANE_M / 2
            for i in range(ACROSS):
                box = WALLS + row * ACROSS + i
                side = 2 * i - 1
                edge = middle + side * gap / 2
                long = (LANE_M / 2 - side * edge).clamp(min=0.02) / 2
                x = torch.where(fence, edge + side * long, first)
                size = torch.stack(
                    [torch.where(fence, long, 0.05), torch.where(fence, deep, 0.05), height], -1
                )
                there = here & torch.where(fence, i < 2 and long > 0.025, x < LANE_M / 2)
                at[:, box, 0] = x
                at[:, box, 1] = y + between(-0.2, 0.2) * ~fence
                at[:, box, 2] = torch.where(there, height, AWAY)
                half[:, box] = size
                first = first + gap + 0.1 + between(0, 0.3)
            y = y + between(1.5, 1.8)
        aside = LANE_M / 2 - 0.5
        start = torch.stack([between(-aside, aside), torch.zeros(n, device=device)], -1)
        post = torch.stack([between(-aside, aside), y - 0.3], -1)
        back, end = -0.7, post[:, 1] + 0.8
        for i, side in enumerate((-1, 1)):
            at[:, i, 0], at[:, i, 1] = side * (LANE_M / 2 + 0.05), (back + end) / 2
            half[:, i, 0], half[:, i, 1] = 0.05, (end - back) / 2
        at[:, 2, 1], at[:, 3, 1] = back - 0.05, end + 0.05
        half[:, 2:4, 0], half[:, 2:4, 1] = LANE_M / 2 + 0.1, 0.05
        at[:, :4, 2] = half[:, :4, 2] = 0.25
        shift = (back + end) / 2
        at[:, :FURNITURE, 1] -= shift[:, None]
        start[:, 1] -= shift
        post[:, 1] -= shift
        return start, post

    def _fields(self, space: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
        """Length of the way to the post from every cell, where a tight way counts as longer."""
        tight = 1 + 2 * ((0.5 - space) / 0.18).clamp(0, 1)
        cost = torch.where(space < ROBOT_M, BLOCKED, tight) * CELL_M
        off = (self._grid - post[:, None, None]).norm(dim=-1)
        way = torch.where(off < THERE_M, 0.0, 1e3)
        for i in range(220):
            wide = torch.nn.functional.pad(way, (1, 1, 1, 1), value=1e3)
            near = torch.stack(
                [wide[:, 2:, 1:-1], wide[:, :-2, 1:-1], wide[:, 1:-1, 2:], wide[:, 1:-1, :-2]]
            )
            slant = torch.stack(
                [wide[:, 2:, 2:], wide[:, :-2, :-2], wide[:, 2:, :-2], wide[:, :-2, 2:]]
            )
            new = torch.minimum(near.amin(0) + cost, slant.amin(0) + 1.414 * cost)
            new = torch.minimum(way, new)
            if i % 20 == 19 and torch.equal(new, way):
                break
            way = new
        return way

    def _in_field(self, points: torch.Tensor) -> torch.Tensor:
        """The way from some places (x, y) of each robot."""
        where = points.flip(-1)[:, None] / (CELLS * CELL_M / 2)
        found = torch.nn.functional.grid_sample(
            self._field[:, None], where, padding_mode="border", align_corners=False
        )
        return found[:, 0, 0]

    def _restart(self, mask: torch.Tensor) -> None:
        r, device = self.robots, self.device
        for which in torch.nonzero(mask)[:, 0].split(256):
            n, env = len(which), torch.arange(len(which), device=device)
            at, half, yaw, room, _ = self._rooms(n)
            # Fewer things in the way at first.
            gone = torch.rand(n, FURNITURE - WALLS, device=device)
            gone = gone > 0.3 + 0.7 * self.level.values[which, None]
            # A table goes as a whole.
            tables = 5 * TABLES
            gone[:, :tables] = gone[:, :tables:5].repeat_interleave(5, 1)
            at[:, WALLS:FURNITURE, 2].masked_fill_(gone, AWAY)
            at[:, FURNITURE:, 2] = AWAY
            places = (2 * torch.rand(n, 64, 2, device=device) - 1) * (room[:, None, None] - 0.45)
            space = _distance(places, at, half, yaw).amin(-1).clamp(max=0.6)
            best = (space + 0.1 * torch.rand_like(space)).argmax(1)
            post = places[env, best]
            start = places[:, 0].clone()

            lane = self._slalom[which]
            course = [v.clone() for v in (at, half, yaw)]
            lane_start, lane_post = self._slaloms(*course, self.level.values[which])
            for values, others in zip((at, half, yaw), course, strict=True):
                values[lane] = others[lane]
            post = torch.where(lane[:, None], lane_post, post)

            space = _distance(self._grid.reshape(1, -1, 2).expand(n, -1, -1), at, half, yaw)
            space = space.amin(-1).unflatten(1, (CELLS, CELLS))
            self._field[which] = self._fields(space, post)
            # Somewhere in the room with a way to the post that is neither short nor blocked.
            cell = ((places / CELL_M) + CELLS / 2).long().clamp(0, CELLS - 1)
            way = self._field[which][env[:, None], cell[..., 0], cell[..., 1]]
            room_here = space[env[:, None], cell[..., 0], cell[..., 1]]
            fits = (way > 2.8) & (way < 12.0) & (room_here > 0.42)
            # If there is none, as far as it gets.
            rest = way.clamp(max=4) - 10.0 * (room_here < 0.42) - 5.0 * (way > 12)
            pick = torch.where(fits, 10 + torch.rand_like(way), rest).argmax(1)
            start = torch.where(lane[:, None], lane_start, places[env, pick])

            at[:, POST, :2], at[:, POST, 2] = post, POST_M[2]
            half[:, POST] = torch.tensor(POST_M, device=device)
            yaw[:, POST] = math.pi / 2 * torch.rand(n, device=device)
            self._box_at[which], self._box_half[which] = at, half
            self._box_yaw[which], self._half_room[which] = yaw, room
            self._post[which] = post

            heading = 2 * math.pi * torch.rand(n, device=device)
            qpos = r.qpos.clone()
            qpos[which] = self._stand
            qpos[which, :2] = start
            qpos[which, 3], qpos[which, 6] = torch.cos(heading / 2), torch.sin(heading / 2)
            own = torch.zeros_like(mask)
            own[which] = True
            quat = torch.zeros(self.num_envs, BOXES, 4, device=device)
            quat[..., 0], quat[..., 3] = torch.cos(self._box_yaw / 2), torch.sin(self._box_yaw / 2)
            r.furnish(own, self._box_at, quat, self._box_half)
            r.place(own, qpos, torch.zeros_like(r.qvel), qpos[:, r._q].clone())
        for values in (
            self._last_joints, self._wish, self._track, self._left, self._thinks, self._age,
            self._knows, self._touched, self.episode_length_buf,
        ):  # fmt: skip
            values[mask] = 0
        self._fresh_legs |= mask
        self._way = torch.where(mask, self._in_field(r.qpos[:, None, :2])[:, 0], self._way)

    def _look(self, fresh: torch.Tensor) -> None:
        who = torch.nonzero(fresh)[:, 0]
        if len(who):
            eye, turn = self.robots.camera
            depth = self.robots.sight(eye, turn, self._fine, who)
            noisy = depth * (1 + self.noise * 0.01 * depth * torch.randn_like(depth))
            seen = (depth >= NEAR_M) & (depth <= MOST_M)
            self._near[who] = torch.where(seen, 1 - noisy / MOST_M, 0.0)[:, self._own]
            self._tall[who] = self._tallest(noisy, seen, turn[who])
        self._read_tags(fresh)

    def _tallest(self, depth: torch.Tensor, seen: torch.Tensor, turn: torch.Tensor) -> torch.Tensor:
        """The height of the tallest thing in each part of the picture, as `walker.rs` does."""
        # It knows which way is up only so well, so it looks for the floor in the picture.
        up = torch.zeros(len(depth), 3, device=self.device)
        up[:, 2] = 1.0
        up[:, :2] = self.noise * 0.02 * torch.randn_like(up[:, :2])
        rays = self._fine @ turn.transpose(1, 2)
        high = EYE_M + (rays @ up[..., None])[..., 0] * depth
        at = torch.cat([torch.ones_like(depth)[..., None], rays[..., :2] * depth[..., None]], -1)
        at, flat = torch.where(seen[..., None], at, 0.0), torch.where(seen, high, 0.0)
        floor = torch.zeros(len(depth), 3, 1, device=self.device)
        for near_m in FLOOR_M:
            near = ((flat - (at @ floor)[..., 0]).abs() < near_m) & seen
            these = at * near[..., None]
            square = these.transpose(1, 2) @ these + torch.eye(3, device=self.device)
            floor = torch.linalg.solve(square, these.transpose(1, 2) @ flat[..., None])
        high = high - (at @ floor)[..., 0]
        high = torch.where(seen, high, -torch.inf)
        high = high.unflatten(1, (HEIGHT, PART // 2, WIDTH, PART // 2)).amax((2, 4)).flatten(1)
        return torch.where(high.isfinite(), (high / TALL_M).clamp(-0.5, 1), 0.0)

    def _heading(self) -> torch.Tensor:
        turn = rotation(self.robots.qpos[:, 3:7])
        return torch.atan2(turn[:, 1, 1], turn[:, 0, 1])

    def _read_tags(self, fresh: torch.Tensor) -> None:
        r, n = self.robots, self.num_envs
        eye, turn = r.camera
        side = self._box_yaw[:, POST, None] + torch.arange(4, device=self.device) * math.pi / 2
        out = torch.stack([torch.cos(side), torch.sin(side), torch.zeros_like(side)], -1)
        tags = torch.cat([self._post, torch.full((n, 1), TAG_AT_M, device=self.device)], 1)
        tags = tags[:, None] + (POST_M[0] + 0.001) * out
        off = tags - eye[:, None]
        far = off.norm(dim=-1)
        x, deep, z = (off @ turn).unbind(-1)
        edges = [math.tan(math.radians(v / 2)) * deep for v in VIEW_DEG]
        whole = (deep > 0.05) & (x.abs() + TAG_M / 2 < edges[0]) & (z.abs() + TAG_M / 2 < edges[1])
        size_px = FOCAL_PX * TAG_M / deep.clamp(min=0.05)
        across_px = size_px * -(out * off).sum(-1) / far
        # How fast it crosses the picture.
        body = rotation(r.qpos[:, 3:7])
        pan, tilt = r.qvel[:, r.head_q - 1].unbind(1)
        spin = (body @ r.qvel[:, 3:6, None])[..., 0] + body[:, :, 2] * pan[:, None]
        spin = spin + turn[:, :, 0] * tilt[:, None]
        moves = torch.linalg.cross(spin[:, None].expand_as(off), off) + r.qvel[:, None, :3]
        along = off / far[..., None]
        moves = moves - (moves * along).sum(-1, keepdim=True) * along
        blur_px = moves.norm(dim=-1) / far * FOCAL_PX * EXPOSURE_S
        good = whole & (across_px > MIN_PX) & (blur_px < across_px / 8)
        which = torch.cat([r.boxes, r._limbs])
        half = torch.cat([r.box_half(), r._limb_half.expand(n, -1, -1)], 1)
        hit = cast(eye, off, r.geom_pos[:, which], r.geom_rotation(which), half)
        good &= hit > 1 - 0.01 / far
        self.sees = good.any(1)

        far = torch.where(good, far, torch.inf)
        nearest = far.argmin(1)
        seen = off[torch.arange(n, device=self.device), nearest, :2]
        error = self.noise * EDGE_PX * torch.randn(n, 2, device=self.device)
        flat = seen.norm(dim=1)
        flat_noisy = flat * (1 + error[:, 0] * flat / (FOCAL_PX * TAG_M)) + POST_M[0]
        # From its own heading into its own reckoning.
        way = torch.atan2(seen[:, 1], seen[:, 0]) - self._heading() + error[:, 1] / FOCAL_PX
        way = way + self.noise * 0.02 * torch.randn_like(way) + self._left
        place = flat_noisy[:, None] * torch.stack([torch.cos(way), torch.sin(way)], -1)
        new = self.sees & fresh
        self._thinks = torch.where(new[:, None], self._track + place, self._thinks)
        self._age = torch.where(new, 0.0, self._age)
        self._knows = torch.where(new, 1.0, self._knows)

    def _row(self) -> torch.Tensor:
        off = _turned(self._thinks - self._track, -self._left)
        far = off.norm(dim=1).clamp(min=1e-3)
        where = torch.stack(
            [-off[:, 1] / far, off[:, 0] / far, (far / FAR_M).clamp(max=1),
             (self._age / AGO_S).clamp(max=1), torch.ones_like(far)], 1,
        )  # fmt: skip
        never = torch.tensor([0.0, 0, 0, 1, 0], device=self.device)
        where = torch.where(self._knows[:, None] > 0, where, never)
        return torch.cat([super()._row(), where], 1)

    def _critic_map(self) -> torch.Tensor:
        """For the critic only: how far the way is, and how much space there is, around it."""
        r = self.robots
        steps = (torch.arange(AROUND, device=self.device) - AROUND // 2) * AROUND_M
        ahead, left = torch.meshgrid(steps, steps, indexing="ij")
        turn = rotation(r.qpos[:, 3:7])
        front = torch.nn.functional.normalize(turn[:, :2, 1], dim=1)
        side = torch.stack([-front[:, 1], front[:, 0]], 1)
        points = r.qpos[:, None, :2] + ahead.flatten()[:, None] * front[:, None]
        points = points + left.flatten()[:, None] * side[:, None]
        space = _distance(points, self._box_at, self._box_half, self._box_yaw).amin(-1)
        here = self._in_field(r.qpos[:, None, :2])
        nearer = (self._in_field(points) - here).clamp(-2, 2)
        return torch.cat([space.clamp(0, 1), nearer, 0.1 * here], 1)

    def get_observations(self) -> TensorDict:
        r = self.robots
        turn = rotation(r.qpos[:, 3:7])
        speed = ahead_left_up((r.qvel[:, None, :3] @ turn)[:, 0])
        left = (self.episode_length_buf / self.max_episode_length)[:, None]
        truth = [self._frames[:, -1], speed, left, self._touched[:, None], self._critic_map()]
        pilot = torch.cat([self._frames.flatten(1), self._talls.flatten(1)], 1)
        groups = {"policy": pilot, "critic": torch.cat([*truth, self._tall], 1)}
        return TensorDict(groups, batch_size=self.num_envs, device=self.device)

    def _walk(self, wish: torch.Tensor) -> None:
        r = self.robots
        ahead, right_turn = AHEAD_MPS * wish[:, 0], TURN_RAD_S * wish[:, 1]

        def rough(values: torch.Tensor, size: float) -> torch.Tensor:
            return values + self.noise * size * torch.randn_like(values)

        gyro, speeds = rough(r.gyro, 0.05), rough(r.speeds, 0.2)
        asked = torch.stack([ahead, torch.zeros_like(ahead), -right_turn], 1)
        body = torch.cat([gyro, -rough(r.up, 0.02), rough(r.angles, 0.01) - r.start], 1)
        row = torch.cat([asked, body, 0.05 * speeds, self._last_joints.clamp(-MOST, MOST)], 1)
        frames = torch.cat([self._leg_frames[:, 1:], row[:, None]], 1)
        self._leg_frames = torch.where(self._fresh_legs[:, None, None], row[:, None], frames)
        self._fresh_legs[:] = False
        known = asked.clone()
        known[:, 0].clamp_(-KNOWN_MPS, KNOWN_MPS)
        with torch.no_grad():
            raw = self.walking(torch.cat([known, body, speeds, self._last_joints], 1))
            raw = raw + self.legs(self._leg_frames.flatten(1))
        self._last_joints = raw
        r.target.copy_(r.start + WALK_RAD * raw.clamp(-MOST, MOST))
        r.head_target.copy_(torch.stack([-PAN_RAD * wish[:, 2], self._tilt(wish[:, 3])], 1))
        # Its own reckoning, by what it asks of its legs.
        self._left += (gyro * r.up).sum(1) / DECISION_HZ
        way = torch.stack([torch.cos(self._left), torch.sin(self._left)], -1)
        self._track += way * ahead[:, None] / DECISION_HZ
        self._age += 1 / DECISION_HZ
        r.step()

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
        there = self.success()
        way = self._in_field(r.qpos[:, None, :2])[:, 0]
        nearer = (self._way - way).clamp(-1, 1)
        self._way = way
        bumped = (touching > 0) & (self._touched == 0)
        self._touched = torch.maximum(self._touched, (touching > 0).float())
        clean = there & (self._touched == 0)
        # A touch or a fall costs more than any haste can win.
        w = self.weights
        parts = {
            "nearer": w["nearer"] * nearer,
            "there": w["there"] * (15.0 * there + 25.0 * clean),
            "time": w["time"] * torch.ones_like(way),
            "bumped": w["bumped"] * bumped,
            "touching": w["touching"] * touching,
            "fallen": w["fallen"] * fell,
            "sees": w["sees"] * self.sees * (1 - self.level.values.mean()),
            "steering": w["steering"] * (wish - self._wish)[:, :2].square().sum(1),
            "head": w["head"] * (wish - self._wish)[:, 2:].square().sum(1),
        }
        rewards = sum(parts.values())
        assert isinstance(rewards, torch.Tensor)
        self.parts = parts
        log = {f"/reward {name}": value.nan_to_num().mean() for name, value in parts.items()}
        self._wish = wish.clone()

        late = self.episode_length_buf >= self.max_episode_length
        done = fell | late | there
        self.level.update(done, clean)
        log |= self.level.log()
        log["/sees the post"] = self.sees.float().mean()
        for name, ones in (("slalom", self._slalom), ("room", ~self._slalom)):
            ended = done & ones
            if ended.any():
                log[f"/clean {name}"] = clean[ended].float().mean()
                log[f"/there {name}"] = there[ended].float().mean()
                log[f"/fell {name}"] = fell[ended].float().mean()
        if clean.any():
            log["/seconds when clean"] = self.episode_length_buf[clean].float().mean() / PILOT_HZ
        self.ended = {"clean": clean, "there": there, "fallen": fell, "done": done}
        if done.any():
            self._restart(done)
        r.forward()
        self._look(done)
        row = self._row()
        frames = torch.cat([self._frames[:, 1:], row[:, None]], 1)
        self._frames = torch.where(done[:, None, None], row[:, None], frames)
        talls = torch.cat([self._talls[:, 1:], self._tall[:, None]], 1)
        self._talls = torch.where(done[:, None, None], self._tall[:, None], talls)
        return (
            self.get_observations(),
            (0.1 * rewards).nan_to_num(),
            done,
            {"time_outs": late & ~fell & ~there, "log": log},
        )

    def success(self) -> torch.Tensor:
        """At the post, standing."""
        r = self.robots
        return ~fallen(r, self.checks) & ((r.qpos[:, :2] - self._post).norm(dim=1) < THERE_M)

    def probes(self) -> dict[str, preflight.Probe]:
        r = self.robots

        def near_the_post(far_m: float) -> None:
            """On the way from where it started, facing the post."""
            way = torch.nn.functional.normalize(r.qpos[:, :2] - self._post, dim=1)
            r.qpos[:, :2] = self._post + far_m * way
            heading = torch.atan2(way[:, 0], -way[:, 1])
            r.qpos[:, 3:7] = 0.0
            r.qpos[:, 3], r.qpos[:, 6] = torch.cos(heading / 2), torch.sin(heading / 2)
            r.forward()

        def nearer() -> None:
            self._way += 1.0

        def looking() -> torch.Tensor:
            """At the post, its head turned up as far as the tags."""
            near_the_post(1.5)
            up = torch.zeros(self.num_envs, self.num_actions, device=self.device)
            up[:, 3] = 0.5
            r.qpos[:, r.head_q[1]] = self._tilt(up[:, 3])
            r.forward()
            return up

        return {
            "nearer": nearer,
            "there": lambda: near_the_post(0.4),
            "time": preflight.as_is,
            "bumped": lambda: preflight.boxed(r, r.feet[0]),
            "touching": lambda: preflight.boxed(r, r.feet[0]),
            "fallen": lambda: preflight.lie(r),
            "sees": looking,
            "steering": preflight.shaken(self),
            "head": preflight.shaken(self),
            preflight.SUCCESS: lambda: near_the_post(0.4),
        }


def mirrored(
    env: Course, obs: TensorDict | None, actions: torch.Tensor | None
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """Everything again as seen in a mirror."""
    signs = torch.tensor([1.0, -1, 1, -1, 1, -1, -1, 1, -1, 1, -1, 1, 1, 1, 1], device=env.device)

    def flipped(pictures: torch.Tensor) -> torch.Tensor:
        return pictures.unflatten(-1, (-1, WIDTH)).flip(-1).flatten(-2)

    def row(values: torch.Tensor) -> torch.Tensor:
        picture, rest = values.split([WIDTH * HEIGHT, REST + SEEN], -1)
        return torch.cat([flipped(picture), rest * signs], -1)

    if obs is not None:
        frames, talls = obs["policy"].split([FRAMES * ROW, FRAMES * PIXELS], 1)
        frames = row(frames.unflatten(1, (FRAMES, ROW))).flatten(1)
        sizes = [ROW, 3, 2, 2 * AROUND * AROUND, 1, PIXELS]
        seen, speed, flags, around, here, tall = obs["critic"].split(sizes, 1)
        speed = speed * torch.tensor([1.0, -1, 1], device=env.device)
        around = around.unflatten(1, (2, AROUND, AROUND)).flip(-1).flatten(1)
        critic = torch.cat([row(seen), speed, flags, around, here, flipped(tall)], 1)
        both = {"policy": torch.cat([frames, flipped(talls)], 1), "critic": critic}
        obs = TensorDict.cat([obs, TensorDict(both, obs.batch_size).to(obs.device)], 0)
    if actions is not None:
        turn = torch.tensor([1.0, -1, -1, 1], device=env.device)
        actions = torch.cat([actions, actions * turn], 0)
    return obs, actions
