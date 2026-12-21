"""Walking for a small robot with two legs, from nothing: many copies of the Open Duck Mini in
MuJoCo Warp with servos like those of the simulated real one. Runs on the processor too, for
tests."""

import math
from dataclasses import dataclass
from typing import Any

import mujoco as mj
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp
from tensordict import TensorDict

from training.gpu.robots import (
    PHYSICS_HZ,
    ahead_left_up,
    host_model,
    mirrored_joints,
    rotation,
)

DECISION_HZ = 50
SUBSTEPS = PHYSICS_HZ // DECISION_HZ
FRAMES = 5
ACTION_RAD = 0.25
MOST = 4.0
STILL = 0.05
"""These and the rows that `Duck` remembers are the same as in `duck.rs` in robots-gym."""

NM_PER_VOLT, NM_PER_RAD_S = 0.2746, 0.3508
"""What a STS3215 for 7.4 V can pull at most: the first times its voltage, less the second times its
speed. From 1.91 N·m and 2.5 A stalled, and 52 rpm and 0.15 A without load."""
PRESSED_N = 1.47
"""Closes the switch under a foot."""
LIFT_M = 0.03
"""How high a foot swings in the middle of its step."""
FALLEN_UP = 0.5


@dataclass(frozen=True)
class Spread:
    """How much the robots and their floors differ, so that a policy doesn't rely on details."""

    friction: tuple[float, float] = (0.4, 1.1)
    softness_s: tuple[float, float] = (0.01, 0.03)
    slope_rad: float = 0.04
    volts: tuple[float, float] = (6.4, 8.3)
    stiffness: tuple[float, float] = (0.7, 1.1)
    mass: tuple[float, float] = (0.9, 1.1)
    trunk_off_m: float = 0.012
    armature: tuple[float, float] = (0.8, 1.3)
    joint_friction: tuple[float, float] = (0.4, 1.8)
    zero_off_rad: float = 0.015
    tilt_off: float = 0.015
    delay_steps: int = 3


@wp.kernel
def _drive(
    substep: int,
    delay: wp.array[int],
    before: wp.array2d[float],
    after: wp.array2d[float],
    volts: wp.array[float],
    limits: wp.array[float],
    speed_at: wp.array[int],
    qvel: wp.array2d[float],
    ctrl: wp.array2d[float],
    force: wp.array2d[wp.vec2],
):
    """The target after a delay, and what the servo can pull at its speed and voltage."""
    world, i = wp.tid()
    ctrl[world, i] = after[world, i] if substep >= delay[world] else before[world, i]
    stalled = NM_PER_VOLT * volts[world]
    lost = NM_PER_RAD_S * qvel[world, speed_at[i]]
    limit = limits[i]
    force[world, i] = wp.vec2(
        wp.clamp(-stalled - lost, -limit, limit), wp.clamp(stalled - lost, -limit, limit)
    )


class Ducks:
    """`robot` is what `robots_gym.SimConfig.practice()` returns. Its legs are the first joints."""

    def __init__(
        self,
        robot: dict[str, Any],
        count: int,
        spread: Spread | None = None,
        contacts: int = 24,
        device: str = "cuda",
    ) -> None:
        self.count, self.spread, self.gait = count, spread, robot["gait"]
        joints = robot["joints"]
        self.legs = robot["gait"]["legs"]
        every_limit = [j["torque_limit_nm"] for j in joints]
        self.host = self._with_switches(robot["mjcf"], joints, every_limit)
        self.device = torch.device(device)
        names = [j["name"] for j in joints]

        def ids(values: Any) -> torch.Tensor:
            return torch.tensor(np.array(values, np.int64), device=self.device)

        def numbers(values: Any) -> torch.Tensor:
            return torch.tensor(np.array(values, np.float32), device=self.device)

        self._every_q = ids([self.host.joint(n).qposadr[0] for n in names])
        speed_at = [int(self.host.joint(n).dofadr[0]) for n in names]
        self._every_start = numbers([j["start_rad"] for j in joints])
        legs = names[: self.legs]
        self.q, self.v = self._every_q[: self.legs], ids(speed_at)[: self.legs]
        self.start = self._every_start[: self.legs]
        self.low, self.high = numbers([self.host.joint(n).range for n in legs]).T
        self.limits = numbers(every_limit)[: self.legs]
        feet = [self.host.body(f"{side}_foot") for side in ("left", "right")]
        # The sole is the first shape of a foot.
        self.soles = ids([foot.geomadr[0] for foot in feet])
        self._sole_half = numbers(self.host.geom_size)[self.soles]
        switches = [self.host.sensor(f"{side} switch").adr[0] for side in ("left", "right")]
        self._switches = ids(switches)
        mirrors = [(left, right) for left, right in robot["roles"]["mirrors"]]
        self.mirror, signs = mirrored_joints(self.host, legs, mirrors)
        self.mirror_sign = numbers(signs)
        self.stand_m, self._flat = self._standing()

        with wp.ScopedDevice(device):
            self.model = mjw.put_model(self.host)
            self.model.opt.warn_overflow = False
            self.data = mjw.make_data(
                self.host, nworld=count, nconmax=contacts, njmax=50 + 4 * contacts
            )
            self._old = wp.zeros((count, len(names)), dtype=float)
            self._new = wp.zeros((count, len(names)), dtype=float)
            self._delay = wp.zeros(count, dtype=int)
            self._volts = wp.full(count, 7.4, dtype=float)
            self._most = wp.array(np.array(every_limit, np.float32), dtype=float)
            self._speed_at = wp.array(np.array(speed_at, np.int32), dtype=int)
        self.qpos, self.qvel = wp.to_torch(self.data.qpos), wp.to_torch(self.data.qvel)
        self.target = wp.to_torch(self._new)
        self.target.copy_(self._every_start.expand_as(self.target))
        self._own("actuator_forcerange")
        self._gravity = wp.to_torch(self.model.opt.gravity)[:1].repeat(count, 1).contiguous()
        self.model.opt.gravity = wp.from_torch(self._gravity, dtype=wp.vec3f)
        self.zero_off = torch.zeros(count, self.legs, device=self.device)
        self.tilt_off = torch.zeros(count, 3, device=self.device)
        self.friction = torch.full((count, 1), 0.7, device=self.device)
        if spread:
            self._differ(spread)
        self._graph = self._record(self._physics)
        self._forward = self._record(lambda: mjw.forward(self.model, self.data))

    @staticmethod
    def _with_switches(mjcf: str, joints: list[dict[str, Any]], limits: list[float]) -> mj.MjModel:
        spec = mj.MjSpec.from_string(mjcf)
        for side in ("left", "right"):
            foot = spec.body(f"{side}_foot")
            # Around all of the foot: it adds up what presses on it.
            foot.add_site(name=f"{side} sole", type=mj.mjtGeom.mjGEOM_SPHERE, size=[0.2, 0, 0])
            spec.add_sensor(
                name=f"{side} switch",
                type=mj.mjtSensor.mjSENS_TOUCH,
                objtype=mj.mjtObj.mjOBJ_SITE,
                objname=f"{side} sole",
            )
        return host_model(spec.to_xml(), joints, limits)

    def _standing(self) -> tuple[float, torch.Tensor]:
        """Height of the trunk's origin, and which way is up for each sole then."""
        data = mj.MjData(self.host)
        data.qpos[self._every_q.cpu().numpy()] = self._every_start.cpu().numpy()
        mj.mj_forward(self.host, data)
        soles = self.soles.cpu().numpy()
        up = data.geom_xmat[soles].reshape(-1, 3, 3)[:, 2]
        low = data.geom_xpos[soles, 2] - (np.abs(up) * self.host.geom_size[soles]).sum(1)
        return float(data.qpos[2] - low.min()), torch.tensor(
            np.eye(3)[np.abs(up).argmax(1)] * np.sign(up), device=self.device, dtype=torch.float32
        )

    def _record(self, work: Any) -> Any:
        """A function that does it, recorded for the graphics card if there is one."""
        if self.device.type != "cuda":
            return work
        with wp.ScopedCapture() as capture:
            work()
        return lambda: wp.capture_launch(capture.graph)

    def _physics(self) -> None:
        for substep in range(SUBSTEPS):
            inputs = [substep, self._delay, self._old, self._new, self._volts, self._most]
            inputs += [self._speed_at, self.data.qvel]
            outputs = [self.data.ctrl, self.model.actuator_forcerange]
            wp.launch(_drive, self._new.shape, inputs, outputs, device=str(self.device))
            mjw.step(self.model, self.data)

    def _own(self, name: str) -> torch.Tensor:
        """Gives every robot its own values of a field of the model."""
        field = getattr(self.model, name)
        values = wp.to_torch(field)
        if len(values) != self.count:
            values = values[:1].repeat(self.count, *[1] * (values.dim() - 1)).contiguous()
            setattr(self.model, name, wp.from_torch(values, dtype=field.dtype))
        return values

    def _differ(self, spread: Spread) -> None:
        def within(limits: tuple[float, float], width: int) -> torch.Tensor:
            low, high = limits
            return low + (high - low) * torch.rand(self.count, width, device=self.device)

        self.friction = within(spread.friction, 1)
        self._own("geom_friction")[..., 0] = self.friction
        self._own("geom_solref")[..., 0] = within(spread.softness_s, 1)
        mass = within(spread.mass, self.host.nbody)
        self._own("body_mass").mul_(mass)
        self._own("body_inertia").mul_(mass[..., None])
        trunk = self.host.body("trunk").id
        off = spread.trunk_off_m * (2 * torch.rand(self.count, 3, device=self.device) - 1)
        self._own("body_ipos")[:, trunk] += off
        self._own("dof_armature").mul_(within(spread.armature, self.host.nv))
        self._own("dof_frictionloss").mul_(within(spread.joint_friction, self.host.nv))
        stiffness = within(spread.stiffness, self.host.nu)
        self._own("actuator_gainprm")[..., 0] *= stiffness
        self._own("actuator_biasprm")[..., 1] *= stiffness
        wp.to_torch(self._volts).copy_(within(spread.volts, 1)[:, 0])
        # A floor that slopes, or the same seen from the robot: gravity that does.
        slope = spread.slope_rad * torch.rand(self.count, device=self.device)
        way = 2 * math.pi * torch.rand(self.count, device=self.device)
        aside = torch.sin(slope)
        down = torch.stack([aside * torch.cos(way), aside * torch.sin(way), -torch.cos(slope)], 1)
        self._gravity.copy_(down * self._gravity.norm(dim=1, keepdim=True))
        self.zero_off.normal_(0, spread.zero_off_rad)
        self.tilt_off.normal_(0, spread.tilt_off)

    def step(self) -> None:
        """One decision: the servos go for `target`, after each robot's own delay."""
        if self.spread:
            wp.to_torch(self._delay).random_(0, self.spread.delay_steps + 1)
        self._graph()
        wp.copy(self._old, self._new)

    def forward(self) -> None:
        """Brings everything that follows from the state up to date."""
        self._forward()

    def place(self, mask: torch.Tensor, qpos: torch.Tensor, qvel: torch.Tensor) -> None:
        """Starts the robots in `mask` again in another state, which they try to keep."""
        mask = mask[:, None]
        self.qpos.copy_(torch.where(mask, qpos, self.qpos))
        self.qvel.copy_(torch.where(mask, qvel, self.qvel))
        for values in (wp.to_torch(self.data.qacc_warmstart), wp.to_torch(self.data.qacc)):
            values.masked_fill_(mask, 0.0)
        self.target.copy_(torch.where(mask, qpos[:, self._every_q], self.target))
        old = wp.to_torch(self._old)
        old.copy_(torch.where(mask, self.target, old))

    def standing(self) -> torch.Tensor:
        """Everything where it starts, just above the floor."""
        qpos = torch.zeros_like(self.qpos)
        qpos[:, 2], qpos[:, 3] = self.stand_m + 0.002, 1.0
        qpos[:, self._every_q] = self._every_start
        return qpos

    @property
    def angles(self) -> torch.Tensor:
        return self.qpos[:, self.q]

    @property
    def speeds(self) -> torch.Tensor:
        return self.qvel[:, self.v]

    @property
    def torques(self) -> torch.Tensor:
        return wp.to_torch(self.data.actuator_force)[:, : self.legs]

    @property
    def turn(self) -> torch.Tensor:
        return rotation(self.qpos[:, 3:7])

    @property
    def up(self) -> torch.Tensor:
        """Away from the pull of gravity, as its IMU has it."""
        up = -torch.nn.functional.normalize(self._gravity, dim=1)
        return ahead_left_up((up[:, None] @ self.turn)[:, 0])

    @property
    def gyro(self) -> torch.Tensor:
        return ahead_left_up(self.qvel[:, 3:6])

    @property
    def pressed_n(self) -> torch.Tensor:
        return wp.to_torch(self.data.sensordata)[:, self._switches]

    def feet(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The middle of each sole, how far its lowest corner is above the floor, and how much of it
        points up."""
        at = wp.to_torch(self.data.geom_xpos)[:, self.soles]
        turn = rotation(wp.to_torch(self.data.geom_xquat)[:, self.soles])
        low = at[..., 2] - (turn[..., 2, :].abs() * self._sole_half).sum(-1)
        return at, low, (turn[..., 2, :] * self._flat).sum(-1)

    def touches_itself(self) -> torch.Tensor:
        """How many places of each robot touch another part of it."""
        contact = self.data.contact
        used = int(self.data.nacon.numpy()[0])
        pair = wp.to_torch(contact.geom)[:used].long()
        body = torch.as_tensor(self.host.geom_bodyid, device=self.device)[pair] != 0
        hit = body.all(1) & (wp.to_torch(contact.dist)[:used] < 0)
        world = wp.to_torch(contact.worldid)[:used].long()
        return torch.zeros(self.count, device=self.device).index_add_(0, world, hit.float())


class Duck:
    """An environment for rsl-rl: wishes that change all the time, shoves, and different floors."""

    def __init__(
        self,
        robot: dict[str, Any],
        num_envs: int,
        episode_s: float = 20.0,
        spread: bool = True,
        seed: int = 0,
        device: str = "cuda",
    ) -> None:
        torch.manual_seed(seed)
        self.robots = r = Ducks(robot, num_envs, Spread() if spread else None, device=device)
        self.num_envs, self.num_actions = num_envs, r.legs
        self.device, self.cfg = r.device, {}
        self.max_episode_length = int(episode_s * DECISION_HZ)
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=r.device)
        self.noise = 1.0 if spread else 0.0
        gait = r.gait
        fastest = (gait["fastest_mps"], gait["fastest_aside_mps"], gait["fastest_rad_s"])
        self._fastest = torch.tensor(fastest, device=r.device)

        def per_env(*shape: int) -> torch.Tensor:
            return torch.zeros(num_envs, *shape, device=r.device)

        self._last, self._before = per_env(r.legs), per_env(r.legs)
        self._wish, self._going, self._phase = per_env(3), per_env(3), per_env()
        self._moves = torch.zeros(num_envs, dtype=torch.bool, device=r.device)
        self._old_imu, self._feet_were, self._off = per_env(6), per_env(2, 2), per_env()
        self.level = torch.rand(num_envs, device=r.device) * 0.2
        names = [j["name"] for j in robot["joints"][: r.legs]]
        # What doesn't bend a leg ahead and back moves it to a side.
        bends = {b for leg in robot["roles"]["legs"] for b in leg["bends"] or []}
        sideways = [n not in bends for n in names]
        self._sideways = torch.tensor(sideways, device=r.device)
        self._restart(torch.ones(num_envs, dtype=torch.bool, device=r.device))
        r.forward()
        self._feet_were.copy_(r.feet()[0][..., :2])
        self._frames = self._row()[:, None].repeat(1, FRAMES, 1)

    def resumed(self) -> None:
        self.level = 0.3 + 0.5 * torch.rand_like(self.level)

    def _restart(self, mask: torch.Tensor) -> None:
        r, n = self.robots, self.num_envs
        heading = 2 * math.pi * torch.rand(n, device=self.device)
        qpos = r.standing()
        qpos[:, 3], qpos[:, 6] = torch.cos(heading / 2), torch.sin(heading / 2)
        qpos[:, r.q] += 0.05 * self.noise * torch.randn(n, r.legs, device=self.device)
        qpos[:, r.q] = torch.minimum(torch.maximum(qpos[:, r.q], r.low), r.high)
        r.place(mask, qpos, 0.1 * self.noise * torch.randn_like(r.qvel))
        for values in (self._last, self._before, self._going, self._phase, self._off):
            values.masked_fill_(mask.reshape(-1, *[1] * (values.dim() - 1)), 0.0)
        self._moves &= ~mask
        self._wish = torch.where(mask[:, None], self._wishes(), self._wish)
        self.episode_length_buf.masked_fill_(mask, 0)

    def _wishes(self) -> torch.Tensor:
        """Speed ahead and to the left, and turning left."""
        n, device = self.num_envs, self.device
        u = 2 * torch.rand(n, 3, device=device) - 1
        kind = torch.rand(n, device=device)
        keep = torch.ones(n, 3, device=device)
        for low, high, which in (
            (0.0, 0.3, (1.0, 0, 0)),
            (0.3, 0.45, (0.0, 0, 1)),
            (0.45, 0.6, (0.0, 1, 0)),
            (0.6, 0.72, (0.0, 0, 0)),
            (0.72, 0.87, (1.0, 0, 1)),
        ):
            chosen = (kind >= low) & (kind < high)
            keep = torch.where(chosen[:, None], torch.tensor(which, device=device), keep)
        # Ahead is asked for most.
        u[:, 0] = torch.where(u[:, 0] < -0.4, (u[:, 0] + 0.4) / 0.6, (u[:, 0] + 0.4) / 1.4)
        share = 0.6 + 0.4 * self.level
        return u * keep * self._fastest * share[:, None]

    def _row(self) -> torch.Tensor:
        """What it remembers of each moment, and the next beat of its rhythm."""
        r = self.robots
        moves = (self._wish.abs() > STILL * self._fastest).any(1)
        beat = (self._phase + r.gait["rhythm_hz"] / DECISION_HZ) % 1.0
        self._phase = torch.where(moves & self._moves, beat, 0.0)
        self._moves = moves
        angle = 2 * math.pi * self._phase
        self._swing = torch.sin(angle) * moves
        rhythm = torch.stack([self._swing, torch.cos(angle) * moves], 1)

        def rough(values: torch.Tensor, size: float) -> torch.Tensor:
            return values + self.noise * size * torch.randn_like(values)

        imu = torch.cat([rough(r.gyro, 0.05), rough(r.up + r.tilt_off, 0.01)], 1)
        # It measures 100 times per second, so half of the time what it says is old.
        late = self.noise * torch.rand(self.num_envs, 1, device=self.device) > 0.5
        seen = torch.where(late & (self.episode_length_buf[:, None] > 0), self._old_imu, imu)
        self._old_imu = imu
        return torch.cat(
            [
                self._wish,
                seen,
                rough(r.angles - r.zero_off, 0.008) - r.start,
                0.05 * rough(r.speeds, 0.2),
                self._last,
                (r.pressed_n > PRESSED_N).float(),
                rhythm,
            ],
            1,
        )

    def _speed(self) -> torch.Tensor:
        """Ahead and to the left over the floor, and turning left."""
        r = self.robots
        front = torch.nn.functional.normalize(r.turn[:, :2, 1], dim=1)
        left = torch.stack([-front[:, 1], front[:, 0]], 1)
        speed = [(r.qvel[:, :2] * v).sum(1) for v in (front, left)]
        return torch.stack([*speed, r.gyro[:, 2]], 1)

    def _places(self) -> torch.Tensor:
        """Of the soles, from the trunk: to the right, ahead and up."""
        r = self.robots
        return torch.einsum("nfi,nij->nfj", r.feet()[0] - r.qpos[:, None, :3], r.turn)

    def get_observations(self) -> TensorDict:
        r = self.robots
        truth = [
            self._frames[:, -1],
            self._speed(),
            self._going,
            self._places().flatten(1),
            r.pressed_n / 20,
            r.torques / r.limits,
            r.qpos[:, 2:3] - r.stand_m,
            r.friction,
        ]
        groups = {"policy": self._frames.flatten(1).clone(), "critic": torch.cat(truth, 1)}
        return TensorDict(groups, batch_size=self.num_envs, device=self.device)

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        r = self.robots
        whole = actions.clamp(-MOST, MOST)
        target = r.start + ACTION_RAD * whole
        target = torch.minimum(torch.maximum(target, r.low), r.high)
        r.target[:, : r.legs] = target + r.zero_off
        r.step()
        r.forward()
        self.episode_length_buf += 1
        # It sways as it steps, so what counts is its speed over about one round of the rhythm.
        self._going += (self._speed() - self._going) * min(1, 2.5 / DECISION_HZ)

        broken = ~(torch.isfinite(r.qpos).all(1) & (r.qvel.abs().amax(1) < 200))
        fallen = broken | (r.up[:, 2] < FALLEN_UP) | (r.qpos[:, 2] < 0.6 * r.stand_m)
        rewards, off, log = self._judge(whole, fallen)
        self._before, self._last = self._last, whole.clone()
        self._off += off / self.max_episode_length

        late = self.episode_length_buf >= self.max_episode_length
        done = fallen | late
        good = late & ~fallen & (self._off < 0.35)
        self.level = (self.level + 0.1 * good - 0.05 * (done & ~good)).clamp(0, 1)
        log["/falls per minute"] = fallen.float().mean() * 60 * DECISION_HZ
        log["/level"] = self.level.mean()
        fast = self._wish[:, 0] > 0.6 * self._fastest[0]
        if fast.any():
            log["/share of a fast wish"] = (self._going[fast, 0] / self._wish[fast, 0]).mean()
        if late.any():
            log["/off from the wish"] = self._off[late].mean()
        self._restart(done)
        if self.noise:
            shoved = torch.rand(self.num_envs, 1, device=r.device) < 0.2 / DECISION_HZ
            push = (0.1 + 0.3 * self.level[:, None]) * torch.randn_like(r.qvel[:, :2])
            r.qvel[:, :2] += shoved * push
        change = torch.rand(self.num_envs, 1, device=r.device) < 0.25 / DECISION_HZ
        self._wish = torch.where(change, self._wishes(), self._wish)
        r.forward()
        self._feet_were.copy_(r.feet()[0][..., :2])
        row = self._row()
        frames = torch.cat([self._frames[:, 1:], row[:, None]], 1)
        self._frames = torch.where(done[:, None, None], row[:, None], frames)
        log = {name: value.detach() for name, value in log.items()}
        return self.get_observations(), rewards, done, {"time_outs": late & ~fallen, "log": log}

    def _judge(
        self, whole: torch.Tensor, fallen: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        r = self.robots
        # As shares of what it can at most.
        off = (self._going - self._wish) / self._fastest
        walks, spins = off[:, :2].norm(dim=1), off[:, 2].abs()
        moves = self._moves.float()
        at, low, flat = r.feet()
        down = r.pressed_n > PRESSED_N
        # The left foot swings in the first half of a round and the right one in the second.
        swing = torch.stack([self._swing, -self._swing], 1)
        fits = torch.where(
            swing > 0.15, (~down).float(), torch.where(swing < -0.15, down.float(), 1.0)
        )
        high = LIFT_M * swing.clamp(min=0)
        lifts = torch.exp(-((low - high) / 0.01).square()) * (swing > 0.15)
        slides = ((at[..., :2] - self._feet_were).norm(dim=-1) * DECISION_HZ * down).sum(1)
        angles = r.angles - r.start
        beyond = (r.low + 0.03 - r.angles).clamp(0) + (r.angles - r.high + 0.03).clamp(0)
        place = self._places()
        apart = (place[:, 0, 0] - place[:, 1, 0]).abs()
        parts = {
            "alive": torch.ones_like(walks),
            "speed": 2.5 * torch.exp(-walks.square() / 0.05) - 0.5 * walks,
            "turning": 1.5 * torch.exp(-spins.square() / 0.05) - 0.3 * spins,
            "rhythm": 1.5 * (fits.mean(1) - 0.5) * moves,
            "lifts": 2.0 * lifts.sum(1) * moves,
            "flat": -1.0 * (1 - flat).sum(1),
            "slides": -1.0 * slides,
            "upright": -5.0 * (1 - r.up[:, 2]),
            "low": -20.0 * (r.stand_m - 0.01 - r.qpos[:, 2]).clamp(min=0),
            "wobble": -0.05 * r.gyro[:, :2].square().sum(1),
            "bounces": -1.0 * r.qvel[:, 2].square(),
            "sideways": -0.5 * angles[:, self._sideways].square().sum(1),
            "still": -1.0 * (angles.square().sum(1) + 0.3 * (~down).sum(1)) * (1 - moves),
            "jerk": -0.02 * (whole - self._last).square().sum(1),
            "smooth": -0.01 * (whole - 2 * self._last + self._before).square().sum(1),
            "effort": -0.1 * (r.torques / r.limits).square().sum(1),
            "limits": -2.0 * beyond.sum(1),
            "itself": -0.5 * r.touches_itself().clamp(max=4),
            "narrow": -10.0 * (0.11 - apart).clamp(min=0),
        }
        total = sum(parts.values())
        assert isinstance(total, torch.Tensor)
        log = {f"/reward {name}": value.nan_to_num().mean() for name, value in parts.items()}
        reward = torch.where(fallen, -5.0, 0.05 * total).nan_to_num()
        return reward, (walks + 0.3 * spins).nan_to_num(), log


def mirrored(
    env: Duck, obs: TensorDict | None, actions: torch.Tensor | None
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """Everything again as seen in a mirror."""
    r, legs = env.robots, env.num_actions

    def signs(*values: float) -> torch.Tensor:
        return torch.tensor(values, device=env.device)

    def swap(values: torch.Tensor) -> torch.Tensor:
        return values[..., r.mirror] * r.mirror_sign

    def row(values: torch.Tensor) -> torch.Tensor:
        sizes = [3, 3, 3, legs, legs, legs, 2, 2]
        wish, gyro, up, angles, speeds, last, switches, rhythm = values.split(sizes, -1)
        turned = [wish * signs(1, -1, -1), gyro * signs(-1, 1, -1), up * signs(1, -1, 1)]
        turned += [swap(angles), swap(speeds), swap(last), switches.flip(-1), -rhythm]
        return torch.cat(turned, -1)

    if obs is not None:
        width = 13 + 3 * legs
        sizes = [width, 3, 3, 6, 2, legs, 2]
        seen, speed, going, feet, pressed, torques, same = obs["critic"].split(sizes, 1)
        critic = [
            row(seen),
            speed * signs(1, -1, -1),
            going * signs(1, -1, -1),
            (feet.unflatten(1, (2, 3)).flip(1) * signs(-1, 1, 1)).flatten(1),
            pressed.flip(1),
            swap(torques),
            same,
        ]
        policy = row(obs["policy"].unflatten(1, (FRAMES, width))).flatten(1)
        both = {"policy": policy, "critic": torch.cat(critic, 1)}
        obs = TensorDict.cat([obs, TensorDict(both, obs.batch_size).to(obs.device)], 0)
    if actions is not None:
        actions = torch.cat([actions, swap(actions)], 0)
    return obs, actions
