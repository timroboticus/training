"""Many copies of one robot in MuJoCo Warp, with the drives of the simulated real one.

Vectors are in the robot's frame: ahead, left, up.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import mujoco as mj
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

wp.config.quiet = True

DECISION_HZ = 25
PHYSICS_HZ = 250
SUBSTEPS = PHYSICS_HZ // DECISION_HZ


@dataclass(frozen=True)
class Spread:
    """How much the robots differ from each other, so that a policy doesn't rely on details."""

    friction: tuple[float, float] = (0.4, 1.0)
    strength: tuple[float, float] = (0.85, 1.1)
    mass: tuple[float, float] = (0.93, 1.07)
    armature: tuple[float, float] = (0.8, 1.5)
    joint_friction: tuple[float, float] = (0.5, 2.0)
    delay_steps: int = 4


@wp.kernel
def _command(
    substep: int,
    delay: wp.array[int],
    old: wp.array2d[float],
    new: wp.array2d[float],
    ctrl: wp.array2d[float],
):
    world, i = wp.tid()
    ctrl[world, i] = new[world, i] if substep >= delay[world] else old[world, i]


def rotation(quat: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat.unbind(-1)
    rows = [
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ]  # fmt: skip
    return torch.stack(rows, -1).reshape(*quat.shape[:-1], 3, 3)


def ahead_left_up(v: torch.Tensor) -> torch.Tensor:
    """From the model's x right, y ahead, z up."""
    return torch.stack([v[..., 1], -v[..., 0], v[..., 2]], -1)


class Robots:
    """`robot` is what `robots_gym.SimConfig.practice()` returns."""

    def __init__(
        self,
        robot: dict[str, Any],
        count: int,
        torque_limits_nm: Sequence[float] | None = None,
        spread: Spread | None = None,
        boxes: int = 0,
        contacts: int = 40,
    ) -> None:
        self.count = count
        self.joints = robot["joints"]
        limits = torque_limits_nm or [j["torque_limit_nm"] for j in self.joints]
        self.host = self._model(robot["mjcf"], limits, boxes)
        names = [j["name"] for j in self.joints]
        self.device = torch.device("cuda")

        def ids(values: Any) -> torch.Tensor:
            return torch.tensor(np.array(values, np.int64), device=self.device)

        self._q = ids([self.host.joint(n).qposadr[0] for n in names])
        self._v = ids([self.host.joint(n).dofadr[0] for n in names])
        ranges = np.array([self.host.joint(n).range for n in names], np.float32)
        self.low, self.high = torch.tensor(ranges.T, device=self.device)
        self.start = torch.tensor([j["start_rad"] for j in self.joints], device=self.device)
        self.limits = torch.tensor(limits, device=self.device, dtype=torch.float32)
        self.stiffness = torch.tensor(
            [j["stiffness_nm_per_rad"] for j in self.joints], device=self.device
        )
        self.feet = ids([g for g in range(self.host.ngeom) if "ankle_roll" in self._geom(g)])
        self.boxes = ids([self.host.geom(f"box {i}").id for i in range(boxes)])
        self.mirror, self.mirror_sign = self._mirrored(names)

        self.model = mjw.put_model(self.host)
        self.model.opt.warn_overflow = False
        self.data = mjw.make_data(
            self.host, nworld=count, nconmax=contacts, njmax=110 + 4 * contacts
        )
        self.qpos = wp.to_torch(self.data.qpos)
        self.qvel = wp.to_torch(self.data.qvel)
        self.qpos[:, 3:7] = torch.tensor([1.0, 0, 0, 0], device=self.device)
        self._old = wp.zeros((count, len(names)), dtype=float)
        self._new = wp.zeros((count, len(names)), dtype=float)
        self._delay = wp.zeros(count, dtype=int)
        self.target = wp.to_torch(self._new)
        self.spread = spread
        if spread:
            self._differ(spread)
        if boxes:
            self._own_boxes()
        with wp.ScopedCapture() as capture:
            for substep in range(SUBSTEPS):
                inputs = [substep, self._delay, self._old, self._new]
                wp.launch(_command, self._new.shape, inputs, [self.data.ctrl])
                mjw.step(self.model, self.data)
        self._graph = capture.graph
        with wp.ScopedCapture() as capture:
            mjw.forward(self.model, self.data)
        self._forward = capture.graph

    def _geom(self, i: int) -> str:
        return self.host.geom(i).name

    def _model(self, mjcf: str, limits: Sequence[float], boxes: int) -> mj.MjModel:
        spec = mj.MjSpec.from_string(mjcf)
        floor, *walls = [g for g in spec.worldbody.geoms if g.name.startswith("static/")]
        floor.name, floor.type = "floor", mj.mjtGeom.mjGEOM_PLANE
        floor.pos, floor.size = [0, 0, 0], [0, 0, 1]
        for wall in walls:
            spec.delete(wall)
        for body in spec.bodies:
            body.sleep = mj.mjtSleepPolicy.mjSLEEP_AUTO
        for i in range(boxes):
            # Far below the floor until a room places it.
            spec.worldbody.add_geom(
                name=f"box {i}", type=mj.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.1],
                pos=[0, 0, -9], friction=[0.5, 0.005, 0.0001],
            )  # fmt: skip
        for old in list(spec.actuators):
            spec.delete(old)
        # MuJoCo's own position servo, which it can integrate at a lower rate than the drives'.
        for joint, limit in zip(self.joints, limits, strict=True):
            gears = joint["gear_efficiency"]
            servo = spec.add_actuator(name=joint["name"], target=joint["name"])
            servo.trntype = mj.mjtTrn.mjTRN_JOINT
            servo.gaintype, servo.biastype = mj.mjtGain.mjGAIN_FIXED, mj.mjtBias.mjBIAS_AFFINE
            servo.gainprm[0] = joint["stiffness_nm_per_rad"] * gears
            servo.biasprm[1] = -joint["stiffness_nm_per_rad"] * gears
            servo.biasprm[2] = -joint["damping_nm_s_per_rad"] * gears
            servo.forcerange, servo.forcelimited = [-limit * gears, limit * gears], 1
        spec.option.timestep = 1 / PHYSICS_HZ
        return spec.compile()

    def _mirrored(self, names: list[str]) -> tuple[list[int], torch.Tensor]:
        """For each joint, the one on the other side and the sign that its angle has there."""
        swap = {"left": "right", "right": "left"}
        other = [names.index("_".join(swap.get(w, w) for w in n.split("_"))) for n in names]
        data = mj.MjData(self.host)
        mj.mj_forward(self.host, data)
        axes = np.array([data.xaxis[self.host.joint(n).id] for n in names])
        # A turn seen in a mirror across x keeps its x part and reverses the rest.
        signs = np.sign((axes * [1, -1, -1] * axes[other]).sum(1))
        return other, torch.tensor(signs, device=self.device, dtype=torch.float32)

    def _differ(self, spread: Spread) -> None:
        def factor(limits: tuple[float, float], width: int) -> torch.Tensor:
            low, high = limits
            return low + (high - low) * torch.rand(self.count, width, device=self.device)

        def scale(name: str, by: torch.Tensor) -> None:
            field = getattr(self.model, name)
            values = wp.to_torch(field)
            by = by.reshape(*by.shape, *[1] * (values.dim() - 2))
            changed = (values * by).contiguous()
            setattr(self.model, name, wp.from_torch(changed, dtype=field.dtype))

        friction = wp.to_torch(self.model.geom_friction).repeat(self.count, 1, 1)
        friction[..., 0] = factor(spread.friction, 1)
        self.model.geom_friction = wp.from_torch(friction.contiguous(), dtype=wp.vec3f)
        mass = factor(spread.mass, self.host.nbody)
        scale("body_mass", mass)
        scale("body_inertia", mass)
        scale("dof_armature", factor(spread.armature, self.host.nv))
        scale("dof_frictionloss", factor(spread.joint_friction, self.host.nv))
        strength = factor(spread.strength, self.host.nu)
        for name in ("actuator_gainprm", "actuator_biasprm", "actuator_forcerange"):
            scale(name, strength)

    def _own_boxes(self) -> None:
        """Gives every robot boxes of its own sizes."""
        for name in ("geom_size", "geom_rbound", "geom_aabb"):
            field = getattr(self.model, name)
            values = wp.to_torch(field)
            values = values.repeat(self.count, *[1] * (values.dim() - 1)).contiguous()
            setattr(self.model, name, wp.from_torch(values, dtype=field.dtype))

    def furnish(
        self, mask: torch.Tensor, at: torch.Tensor, quat: torch.Tensor, half: torch.Tensor
    ) -> None:
        """Puts the boxes of the robots in `mask` somewhere else, with other half sizes."""
        size = wp.to_torch(self.model.geom_size)
        bound = wp.to_torch(self.model.geom_rbound)
        span = wp.to_torch(self.model.geom_aabb)
        which = torch.nonzero(mask)
        # What doesn't move keeps its place in the data, not in the model.
        wp.to_torch(self.data.geom_xpos)[which, self.boxes] = at[mask]
        wp.to_torch(self.data.geom_xquat)[which, self.boxes] = quat[mask]
        size[which, self.boxes] = half[mask]
        bound[which, self.boxes] = half[mask].norm(dim=-1)
        span[which, self.boxes, 1] = half[mask]

    def step(self) -> None:
        """One decision: the drives go for `target`, after each robot's own delay."""
        if self.spread:
            delay = wp.to_torch(self._delay)
            delay.random_(0, self.spread.delay_steps + 1)
        wp.capture_launch(self._graph)
        wp.copy(self._old, self._new)

    def place(
        self, mask: torch.Tensor, qpos: torch.Tensor, qvel: torch.Tensor, target: torch.Tensor
    ) -> None:
        """Starts the robots in `mask` again in another state."""
        mask = mask[:, None]
        self.qpos.copy_(torch.where(mask, qpos, self.qpos))
        self.qvel.copy_(torch.where(mask, qvel, self.qvel))
        for values in (wp.to_torch(self.data.qacc_warmstart), wp.to_torch(self.data.qacc)):
            values.masked_fill_(mask, 0.0)
        for values in (wp.to_torch(self._old), self.target):
            values.copy_(torch.where(mask, target, values))

    def forward(self) -> None:
        """Brings everything that follows from the state up to date."""
        wp.capture_launch(self._forward)

    @property
    def angles(self) -> torch.Tensor:
        return self.qpos[:, self._q]

    @property
    def speeds(self) -> torch.Tensor:
        return self.qvel[:, self._v]

    @property
    def up(self) -> torch.Tensor:
        return ahead_left_up(rotation(self.qpos[:, 3:7])[:, 2])

    @property
    def gyro(self) -> torch.Tensor:
        return ahead_left_up(self.qvel[:, 3:6])

    @property
    def torques(self) -> torch.Tensor:
        return wp.to_torch(self.data.actuator_force)

    @property
    def geom_pos(self) -> torch.Tensor:
        return wp.to_torch(self.data.geom_xpos)

    def geom_rotation(self, which: torch.Tensor) -> torch.Tensor:
        return rotation(wp.to_torch(self.data.geom_xquat)[:, which])

    def touches(self, *, boxes: bool) -> torch.Tensor:
        """How many places of each robot touch the boxes, or another part of itself."""
        contact = self.data.contact
        used = int(self.data.nacon.numpy()[0])
        pair = wp.to_torch(contact.geom)[:used].long()
        body = torch.as_tensor(self.host.geom_bodyid, device=self.device)[pair] != 0
        box = (pair[..., None] == self.boxes).any(-1)
        wanted = (body.any(1) & box.any(1)) if boxes else body.all(1)
        wanted &= wp.to_torch(contact.dist)[:used] < 0
        world = wp.to_torch(contact.worldid)[:used].long()
        return torch.zeros(self.count, device=self.device).index_add_(0, world, wanted.float())
