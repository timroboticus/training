"""Many copies of one robot in MuJoCo Warp, with the drives of the simulated real one. Its
joints are those of the body; a head has its own, and grippers are held shut. Parts are found by
their roles (ADR 0035), never by name.

Vectors are in the robot's frame: ahead, left, up.
"""

import struct
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco as mj
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from training.gpu.devices import sim_device

wp.config.quiet = True

DECISION_HZ = 25
PHYSICS_HZ = 250
SUBSTEPS = PHYSICS_HZ // DECISION_HZ


@dataclass(frozen=True)
class Roles:
    """What a robot's parts are for, as `practice()` in robots-gym says, with their names in its
    MJCF."""

    legs: list[dict[str, Any]]
    arms: list[dict[str, Any]]
    head: dict[str, Any] | None
    mirrors: list[tuple[str, str]]

    @staticmethod
    def of(robot: dict[str, Any]) -> "Roles":
        if "roles" not in robot:
            raise ValueError("this robot has no roles: write it again with robots_gym.practice")
        r = robot["roles"]
        return Roles(r["legs"], r["arms"], r["head"], [tuple(m) for m in r["mirrors"]])

    @property
    def head_joints(self) -> list[str]:
        head = self.head or {}
        return [j for j in (head.get("pan"), head.get("tilt")) if j]

    @property
    def hands(self) -> list[dict[str, Any]]:
        return [a["hand"] for a in self.arms if a["hand"]]

    @property
    def arm_joints(self) -> list[str]:
        return [j for a in self.arms for j in a["joints"]]

    def bends(self, at: int) -> list[str]:
        """Of every leg, the joint that bends it at the hip (0), the knee (1) or the ankle (2)."""
        return [leg["bends"][at] for leg in self.legs if leg["bends"]]


def body_joints(robot: dict[str, Any]) -> list[dict[str, Any]]:
    """The joints of a robot without those of its head and its hands."""
    roles = Roles.of(robot)
    others = set(roles.head_joints) | {h["joint"] for h in roles.hands}
    return [j for j in robot["joints"] if j["name"] not in others]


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
    before: wp.array2d[float],
    after: wp.array2d[float],
    ctrl: wp.array2d[float],
):
    world, i = wp.tid()
    ctrl[world, i] = after[world, i] if substep >= delay[world] else before[world, i]


def recorded(device: torch.device, work: Callable[[], None]) -> Callable[[], None]:
    """A function that does it, recorded for the graphics card if there is one."""
    if device.type != "cuda":
        return work
    with wp.ScopedCapture(device=str(device)) as capture:
        work()
    return lambda: wp.capture_launch(capture.graph)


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


def camera_rays(width: int, height: int, fov_deg: tuple[float, float], device: Any) -> torch.Tensor:
    """One per pixel from the top left, each a metre long along the camera's axis."""
    wide, high = np.tan(np.radians(fov_deg) / 2)
    x = (2 * torch.arange(width, device=device) + 1) / width - 1
    y = (2 * torch.arange(height, device=device) + 1) / height - 1
    rows, columns = torch.meshgrid(y, x, indexing="ij")
    rays = torch.stack([columns * wide, torch.ones_like(rows), -rows * high], -1)
    return rays.reshape(-1, 3)


def cast(
    eye: torch.Tensor, rays: torch.Tensor, at: torch.Tensor, turn: torch.Tensor, half: torch.Tensor
) -> torch.Tensor:
    """How far each robot's rays get before they hit the floor or one of its boxes."""
    floor = torch.where(rays[..., 2] < -1e-4, -eye[:, None, 2] / rays[..., 2], torch.inf)
    # In each box's own frame it is a slab per axis.
    off = torch.einsum("nbij,nbi->nbj", turn, eye[:, None] - at)[:, None]
    way = torch.einsum("nbij,nri->nrbj", turn, rays)
    way = torch.where(way.abs() < 1e-6, 1e-6, way)
    one, other = (-half[:, None] - off) / way, (half[:, None] - off) / way
    enter = torch.minimum(one, other).amax(-1)
    leave = torch.maximum(one, other).amin(-1)
    hit = torch.where((leave > enter) & (enter > 0), enter, torch.inf).amin(-1)
    return torch.minimum(floor, hit)


def host_model(
    mjcf: str,
    joints: list[dict[str, Any]],
    limits: Sequence[float],
    boxes: int = 0,
    things: int = 0,
) -> mj.MjModel:
    """The robot alone on a floor without end, and its servos."""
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
    for i in range(things):
        # Loose, to be picked up: a block of 0.15 kg, its size each robot's own.
        thing = spec.worldbody.add_body(name=f"thing {i}", pos=[2 + i, 0, -5])
        thing.add_freejoint(name=f"thing {i}")
        thing.add_geom(
            name=f"thing {i}", type=mj.mjtGeom.mjGEOM_BOX, size=[0.03, 0.03, 0.04],
            mass=0.15, friction=[0.8, 0.005, 0.0001], condim=4,
        )  # fmt: skip
    for old in list(spec.actuators):
        spec.delete(old)
    # MuJoCo's own position servo, which it can integrate at a lower rate than the drives'.
    for joint, limit in zip(joints, limits, strict=True):
        gears = joint["gear_efficiency"]
        servo = spec.add_actuator(name=joint["name"], target=joint["name"])
        servo.trntype = mj.mjtTrn.mjTRN_JOINT
        servo.gaintype, servo.biastype = mj.mjtGain.mjGAIN_FIXED, mj.mjtBias.mjBIAS_AFFINE
        servo.gainprm[0] = joint["stiffness_nm_per_rad"] * gears
        servo.biasprm[1] = -joint["stiffness_nm_per_rad"] * gears
        servo.biasprm[2] = -joint["damping_nm_s_per_rad"] * gears
        servo.forcerange, servo.forcelimited = [-limit * gears, limit * gears], 1
    spec.option.timestep = 1 / PHYSICS_HZ
    # Finger pads turn on the no-slip solver, which keeps held things from creeping and is 7 times
    # slower here. Nothing is held in practice.
    spec.option.noslip_iterations = 0
    return spec.compile()


def mirrored_joints(
    host: mj.MjModel, names: list[str], mirrors: list[tuple[str, str]]
) -> tuple[list[int], np.ndarray]:
    """For each joint, the one on the other side and the sign that its angle has there."""
    swap = dict(mirrors) | {right: left for left, right in mirrors}
    other = [names.index(swap.get(n, n)) for n in names]
    data = mj.MjData(host)
    mj.mj_forward(host, data)
    axes = np.array([data.xaxis[host.joint(n).id] for n in names])
    # A turn seen in a mirror across x keeps its x part and reverses the rest.
    signs = np.sign((axes * [1, -1, -1] * axes[other]).sum(1))
    return other, signs.astype(np.float32)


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
        things: int = 0,
    ) -> None:
        self.count = count
        self.roles = roles = Roles.of(robot)
        everything = robot["joints"]
        self.joints = body_joints(robot)
        head = [j for j in everything if j["name"] in roles.head_joints]
        hands = [j for j in everything if j["name"] in {h["joint"] for h in roles.hands}]
        assert everything == self.joints + head + hands
        limits = list(torque_limits_nm or [j["torque_limit_nm"] for j in self.joints])
        every_limit = limits + [j["torque_limit_nm"] for j in head + hands]
        self.host = host_model(robot["mjcf"], everything, every_limit, boxes, things)
        names = [j["name"] for j in self.joints]
        self.device = torch.device(sim_device())

        def ids(values: Any) -> torch.Tensor:
            return torch.tensor(np.array(values, np.int64), device=self.device)

        self._q = ids([self.host.joint(n).qposadr[0] for n in names])
        self._v = ids([self.host.joint(n).dofadr[0] for n in names])
        ranges = np.array([self.host.joint(n).range for n in names], np.float32)
        self.low, self.high = torch.tensor(ranges.T, device=self.device)
        self.head_q = ids([self.host.joint(j["name"]).qposadr[0] for j in head])
        self.head_start = torch.tensor([j["start_rad"] for j in head], device=self.device)
        self.hand_q = ids([self.host.joint(j["name"]).qposadr[0] for j in hands])
        shut = [self.host.joint(j["name"]).range[0] for j in hands]
        self.hand_shut = torch.tensor(shut, device=self.device, dtype=torch.float32)
        self.start = torch.tensor([j["start_rad"] for j in self.joints], device=self.device)
        self.limits = torch.tensor(limits, device=self.device, dtype=torch.float32)
        self.stiffness = torch.tensor(
            [j["stiffness_nm_per_rad"] for j in self.joints], device=self.device
        )
        self.feet = ids([self.host.geom(g).id for leg in roles.legs for g in leg["foot"]])
        self.boxes = ids([self.host.geom(f"box {i}").id for i in range(boxes)])
        self.things = ids([self.host.geom(f"thing {i}").id for i in range(things)])
        self.thing_q = ids([self.host.joint(f"thing {i}").qposadr[0] for i in range(things)])
        self.thing_v = ids([self.host.joint(f"thing {i}").dofadr[0] for i in range(things)])
        self.bumps = self.boxes
        self.pads = [
            ids([[self.host.geom(g).id for g in pads[:1]] for pads in hand["pads"]])[:, 0]
            for hand in roles.hands
        ]
        """Of each hand, a pad of the fixed finger and one of the moving finger."""
        fingers = {int(self.host.geom_bodyid[p]) for pads in self.pads for p in pads.tolist()}
        self.hand_geoms = ids(
            [g for g in range(self.host.ngeom) if self.host.geom_bodyid[g] in fingers]
        )
        self.mirror, signs = mirrored_joints(self.host, names, roles.mirrors)
        self.mirror_sign = torch.tensor(signs, device=self.device)
        # What the camera sees of the robot. A box stands in for a cylinder.
        # Not what it is mounted on.
        camera = (roles.head or {}).get("camera")
        mount = self.host.body(camera).id if camera else -1
        others = (0, mount, int(self.host.body_parentid[mount]) if camera else -1)
        limbs = [g for g in range(self.host.ngeom) if self.host.geom_bodyid[g] not in others]
        size = self.host.geom_size[limbs].copy()
        tube = self.host.geom_type[limbs] == mj.mjtGeom.mjGEOM_CYLINDER
        size[tube] = np.stack([0.9 * size[tube, 0], 0.9 * size[tube, 0], size[tube, 1]], 1)
        self._limbs = ids(limbs)
        self._limb_half = torch.tensor(size, device=self.device, dtype=torch.float32)

        with wp.ScopedDevice(str(self.device)):
            self.model = mjw.put_model(self.host)
            self.model.opt.warn_overflow = False
            self.data = mjw.make_data(
                self.host, nworld=count, nconmax=contacts, njmax=110 + 4 * contacts
            )
            self._old = wp.zeros((count, len(everything)), dtype=float)
            self._new = wp.zeros((count, len(everything)), dtype=float)
            self._delay = wp.zeros(count, dtype=int)
        self.qpos = wp.to_torch(self.data.qpos)
        self.qvel = wp.to_torch(self.data.qvel)
        self.qpos[:, 3:7] = torch.tensor([1.0, 0, 0, 0], device=self.device)
        self.target = wp.to_torch(self._new)[:, : len(names)]
        self.head_target = wp.to_torch(self._new)[:, len(names) : len(names) + len(head)]
        self.head_target.copy_(self.head_start.expand_as(self.head_target))
        self.hand_target = wp.to_torch(self._new)[:, len(names) + len(head) :]
        self.hand_target.copy_(self.hand_shut.expand_as(self.hand_target))
        self.qpos[:, self.head_q] = self.head_start
        self.qpos[:, self.hand_q] = self.hand_shut
        self._camera = mount
        self.spread = spread
        if spread:
            self._differ(spread)
        if boxes or things:
            self._own_boxes()
        self._own_strength()
        self._graph = recorded(self.device, self._physics)
        self._forward = recorded(self.device, lambda: mjw.forward(self.model, self.data))

    def _physics(self) -> None:
        for substep in range(SUBSTEPS):
            inputs = [substep, self._delay, self._old, self._new]
            wp.launch(_command, self._new.shape, inputs, [self.data.ctrl], device=str(self.device))
            mjw.step(self.model, self.data)

    def _geom(self, i: int) -> str:
        return self.host.geom(i).name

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

    def _own_strength(self) -> None:
        field = self.model.actuator_forcerange
        values = wp.to_torch(field)
        values = values.expand(self.count, -1, -1).clone().contiguous()
        self.model.actuator_forcerange = wp.from_torch(values, dtype=field.dtype)
        self._most = values.clone()

    def use(self, share: torch.Tensor) -> None:
        """Lets every joint of each robot use only this share of its torque limit."""
        own = len(self.joints)
        now = wp.to_torch(self.model.actuator_forcerange)
        now[:, :own] = self._most[:, :own] * share[..., None]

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

    def shape_things(self, mask: torch.Tensor, half: torch.Tensor) -> None:
        """Gives the things of the robots in `mask` other half sizes."""
        which = torch.nonzero(mask)
        wp.to_torch(self.model.geom_size)[which, self.things] = half[mask]
        wp.to_torch(self.model.geom_rbound)[which, self.things] = half[mask].norm(dim=-1)
        wp.to_torch(self.model.geom_aabb)[which, self.things, 1] = half[mask]

    def pairs_touch(self, ours: torch.Tensor, theirs: torch.Tensor) -> torch.Tensor:
        """For each robot and each geom of `ours`, whether it touches one of `theirs`."""
        contact = self.data.contact
        used = int(self.data.nacon.numpy()[0])
        pair = wp.to_torch(contact.geom)[:used].long()
        near = wp.to_torch(contact.dist)[:used] < 0.002
        world = wp.to_torch(contact.worldid)[:used].long()
        touching = torch.zeros(self.count, len(ours), device=self.device)
        for a, b in ((0, 1), (1, 0)):
            mine = pair[:, a, None] == ours
            other = (pair[:, b, None] == theirs).any(-1, keepdim=True)
            hit = (mine & other & near[:, None]).float()
            touching.index_add_(0, world, hit)
        return touching > 0

    def box_half(self) -> torch.Tensor:
        return wp.to_torch(self.model.geom_size)[:, self.boxes]

    def step(self) -> None:
        """One decision: the drives go for `target`, after each robot's own delay."""
        if self.spread:
            delay = wp.to_torch(self._delay)
            delay.random_(0, self.spread.delay_steps + 1)
        self._graph()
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
        self.target.copy_(torch.where(mask, target, self.target))
        head = torch.where(mask, qpos[:, self.head_q], self.head_target)
        self.head_target.copy_(head)
        old = wp.to_torch(self._old)
        old.copy_(torch.where(mask, wp.to_torch(self._new), old))

    def forward(self) -> None:
        """Brings everything that follows from the state up to date."""
        self._forward()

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
        return wp.to_torch(self.data.actuator_force)[:, : len(self.joints)]

    @property
    def camera(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Where it is, and how it is turned."""
        at = wp.to_torch(self.data.xpos)[:, self._camera]
        return at, rotation(wp.to_torch(self.data.xquat)[:, self._camera])

    def sight(
        self, eye: torch.Tensor, turn: torch.Tensor, rays: torch.Tensor, who: Any = slice(None)
    ) -> torch.Tensor:
        """Distances that a camera at `eye` measures along `camera_rays`, for some of the robots."""
        which = torch.cat([self.boxes, self._limbs])
        half = torch.cat([self.box_half(), self._limb_half.expand(self.count, -1, -1)], 1)
        rays = rays @ turn.transpose(1, 2)
        at, turned = self.geom_pos[:, which], self.geom_rotation(which)
        # All at once would take more memory than the card has.
        every = (v[who].split(512) for v in (eye, rays, at, turned, half))
        parts = zip(*every, strict=True)
        return torch.cat([cast(*part) for part in parts])

    @property
    def geom_pos(self) -> torch.Tensor:
        return wp.to_torch(self.data.geom_xpos)

    def geom_rotation(self, which: torch.Tensor) -> torch.Tensor:
        return rotation(wp.to_torch(self.data.geom_xquat)[:, which])

    def hand_touches(self) -> torch.Tensor:
        """How many places of each robot's grippers touch something that isn't the robot."""
        contact = self.data.contact
        used = int(self.data.nacon.numpy()[0])
        pair = wp.to_torch(contact.geom)[:used].long()
        own = torch.as_tensor(self.host.geom_bodyid, device=self.device)[pair] != 0
        hand = (pair[..., None] == self.hand_geoms).any(-1)
        wanted = (hand & own).any(1) & ~own.all(1)
        wanted &= wp.to_torch(contact.dist)[:used] < 0
        world = wp.to_torch(contact.worldid)[:used].long()
        return torch.zeros(self.count, device=self.device).index_add_(0, world, wanted.float())

    def touches(self, *, boxes: bool) -> torch.Tensor:
        """How many places of each robot touch the boxes, or another part of itself."""
        contact = self.data.contact
        used = int(self.data.nacon.numpy()[0])
        pair = wp.to_torch(contact.geom)[:used].long()
        body = torch.as_tensor(self.host.geom_bodyid, device=self.device)[pair] != 0
        body &= ~(pair[..., None] == self.things).any(-1)
        box = (pair[..., None] == self.bumps).any(-1)
        wanted = (body.any(1) & box.any(1)) if boxes else body.all(1)
        wanted &= wp.to_torch(contact.dist)[:used] < 0
        world = wp.to_torch(contact.worldid)[:used].long()
        return torch.zeros(self.count, device=self.device).index_add_(0, world, wanted.float())
