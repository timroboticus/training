"""Many copies of a robot arm with its table and a block in MuJoCo Warp, with the drives of the
simulated real one. Runs on the processor too, for tests.

Positions are in the frame of the arm's base, as in robots-gym: x to the right, y up from the table,
z back.
"""

from dataclasses import dataclass
from typing import Any

import mujoco as mj
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from training.gpu.robots import _command, rotation

wp.config.quiet = True

DECISION_HZ = 20
PHYSICS_HZ = 240
SUBSTEPS = PHYSICS_HZ // DECISION_HZ


@dataclass(frozen=True)
class Spread:
    """How much the arms and blocks differ from each other, so that a policy doesn't rely on
    details."""

    friction: tuple[float, float] = (0.35, 0.8)
    strength: tuple[float, float] = (0.85, 1.1)
    armature: tuple[float, float] = (0.8, 1.3)
    joint_friction: tuple[float, float] = (0.5, 1.5)
    density_kg_m3: tuple[float, float] = (250.0, 1200.0)
    delay_steps: int = 5


def ours(v: Any) -> Any:
    """From MuJoCo's x right, y ahead, z up."""
    stack = torch.stack if isinstance(v, torch.Tensor) else np.stack
    return stack([v[..., 0], v[..., 2], -v[..., 1]], -1)


def theirs(v: Any) -> Any:
    stack = torch.stack if isinstance(v, torch.Tensor) else np.stack
    return stack([v[..., 0], -v[..., 2], v[..., 1]], -1)


def host_model(robot: dict[str, Any]) -> mj.MjModel:
    """The arm, the top of its table and the block, with MuJoCo's own position servos, which it can
    integrate at a lower rate than the drives'."""
    spec = mj.MjSpec.from_string(robot["mjcf"])
    still = [g for g in spec.worldbody.geoms if g.name.startswith("static/")]
    stands_m = next(b for b in spec.bodies if b.name == "base").pos[2]
    top = next(g for g in still if abs(g.pos[2] + g.size[2] - stands_m) < 1e-4)
    top.name = "table"
    for geom in still:
        if geom is not top:
            spec.delete(geom)
    for body in spec.bodies:
        body.sleep = mj.mjtSleepPolicy.mjSLEEP_AUTO
    for old in list(spec.actuators):
        spec.delete(old)
    for joint in robot["joints"]:
        gears, limit = joint["gear_efficiency"], joint["torque_limit_nm"]
        servo = spec.add_actuator(name=joint["name"], target=joint["name"])
        servo.trntype = mj.mjtTrn.mjTRN_JOINT
        servo.gaintype, servo.biastype = mj.mjtGain.mjGAIN_FIXED, mj.mjtBias.mjBIAS_AFFINE
        servo.gainprm[0] = joint["stiffness_nm_per_rad"] * gears
        servo.biasprm[1] = -joint["stiffness_nm_per_rad"] * gears
        servo.biasprm[2] = -joint["damping_nm_s_per_rad"] * gears
        servo.forcerange, servo.forcelimited = [-limit * gears, limit * gears], 1
    spec.option.timestep = 1 / PHYSICS_HZ
    spec.option.enableflags &= ~int(mj.mjtEnableBit.mjENBL_SLEEP)
    return spec.compile()


def finger_geoms(host: mj.MjModel, fingers: list[str]) -> list[list[int]]:
    """Of each finger and what is welded to it."""

    def finger(geom: int) -> str | None:
        body = host.geom_bodyid[geom]
        while body:
            name = host.body(body).name
            if name in fingers:
                return name
            if host.body_jntnum[body]:
                return None
            body = host.body_parentid[body]
        return None

    return [[g for g in range(host.ngeom) if finger(g) == name] for name in fingers]


class Arms:
    """`robot` is what `robots_gym.SimConfig.practice()` returns."""

    def __init__(
        self,
        robot: dict[str, Any],
        count: int,
        spread: Spread | None = None,
        contacts: int = 24,
        device: str = "cuda",
    ) -> None:
        self.count, self.joints, self.spread = count, robot["joints"], spread
        self.host = host_model(robot)
        self.device = torch.device(device)
        names = [j["name"] for j in self.joints]

        def ids(values: Any) -> torch.Tensor:
            return torch.tensor(np.array(values, np.int64), device=self.device)

        def numbers(values: Any) -> torch.Tensor:
            return torch.tensor(np.array(values, np.float32), device=self.device)

        block = self.host.joint(int(self.host.body("block").jntadr[0]))
        self._q = ids([self.host.joint(n).qposadr[0] for n in names])
        self._v = ids([self.host.joint(n).dofadr[0] for n in names])
        self._block_q, self._block_v = int(block.qposadr[0]), int(block.dofadr[0])
        self.low, self.high = numbers([self.host.joint(n).range for n in names]).T
        self.start = numbers([j["start_rad"] for j in self.joints])
        self.limits = numbers([j["torque_limit_nm"] for j in self.joints])
        hand = robot["hand"]
        self._hand = self.host.body(hand["link"]).id
        self._hand_at = theirs(numbers(hand["at_m"]))
        self._hand_points = theirs(numbers(hand["points"]))
        self._hand_across = theirs(numbers(hand["across"]))
        self.base = numbers(self.host.body("base").pos)
        self._block = self.host.body("block").id
        self.block_geom = int(self.host.body_geomadr[self._block])
        self.table_geom = self.host.geom("table").id
        fingers = finger_geoms(self.host, hand["fingers"])
        self._fingers = [ids(f) for f in fingers]
        self._limbs = ids([g for g in range(self.host.ngeom)
                           if g not in (self.block_geom, self.table_geom)
                           and self.host.body_weldid[self.host.geom_bodyid[g]]])  # fmt: skip
        self._limb_size = numbers(self.host.geom_size)[self._limbs]

        with wp.ScopedDevice(device):
            self.model = mjw.put_model(self.host)
            self.model.opt.warn_overflow = False
            self.data = mjw.make_data(
                self.host, nworld=count, nconmax=contacts, njmax=40 + 6 * contacts
            )
            self._old = wp.zeros((count, len(names)), dtype=float)
            self._new = wp.zeros((count, len(names)), dtype=float)
            self._delay = wp.zeros(count, dtype=int)
        self.qpos = wp.to_torch(self.data.qpos)
        self.qvel = wp.to_torch(self.data.qvel)
        self.target = wp.to_torch(self._new)
        self._own_blocks()
        self.density = torch.full((count,), 600.0, device=self.device)
        if spread:
            self._differ(spread)
        self._gain, self._bias = self._own("actuator_gainprm"), self._own("actuator_biasprm")
        self._strong = self._gain.clone(), self._bias.clone()
        self._graph = self._record(self._physics)
        self._forward = self._record(lambda: mjw.forward(self.model, self.data))

    def _record(self, work: Any) -> Any:
        """A function that does it, recorded for the graphics card if there is one."""
        if self.device.type != "cuda":
            return work
        with wp.ScopedCapture() as capture:
            work()
        return lambda: wp.capture_launch(capture.graph)

    def _physics(self) -> None:
        for substep in range(SUBSTEPS):
            inputs = [substep, self._delay, self._old, self._new]
            wp.launch(_command, self._new.shape, inputs, [self.data.ctrl], device=str(self.device))
            mjw.step(self.model, self.data)

    def _own(self, name: str) -> torch.Tensor:
        """Gives every arm its own values of a field of the model."""
        field = getattr(self.model, name)
        values = wp.to_torch(field)
        if len(values) != self.count:
            values = values[:1].repeat(self.count, *[1] * (values.dim() - 1)).contiguous()
            setattr(self.model, name, wp.from_torch(values, dtype=field.dtype))
        return values

    def _own_blocks(self) -> None:
        sizes = ("geom_size", "geom_rbound", "geom_aabb")
        self._size, self._bound, self._span = (self._own(name) for name in sizes)
        self._mass, self._inertia = self._own("body_mass"), self._own("body_inertia")
        self._subtree = self._own("body_subtreemass")
        # What the solver takes as the weight of the block.
        self._body_weight, self._dof_weight = (
            self._own(n) for n in ("body_invweight0", "dof_invweight0")
        )

    def _differ(self, spread: Spread) -> None:
        def factor(limits: tuple[float, float], width: int) -> torch.Tensor:
            low, high = limits
            return low + (high - low) * torch.rand(self.count, width, device=self.device)

        # The higher friction of the two counts.
        friction = self._own("geom_friction")
        friction[..., 0] = factor(spread.friction, 1)
        self._own("dof_armature").mul_(factor(spread.armature, self.host.nv))
        self._own("dof_frictionloss").mul_(factor(spread.joint_friction, self.host.nv))
        strength = factor(spread.strength, self.host.nu)[..., None]
        for name in ("actuator_gainprm", "actuator_biasprm", "actuator_forcerange"):
            self._own(name).mul_(strength)
        self.density = factor(spread.density_kg_m3, 1)[:, 0]

    def limp(self, failed: torch.Tensor) -> None:
        """The joints in `failed`, one row per arm, turn freely, as with a broken servo or link."""
        alive = (~failed).float()[..., None]
        self._gain.copy_(self._strong[0] * alive)
        self._bias.copy_(self._strong[1] * alive)

    @property
    def half(self) -> torch.Tensor:
        """Half the size of every block, in MuJoCo's order."""
        return self._size[:, self.block_geom]

    def shape(self, mask: torch.Tensor, half: torch.Tensor) -> None:
        """Gives the arms in `mask` blocks of another size."""
        g, b, v = self.block_geom, self._block, self._block_v
        where = mask[:, None]
        mass = 8 * half.prod(1) * self.density
        square = half.square()
        inertia = mass[:, None] / 3 * (square.sum(1, keepdim=True) - square)
        before = self._mass[:, b].clone()
        for field, new in (
            (self._size[:, g], half),
            (self._span[:, g, 1], half),
            (self._inertia[:, b], inertia),
            (self._dof_weight[:, v : v + 3], 1 / mass[:, None].expand(-1, 3)),
            (self._dof_weight[:, v + 3 : v + 6], 1 / inertia),
            (self._body_weight[:, b], torch.stack([1 / mass, (1 / inertia).mean(1)], 1)),
        ):
            field.copy_(torch.where(where, new, field))
        self._bound[:, g] = torch.where(mask, half.norm(dim=1), self._bound[:, g])
        self._mass[:, b] = torch.where(mask, mass, self._mass[:, b])
        self._subtree[:, b] = self._mass[:, b]
        self._subtree[:, 0] += self._mass[:, b] - before

    def step(self) -> None:
        """One decision: the drives go for `target`, after each arm's own delay."""
        if self.spread:
            wp.to_torch(self._delay).random_(0, self.spread.delay_steps + 1)
        self._graph()
        wp.copy(self._old, self._new)

    def forward(self) -> None:
        """Brings everything that follows from the state up to date."""
        self._forward()

    def place(
        self, mask: torch.Tensor, qpos: torch.Tensor, qvel: torch.Tensor, target: torch.Tensor
    ) -> None:
        """Starts the arms in `mask` again in another state."""
        mask = mask[:, None]
        self.qpos.copy_(torch.where(mask, qpos, self.qpos))
        self.qvel.copy_(torch.where(mask, qvel, self.qvel))
        for values in (wp.to_torch(self.data.qacc_warmstart), wp.to_torch(self.data.qacc)):
            values.masked_fill_(mask, 0.0)
        self.target.copy_(torch.where(mask, target, self.target))
        old = wp.to_torch(self._old)
        old.copy_(torch.where(mask, self.target, old))

    def state(self, block_at: torch.Tensor, turn_rad: torch.Tensor) -> torch.Tensor:
        """Everything where it starts, with the block at a place and turned around the vertical."""
        qpos = torch.zeros_like(self.qpos)
        qpos[:, self._q] = self.start
        b = self._block_q
        qpos[:, b : b + 3] = self.base + theirs(block_at)
        qpos[:, b + 3], qpos[:, b + 6] = torch.cos(turn_rad / 2), torch.sin(turn_rad / 2)
        return qpos

    @property
    def angles(self) -> torch.Tensor:
        return self.qpos[:, self._q]

    @property
    def speeds(self) -> torch.Tensor:
        return self.qvel[:, self._v]

    @property
    def torques(self) -> torch.Tensor:
        return wp.to_torch(self.data.actuator_force)

    def hand(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Where it is, which way it points, and from one finger to the other."""
        turn = rotation(wp.to_torch(self.data.xquat)[:, self._hand])
        at = wp.to_torch(self.data.xpos)[:, self._hand] + turn @ self._hand_at - self.base
        return ours(at), ours(turn @ self._hand_points), ours(turn @ self._hand_across)

    def block(self) -> torch.Tensor:
        b = self._block_q
        return ours(self.qpos[:, b : b + 3] - self.base)

    def block_turn(self) -> torch.Tensor:
        """Its own x and y as MuJoCo has them, in our frame, and which way is up for it."""
        b = self._block_q
        return ours(rotation(self.qpos[:, b + 3 : b + 7]).transpose(1, 2))

    def block_speed(self) -> torch.Tensor:
        return self.qvel[:, self._block_v : self._block_v + 6]

    def touches(self) -> torch.Tensor:
        """Whether the first finger, the other one and the table touch the block."""
        contact = self.data.contact
        used = int(self.data.nacon.numpy()[0])
        pair = wp.to_torch(contact.geom)[:used].long()
        world = wp.to_torch(contact.worldid)[:used].long()
        touching = wp.to_torch(contact.dist)[:used] < 0
        with_block = touching & (pair == self.block_geom).any(1)
        table = torch.tensor([self.table_geom], device=self.device)
        columns = []
        for geoms in (*self._fingers, table):
            hit = with_block & torch.isin(pair, geoms).any(1)
            total = torch.zeros(self.count, device=self.device).index_add_(0, world, hit.float())
            columns.append(total > 0)
        return torch.stack(columns, 1)

    def hides(self, eye: torch.Tensor, at: torch.Tensor) -> torch.Tensor:
        """Whether the arm may be between a camera at `eye` and a place: a ball around each of its
        shapes stands in for the shape."""
        where = ours(wp.to_torch(self.data.geom_xpos)[:, self._limbs] - self.base)
        way = at - eye
        along = ((where - eye) * way[:, None]).sum(2) / way.square().sum(1, keepdim=True)
        off = (where - eye - along.clamp(0, 1)[..., None] * way[:, None]).norm(dim=2)
        return (off < 0.7 * self._limb_size.norm(dim=1) + 0.03).any(1)
