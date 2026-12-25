"""How much the robots of a practice differ from each other, so that a policy doesn't rely on
details (ADR 0039). One kind of spread for every robot: what is `None` isn't drawn.

The presets `ROBOTS`, `ARM` and `DUCK` are what the practices have always drawn, in the same order.
With `parts`, the robot's own shapes, bodies and joints differ instead as the simulator's builds
do, within the ranges of `practice()["spread"]`.
"""

import math
from dataclasses import dataclass
from typing import Any

import mujoco as mj
import torch

from training.gpu.physics import Physics


@dataclass(frozen=True)
class Spread:
    friction: tuple[float, float] | None = None
    """Of every shape, the same within a robot."""
    softness_s: tuple[float, float] | None = None
    """Time constant of every contact."""
    mass: tuple[float, float] | None = None
    """Factor on each body's mass and inertia."""
    trunk_off_m: float | None = None
    """How far the trunk's center of mass is off, each way."""
    armature: tuple[float, float] | None = None
    joint_friction: tuple[float, float] | None = None
    strength: tuple[float, float] | None = None
    """Factor on all of each drive's gains and torque limit."""
    stiffness: tuple[float, float] | None = None
    """Factor on only each servo's stiffness. Not with `strength`."""
    density_kg_m3: tuple[float, float] | None = None
    """Of a practice's loose things, which it reads from `Drawn.density`."""
    volts: tuple[float, float] | None = None
    """What the servos run on."""
    slope_rad: float | None = None
    """A floor that slopes up to this much, or the same seen from the robot: gravity that does."""
    zero_off_rad: float | None = None
    """Standard deviation of how far off the zero of each joint in `apply(joints=...)` is."""
    tilt_off: float | None = None
    """Standard deviation of how far off the robot's sense of up is."""
    delay_steps: int = 0
    """Each robot waits up to this many substeps before its drives go for a new target."""
    parts: bool = False
    """The robot's shapes, bodies and joints as `practice()["spread"]` says, where it says: their
    friction, mass, strength and the friction of their drives are drawn there instead."""


ROBOTS = Spread(
    friction=(0.4, 1.0), mass=(0.93, 1.07), armature=(0.8, 1.5), joint_friction=(0.5, 2.0),
    strength=(0.85, 1.1), delay_steps=4,
)  # fmt: skip
ARM = Spread(
    friction=(0.35, 0.8), armature=(0.8, 1.3), joint_friction=(0.5, 1.5), strength=(0.85, 1.1),
    density_kg_m3=(250.0, 1200.0), delay_steps=5,
)  # fmt: skip
DUCK = Spread(
    friction=(0.4, 1.1), softness_s=(0.01, 0.03), mass=(0.9, 1.1), trunk_off_m=0.012,
    armature=(0.8, 1.3), joint_friction=(0.4, 1.8), stiffness=(0.7, 1.1), volts=(6.4, 8.3),
    slope_rad=0.04, zero_off_rad=0.015, tilt_off=0.015, delay_steps=3,
)  # fmt: skip


@dataclass
class Drawn:
    """What a practice reads of a spread, one row per robot. `None` where nothing was drawn."""

    friction: torch.Tensor | None = None
    density: torch.Tensor | None = None
    zero_off: torch.Tensor | None = None
    tilt_off: torch.Tensor | None = None


def apply(
    spread: Spread,
    physics: Physics,
    robot: dict[str, Any] | None = None,
    joints: list[str] | tuple[str, ...] = (),
) -> Drawn:
    """Draws every robot of `physics` anew. `robot` is what `practice()` returns, for `parts`;
    `joints` are those whose zeros are off."""
    host, count, device = physics.host, physics.count, physics.device
    drawn = Drawn()

    def within(limits: tuple[float, float], width: int) -> torch.Tensor:
        low, high = limits
        return low + (high - low) * torch.rand(count, width, device=device)

    def scale(name: str, by: torch.Tensor) -> None:
        values = physics.own(name)
        values.mul_(by.reshape(*by.shape, *[1] * (values.dim() - 2)))

    if spread.friction:
        drawn.friction = within(spread.friction, 1)
        physics.own("geom_friction")[..., 0] = drawn.friction
    if spread.softness_s:
        physics.own("geom_solref")[..., 0] = within(spread.softness_s, 1)
    if spread.mass:
        mass = within(spread.mass, host.nbody)
        scale("body_mass", mass)
        scale("body_inertia", mass)
        weigh(physics, host)
    if spread.trunk_off_m:
        trunk = int(host.jnt_bodyid[list(host.jnt_type).index(mj.mjtJoint.mjJNT_FREE)])
        off = spread.trunk_off_m * (2 * torch.rand(count, 3, device=device) - 1)
        physics.own("body_ipos")[:, trunk] += off
    if spread.armature:
        scale("dof_armature", within(spread.armature, host.nv))
    if spread.joint_friction:
        scale("dof_frictionloss", within(spread.joint_friction, host.nv))
    if spread.strength:
        strength = within(spread.strength, host.nu)
        for name in ("actuator_gainprm", "actuator_biasprm", "actuator_forcerange"):
            scale(name, strength)
    if spread.stiffness:
        stiffness = within(spread.stiffness, host.nu)
        physics.own("actuator_gainprm")[..., 0] *= stiffness
        physics.own("actuator_biasprm")[..., 1] *= stiffness
    if spread.density_kg_m3:
        drawn.density = within(spread.density_kg_m3, 1)[:, 0]
    if spread.volts:
        physics.volts.copy_(within(spread.volts, 1)[:, 0])
    if spread.slope_rad:
        gravity = physics.own("opt.gravity")
        slope = spread.slope_rad * torch.rand(count, device=device)
        way = 2 * math.pi * torch.rand(count, device=device)
        aside = torch.sin(slope)
        down = torch.stack([aside * torch.cos(way), aside * torch.sin(way), -torch.cos(slope)], 1)
        gravity.copy_(down * gravity.norm(dim=1, keepdim=True))
    if spread.zero_off_rad:
        drawn.zero_off = torch.zeros(count, len(joints), device=device)
        drawn.zero_off.normal_(0, spread.zero_off_rad)
    if spread.tilt_off:
        drawn.tilt_off = torch.zeros(count, 3, device=device)
        drawn.tilt_off.normal_(0, spread.tilt_off)
    if spread.parts and robot and "spread" in robot:
        _parts(spread, physics, robot["spread"], joints, drawn)
    return drawn


def _parts(
    spread: Spread, physics: Physics, ranges: dict[str, Any], joints: Any, drawn: Drawn
) -> None:
    host, count, device = physics.host, physics.count, physics.device

    def uniform(limits: list[tuple[float, float]]) -> torch.Tensor:
        low, high = torch.tensor(limits, device=device, dtype=torch.float32).reshape(-1, 2).T
        return low + (high - low) * torch.rand(count, len(limits), device=device)

    shapes = ranges["shapes"]
    named = [(g, host.geom(g).name) for g in range(host.ngeom)]
    ours = [(g, n if n in shapes else n.rsplit("/", 1)[0]) for g, n in named]
    ours = [(g, n) for g, n in ours if n in shapes]
    if ours:
        geoms = [g for g, _ in ours]
        physics.own("geom_friction")[:, geoms, 0] = uniform(
            [shapes[n]["friction"] for _, n in ours]
        )

    def nominal(name: str, which: list[int]) -> torch.Tensor:
        values = getattr(host, name)[which]
        return torch.tensor(values, device=device, dtype=torch.float32)

    bodies = [(b, host.body(b).name) for b in range(host.nbody)]
    bodies = [(b, n) for b, n in bodies if n in ranges["bodies"] and host.body_mass[b] > 0]
    if bodies:
        which = [b for b, _ in bodies]
        limits = [ranges["bodies"][n] for _, n in bodies]
        middle = torch.tensor([sum(r) / 2 for r in limits], device=device)
        factor = uniform(limits) / middle
        physics.own("body_mass")[:, which] = nominal("body_mass", which) * factor
        physics.own("body_inertia")[:, which] = nominal("body_inertia", which) * factor[..., None]
        weigh(physics, host)

    rows = ranges["joints"]
    driven = [(a, host.joint(int(host.actuator_trnid[a, 0])).name) for a in range(host.nu)]
    driven = [(a, n) for a, n in driven if n in rows]
    if driven:
        which = [a for a, _ in driven]
        strength = uniform([rows[n]["strength"] for _, n in driven])
        if spread.stiffness:
            gain, bias = physics.own("actuator_gainprm"), physics.own("actuator_biasprm")
            gain[:, which, 0] = nominal("actuator_gainprm", which)[:, 0] * strength
            bias[:, which, 1] = nominal("actuator_biasprm", which)[:, 1] * strength
        else:
            for name in ("actuator_gainprm", "actuator_biasprm", "actuator_forcerange"):
                physics.own(name)[:, which] = nominal(name, which) * strength[..., None]
        dofs = [int(host.jnt_dofadr[host.joint(n).id]) for _, n in driven]
        factor = uniform([rows[n]["friction"] for _, n in driven])
        physics.own("dof_frictionloss")[:, dofs] = nominal("dof_frictionloss", dofs) * factor
    if joints and all(n in rows for n in joints):
        most = [rows[n]["zero_offset_rad"] for n in joints]
        drawn.zero_off = uniform([(-m, m) for m in most])


def weigh(physics, host) -> None:
    """Sums each body's mass with all it carries again, after masses changed. MuJoCo keeps that sum as a constant
    of the model, and with a stale one a turning free body is pushed by a force from nowhere."""
    total = physics.own("body_mass").clone()
    for body in range(host.nbody - 1, 0, -1):
        total[:, host.body_parentid[body]] += total[:, body]
    physics.own("body_subtreemass").copy_(total)
