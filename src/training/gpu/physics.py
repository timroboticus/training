"""What the practices need of a simulator, so that it can be any of several (ADR 0036). In MuJoCo's
own terms: fields of `mjModel` and `mjData` by name, as torch tensors with one row per robot.

`ROBOTS_PHYSICS` chooses one, `warp` or `mujoco`, and `ROBOTS_SIM_DEVICE` where it runs; otherwise
MuJoCo Warp on an NVIDIA card if there is one, and plain MuJoCo on the processor if not.
"""

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass

import mujoco as mj
import torch


@dataclass(frozen=True)
class Servo:
    """Drives that pull at most their voltage times `nm_per_volt`, less their speed times
    `nm_per_rad_s`, and never more than `most_nm`: one number for each actuator, or one for all."""

    nm_per_volt: float | list[float]
    nm_per_rad_s: float | list[float]
    most_nm: list[float]

    def each(self, values: float | list[float]) -> list[float]:
        return values if isinstance(values, list) else [values] * len(self.most_nm)


@dataclass(frozen=True)
class Contacts:
    """Every contact of every robot: the two geoms, how far apart they are (below 0 when they
    press into each other) and whose it is."""

    geom: torch.Tensor
    dist: torch.Tensor
    world: torch.Tensor

    def count(self, hit: torch.Tensor, robots: int) -> torch.Tensor:
        """How many of the contacts in `hit` each robot has."""
        zeros = torch.zeros(robots, device=hit.device)
        return zeros.index_add_(0, self.world, hit.float())


class Physics(ABC):
    """`count` copies of `host`. A decision is `substeps` of its timestep, in which the drives go
    for `target`: before a robot's own `delay` in substeps still for the target before it."""

    target: torch.Tensor
    """One row per robot, one column per actuator."""
    delay: torch.Tensor
    volts: torch.Tensor
    """What each robot's `servo` runs on."""

    def __init__(
        self,
        host: mj.MjModel,
        count: int,
        substeps: int,
        device: torch.device,
        contacts: int,
        constraints: int,
        servo: Servo | None,
    ) -> None:
        self.host, self.count, self.substeps, self.device = host, count, substeps, device
        self.servo = servo

    @abstractmethod
    def state(self, name: str) -> torch.Tensor:
        """A field of `mjData`. Writes to it go into the simulation."""

    @abstractmethod
    def own(self, name: str) -> torch.Tensor:
        """A field of `mjModel`, such as `geom_size` or `opt.gravity`, from now on each robot's own.
        Writes to it go into the simulation. Fields are owned before the first step."""

    @abstractmethod
    def step(self) -> None:
        """One decision."""

    @abstractmethod
    def forward(self) -> None:
        """Brings everything that follows from the state up to date."""

    @abstractmethod
    def contacts(self) -> Contacts: ...

    @abstractmethod
    def restart(self, mask: torch.Tensor) -> None:
        """The robots in `mask` were placed anew: they forget how they moved, and their drives
        have gone for `target` all along."""


def sim_device() -> torch.device:
    """`cuda` is an NVIDIA card, or an AMD one with AMD's builds of Warp and PyTorch."""
    if chosen := os.environ.get("ROBOTS_SIM_DEVICE"):
        return torch.device(chosen)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def chosen(device: str | torch.device | None = None) -> tuple[str, torch.device]:
    """The simulator `make` takes, and where it runs."""
    place = torch.device(device) if device else sim_device()
    return os.environ.get("ROBOTS_PHYSICS") or ("warp" if place.type == "cuda" else "mujoco"), place


def make(
    host: mj.MjModel,
    count: int,
    substeps: int,
    *,
    device: str | torch.device | None = None,
    contacts: int = 24,
    constraints: int = 100,
    servo: Servo | None = None,
) -> Physics:
    which, place = chosen(device)
    if which == "warp":
        from training.gpu.warp_physics import WarpPhysics

        return WarpPhysics(host, count, substeps, place, contacts, constraints, servo)
    if which == "mujoco":
        from training.gpu.mujoco_physics import MujocoPhysics

        return MujocoPhysics(host, count, substeps, place, contacts, constraints, servo)
    raise SystemExit(f"ROBOTS_PHYSICS is {which!r}: it can be warp or mujoco")
