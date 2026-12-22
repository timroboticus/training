"""Plain MuJoCo on the processor's threads, for computers without an NVIDIA card (ADR 0036). Not
written yet: on 4 cores it simulated the duck 26 times as fast as MuJoCo Warp there.

How it is to work:
- One `MjData` for each robot, and one `MjModel` for each robot once it owns a field; until then
  they share `host`. The robots are stepped in a pool of threads, a share of them each:
  `mj_step` releases the GIL.
- Tensors on the processor whose rows are those robots' fields, so writes go straight into the
  simulation. A field that MuJoCo keeps per contact or per constraint is gathered instead.
- The drives as in `warp_physics._command` and `_drive`, between the substeps.
"""

import mujoco as mj
import torch

from training.gpu.physics import Contacts, Physics, Servo

LATER = "plain MuJoCo is planned (ADR 0036), not written yet: ROBOTS_PHYSICS=warp"


class MujocoPhysics(Physics):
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
        if device.type != "cpu":
            raise SystemExit("plain MuJoCo simulates on the processor: ROBOTS_SIM_DEVICE=cpu")
        super().__init__(host, count, substeps, device, contacts, constraints, servo)
        raise NotImplementedError(LATER)

    def state(self, name: str) -> torch.Tensor:
        """A view of `getattr(data, name)` of each robot's `MjData`, stacked."""
        raise NotImplementedError(LATER)

    def own(self, name: str) -> torch.Tensor:
        """Gives each robot a copy of `host` the first time, then a view of the field of each."""
        raise NotImplementedError(LATER)

    def step(self) -> None:
        """For each substep: the drives' `ctrl` (and force range, with a servo), then `mj_step`,
        across the threads."""
        raise NotImplementedError(LATER)

    def forward(self) -> None:
        """`mj_forward` of every robot, across the threads."""
        raise NotImplementedError(LATER)

    def contacts(self) -> Contacts:
        """`data.contact.geom` and `.dist` of every robot, after one another, and whose they are."""
        raise NotImplementedError(LATER)

    def restart(self, mask: torch.Tensor) -> None:
        """Zeroes `qacc_warmstart` and `qacc`, and the target before is `target`."""
        raise NotImplementedError(LATER)
