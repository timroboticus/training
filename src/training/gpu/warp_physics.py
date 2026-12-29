"""MuJoCo Warp: thousands of robots at once on an NVIDIA card, or slowly on the processor."""

from collections.abc import Callable
from functools import reduce

import mujoco as mj
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from training.gpu.physics import Contacts, Physics, Servo

wp.config.quiet = True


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


@wp.kernel
def _drive(
    substep: int,
    delay: wp.array[int],
    before: wp.array2d[float],
    after: wp.array2d[float],
    nm_per_volt: wp.array[float],
    nm_per_rad_s: wp.array[float],
    volts: wp.array[float],
    most: wp.array[float],
    speed_at: wp.array[int],
    qvel: wp.array2d[float],
    ctrl: wp.array2d[float],
    force: wp.array2d[wp.vec2],
):
    """The target after a delay, and what the servo can pull at its speed and voltage."""
    world, i = wp.tid()
    ctrl[world, i] = after[world, i] if substep >= delay[world] else before[world, i]
    stalled = nm_per_volt[i] * volts[world]
    lost = nm_per_rad_s[i] * qvel[world, speed_at[i]]
    limit = most[i]
    force[world, i] = wp.vec2(
        wp.clamp(-stalled - lost, -limit, limit), wp.clamp(stalled - lost, -limit, limit)
    )


class WarpPhysics(Physics):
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
        super().__init__(host, count, substeps, device, contacts, constraints, servo)
        if device.type == "cuda" and not wp.is_cuda_available():
            raise SystemExit("PyTorch finds a card, but Warp doesn't: ROBOTS_SIM_DEVICE=cpu")
        self._where = str(device)
        with wp.ScopedDevice(self._where):
            self.model = mjw.put_model(host)
            self.model.opt.warn_overflow = False
            self.data = mjw.make_data(host, nworld=count, nconmax=contacts, njmax=constraints)
            self._old = wp.zeros((count, host.nu), dtype=float)
            self._new = wp.zeros((count, host.nu), dtype=float)
            self._delay = wp.zeros(count, dtype=int)
            self._volts = wp.full(count, 7.4, dtype=float)
            if servo:
                speed_at = host.jnt_dofadr[host.actuator_trnid[:, 0]]
                self._most, self._per_volt, self._per_rad_s = (
                    wp.array(np.array(servo.each(values), np.float32), dtype=float)
                    for values in (servo.most_nm, servo.nm_per_volt, servo.nm_per_rad_s)
                )
                self._speed_at = wp.array(speed_at.astype(np.int32), dtype=int)
        self.target = wp.to_torch(self._new)
        self.delay = wp.to_torch(self._delay)
        self.volts = wp.to_torch(self._volts)
        self._owned: set[str] = set()
        self._decision: Callable[[], None] | None = None
        self._forward: Callable[[], None] | None = None
        if servo:
            self.own("actuator_forcerange")

    def state(self, name: str) -> torch.Tensor:
        return wp.to_torch(getattr(self.data, name))

    def own(self, name: str) -> torch.Tensor:
        *path, last = name.split(".")
        holder = reduce(getattr, path, self.model)
        field = getattr(holder, last)
        values = wp.to_torch(field)
        if name not in self._owned:
            # A recorded step would go on reading the field that all robots shared.
            if self._decision or self._forward:
                raise RuntimeError(f"{name} is owned after the first step")
            if len(values) != self.count:
                values = values[:1].repeat(self.count, *[1] * (values.dim() - 1)).contiguous()
                setattr(holder, last, wp.from_torch(values, dtype=field.dtype))
            self._owned.add(name)
        return values

    def _recorded(self, work: Callable[[], None]) -> Callable[[], None]:
        """Recorded once for the card, which then does it all without asking each time."""
        if self.device.type != "cuda":
            return work
        with wp.ScopedCapture(device=self._where) as capture:
            work()
        return lambda: wp.capture_launch(capture.graph)

    def _physics(self) -> None:
        for substep in range(self.substeps):
            timing = [substep, self._delay, self._old, self._new]
            if self.servo:
                inputs = [*timing, self._per_volt, self._per_rad_s, self._volts, self._most]
                inputs += [self._speed_at, self.data.qvel]
                outputs = [self.data.ctrl, self.model.actuator_forcerange]
                wp.launch(_drive, self._new.shape, inputs, outputs, device=self._where)
            else:
                outputs = [self.data.ctrl]
                wp.launch(_command, self._new.shape, timing, outputs, device=self._where)
            mjw.step(self.model, self.data)

    def step(self) -> None:
        # MuJoCo Warp makes some arrays as it goes, on Warp's own device unless told.
        with wp.ScopedDevice(self._where):
            if self._decision is None:
                self._decision = self._recorded(self._physics)
            self._decision()
            wp.copy(self._old, self._new)

    def forward(self) -> None:
        with wp.ScopedDevice(self._where):
            if self._forward is None:
                self._forward = self._recorded(lambda: mjw.forward(self.model, self.data))
            self._forward()

    def contacts(self) -> Contacts:
        contact = self.data.contact
        used = int(self.data.nacon.numpy()[0])
        return Contacts(
            wp.to_torch(contact.geom)[:used].long(),
            wp.to_torch(contact.dist)[:used],
            wp.to_torch(contact.worldid)[:used].long(),
        )

    def restart(self, mask: torch.Tensor) -> None:
        rows = mask[:, None]
        for name in ("qacc_warmstart", "qacc"):
            self.state(name).masked_fill_(rows, 0.0)
        old = wp.to_torch(self._old)
        old.copy_(torch.where(rows, self.target, old))
