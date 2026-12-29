"""Plain MuJoCo on the processor's threads, for computers without an NVIDIA card (ADR 0036).

The robots' state is one array, a row per robot, that MuJoCo's `rollout` steps across a pool of
threads. After a decision, `forward()` sets each robot's state into one `MjData` per thread and
runs `mj_forward`, for what follows from it: frames, forces, sensors and contacts. A robot gets its
own `MjModel` once it owns a field.

The tensors are copies: what a practice writes to them goes into the simulation at the next
`step()` or `forward()`, for the robots whose rows changed.
"""

import copy
from concurrent.futures import ThreadPoolExecutor
from functools import reduce

import mujoco as mj
import numpy as np
import torch
from mujoco import rollout
from robots_gym.capacity import cpu_threads

from training.gpu.physics import Contacts, Physics, Servo

S = mj.mjtState
FULL = S.mjSTATE_FULLPHYSICS.value
CONTROL = S.mjSTATE_CTRL.value | S.mjSTATE_XFRC_APPLIED.value
SHAPES = {"geom_aabb": (2, 3)}
"""Fields that MuJoCo Warp keeps in another shape: there they are."""
IN_STATE = {"qpos": S.mjSTATE_QPOS.value, "qvel": S.mjSTATE_QVEL.value, "act": S.mjSTATE_ACT.value}


def _part(model: mj.MjModel, spec: int, bit: int) -> slice:
    """Where one part of a state of `spec` is: they follow one another in the order of the bits."""
    start = mj.mj_stateSize(model, spec & (bit - 1))
    return slice(start, start + mj.mj_stateSize(model, bit))


def _field(holder: object, name: str) -> np.ndarray:
    *path, last = name.split(".")
    return getattr(reduce(getattr, path, holder), last)


def quaternions(mat: torch.Tensor) -> torch.Tensor:
    """Rotation matrices, flat in their last dimension, as quaternions (w, x, y, z)."""
    m = mat.reshape(*mat.shape[:-1], 3, 3)
    m00, m11, m22 = m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]
    q = torch.stack(
        [
            1 + m00 + m11 + m22,
            1 + m00 - m11 - m22,
            1 - m00 + m11 - m22,
            1 - m00 - m11 + m22,
        ],
        -1,
    )
    # From the largest of the four, which is far from 0 (Shepperd).
    big = q.argmax(-1, keepdim=True)
    q = q.clamp(min=0).sqrt() / 2
    w, x, y, z = q.unbind(-1)
    d = 4 * q.gather(-1, big)[..., 0]
    zy, xz, yx = (
        m[..., 2, 1] - m[..., 1, 2],
        m[..., 0, 2] - m[..., 2, 0],
        m[..., 1, 0] - m[..., 0, 1],
    )
    yz, zx, xy = (
        m[..., 2, 1] + m[..., 1, 2],
        m[..., 0, 2] + m[..., 2, 0],
        m[..., 1, 0] + m[..., 0, 1],
    )
    choices = torch.stack(
        [
            torch.stack([w, zy / d, xz / d, yx / d], -1),
            torch.stack([zy / d, x, xy / d, zx / d], -1),
            torch.stack([xz / d, xy / d, y, yz / d], -1),
            torch.stack([yx / d, zx / d, yz / d, z], -1),
        ],
        -2,
    )
    index = big[..., None].expand(*big.shape[:-1], 1, 4)
    return choices.gather(-2, index)[..., 0, :]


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
        self.threads = min(cpu_threads(), count)
        self._rollout = rollout.Rollout(nthread=self.threads)
        self._pool = ThreadPoolExecutor(self.threads)
        self._datas = [mj.MjData(host) for _ in range(self.threads)]
        self._models = [host] * count
        start = self._datas[0]
        mj.mj_forward(host, start)
        self._start = start
        state = np.empty(mj.mj_stateSize(host, FULL))
        mj.mj_getState(host, start, state, FULL)
        self._state = np.tile(state, (count, 1))
        self._ctrl = np.zeros((count, host.nu))
        self._at = {name: _part(host, FULL, bit) for name, bit in IN_STATE.items()}

        self.target = torch.zeros(count, host.nu)
        self._old = torch.zeros(count, host.nu)
        self.delay = torch.zeros(count, dtype=torch.int64)
        self.volts = torch.full((count,), 7.4)

        self._tensors: dict[str, torch.Tensor] = {}
        self._was: dict[str, np.ndarray] = {}
        """What the tensors that a practice writes to held when they were last taken in."""
        self._owned: dict[str, list[np.ndarray]] = {}
        self._derived: dict[str, np.ndarray] = {}
        self._geoms: list[np.ndarray] = [np.zeros((0, 2), np.int32)] * count
        self._dists: list[np.ndarray] = [np.zeros(0)] * count
        self._contacts: Contacts | None = None
        self._moved = True
        self._statics = np.flatnonzero(host.geom_bodyid == 0)
        for name in ("qpos", "qvel", "xfrc_applied", "qacc_warmstart"):
            self.state(name)
        if servo:
            self._speed_at = host.jnt_dofadr[host.actuator_trnid[:, 0]]
            self._most = np.array(servo.most_nm)[:, None]
            self.own("actuator_forcerange")

    def model(self, robot: int) -> mj.MjModel:
        """A robot's own model as it is now, to draw it."""
        self._sync()
        return self._models[robot]

    def _watch(self, name: str, values: torch.Tensor) -> torch.Tensor:
        self._tensors[name] = values
        self._was[name] = values.numpy().copy()
        return values

    def state(self, name: str) -> torch.Tensor:
        if name in self._tensors:
            return self._tensors[name]
        if name in IN_STATE:
            return self._watch(name, torch.from_numpy(self._state[:, self._at[name]]).float())
        if name == "xfrc_applied":
            return self._watch(name, torch.zeros(self.count, *self._start.xfrc_applied.shape))
        if name == "qacc_warmstart":
            self._tensors[name] = torch.zeros(self.count, self.host.nv)
            return self._tensors[name]
        source = "geom_xmat" if name == "geom_xquat" else name
        if not hasattr(self._start, source):
            raise KeyError(f"mjData has no {name}")
        shape = (self.count, *getattr(self._start, source).shape)
        self._derived[source] = np.zeros(shape, np.float32)
        quats = name == "geom_xquat"
        self._tensors[name] = (
            torch.zeros(self.count, self.host.ngeom, 4) if quats else torch.zeros(shape)
        )
        self._moved = True
        self.forward()
        if name in ("geom_xpos", "geom_xquat"):
            self._was[name] = self._tensors[name].numpy()[:, self._statics].copy()
        return self._tensors[name]

    def own(self, name: str) -> torch.Tensor:
        if name in self._owned:
            return self._tensors[name]
        if self._models[0] is self.host:
            self._models = [copy.copy(self.host) for _ in range(self.count)]
            for model in self._models:
                # Else MuJoCo takes a geom at its body's place, whatever `geom_pos` says.
                model.geom_sameframe[self._statics] = 0
                # Its tree of what doesn't move is from where things were when it was compiled.
                model.opt.disableflags |= mj.mjtDisableBit.mjDSBL_MIDPHASE
        views = [_field(m, name) for m in self._models]
        if name in SHAPES:
            views = [v.reshape(len(v), *SHAPES[name]) for v in views]
        self._owned[name] = views
        return self._watch(name, torch.from_numpy(np.stack(views)).float())

    def _taken(self, name: str, now: np.ndarray) -> np.ndarray:
        """Which robots' rows changed, and remembers them as they are now."""
        was = self._was[name]
        rows = (now != was).reshape(self.count, -1).any(1)
        if rows.any():
            was[rows] = now[rows]
        return rows

    def _sync(self) -> np.ndarray:
        """Takes in what was written to the tensors since; returns which robots it changed."""
        changed = np.zeros(self.count, dtype=bool)
        # What doesn't move is where the model puts it, for plain MuJoCo.
        for name, model in (("geom_xpos", "geom_pos"), ("geom_xquat", "geom_quat")):
            if name in self._was:
                now = self._tensors[name].numpy()[:, self._statics]
                rows = self._taken(name, now)
                if rows.any():
                    self.own(model).numpy()[np.ix_(rows, self._statics)] = now[rows]
        for name, part in self._at.items():
            if name in self._tensors:
                now = self._tensors[name].numpy()
                rows = self._taken(name, now)
                self._state[rows, part] = now[rows]
                changed |= rows
        changed |= self._taken("xfrc_applied", self._tensors["xfrc_applied"].numpy())
        for name, views in self._owned.items():
            now = self._tensors[name].numpy()
            rows = self._taken(name, now)
            for i in np.flatnonzero(rows):
                views[i][...] = now[i]
            changed |= rows
        return changed

    def _drive(self, substep: int) -> np.ndarray:
        late = (substep < self.delay.numpy())[:, None]
        ctrl = np.where(late, self._old.numpy(), self.target.numpy())
        if self.servo:
            s = self.servo
            qvel = self._state[:, self._at["qvel"]][:, self._speed_at]
            stalled = np.array(s.each(s.nm_per_volt)) * self.volts.numpy()[:, None]
            lost = np.array(s.each(s.nm_per_rad_s)) * qvel
            force = np.clip(
                np.stack([-stalled - lost, stalled - lost], -1), -self._most, self._most
            )
            for view, row in zip(self._owned["actuator_forcerange"], force, strict=True):
                view[...] = row
            self._tensors["actuator_forcerange"].copy_(torch.from_numpy(force))
            self._was["actuator_forcerange"][:] = force
        return ctrl

    def step(self) -> None:
        self._sync()
        nu = self.host.nu
        control = np.empty((self.count, self.substeps, mj.mj_stateSize(self.host, CONTROL)))
        control[..., nu:] = self._tensors["xfrc_applied"].numpy().reshape(self.count, 1, -1)
        warm = self._tensors["qacc_warmstart"].numpy().astype(np.float64)
        # A servo pulls by its speed, which changes in every substep.
        nstep = 1 if self.servo else self.substeps
        out = np.empty((self.count, nstep, self._state.shape[1]))
        sensors = np.empty((self.count, nstep, self.host.nsensordata))
        for first in range(0, self.substeps, nstep):
            for substep in range(first, first + nstep):
                control[:, substep, :nu] = self._drive(substep)
            self._rollout.rollout(
                self._models,
                self._datas,
                self._state,
                np.ascontiguousarray(control[:, first : first + nstep]),
                control_spec=CONTROL,
                skip_checks=True,
                nstep=nstep,
                initial_warmstart=warm if first == 0 else None,
                state=out,
                sensordata=sensors,
            )
            self._state[:] = out[:, -1]
        self._ctrl[:] = control[:, -1, :nu]
        for name, part in self._at.items():
            if name in self._tensors:
                self._tensors[name].numpy()[:] = self._state[:, part]
                self._was[name][:] = self._tensors[name].numpy()
        self._old.copy_(self.target)
        self._moved = True

    def forward(self) -> None:
        changed = self._sync()
        rows = np.arange(self.count) if self._moved else np.flatnonzero(changed)
        self._moved = False
        if not len(rows):
            return
        self._contacts = None
        warm = self._tensors["qacc_warmstart"].numpy()
        derived = list(self._derived.items())
        xfrc = self._tensors["xfrc_applied"].numpy()

        def refresh(data: mj.MjData, mine: np.ndarray) -> None:
            for i in mine:
                model = self._models[i]
                mj.mj_setState(model, data, self._state[i], FULL)
                data.ctrl[:] = self._ctrl[i]
                data.xfrc_applied[:] = xfrc[i]
                # The solver starts from it; else from the robot this data had before.
                data.qacc_warmstart[:] = warm[i]
                mj.mj_forward(model, data)
                for name, out in derived:
                    out[i] = getattr(data, name)
                warm[i] = data.qacc
                self._geoms[i] = data.contact.geom.copy()
                self._dists[i] = data.contact.dist.copy()

        parts = np.array_split(rows, self.threads)
        done = [self._pool.submit(refresh, d, p) for d, p in zip(self._datas, parts, strict=True)]
        for future in done:
            future.result()
        for name, out in derived:
            if name in self._tensors:
                self._tensors[name].numpy()[rows] = out[rows]
        if "geom_xquat" in self._tensors:
            mats = torch.from_numpy(self._derived["geom_xmat"][rows])
            self._tensors["geom_xquat"][torch.from_numpy(rows)] = quaternions(mats)
        for name in ("geom_xpos", "geom_xquat"):
            if name in self._was:
                self._was[name][rows] = self._tensors[name].numpy()[rows][:, self._statics]

    def contacts(self) -> Contacts:
        if self._contacts is None:
            counts = [len(d) for d in self._dists]
            self._contacts = Contacts(
                torch.from_numpy(np.concatenate(self._geoms)).long(),
                torch.from_numpy(np.concatenate(self._dists)).float(),
                torch.from_numpy(np.repeat(np.arange(self.count), counts)),
            )
        return self._contacts

    def restart(self, mask: torch.Tensor) -> None:
        rows = mask[:, None]
        for name in ("qacc_warmstart", "qacc"):
            if name in self._tensors:
                self._tensors[name].masked_fill_(rows, 0.0)
        self._old.copy_(torch.where(rows, self.target, self._old))
