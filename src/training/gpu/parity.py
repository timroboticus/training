"""Where the practice and the exam part. It takes a try that the exam recorded (`humanoid --dump`
of the humanoid example, or any program that writes the same), builds its scene for one robot in the
practice of `whole.py` on plain MuJoCo, and replays it:

- one step: from every recorded moment it applies the recorded joint targets for one decision and
  says how the joints, the trunk and the thing then differ from the record;
- open loop: the same without setting the state again, from the start and from every second;
- what it knows: at every recorded moment it builds the network's inputs as the practice does and
  compares them with the recorded ones, input by input, and its depth pictures;
- with `--network`, closed loop: that network in the practice from the same start, as a story.

    python -m training.gpu.parity DUMP.json --run RUN [--network FILE] [--out REPORT.txt]

RUN has the `config.toml` and `robot.json` of a practice of the whole body.
"""

import argparse
import gzip
import json
import math
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np
import torch

from training.gpu import whole
from training.gpu.contract import HUMANOID
from training.gpu.copy_whole import AGO, FRAMES, PICTURES, Senses
from training.gpu.mujoco_physics import MujocoPhysics
from training.gpu.robots import DECISION_HZ, Network, rotation
from training.gpu.train import make_env

PASSES = {"legs": 0.05, "arms": 0.05, "head": 0.05, "jaws": 0.05, "trunk": 0.03, "thing": 0.01}
"""How far the practice may be from the record before it has parted: joints in radians, the
trunk and the thing in metres."""
LAGS_S = np.arange(-0.04, 0.1001, 0.004)
EVERY_S = 1.0
"""Open loop starts anew this often along the record."""
TIPPED_DEG = 20.0


class Recording:
    """A dump: the decisions, and the state at every step of the engine, which `at` reads
    between the steps."""

    def __init__(self, file: Path) -> None:
        read = gzip.open if file.suffix == ".gz" else open
        with read(file, "rt") as text:
            d = json.load(text)
        if "frames" not in d or "scene" not in d:
            raise SystemExit(f"{file} has no `frames` and `scene`: dump it with a newer example")
        self.about = {k: d[k] for k in ("arena", "level", "seed", "latency", "physics_hz")}
        self.names = [j["drive"] for j in d["joints"]]
        self.starts = torch.tensor([j["start"] for j in d["joints"]])
        self.scene, self.story = d["scene"], d.get("story", [])
        ticks = d["ticks"]
        self.times = np.array([t["time"] for t in ticks])
        self.inputs, self.actions, self.targets = (
            torch.tensor([t[k] for t in ticks]) for k in ("inputs", "actions", "targets")
        )
        self.really = torch.tensor([t["really"] or [math.nan] * 6 for t in ticks])
        frames = [f for f in d["frames"] if f["time"] > 0 and f["trunk"] and f["thing"]]
        self._times = np.array([f["time"] for f in frames])
        self._parts = {
            k: np.array([f[k] for f in frames], dtype=np.float64)
            for k in ("trunk", "thing", "angles", "speeds")
        }
        for pose in (self._parts["trunk"], self._parts["thing"]):
            # The same turn has two quaternions: between two frames the nearer one.
            flips = np.sign((pose[1:, 3:7] * pose[:-1, 3:7]).sum(1))
            pose[1:, 3:7] *= np.cumprod(np.where(flips == 0, 1, flips))[:, None]

    def __len__(self) -> int:
        return len(self.times)

    def at(self, time: float) -> dict[str, torch.Tensor]:
        """The trunk and the thing (where, turned, speed and turning in the world) and what the
        drives measure of their joints, at that time."""
        t = float(np.clip(time, self._times[0], self._times[-1]))
        i = int(np.clip(np.searchsorted(self._times, t) - 1, 0, len(self._times) - 2))
        share = (t - self._times[i]) / (self._times[i + 1] - self._times[i])
        found = {}
        for name, values in self._parts.items():
            value = (1 - share) * values[i] + share * values[i + 1]
            if name in ("trunk", "thing"):
                value[3:7] /= np.linalg.norm(value[3:7])
            found[name] = torch.tensor(value, dtype=torch.float32)
        return found

    def measured(self, name: str, lag_s: float = 0.0) -> torch.Tensor:
        """`angles` or `speeds` at every decision, or that long before it."""
        return torch.stack([self.at(t - lag_s)[name] for t in self.times])


def yaw(quat: list[float]) -> float:
    return 2 * math.atan2(quat[3], quat[0])


def stands_on(solids: list[dict[str, Any]], bottom: list[float]) -> int | None:
    """The solid that reaches the floor and has that point on its top."""
    found = None
    for i, s in enumerate(solids):
        (x, y, z), (hx, hy, hz) = s["at"], s["half"]
        turn = yaw(s["turned"])
        dx, dy = bottom[0] - x, bottom[1] - y
        across = dx * math.cos(turn) + dy * math.sin(turn)
        deep = -dx * math.sin(turn) + dy * math.cos(turn)
        on = abs(across) < hx and abs(deep) < hy and abs(z + hz - bottom[2]) < 0.02
        if on and z - hz < 0.02 and (found is None or hx * hy > math.prod(solids[found]["half"])):
            found = i
    return found


@dataclass
class Finding:
    """One difference, in plain words, and how much it matters: 1 is at the edge of what is fine."""

    weight: float
    words: str


@dataclass
class Report:
    findings: list[Finding] = field(default_factory=list)
    sections: list[str] = field(default_factory=list)

    def find(self, weight: float, words: str) -> None:
        if weight >= 1:
            self.findings.append(Finding(weight, words))

    def text(self, title: str, top: int = 12) -> str:
        ranked = sorted(self.findings, key=lambda f: -f.weight)[:top]
        lines = [title, "", "TOP DIFFERENCES (largest first; ×N is how far past what is fine)"]
        lines += [f"{i + 1:2}. ×{f.weight:<5.3g} {f.words}" for i, f in enumerate(ranked)]
        if not ranked:
            lines.append("    none past what is fine")
        return "\n".join([*lines, "", *self.sections]) + "\n"


class Parity:
    """`config` and `robot` are a practice's, as `train.make_env` takes them."""

    def __init__(self, recording: Recording, config: dict[str, Any], robot: dict[str, Any]) -> None:
        self.rec, self.config, self.robot = recording, config, robot
        rec = recording
        env = dict(self.config["env"])
        # Nothing drawn and nobody guiding: the record says what happens.
        for name in ("guided", "led", "steadied", "motions", "motion_kinds"):
            env.pop(name, None)
        self.env = e = make_env(
            {**self.config, "env": env}, self.robot, num_envs=1, spread=False, led=0.0
        )
        if not isinstance(e, whole.Whole):
            raise SystemExit("the run's practice is not one of the whole body")
        if e.num_actions != len(rec.names):
            raise SystemExit(f"the dump has {len(rec.names)} joints, the robot {e.num_actions}")
        e.absolute, e.noise = True, 0.0
        e.max_episode_length = 10**9
        if not isinstance(e.robots.physics, MujocoPhysics):
            raise SystemExit("parity replays on plain MuJoCo: ROBOTS_PHYSICS=mujoco")
        self.block = e.sensed().width
        legs, arms = e._legs.tolist(), e._arm.tolist()
        count = e.num_actions
        self.groups = {
            "legs": legs, "arms": arms, "head": list(range(count)[e._head]),
            "jaws": list(range(count)[e._jaws]),
        }  # fmt: skip
        # Joints that the record does not have and a tendon ties to one that it has, such as a
        # servo's horn behind its clutch, go with that one.
        host, ties = e.robots.host, []
        recorded = {int(host.joint(j["name"]).id): i for i, j in enumerate(robot["joints"])}
        for t in range(host.ntendon):
            wraps = range(host.tendon_adr[t], host.tendon_adr[t] + host.tendon_num[t])
            pair = [(int(host.wrap_objid[w]), float(host.wrap_prm[w])) for w in wraps]
            if len(pair) == 2 and all(host.wrap_type[w] == mj.mjtWrap.mjWRAP_JOINT for w in wraps):
                (a, by_a), (b, by_b) = sorted(pair, key=lambda joint: joint[0] not in recorded)
                if a in recorded and b not in recorded:
                    at = (int(host.jnt_qposadr[b]), int(host.jnt_dofadr[b]))
                    ties.append((*at, recorded[a], -by_a / by_b))
        self._ties = ties
        self._furnish()

    def _furnish(self) -> None:
        """The exam's scene, as far as the practice can hold it: two tables, the thing, the mark."""
        e, rec, r = self.env, self.rec, self.env.robots
        solids, thing = rec.scene["solids"], rec.scene["things"][0]
        first = rec.at(0.0)["thing"]
        self.half = torch.tensor([thing["half"]])
        bottom = [float(first[0]), float(first[1]), float(first[2]) - thing["half"][2]]
        chosen = [stands_on(solids, bottom), stands_on(solids, thing["mark"])]
        self.tables = [solids[i] if i is not None else None for i in chosen]
        rows = []
        for s in self.tables:
            # Nothing under it: a table far away, so that the floor is what it stands on.
            at, half = (s["at"], s["half"]) if s else ([50.0, 50.0, 0.05], [0.1, 0.1, 0.05])
            turn, across, deep = yaw(s["turned"]) if s else 0.0, half[0], half[1]
            if across < deep:
                # The practice's tables are wider than deep.
                turn, across, deep = turn + math.pi / 2, deep, across
            rows.append([at[0], at[1], turn, at[2] + half[2], across, deep])
        mark = torch.tensor([thing["mark"]]) + torch.tensor([0.0, 0.0, thing["half"][2]])
        self._scene = (
            torch.tensor([rows]),
            self.half,
            mark,
            torch.stack([first[:3][None], mark], 1),
        )
        self.others = [s for i, s in enumerate(solids) if i not in chosen and s["at"][2] > 0]
        p = r.physics
        assert isinstance(p, MujocoPhysics)
        thing_id = int(r.host.geom_bodyid[int(r.things[0])])
        self.practice_kg = float(r.host.body_mass[thing_id])
        scale = thing["kg"] / self.practice_kg
        p.own("body_mass")[:, thing_id] *= scale
        p.own("body_inertia")[:, thing_id] *= scale
        p.own("geom_friction")[:, r.things[0], 0] = thing["friction"]
        for i, s in enumerate(self.tables):
            if s:
                p.own("geom_friction")[:, r.boxes[i], 0] = s["friction"]
        # What the solver takes each body's inertia for follows from the masses: with a thing a
        # third heavier and those left as they were, every try ended at the first touch.
        model = p.model(0)
        mj.mj_setConst(model, mj.MjData(model))
        e.stage(*self._scene)

    def see_all(self, on: bool) -> None:
        """Whether the practice's camera also sees the exam's solids that the practice has not."""
        if not on or not self.others:
            self.env.robots.scenery = None
            return
        at = torch.tensor([s["at"] for s in self.others])
        turn = rotation(torch.tensor([s["turned"] for s in self.others]))
        self.env.robots.scenery = (at, turn, torch.tensor([s["half"] for s in self.others]))

    def state(self, time: float) -> tuple[torch.Tensor, torch.Tensor]:
        """The practice's whole state as the record has it at that time."""
        e, r, now = self.env, self.env.robots, self.rec.at(time)
        qpos, qvel = r.qpos.clone(), torch.zeros_like(r.qvel)
        for pose, q, v in (
            (now["trunk"], 0, 0),
            (now["thing"], int(r.thing_q[0]), int(r.thing_v[0])),
        ):
            qpos[0, q : q + 7] = pose[:7]
            qvel[0, v : v + 3] = pose[7:10]
            # A body that moves freely turns in its own frame.
            qvel[0, v + 3 : v + 6] = pose[10:13] @ rotation(pose[3:7])
        qpos[0, e._q], qvel[0, e._v] = now["angles"], now["speeds"]
        for q, v, joint, times in self._ties:
            qpos[0, q], qvel[0, v] = times * now["angles"][joint], times * now["speeds"][joint]
        return qpos, qvel

    def put(self, tick: int) -> None:
        """The practice at decision `tick` of the record, before that decision."""
        rec, e = self.rec, self.env
        qpos, qvel = self.state(rec.times[tick])
        told = rec.targets[tick - 1][None] if tick else qpos[:, e._q]
        last = rec.actions[tick - 1][None] if tick else torch.zeros(1, e.num_actions)
        last = last.clamp(-whole.MOST, whole.MOST)
        e.stage(*self._scene)
        e.put(qpos, qvel, told, last)

    def apart(self, time: float) -> dict[str, float]:
        """How far the practice is from the record at that time."""
        e, r, want = self.env, self.env.robots, self.rec.at(time)
        off = (r.qpos[0, e._q] - want["angles"]).abs()
        found = {name: float(off[joints].max()) for name, joints in self.groups.items()}
        found["trunk"] = float((r.qpos[0, :3] - want["trunk"][:3]).norm())
        q = int(r.thing_q[0])
        found["thing"] = float((r.qpos[0, q : q + 3] - want["thing"][:3]).norm())
        return found

    def drive(self, tick: int) -> None:
        """One decision with the joint targets that the record has after decision `tick`."""
        r = self.env.robots
        r.physics.target.copy_(self.rec.targets[tick][None])
        r.step()
        r.forward()

    # The replays

    def one_step(self) -> dict[str, Any]:
        """From every recorded moment one decision ahead: how each joint, the trunk and the thing
        moved in the practice, less how they moved in the record."""
        rec, e, r = self.rec, self.env, self.env.robots
        q = int(r.thing_q[0])
        joints, moved, others = [], [], []
        for k in range(len(rec) - 1):
            self.put(k)
            before = r.qpos[0].clone()
            self.drive(k)
            want = rec.at(rec.times[k + 1])
            now = rec.at(rec.times[k])
            joints.append(r.qpos[0, e._q] - want["angles"])
            moved.append(want["angles"] - now["angles"])
            others.append(
                torch.cat([r.qpos[0, :3] - want["trunk"][:3],
                           r.qpos[0, q : q + 3] - want["thing"][:3],
                           before[q : q + 3] - now["thing"][:3]])
            )  # fmt: skip
        return {
            "joints": torch.stack(joints), "moved": torch.stack(moved),
            "others": torch.stack(others),
        }  # fmt: skip

    def open_loop(self, first: int, ticks: int) -> dict[str, np.ndarray]:
        """From decision `first` on, the recorded targets alone: how far apart after each, and
        there each joint's angle less the record's (`joints`) and where the hands are from the
        trunk (`hands`: ahead, left, up)."""
        e, r = self.env, self.env.robots
        self.put(first)
        rows, joints, hands = [], [], []
        for k in range(first, min(first + ticks, len(self.rec) - 1)):
            self.drive(k)
            time = self.rec.times[k + 1]
            rows.append(self.apart(time))
            joints.append((r.qpos[0, e._q] - self.rec.at(time)["angles"]).numpy())
            hands.append(e._local(e._hands())[0].numpy())
        found = {name: np.nan_to_num([row[name] for row in rows], nan=np.inf) for name in PASSES}
        return found | {"joints": np.array(joints), "hands": np.array(hands)}

    def known(self) -> dict[str, torch.Tensor]:
        """At every recorded moment: the row and the pictures that the practice builds, with
        and without the exam's other solids, what it turns the recorded actions into, and where
        the nearest hand is from the thing (ahead, left, up of the trunk)."""
        rec, e = self.rec, self.env
        senses = Senses(e)
        rows, told, bare, full, hands, hand_at, ended = [], [], [], [], [], [], []
        for k in range(len(rec)):
            self.put(k)
            rows.append(e.senses()[0])
            hand_at.append(e._local(e._hands())[0])
            off = hand_at[-1][None] - e._local(e._thing()[0])[:, None]
            hands.append(off[0, off[0].norm(dim=1).argmin()])
            bare.append(senses.picture()[0])
            self.see_all(True)
            full.append(senses.picture()[0])
            self.see_all(False)
            e.step(rec.actions[k][None])
            # A try that ends here starts anew, and what its joints are told with it.
            ended.append(bool(e.episode_length_buf[0] == 0))
            told.append(e.told[0].clone())
        return {
            "rows": torch.stack(rows), "told": torch.stack(told), "bare": torch.stack(bare),
            "full": torch.stack(full), "hands": torch.stack(hands), "ended": torch.tensor(ended),
            "hand_at": torch.stack(hand_at),
        }  # fmt: skip

    def closed_loop(
        self, network: Path, seconds: float, sees_all: bool = False
    ) -> list[tuple[float, str]]:
        """The network in the practice from the record's first moment: what happens, and when.
        With `sees_all` its camera also sees the exam's solids that the practice has not."""
        e = self.env
        net = Network(network, e.device)
        self.see_all(sees_all)
        self.put(0)
        senses = Senses(e)
        story: list[tuple[float, str]] = []
        touched = gripped = lifted = tipped = False
        before = ""
        with torch.no_grad():
            for step in range(round(seconds * DECISION_HZ)):
                _, _, done, _ = e.step(net(senses.all()))
                now = (step + 1) / DECISION_HZ
                if done[0]:
                    how = next((k for k, v in e.ended.items() if v[0]), "ended")
                    # A simulation that breaks counts as a fall, and the try starts anew at once.
                    ends = {
                        "won": "placed it",
                        "late": "time is up",
                        "fell": f"fell, or the simulation broke; a decision before, {before}",
                    }
                    how = ends.get(how, how)
                    story.append((now, how))
                    break
                senses.look(done)
                s = e._state()
                v = int(e.robots.thing_v[0])
                tilt = math.degrees(math.acos(min(1.0, float(e.robots.up[0, 2]))))
                before = (
                    f"the trunk was {float(e.robots.qpos[0, 2]):.2f} m high and {tilt:.0f}° off "
                    f"upright, the thing went {float(e.robots.qvel[0, v : v + 3].norm()):.1f} m/s"
                )
                off = e._local(e._hands()) - e._local(s["thing"])[:, None]
                near = off[0, off[0].norm(dim=1).argmin()]
                hand = "hand {:+.3f} ahead, {:+.3f} left, {:+.3f} up of it".format(*near.tolist())
                touches = bool(s["touching"].any())
                loose = not bool(s["gripped"][0])
                if not tipped and loose and tilt_deg(e._thing()[1][0]) > TIPPED_DEG:
                    story.append((now, f"the thing tips over, {hand}"))
                    tipped = True
                if touches and not touched:
                    story.append((now, f"touches the thing, {hand}"))
                if touched and not touches:
                    story.append((now, "lets go of it"))
                if s["gripped"][0] and not gripped:
                    story.append((now, f"grips it, {hand}"))
                    gripped = True
                if not lifted and s["bottom"][0] - s["ground"][0] > e.checks.lifted_m:
                    story.append((now, "lifts it"))
                    lifted = True
                touched = touches
        self.see_all(False)
        return story


def tilt_deg(quat: torch.Tensor) -> float:
    """How far a body's own up is from straight up or down."""
    return math.degrees(math.acos(min(1.0, abs(float(rotation(quat)[2, 2])))))


def lag(rec: Recording, name: str, seen: torch.Tensor) -> tuple[float, float, float]:
    """How old what the network got is: the lag at which the record fits it best, the error
    there and the error with no lag."""
    errors = [float((rec.measured(name, s) - seen).square().mean().sqrt()) for s in LAGS_S]
    best = int(np.argmin(errors))
    return float(LAGS_S[best]), errors[best], errors[int(np.argmin(np.abs(LAGS_S)))]


def rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values)))) if len(values) else math.nan


def first_past(values: np.ndarray, limit: float) -> float:
    """Seconds until the first value past `limit`; infinite if none is."""
    past = np.flatnonzero(values > limit)
    return (past[0] + 1) / DECISION_HZ if len(past) else math.inf


def exam_options(mjcf: str) -> dict[str, float]:
    option = mj.MjSpec.from_string(mjcf).option
    return {
        "physics_hz": round(1 / option.timestep), "noslip": option.noslip_iterations,
        "impratio": option.impratio, "cone": int(option.cone),
    }  # fmt: skip


def compare(
    parity: Parity, network: Path | None = None, seconds: float = 20.0, tries: int = 3
) -> Report:
    rec, e, r = parity.rec, parity.env, parity.env.robots
    report, names = Report(), rec.names
    note = report.sections.append

    # The scene.
    thing = rec.scene["things"][0]
    lines = ["THE SCENE (exam; what the practice draws)"]
    drawn = {
        "thing's mass (kg)": (thing["kg"], (parity.practice_kg, parity.practice_kg)),
        "thing's friction": (thing["friction"], tuple(sorted(whole.GRIP))),
        **{
            f"thing's half size {axis} (m)": (thing["half"][i], whole.THING_HALF_M[i])
            for i, axis in enumerate(("across", "deep", "up"))
        },
    }
    for i, table in enumerate(parity.tables):
        if table is None:
            lines.append(f"  table {i + 1}: none under it in the exam; the floor")
            continue
        top = table["at"][2] + table["half"][2]
        drawn[f"table {i + 1}'s top (m)"] = (top, e.top_m)
        sizes = sorted(table["half"][:2], reverse=True)
        for j, way in enumerate(("across", "deep")):
            drawn[f"table {i + 1}'s half size {way} (m)"] = (sizes[j], whole.TABLE_HALF_M[j])
    for name, (value, (low, high)) in drawn.items():
        out = value < low - 1e-6 or value > high + 1e-6
        lines.append(
            f"  {name}: {value:.3g}; {low:.3g} to {high:.3g}{'  <-- outside' if out else ''}"
        )
        if out:
            span = max(high - low, 0.1 * abs(high), 1e-6)
            far = max(low - value, value - high) / span
            report.find(
                1 + far,
                f"The exam's {name} is {value:.3g}; the practice draws {low:.3g} to {high:.3g}.",
            )
    lines.append(
        f"  {len(parity.others)} more solids stand in the exam that the practice has not "
        f"({', '.join(sorted({s['name'] for s in parity.others})) or 'none'})"
    )
    exam, host = exam_options(parity.robot["mjcf"]), r.host.opt
    exam["physics_hz"] = rec.about["physics_hz"]
    ours = {
        "physics_hz": round(1 / host.timestep), "noslip": host.noslip_iterations,
        "impratio": host.impratio, "cone": int(host.cone),
    }  # fmt: skip
    lines.append(f"  physics, exam: {exam}")
    lines.append(
        f"  physics, practice: {ours}; drives: MuJoCo's position servo (exam: a motor on a circuit)"
    )
    note("\n".join(lines))

    # What it knows.
    known = parity.known()
    newest = rec.inputs[:, (FRAMES - 1) * parity.block : FRAMES * parity.block]
    scales = {"thing": 0.01, "mark": 0.01, "gyro": 0.1, "down": 0.02, "angles": 0.01,
              "speeds": 0.2 * HUMANOID["speed_scale"], "told": 0.002, "last": 0.01}  # fmt: skip
    lines = ["WHAT IT KNOWS (the practice's row at the recorded state, less the recorded row)",
             f"  {'input':8} {'mean':>9} {'mean |d|':>9} {'worst':>9}  worst at"]  # fmt: skip
    at = 0
    kept = ~known["ended"]
    for name, size, _ in e.sensed().parts:
        d = (known["rows"] - newest)[:, at : at + size]
        if name in ("told", "last"):
            # They hold what the decision before said: there is none before the first.
            d = d[1:]
        at += size
        mean, size_of = d.mean(0), d.abs().mean(0)
        worst = int(size_of.argmax())
        label = names[worst] if size == len(names) else ("ahead", "left", "up")[worst]
        lines.append(
            f"  {name:8} {float(mean[worst]):+9.4f} {float(size_of.mean()):9.4f} "
            f"{float(size_of[worst]):9.4f}  {label}"
        )
        fine = scales.get(name, 0.01)
        if name in ("thing", "mark"):
            where = "; ".join(
                f"{float(mean[i]):+.3f} m {way}" for i, way in enumerate(("ahead", "left", "up"))
            )
            report.find(
                float(size_of.max()) / (3 * fine),
                f"Where the exam's robot believes the {name} is differs from where it is by "
                f"{float(size_of.mean()):.3f} m on average over the try (practice less exam: "
                f"{where}).",
            )
        else:
            report.find(
                float(size_of[worst]) / (3 * fine),
                f"Input `{name}` differs by {float(size_of[worst]):.3g} on average at {label} "
                f"(mean {float(mean[worst]):+.3g}; fine is {fine:.3g}).",
            )
    note("\n".join(lines))

    lines = ["HOW OLD WHAT IT KNOWS IS (the lag at which the recorded state fits the inputs best)"]
    block = dict(
        zip([p[0] for p in e.sensed().parts], newest.split(e.sensed().sizes, 1), strict=True)
    )
    seen = {
        "angles": block["angles"] + rec.starts,
        "speeds": block["speeds"] / HUMANOID["speed_scale"],
    }
    for name, values in seen.items():
        best, error, unlagged = lag(rec, name, values)
        lines.append(
            f"  {name}: {1000 * best:+.0f} ms (error {error:.4f} there, {unlagged:.4f} with none)"
        )
        report.find(
            abs(best) / 0.012,
            f"The joints' {name} that the exam's network gets are {1000 * best:.0f} ms old; "
            "the practice gives it the newest.",
        )
    zero = (rec.measured("angles", lag(rec, "angles", seen["angles"])[0]) - seen["angles"]).mean(0)
    worst = int(zero.abs().argmax())
    lines.append(
        f"  largest steady offset of an angle: {float(zero[worst]):+.4f} rad at {names[worst]}"
    )
    report.find(
        float(zero[worst].abs()) / 0.01,
        f"The angle of {names[worst]} that the network gets is {float(zero[worst]):+.3f} rad off "
        "what its drive measures, all along.",
    )
    note("\n".join(lines))

    told = (known["told"] - rec.targets)[kept]
    worst = int(told.abs().amax(0).argmax())
    lines = [
        "WHAT THE JOINTS ARE TOLD (the practice's targets for the recorded actions, less theirs)",
        f"  worst: {float(told.abs().max()):.4f} rad at {names[worst]}; mean |d| "
        f"{float(told.abs().mean()):.5f}"
        f"; {int((~kept).sum())} of {len(kept)} moments skipped (the practice ended the try there)",
    ]
    for group, joints in parity.groups.items():
        lines.append(f"  {group}: worst {float(told[:, joints].abs().max()):.4f} rad")
    report.find(
        float(told.abs().max()) / 0.005,
        f"The practice turns the same actions into other joint targets: up to "
        f"{float(told.abs().max()):.3f} rad at {names[worst]}.",
    )
    note("\n".join(lines))

    lines = [
        "DEPTH PICTURES (recorded less the practice's at the recorded state; 1 is 0 m, 0 is far)"
    ]
    size = known["bare"].shape[1]
    recorded = rec.inputs[:, FRAMES * parity.block :].split(size, 1)
    halves = {"wide": slice(0, size // 2), "middle": slice(size // 2, size)}
    for which, pictures in (
        ("as practised (two tables)", "bare"),
        ("with all the exam's solids", "full"),
    ):
        for i in range(PICTURES):
            fits = []
            for back in range(min(AGO + 8, len(rec) - 1)):
                ours = known[pictures][: len(rec) - back] if back else known[pictures]
                fits.append(float((recorded[i][back:] - ours).abs().mean()))
            best = int(np.argmin(fits))
            parts = {
                n: float(
                    (recorded[i][best:] - known[pictures][: len(rec) - best])[:, s].abs().mean()
                )
                for n, s in halves.items()
            }
            lines.append(
                f"  picture {i + 1}, {which}: fits best {best} decisions back "
                f"({1000 * best / DECISION_HZ:.0f} ms); mean |d| wide {parts['wide']:.4f}, "
                f"middle {parts['middle']:.4f}"
            )
            if pictures == "full":
                usual = 2 / DECISION_HZ + i * AGO / DECISION_HZ
                report.find(
                    abs(best / DECISION_HZ - usual) / 0.05,
                    f"Depth picture {i + 1} in the exam is {1000 * best / DECISION_HZ:.0f} ms old; "
                    f"the practice shows one {1000 * usual:.0f} ms old (40 to 120 ms).",
                )
                report.find(
                    max(parts.values()) / 0.03,
                    f"Depth picture {i + 1} differs by {max(parts.values()):.3f} of its range even "
                    "with every solid of the exam in the practice's view: the cameras differ.",
                )
            elif i == 0:
                full_fit = float(
                    (recorded[i][best:] - known["full"][: len(rec) - best]).abs().mean()
                )
                report.find(
                    (fits[best] - full_fit) / 0.01,
                    f"The exam's camera sees {len(parity.others)} solids that the practice never "
                    f"shows: its newest depth picture differs by {fits[best]:.3f} of its span "
                    f"on average, {full_fit:.3f} with them.",
                )
    note("\n".join(lines))

    # How it moves.
    step = parity.one_step()
    lines = [
        "ONE STEP (from each recorded moment, one decision with the recorded targets)",
        f"  {'joint':38} {'practice less exam':>19} {'|error|':>8} {'moves':>7} {'by exam':>8}",
    ]
    sound = step["joints"].isfinite().all(1) & step["others"].isfinite().all(1)
    off, moved = step["joints"][sound], step["moved"][sound]
    bias, size_of, moves = off.mean(0), off.abs().mean(0), moved.abs().mean(0)
    # How far a joint goes in the practice for each radian that it goes in the exam.
    share = ((off + moved) * moved).sum(0) / moved.square().sum(0).clamp(min=1e-9)
    for j in size_of.argsort(descending=True)[:8].tolist():
        lines.append(
            f"  {names[j]:38} {float(bias[j]):+19.4f} {float(size_of[j]):8.4f} "
            f"{float(moves[j]):7.4f} {float(share[j]):8.2f}"
        )
    for group, joints in parity.groups.items():
        error, goes = float(size_of[joints].mean()), float(moves[joints].mean())
        lines.append(
            f"  {group}: mean |error| {error:.4f} rad a step, where the joints move {goes:.4f}"
        )
        j = joints[int(size_of[joints].argmax())]
        report.find(
            float(size_of[j]) / 0.01,
            f"One decision on, the {group} are {float(size_of[j]):.3f} rad from the exam at "
            f"{names[j]} (mean {float(bias[j]):+.3f}), which moves {float(moves[j]):.3f} a step "
            f"there and {float(share[j]):.2f} times as far in the practice: the drives differ.",
        )
    others = step["others"][sound]
    trunk, thing = others[:, :3].norm(dim=1), others[:, 3:6].norm(dim=1)
    shot = int((thing > 0.05).sum()) + int((~sound).sum())
    lines.append(
        f"  trunk: median {1000 * float(trunk.median()):.1f} mm, mean "
        f"{[round(1000 * v, 1) for v in others[:, :3].mean(0).tolist()]} mm (x, y, up)"
    )
    lines.append(
        f"  thing: median {1000 * float(thing.median()):.2f} mm; more than 50 mm away or the "
        f"simulation broken in {shot} of {len(sound)} moments"
    )
    report.find(
        float(trunk.median()) / 0.005,
        f"One decision on, the trunk is {1000 * float(trunk.median()):.0f} mm from the exam's.",
    )
    report.find(
        20 * shot / len(sound),
        f"From {shot} of the exam's {len(sound)} moments the practice shoots the thing more than "
        "5 cm away within one decision, or its simulation breaks: where the exam's hand has "
        "the thing between its pads, the practice's contacts do not hold it.",
    )
    assert float(others[:, 6:9].abs().max()) < 1e-4, "the practice does not take the recorded state"
    note("\n".join(lines))

    lines = [
        "OPEN LOOP (recorded targets alone; seconds until it has parted, and how far apart)",
        f"  {'':8}" + "".join(f"{name:>9}" for name in PASSES),
        "  parted when past" + "".join(f"{v:>7}" for v in PASSES.values()) + "  (rad; m)",
    ]
    whole_try = parity.open_loop(0, round(5 * DECISION_HZ))
    lines.append(
        "  from the start: parts after "
        + "".join(f"{first_past(whole_try[n], PASSES[n]):9.2f}" for n in PASSES)
    )
    for s in (1, 2, 5):
        ticks = round(s * DECISION_HZ)
        lines.append(
            f"  RMS over the first {s} s:     "
            + "".join(f"{rms(whole_try[n][:ticks]):9.3f}" for n in PASSES)
        )
    every = round(EVERY_S * DECISION_HZ)
    starts = list(range(0, len(rec) - every, every))
    runs = [parity.open_loop(first, every) for first in starts]
    if not runs:
        starts, runs = [0], [whole_try]
    parted = {n: np.array([first_past(run[n], PASSES[n]) for run in runs]) for n in PASSES}
    lines.append(
        f"  from each second ({len(runs)} starts; inf: not within it), median: "
        + "".join(f"{np.median(parted[n]):9.2f}" for n in PASSES)
    )
    first = min(PASSES, key=lambda n: float(np.median(parted[n])))
    report.find(
        0.5 / max(float(np.median(parted[first])), 1e-3),
        f"Given the same joint targets the practice parts from the exam first in the {first}: past "
        f"{PASSES[first]} after a median {float(np.median(parted[first])):.2f} s.",
    )
    for s in (0.2, 0.5, 1.0):
        at = round(s * DECISION_HZ) - 1
        ends = [
            (first, run) for first, run in zip(starts, runs, strict=True) if len(run["thing"]) > at
        ]
        ends = [(first, run) for first, run in ends if np.isfinite(run["joints"][at]).all()]
        if not ends:
            continue
        lines.append(
            f"  median after {s} s:           "
            + "".join(f"{np.median([run[n][at] for _, run in ends]):9.3f}" for n in PASSES)
        )
        off = np.median([run["joints"][at] for _, run in ends], 0)
        most = np.argsort(-np.abs(off))[:4]
        lines.append(
            "    joints, practice less exam: "
            + ", ".join(f"{names[j].removesuffix(' drive')} {off[j]:+.3f}" for j in most)
        )
        hands = np.median(
            [run["hands"][at] - known["hand_at"][first + at + 1].numpy() for first, run in ends], 0
        )
        lines.append(
            "    hands from the trunk, practice less exam (mm ahead, left, up): "
            + "; ".join(str([round(1000 * float(v)) for v in hand]) for hand in hands)
        )
        if s == 0.5:
            # Before the legs have parted: later the hands are elsewhere because the trunk is.
            j, far = int(most[0]), float(np.abs(hands).max())
            report.find(
                abs(off[j]) / 0.03,
                f"After 0.5 s of the same joint targets the practice's {names[j]} is "
                f"{off[j]:+.3f} rad from the exam's (median of {len(ends)} starts).",
            )
            worst = hands[int(np.abs(hands).max(1).argmax())]
            report.find(
                far / 0.01,
                "After 0.5 s of the same joint targets a hand is {:+.0f} mm ahead, {:+.0f} mm left "
                "and {:+.0f} mm up in the practice from where the exam has it, seen from the "
                "trunk.".format(*(1000 * worst)),
            )
    thrown = sum(bool(run["thing"].max() > 0.5) for run in runs)
    lines.append(
        f"  the thing ends more than 0.5 m from the exam's, or the simulation breaks, in {thrown} "
        f"of {len(runs)} starts"
    )
    report.find(
        10 * thrown / len(runs),
        f"In {thrown} of {len(runs)} replays of one second the practice throws the thing more than "
        "half a metre from where the exam has it, or its simulation breaks.",
    )
    note("\n".join(lines))

    # The stories.
    lines = ["STORIES", "  exam:"]
    times = rec.times
    tips = [k for k in range(len(rec)) if tilt_deg(rec.at(times[k])["thing"][3:7]) > TIPPED_DEG]
    told_story = [(float(when), str(what)) for when, what in rec.story]
    if tips:
        told_story.append((float(times[tips[0]]), "the thing tips over (from its recorded state)"))
    exam_story = sorted(told_story)
    for when, what in exam_story[:8]:
        k = int(np.argmin(np.abs(times - when)))
        hand = "hand {:+.3f} ahead, {:+.3f} left, {:+.3f} up of it".format(
            *known["hands"][k].tolist()
        )
        lines.append(
            f"    {when:6.2f} s  {what}"
            + (f"; {hand}" if "thing" in what or "grips" in what else "")
        )

    def first_time(tale: list[tuple[float, str]], word: str) -> float:
        return next((when for when, what in tale if what.startswith(word)), math.inf)

    words = ("touches the thing", "the thing tips over", "grips it", "lifts it", "placed it")
    lines.append(
        "    first " + ", ".join(f"`{w}` {first_time(exam_story, w):.2f} s" for w in words[:4])
    )
    placed = {}
    views = {
        False: "as it practised",
        True: f"its camera also sees the exam's {len(parity.others)} other solids",
    }
    for sees_all, view in views.items():
        if network is None:
            break
        lines.append(f"  practice, {network.name} from the same start, {view}:")
        stories = []
        for i in range(tries):
            torch.manual_seed(i)
            stories.append(parity.closed_loop(network, seconds, sees_all))
            told = stories[-1][:3] + stories[-1][3:][-1:]
            lines.append(
                f"    try {i + 1}: "
                + ("; ".join(f"{when:.2f} s {what}" for when, what in told) or "nothing happens")
            )
        for word in words:
            firsts = [first_time(story, word) for story in stories]
            ever = [t for t in firsts if math.isfinite(t)]
            lines.append(
                f"    `{word}`: in {len(ever)} of {tries}"
                + (f", first after a median {np.median(ever):.2f} s" if ever else "")
            )
        placed[sees_all] = sum(math.isfinite(first_time(story, "placed it")) for story in stories)
    if network and tries:
        report.find(
            10 * abs(placed[False] - placed[True]) / tries,
            f"Closed loop in the practice from the exam's start, the network places the thing in "
            f"{placed[False]} of {tries} tries as it practised, {placed[True]} of {tries} when "
            f"its camera also sees the exam's {len(parity.others)} other solids (shelves, walls): "
            "what the depth pictures show decides, not the physics.",
        )
    note("\n".join(lines))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dump", type=Path)
    parser.add_argument("--run", type=Path, required=True, help="has config.toml and robot.json")
    parser.add_argument("--config", type=Path, help="instead of the run's")
    parser.add_argument("--network", type=Path, help="for the closed loop")
    parser.add_argument("--seconds", type=float, default=20.0, help="of closed loop")
    parser.add_argument("--tries", type=int, default=5, help="closed loops, which differ by chance")
    parser.add_argument("--out", type=Path, help="the report, also printed")
    args = parser.parse_args()
    os.environ.setdefault("ROBOTS_PHYSICS", "mujoco")
    os.environ.setdefault("ROBOTS_SIM_DEVICE", "cpu")
    torch.manual_seed(0)
    rec = Recording(args.dump)
    config = tomllib.loads((args.config or args.run / "config.toml").read_text())
    parity = Parity(rec, config, json.loads((args.run / "robot.json").read_text()))
    about = ", ".join(f"{k} {v}" for k, v in rec.about.items())
    title = (
        f"PARITY of {args.dump.name} ({about}; {len(rec)} decisions, {rec.times[-1]:.1f} s) with "
        f"the practice of {args.config or args.run}"
    )
    text = compare(parity, args.network, args.seconds, args.tries).text(title)
    print(text)
    if args.out:
        args.out.write_text(text)


if __name__ == "__main__":
    main()
