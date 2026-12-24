"""Draws what a trained network does in its practice, as strips of pictures, and prints what the
practice logs. It runs in plain MuJoCo on the processor, so it can run beside a training.

    python -m training.gpu.look runs/NAME --out pictures/ [--start KIND] [--robots 32]
    python -m training.gpu.look runs/NAME --live [--start KIND] [--follow 'runs/NAME-*']

`--live` opens a window instead, and reads the network again whenever the training writes it.

Needs the `pictures` extra. A practice with several kinds of starts has `begin(kind)`.
"""

import argparse
import json
import os
import struct
import sys
import time
import tomllib
from pathlib import Path
from typing import Any

# MuJoCo chooses how it draws when it is imported: without a window.
if "--live" not in sys.argv:
    os.environ["MUJOCO_GL"] = os.environ.get("MUJOCO_GL") or "egl"

import mujoco as mj  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from training.gpu.robots import DECISION_HZ, Network  # noqa: E402


def strip(shots: list[np.ndarray], across: int = 8) -> np.ndarray:
    rows = [np.concatenate(shots[i : i + across], 1) for i in range(0, len(shots), across)]
    width = rows[0].shape[1]
    rows = [np.pad(row, ((0, 0), (0, width - row.shape[1]), (0, 0))) for row in rows]
    return np.concatenate(rows, 0)


class Camera:
    """Pictures of one robot of a practice, with everything of its own world."""

    def __init__(self, env: Any, size: tuple[int, int] = (360, 480), far_m: float = 2.2) -> None:
        self.body = env.robots if hasattr(env, "robots") else env.arms
        self.far_m = far_m
        self._renderers: dict[int, mj.Renderer] = {}
        self.size = size

    def shot(self, robot: int) -> np.ndarray:
        physics = self.body.physics
        physics.forward()
        model = physics.model(robot)
        if robot not in self._renderers:
            model.vis.headlight.ambient[:] = 0.5
            model.vis.headlight.diffuse[:] = 0.8
            # What stands around in one colour, and loose things in another.
            for geom in range(model.ngeom):
                root = model.body_rootid[model.geom_bodyid[geom]]
                if root == 0 and model.geom_type[geom] != mj.mjtGeom.mjGEOM_PLANE:
                    model.geom_rgba[geom] = [0.75, 0.6, 0.4, 1]
                elif root > 1:
                    model.geom_rgba[geom] = [0.9, 0.15, 0.1, 1]
            self._renderers[robot] = mj.Renderer(model, *self.size)
        data = mj.MjData(model)
        data.qpos[:] = self.body.qpos[robot].numpy()
        mj.mj_forward(model, data)
        view = mj.MjvCamera()
        view.lookat[:] = [*data.qpos[:2], 0.5]
        # From its right side, a little from the front.
        w, _, _, z = data.qpos[3:7]
        heading = np.degrees(2 * np.arctan2(z, w))
        view.distance, view.elevation, view.azimuth = self.far_m, -12, heading + 155
        self._renderers[robot].update_scene(data, view)
        return self._renderers[robot].render()


def motors(scene: Any, model: mj.MjModel, data: mj.MjData, forces: np.ndarray) -> None:
    """Draws each motor's limb in the colour of how hard it pushes: green for nothing, through
    yellow, to red for the most that the motor may."""
    scene.ngeom = 0
    most = np.abs(model.actuator_forcerange).max(1)
    for i in range(min(model.nu, scene.maxgeom)):
        joint = model.actuator_trnid[i, 0]
        share = float(min(abs(forces[i]) / most[i], 1.0)) if most[i] else 0.0
        colour = np.array([min(2 * share, 1), min(2 - 2 * share, 1), 0.1, 1], np.float32)
        geom = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(
            geom, mj.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), colour
        )
        to = data.xipos[model.jnt_bodyid[joint]]
        mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_CAPSULE, 0.012, data.xanchor[joint], to)
        geom = scene.geoms[scene.ngeom + 1]
        mj.mjv_initGeom(
            geom, mj.mjtGeom.mjGEOM_SPHERE, np.full(3, 0.022), data.xanchor[joint],
            np.eye(3).flatten(), colour,
        )  # fmt: skip
        scene.ngeom += 2


def live(env: Any, run: Path, start: str | None, follow: str | None, level: float | None) -> None:
    """One robot in a window, try after try, each kind of start in turn. With `follow` it shows
    the network of whichever run of that pattern was written last, so it outlives a run. The
    comma and full stop keys make the next tries easier and harder, and N takes the next kind
    of start."""
    import mujoco.viewer

    def newest() -> Path:
        files = list(Path().glob(f"{follow}/policy.bin")) if follow else []
        return max(files, key=lambda f: f.stat().st_mtime, default=run / "policy.bin")

    file = newest()
    every = list(getattr(env, "starts", [None]))
    kinds = [start] if start else every
    levels = hasattr(env, "level")
    hard = [level or 0.0]
    body = env.robots if hasattr(env, "robots") else env.arms
    model = body.physics.model(0)
    data = mj.MjData(model)
    read, tries, label = 0.0, 0, ""
    network = None
    shows = [True]

    def pressed(key: int) -> None:
        if key == ord("K"):
            shows[0] = not shows[0]
        elif key in (ord(","), ord(".")) and levels:
            hard[0] = min(1.0, max(0.0, hard[0] + (0.25 if key == ord(".") else -0.25)))
        elif key == ord("N") and every[0]:
            kinds[:] = [every[(every.index(kinds[0]) + 1) % len(every)]]

    with mujoco.viewer.launch_passive(
        model, data, show_left_ui=False, show_right_ui=False, key_callback=pressed
    ) as w:
        w.cam.distance, w.cam.elevation = 2.4, -15
        obs = env.get_observations()
        while w.is_running():
            began = time.monotonic()
            file = newest()
            if file.exists() and file.stat().st_mtime != read:
                try:
                    network, read = Network(file, env.device), file.stat().st_mtime
                    saved = time.strftime("%H:%M:%S", time.localtime(read))
                    print(f"read {file}, written {saved}", flush=True)
                    label = f"{file.parent.name}, saved {saved}"
                except (ValueError, struct.error) as error:
                    print(f"kept the network before: {error}")
            if network is None:
                w.sync()
                time.sleep(1)
                continue
            with torch.no_grad():
                obs, _, done, extras = env.step(network(obs["policy"]))
            if done[0]:
                how = "in time or placed" if extras["time_outs"][0] else "fell or dropped"
                tries += 1
                kind = kinds[tries % len(kinds)]
                print(f"try {tries} ended: {how}; next start: {kind or 'as practised'}", flush=True)
                if levels:
                    env.level.values.fill_(hard[0])
                if kind:
                    env.begin(kind)
                    obs = env.get_observations()
            body.physics.forward()
            data.qpos[:] = body.qpos[0].numpy()
            mj.mj_forward(body.physics.model(0), data)
            w.cam.lookat[:] = [*data.qpos[:2], 0.5]
            with w.lock():
                # Seen through the body, as the skeleton of the A key is.
                w.opt.flags[mj.mjtVisFlag.mjVIS_TRANSPARENT] = shows[0]
                if shows[0]:
                    forces = body.physics.state("actuator_force")[0].numpy()
                    motors(w.user_scn, model, data, forces)
                else:
                    w.user_scn.ngeom = 0
            shown = (mj.mjtFontScale.mjFONTSCALE_150, mj.mjtGridPos.mjGRID_TOPLEFT)
            below = f"start: {kinds[tries % len(kinds)] or 'as practised'} (N: the next kind)"
            if levels:
                below += f"\nlevel of the next try: {hard[0]:.2f} (comma lower, full stop higher)"
            if shows[0]:
                below += "\nmotors: green idle, red at their most (K hides)"
            w.set_texts((*shown, label, below))
            w.sync()
            time.sleep(max(0.0, 1 / DECISION_HZ - (time.monotonic() - began)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="a run's folder, with config.toml and policy.bin")
    parser.add_argument("--out", type=Path, help="a folder for the strips")
    parser.add_argument("--live", action="store_true", help="a window that follows the training")
    parser.add_argument("--follow", help="with --live: runs to follow, such as 'runs/whole-*'")
    parser.add_argument("--start", help="a kind of start, for a practice that has `begin`")
    parser.add_argument("--robots", type=int, default=32)
    parser.add_argument("--shown", type=int, default=2, help="robots that get a strip")
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--every", type=float, default=1.0, help="seconds between pictures")
    parser.add_argument("--level", type=float, help="difficulty, where the practice has levels")
    parser.add_argument("--helped", action="store_true", help="with the practice's help")
    args = parser.parse_args()
    os.environ["ROBOTS_PHYSICS"], os.environ["ROBOTS_SIM_DEVICE"] = "mujoco", "cpu"
    from PIL import Image

    from training.gpu.train import make_env

    config = tomllib.loads((args.run / "config.toml").read_text())
    robot = json.loads((args.run / "robot.json").read_text())
    if args.live == bool(args.out):
        parser.error("either --out FOLDER or --live")
    env = make_env(config, robot, num_envs=2 if args.live else args.robots, spread=False)
    # Help that a practice gives while it trains is off: this shows the network alone.
    if hasattr(env, "led"):
        env.led = 1.0 if args.helped else 0.0
        env._led.fill_(args.helped)
    if args.live:
        return live(env, args.run, args.start, args.follow, args.level)
    network = Network(args.run / "policy.bin", env.device)
    if args.level is not None:
        env.level.values.fill_(args.level)
    if args.start:
        env.begin(args.start)
    camera = Camera(env)
    obs = env.get_observations()
    shots: list[list[np.ndarray]] = [[] for _ in range(args.shown)]
    going = [True] * args.shown
    sums: dict[str, float] = {}
    ended = by_time = steps = 0
    for step in range(round(args.seconds * DECISION_HZ)):
        if step % round(args.every * DECISION_HZ) == 0:
            for i in range(args.shown):
                if going[i]:
                    shots[i].append(camera.shot(i))
        with torch.no_grad():
            obs, _, done, extras = env.step(network(obs["policy"]))
        for i in range(args.shown):
            going[i] &= not bool(done[i])
        ended, by_time = ended + int(done.sum()), by_time + int(extras["time_outs"].sum())
        steps += 1
        for name, value in extras["log"].items():
            sums[name] = sums.get(name, 0.0) + float(value)
    args.out.mkdir(parents=True, exist_ok=True)
    name = args.start or "start"
    for i, pictures in enumerate(shots):
        Image.fromarray(strip(pictures)).save(args.out / f"{name}-{i}.png")
    print(
        f"{args.robots} robots, {steps / DECISION_HZ:.0f} s: {ended} tries ended, {by_time} in time"
    )
    for key, total in sums.items():
        print(f"{key.lstrip('/'):<28} {total / steps:8.4f}")


if __name__ == "__main__":
    main()
