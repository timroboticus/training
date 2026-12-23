"""Draws what a trained network does in its practice, as strips of pictures, and prints what the
practice logs. It runs in plain MuJoCo on the processor, so it can run beside a training.

    python -m training.gpu.look runs/NAME --out pictures/ [--start KIND] [--robots 32]

Needs the `pictures` extra. A practice with several kinds of starts has `begin(kind)`.
"""

import argparse
import json
import os
import tomllib
from pathlib import Path
from typing import Any

# MuJoCo chooses how it draws when it is imported: without a window.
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="a run's folder, with config.toml and policy.bin")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", help="a kind of start, for a practice that has `begin`")
    parser.add_argument("--robots", type=int, default=32)
    parser.add_argument("--shown", type=int, default=2, help="robots that get a strip")
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--every", type=float, default=1.0, help="seconds between pictures")
    parser.add_argument("--level", type=float, help="difficulty, where the practice has levels")
    args = parser.parse_args()
    os.environ["ROBOTS_PHYSICS"], os.environ["ROBOTS_SIM_DEVICE"] = "mujoco", "cpu"
    from PIL import Image

    from training.gpu.train import make_env

    config = tomllib.loads((args.run / "config.toml").read_text())
    robot = json.loads((args.run / "robot.json").read_text())
    env = make_env(config, robot, num_envs=args.robots, spread=False)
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
