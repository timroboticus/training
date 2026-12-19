"""Examines the humanoid's own networks in the simulator with its motors, battery and sensors, which
they were not trained in. Needs the humanoid's files (`python -m robots_gym.get humanoid`), and for
roaming the folder of the objects module in `$ROBOTS_OBJECTS`.

    humanoid getup [--robot ROBOT.ron] [--each 50]
    humanoid roam [--robot ROBOT.ron] [--rooms 50]
"""

import argparse
import warnings
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from robots_gym import HUMANOID, RobotVectorEnv, Signals, StepResult, Task, WorldConfig

Array = NDArray[np.float32]
HZ = 20
FIRST_SEED = 10_000
KINDS = ("back", "belly", "left side", "right side")
WALKING, FALLEN, GETTING_UP = range(3)


class Endless(Task):
    """Nothing ends it, and only the signals matter."""

    observation_size = 1

    def bind(self, config: object, num_envs: int) -> None:
        pass

    def reset(self, signals: Signals, mask: NDArray[np.bool_]) -> None:
        pass

    def observe(self, signals: Signals) -> Array:
        return np.zeros((len(signals["time_s"]), 1), np.float32)

    def step(self, signals: Signals, actions: Array) -> StepResult:
        never = np.zeros(len(actions), np.bool_)
        return StepResult(np.zeros(len(actions), np.float32), never, never, {})


class Robots:
    def __init__(self, world: WorldConfig, seeds: Iterable[int]) -> None:
        seeds = list(seeds)
        self.env = RobotVectorEnv(len(seeds), world, Endless())
        self.signals: Signals = self.env.reset(options={"episode_seeds": seeds})[1]["signals"]
        self.still = np.zeros(self.env.action_space.shape or (), np.float32)

    def step(self, actions: Array) -> Signals:
        self.signals = self.env.step(actions)[4]["signals"]
        return self.signals


def lies_on(accel_mps2: Array) -> NDArray[np.int64]:
    """Index into `KINDS` from the pull of gravity, or -1 in between."""
    right, _, behind = accel_mps2.T
    return np.select([behind < -6, behind > 6, right > 6, right < -6], [0, 1, 2, 3], -1)


def falls(robot: Path, each: int, at_most: int = 30_000) -> None:
    world = WorldConfig(
        robot=robot, control_hz=HZ, obstacles=0, arena_size_m=30.0, picture_px=None, fallen=True
    )
    found: list[list[int]] = [[] for _ in KINDS]
    seed, batch = FIRST_SEED, 512
    # It rarely ends up on its side, so this takes thousands of drops.
    while min(map(len, found)) < each and seed < FIRST_SEED + at_most:
        robots = Robots(world, range(seed, seed + batch))
        kind = np.full(batch, -1)
        waiting = np.ones(batch, np.bool_)
        for _ in range(5 * HZ):
            signals = robots.step(robots.still)
            starts = waiting & (signals["mode"][:, 0] == GETTING_UP)
            kind[starts] = lies_on(signals["accel_mps2"])[starts]
            waiting &= ~starts
            if not waiting.any():
                break
        for i, seeds in enumerate(found):
            seeds.extend((seed + np.flatnonzero(kind == i)).tolist())
        seed += batch

    chosen = [seeds[:each] for seeds in found]
    kind = np.repeat(np.arange(len(KINDS)), [len(seeds) for seeds in chosen])
    count = len(kind)
    robots = Robots(world, [s for seeds in chosen for s in seeds])
    began, took, stood_s = np.full(count, np.nan), np.full(count, np.nan), np.zeros(count)
    for step in range(17 * HZ):
        signals, now = robots.step(robots.still), step / HZ
        began[np.isnan(began) & (signals["mode"][:, 0] == GETTING_UP)] = now
        stands = (signals["true_up"][:, 0] > 0.9) & (signals["true_position"][:, 1] > 0.44)
        stood_s = np.where(stands, stood_s + 1 / HZ, 0.0)
        new = np.isnan(took) & (stood_s >= 3.0)
        took[new] = (now - 3.0 - began)[new]
    good = took <= 10.0
    print("Standing within 10 s, and still 3 s later:")
    for i, name in enumerate(KINDS):
        own = kind == i
        typical = (
            f", typically after {np.median(took[own & good]):.1f} s" if good[own].any() else ""
        )
        print(f"  from its {name:10} {good[own].sum():3} of {own.sum()}{typical}")
    print(f"  all {good.mean():18.0%}")


class TurnAway:
    """The simple rule to compare with: walk, and turn to the freer side while something is near."""

    def __call__(self, signals: Signals) -> Array:
        depth = np.nan_to_num(signals["depth_m"], nan=3.0).reshape(-1, 9, 16)
        # The lower rows see the floor.
        ahead = depth[:, :4]
        left, right = ahead[:, :, :8].mean((1, 2)), ahead[:, :, 8:].mean((1, 2))
        near = ahead[:, :, 4:12].min((1, 2)) < 1.0
        if not hasattr(self, "_side"):
            self._side = np.ones(len(near))
            self._was_near = np.zeros(len(near), np.bool_)
        # It keeps to one side until the way is free.
        fresh = near & ~self._was_near
        self._side[fresh] = np.where(right > left, 1.0, -1.0)[fresh]
        self._was_near = near
        action = np.zeros((len(near), 4), np.float32)
        action[:, 0] = np.where(near, 0.0, 0.8)
        action[:, 1] = np.where(near, self._side, 0.0)
        return action


def own_way(signals: Signals) -> Array:
    action = np.zeros((len(signals["mode"]), 4), np.float32)
    action[:, 3] = 1.0
    return action


def rooms(robot: Path, count: int, minutes: float = 2.0) -> None:
    world = WorldConfig(
        robot=robot,
        control_hz=HZ,
        furnished=True,
        room_size_m=(5.0, 7.0),
        robot_radius_m=0.3,
        picture_px=None,
    )
    pilots: dict[str, Callable[[Signals], Array]] = {"pilot": own_way, "rule": TurnAway()}
    print(f"{count} furnished rooms, {minutes:g} minutes each, on average per room:")
    for name, pilot in pilots.items():
        robots = Robots(world, range(FIRST_SEED, FIRST_SEED + count))
        signals = robots.signals
        fell, rose, touched = np.zeros((3, count))
        mode, touching = signals["mode"][:, 0], signals["touching_s"][:, 0]
        was_touching = np.zeros(count, np.bool_)
        for _ in range(int(60 * minutes * HZ)):
            signals = robots.step(pilot(signals))
            now, before = signals["mode"][:, 0], mode
            fell += (now != WALKING) & (before == WALKING)
            rose += (now == WALKING) & (before == GETTING_UP)
            mode = now
            touches = signals["touching_s"][:, 0] > touching
            touched += touches & ~was_touching
            was_touching, touching = touches, signals["touching_s"][:, 0]
        floor = signals["true_explored"][:, 0]
        print(
            f"  {name:6} visited {floor.mean():4.0%} of the floor it can get to"
            f" (worst room {floor.min():.0%}), touched something {touched.mean():.1f} times for"
            f" {touching.mean():.1f} s, fell {fell.sum():.0f} times in all"
            f" and got up {rose.sum():.0f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("exam", choices=["getup", "roam"])
    parser.add_argument("--robot", type=Path, default=HUMANOID)
    parser.add_argument("--each", type=int, default=50, help="falls onto each side")
    parser.add_argument("--rooms", type=int, default=50)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", module="robots_gym")
    if args.exam == "getup":
        falls(args.robot, args.each)
    else:
        rooms(args.robot, args.rooms)


if __name__ == "__main__":
    main()
