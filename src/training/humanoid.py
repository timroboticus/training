"""Examines the humanoid's own networks in the simulator with its motors, battery and sensors, which
they were not trained in. Needs the humanoid's files (`python -m robots_gym.get humanoid`), and for
roaming the folder of the objects module in `$ROBOTS_OBJECTS`.

    humanoid getup [--robot ROBOT.ron] [--each 50] [--where wall corner gap table steps] [--hands]
    humanoid reach [--robot ROBOT.ron] [--damage]
    humanoid carry [--robot ROBOT.ron] [--each 50]
    humanoid step [--robot ROBOT.ron] [--each 50]
    humanoid kneel [--robot ROBOT.ron] [--each 50] [--ahead -0.05 0.2] [--aside 0.15 0.3]
                   [--high 0.02 0.08] [--damage]
    humanoid stairs [--robot ROBOT.ron] [--each 50] [--steps 0.04 0.08 0.12 0.15 0.18]
    humanoid roam [--robot ROBOT.ron] [--rooms 50]
    humanoid walk [--robot ROBOT.ron] [--each 50] [--hands]
    humanoid course [--robot ROBOT.ron] [--rooms 50]
    humanoid agility [--robot ROBOT.ron] [--each 50] [--levels 0.5 1.0]

`--hands` gives the humanoid its grippers and knee pads, and says how much they were loaded.
`walk` also examines the Open Duck Mini: humanoid walk --robot open-duck-mini
`--run runs/x` also writes every robot's result to `runs/x/exams/<exam>.json` (`--name` to name it
otherwise), with the hashes of the robot's file and networks. The worlds are those of the test seeds
of `robots_gym.scenarios`.
"""

import argparse
import hashlib
import json
import warnings
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from robots_gym import (
    HUMANOID,
    NINJA_STATIONS,
    OPEN_DUCK_MINI,
    LaneRule,
    RobotVectorEnv,
    Signals,
    StepResult,
    Task,
    WorldConfig,
    full_speeds,
)
from robots_gym._sim import SimConfig
from robots_gym.config import bodies_folder
from robots_gym.reach import wrap
from robots_gym.scenarios import SCENARIOS, test_seeds

Array = NDArray[np.float32]
HZ = 20
FIRST_SEED = 10_000
"""Seeds the exams' own random choices, such as where things are put."""
KINDS = ("back", "belly", "left side", "right side")
WALKING, FALLEN, GETTING_UP, CLIMBING, KNEELING = range(5)


@dataclass(frozen=True)
class Record:
    """One robot's result in an exam: `pass`, `fail` or `fell`, when it passed, and a measure."""

    seed: int
    kind: str
    outcome: str
    time_s: float | None = None
    value: float | None = None


def outcome(passed: bool, fell: bool = False) -> str:
    return "fell" if fell else "pass" if passed else "fail"


def record(
    seed: int,
    kind: str,
    passed: bool | np.bool_,
    fell: bool | np.bool_ = False,
    **more: float | None,
) -> Record:
    clean = {
        k: None if v is None or not np.isfinite(v) else round(float(v), 3) for k, v in more.items()
    }
    return Record(int(seed), kind, outcome(bool(passed), bool(fell)), **clean)


def seeds(scenario: str, count: int) -> list[int]:
    return list(SCENARIOS[scenario].seeds(count))


def seed_stream(scenario: str) -> Iterator[int]:
    return test_seeds(SCENARIOS[scenario].base)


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
        self.seeds = list(seeds)
        self.env = RobotVectorEnv(len(self.seeds), world, Endless())
        options = {"episode_seeds": self.seeds}
        self.signals: Signals = self.env.reset(options=options)[1]["signals"]
        self.at = self.env.sim_config.action_at or {}
        """Of the humanoid with hands, where each part of its action begins."""
        self.still = np.zeros(self.env.action_space.shape or (), np.float32)
        self.load = np.zeros_like(self.signals["true_load"])
        self.hottest = self.signals["true_temperatures_c"].copy()
        self.fallen_damage = np.full_like(self.load, np.nan)
        """When it began to get up the first time."""

    def step(self, actions: Array) -> Signals:
        self.signals = self.env.step(actions)[4]["signals"]
        self.load = np.maximum(self.load, self.signals["true_load"])
        self.hottest = np.maximum(self.hottest, self.signals["true_temperatures_c"])
        first = (self.signals["mode"][:, 0] == GETTING_UP) & np.isnan(self.fallen_damage[:, 0])
        self.fallen_damage[first] = self.signals["true_damage"][first]
        return self.signals


def harm(robots: Robots, world: WorldConfig, which: tuple[str, ...] = ("hand", "knee")) -> None:
    """Of the parts and links whose names have one of `which`: the highest load, the median damage,
    and how many robots it broke in, in all and before they began to get up."""
    names = world.build().health_names
    damage = robots.signals["true_damage"]
    print("  load at most, median damage, broken in (of them before getting up):")
    for i, name in enumerate(names):
        if any(w in name for w in which) and robots.load[:, i].max() > 0:
            broken, before = (damage[:, i] >= 1).sum(), (robots.fallen_damage[:, i] >= 1).sum()
            print(
                f"    {name:34} {robots.load[:, i].max():8.0%} {np.median(damage[:, i]):8.1e}"
                f" {broken:4} ({before})"
            )


def humanoid(robot: Path, hands: bool, place: str = "open") -> WorldConfig:
    return WorldConfig(
        robot=robot,
        control_hz=HZ,
        obstacles=0,
        arena_size_m=30.0,
        picture_px=None,
        fallen=True,
        hands=hands,
        fallen_where=place,
    )


def lies_on(accel_mps2: Array) -> NDArray[np.int64]:
    """Index into `KINDS` from the pull of gravity, or -1 in between."""
    right, _, behind = accel_mps2.T
    return np.select([behind < -6, behind > 6, right > 6, right < -6], [0, 1, 2, 3], -1)


def falls(robot: Path, each: int, hands: bool, at_most: int = 30_000) -> list[Record]:
    world = humanoid(robot, hands)
    found: list[list[int]] = [[] for _ in KINDS]
    stream, batch, tried = seed_stream("humanoid-getup"), 512, 0
    # It rarely ends up on its side, so this takes thousands of drops.
    while min(map(len, found)) < each and tried < at_most:
        drops = list(islice(stream, batch))
        tried += batch
        robots = Robots(world, drops)
        kind = np.full(batch, -1)
        waiting = np.ones(batch, np.bool_)
        for _ in range(5 * HZ):
            signals = robots.step(robots.still)
            starts = waiting & (signals["mode"][:, 0] == GETTING_UP)
            kind[starts] = lies_on(signals["accel_mps2"])[starts]
            waiting &= ~starts
            if not waiting.any():
                break
        for i, chosen in enumerate(found):
            chosen.extend(drops[j] for j in np.flatnonzero(kind == i))

    chosen = [kinds[:each] for kinds in found]
    kind = np.repeat(np.arange(len(KINDS)), [len(kinds) for kinds in chosen])
    count = len(kind)
    robots = Robots(world, [s for kinds in chosen for s in kinds])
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
    if hands:
        harm(robots, world)
    return [
        record(s, KINDS[k], g, time_s=t)
        for s, k, g, t in zip(robots.seeds, kind, good, took, strict=True)
    ]


def stood_up(robots: Robots, limit_s: float = 10.0) -> Array:
    """When each robot first stood for 3 s, counted from when it began to get up. `nan` if never."""
    count = len(robots.still)
    began, took, stood_s = np.full(count, np.nan), np.full(count, np.nan), np.zeros(count)
    for step in range(int(limit_s + 7) * HZ):
        signals, now = robots.step(robots.still), step / HZ
        began[np.isnan(began) & (signals["mode"][:, 0] == GETTING_UP)] = now
        # Its feet may be on the step below.
        height = signals["true_position"][:, 1] - signals["true_ground_m"][:, 0]
        on_steps = signals["true_ground_m"][:, 0] > 0
        stands = (signals["true_up"][:, 0] > 0.9) & (height > np.where(on_steps, 0.32, 0.44))
        stood_s = np.where(stands, stood_s + 1 / HZ, 0.0)
        new = np.isnan(took) & (stood_s >= 3.0)
        took[new] = (now - 3.0 - began)[new]
    return took


def falls_between_things(robot: Path, places: list[str], each: int, hands: bool) -> list[Record]:
    print("Standing within 10 s, and still 3 s later, after falling:")
    records = []
    for place in places:
        world = humanoid(robot, hands, place)
        robots = Robots(world, seeds("humanoid-getup", 4 * each))
        lay = np.zeros(4 * each, np.bool_)
        for _ in range(5 * HZ):
            signals = robots.step(robots.still)
            height = signals["true_position"][:, 1] - signals["true_ground_m"][:, 0]
            lay |= (signals["mode"][:, 0] == GETTING_UP) & (height < 0.35)
        # Some end up on top of a thing, or never fall.
        lying = [robots.seeds[i] for i in np.flatnonzero(lay)][:each]
        robots = Robots(world, lying)
        took = stood_up(robots)
        good = took <= 10.0
        typical = f", typically after {np.median(took[good]):.1f} s" if good.any() else ""
        print(f"  {place:7} {good.sum():3} of {len(lying)}{typical}")
        if hands:
            harm(robots, world)
        records += [
            record(s, place, g, time_s=t) for s, g, t in zip(lying, good, took, strict=True)
        ]
    return records


PARALLEL = 0.53
"""A gripper's action that opens its pads parallel, 8.1 cm apart, as kneeling was practised."""


def kneel(
    robot: Path,
    each: int,
    ahead_m: tuple[float, float],
    aside_m: tuple[float, float],
    high_m: tuple[float, float],
    damage: bool,
    down_s: float = 6.0,
    up_s: float = 8.0,
) -> list[Record]:
    """Things on the floor beside it, as many to the left as to the right, placed from the trunk's
    origin: it kneels, holds the hand at the thing, closes the gripper and stands up again."""
    world = WorldConfig(
        robot=robot,
        control_hz=HZ,
        obstacles=0,
        arena_size_m=30.0,
        picture_px=None,
        hands=True,
        damage=damage,
    )
    count = 2 * each
    robots = Robots(world, seeds("humanoid-kneel", count))
    kneel_at = robots.at["kneel"]
    hands_at = slice(robots.at["hands"], robots.at["arms"])
    rng = np.random.default_rng(FIRST_SEED)
    signals = robots.signals
    for _ in range(HZ):
        signals = robots.step(robots.still)
    # Positions are x right, y up, z back; ahead is -z when the heading is 0.
    heading = signals["true_heading"][:, 0]
    ahead = np.stack([-np.sin(heading), -np.cos(heading)], 1)
    left_of = np.stack([-np.cos(heading), np.sin(heading)], 1)
    far, side = rng.uniform(*ahead_m, count), rng.uniform(*aside_m, count)
    side[1::2] *= -1
    at = signals["true_position"][:, [0, 2]] + ahead * far[:, None] + left_of * side[:, None]
    high = rng.uniform(*high_m, count)
    hand = np.where(side > 0, 0, 1)
    action = np.zeros_like(robots.still)
    action[:, hands_at] = PARALLEL
    near_s, reached, took = np.zeros(count), np.zeros(count, np.bool_), np.full(count, np.nan)
    fell, closest, lowest = np.zeros(count, np.bool_), np.full(count, np.inf), np.full(count, 9.0)
    stood_s, stood = np.zeros(count), np.zeros(count, np.bool_)
    for step in range(int((down_s + up_s) * HZ)):
        now, down = step / HZ, step < down_s * HZ
        position, heading = signals["true_position"], signals["true_heading"][:, 0]
        ahead = np.stack([-np.sin(heading), -np.cos(heading)], 1)
        left_of = np.stack([-np.cos(heading), np.sin(heading)], 1)
        off = at - position[:, [0, 2]]
        action[:, kneel_at] = 1.0 if down else 0.0
        action[:, kneel_at + 1] = (off * ahead).sum(1)
        action[:, kneel_at + 2] = (off * left_of).sum(1)
        action[:, kneel_at + 3] = high - position[:, 1]
        # The higher rule closes the gripper that is there.
        shut = reached[:, None] & (np.arange(2) == hand[:, None])
        action[:, hands_at] = np.where(shut, -1.0, PARALLEL)
        signals = robots.step(action)
        hands = signals["true_hands_m"].reshape(count, 2, 3)[np.arange(count), hand]
        thing = np.stack([at[:, 0], high, at[:, 1]], 1)
        distance = np.linalg.norm(hands - thing, axis=1)
        if down:
            closest = np.minimum(closest, distance)
            near_s = np.where(distance < 0.03, near_s + 1 / HZ, 0.0)
            new = ~reached & (near_s >= 0.5)
            took[new] = now
            reached |= new
        mode = signals["mode"][:, 0]
        lowest = np.minimum(lowest, signals["true_position"][:, 1])
        fell |= mode == FALLEN
        standing = (mode == WALKING) & (signals["true_up"][:, 0] > 0.9)
        stood_s = np.where(standing & (not down), stood_s + 1 / HZ, 0.0)
        stood |= stood_s >= 3.0
    print(f"Kneeling to things on the floor, {count} times:")
    typical = f", typically after {np.median(took[reached]):.1f} s" if reached.any() else ""
    print(f"  hand within 3 cm for 0.5 s  {reached.sum():3} of {count}{typical}")
    print(f"  nearest, median             {100 * np.median(closest):5.1f} cm")
    print(f"  trunk at its lowest, median {100 * np.median(lowest):5.1f} cm")
    print(f"  stood again for 3 s         {stood.sum():3} of {count}")
    print(f"  both, without falling       {(reached & stood & ~fell).sum():3} of {count}")
    print(f"  fell                        {fell.sum():3} of {count}")
    names = world.build().health_names
    motors = [i for i, n in enumerate(names) if n.endswith(" motor")]
    hottest = robots.hottest[:, motors].max(0)
    for i in np.argsort(hottest)[::-1][:3]:
        print(f"  hottest motor               {hottest[i]:5.1f} C  {names[motors[i]]}")
    harm(robots, world)
    return [
        record(
            robots.seeds[i],
            "left" if side[i] > 0 else "right",
            reached[i] & stood[i],
            fell[i],
            time_s=took[i],
            value=closest[i],
        )
        for i in range(count)
    ]


def feet(signals: Signals) -> tuple[Array, Array]:
    """The middle of the soles on the floor (x, z), and the way they face, as `true_heading`."""
    soles = signals["true_feet_m"].reshape(-1, 2, 3)[..., [0, 2]]
    across = soles[:, 0] - soles[:, 1]
    return soles.mean(1).astype(np.float32), np.arctan2(across[:, 1], -across[:, 0])


def steps(robot: Path, each: int, step_s: float = 4.0, settle_s: float = 2.0) -> list[Record]:
    """Standing still, the operator asks for the middle of the feet 5 to 20 cm away, turned
    or not, and tells it where that is every step; then it stands still again."""
    world = WorldConfig(
        robot=robot, control_hz=HZ, obstacles=0, arena_size_m=30.0, picture_px=None, hands=True
    )
    rng = np.random.default_rng(FIRST_SEED)
    far = rng.choice([0.05, 0.1, 0.15, 0.2], each)
    way = rng.uniform(-np.pi, np.pi, each)
    turn = rng.choice([0.0, 0.0, -0.3, 0.3], each)
    robots = Robots(world, seeds("humanoid-step", each))
    kneel_at, stand_at = robots.at["kneel"], robots.at["stand"]
    signals = robots.signals
    action = np.zeros_like(robots.still)
    for second in range(3 * HZ):
        # It settles after it is put down, then stands still.
        action[:, stand_at] = 0.25 if second >= HZ else 0.0
        signals = robots.step(action)
    middle, facing = feet(signals)
    heading = signals["true_heading"][:, 0]
    ahead = np.stack([-np.sin(heading), -np.cos(heading)], 1)
    left_of = np.stack([-np.cos(heading), np.sin(heading)], 1)
    ahead_m, left_m = far * np.cos(way), far * np.sin(way)
    goal = middle + ahead * ahead_m[:, None] + left_of * left_m[:, None]
    goal_facing = facing - turn
    fell, fell_stepping = np.zeros(each, np.bool_), np.zeros(each, np.bool_)
    for step in range(int((step_s + settle_s) * HZ)):
        stepping = step < step_s * HZ
        position, heading = signals["true_position"], signals["true_heading"][:, 0]
        ahead = np.stack([-np.sin(heading), -np.cos(heading)], 1)
        left_of = np.stack([-np.cos(heading), np.sin(heading)], 1)
        off = goal - position[:, [0, 2]]
        _, facing = feet(signals)
        action[:, kneel_at + 1] = (off * ahead).sum(1)
        action[:, kneel_at + 2] = (off * left_of).sum(1)
        action[:, kneel_at + 3] = -wrap(goal_facing - facing)
        action[:, stand_at + 1] = 1.0 if stepping else 0.0
        signals = robots.step(action)
        fell |= signals["mode"][:, 0] == FALLEN
        if stepping:
            fell_stepping |= fell
    middle, facing = feet(signals)
    miss = np.linalg.norm(middle - goal, axis=1)
    turned = np.abs(wrap(facing - goal_facing))
    print(f"Stepping {each} times, {step_s:g} s to step and {settle_s:g} s to stand still:")
    for d in (0.05, 0.1, 0.15, 0.2):
        which = (far == d) & ~fell
        print(
            f"  {100 * d:2.0f} cm: within 1 cm {(miss[which] < 0.01).sum():2},"
            f" within 2 cm {(miss[which] < 0.02).sum():2} of {(far == d).sum():2},"
            f" median {100 * np.median(miss[which]):.1f} cm, fell {(fell & (far == d)).sum()}"
        )
    turning = (turn != 0) & ~fell
    print(f"  turned 0.3 rad: off by {np.median(turned[turning]):.2f} rad (median)", end="")
    print(f", not turning: {np.median(turned[(turn == 0) & ~fell]):.2f} rad")
    print(f"  fell {fell.sum()} of {each}, {fell_stepping.sum()} of them while stepping")
    harm(robots, world)
    return [
        record(
            robots.seeds[i],
            f"{100 * far[i]:.0f} cm" + (" turning" if turn[i] else ""),
            miss[i] < 0.02,
            fell[i],
            value=miss[i],
        )
        for i in range(each)
    ]


HOLDING = SimConfig.CONTRACT["humanoid"]["holding"]
"""The arms holding things in front."""


def carry(robot: Path, each: int, walk_s: float = 10.0, stop_s: float = 5.0) -> list[Record]:
    """Walking ahead at 0.4 m/s and stopping, with the arms where an operator holds them."""
    elbows = list(HOLDING)
    elbows[3] = elbows[8] = 0.0
    poses: dict[str, list[float] | None] = {
        "as walking wants": None,
        "elbows at 45°": elbows,
        "held in front": HOLDING,
    }
    world = WorldConfig(
        robot=robot, control_hz=HZ, obstacles=0, arena_size_m=40.0, picture_px=None, hands=True
    )
    print(f"{walk_s:g} s ahead at 0.4 m/s, then {stop_s:g} s standing, {each} times each:")
    records = []
    for name, pose in poses.items():
        robots = Robots(world, seeds("humanoid-walk", each))
        signals, action = robots.signals, np.zeros_like(robots.still)
        start = signals["true_position"][:, [0, 2]]
        fell_walking, fell = np.zeros(each, np.bool_), np.zeros(each, np.bool_)
        for step in range(int((walk_s + stop_s) * HZ)):
            walking = step < walk_s * HZ
            action[:, 0] = 0.4 if walking else 0.0
            if pose is not None:
                action[:, 8] = 1.0
                action[:, 9:19] = pose
            signals = robots.step(action)
            down = signals["mode"][:, 0] == FALLEN
            fell |= down
            if walking:
                fell_walking |= down
        went = np.linalg.norm(signals["true_position"][:, [0, 2]] - start, axis=1)
        print(
            f"  {name:18} fell {fell_walking.sum():2} walking and {(fell & ~fell_walking).sum():2}"
            f" stopping, of {each}; went {np.median(went):.2f} m (median)"
        )
        records += [
            record(s, name, True, f, value=w)
            for s, f, w in zip(robots.seeds, fell, went, strict=True)
        ]
    return records


def reach(robot: Path, damage: bool, hold_s: float = 6.0) -> list[Record]:
    """Places ahead of it at heights of a table and a counter, to the left and the right: where its
    hand gets to standing upright, and leaning, bending and turning as well."""
    aheads, heights, side = (0.3, 0.4, 0.5, 0.6, 0.7), (0.45, 0.6, 0.75, 0.9), 0.15
    places = [(a, h, s) for a in aheads for h in heights for s in (side, -side)]
    world = WorldConfig(
        robot=robot,
        control_hz=HZ,
        obstacles=0,
        arena_size_m=30.0,
        picture_px=None,
        hands=True,
        damage=damage,
    )
    count = len(places)
    far, high, aside = (np.array(v) for v in zip(*places, strict=True))
    hand = np.where(aside > 0, 0, 1)
    print(f"Reaching to {count} places, {hold_s:.0f} s each, gripper pointing down:")
    print("  ahead of the trunk (m)      " + "".join(f"{a:6.1f}" for a in aheads))
    records = []
    for how, still in (("upright", 0.75), ("leaning", 1.0)):
        robots = Robots(world, seeds("humanoid-step", count))
        kneel_at, stand_at = robots.at["kneel"], robots.at["stand"]
        hands_at = slice(robots.at["hands"], robots.at["arms"])
        signals = robots.signals
        for _ in range(HZ):
            signals = robots.step(robots.still)
        heading = signals["true_heading"][:, 0]
        ahead = np.stack([-np.sin(heading), -np.cos(heading)], 1)
        left_of = np.stack([-np.cos(heading), np.sin(heading)], 1)
        start = signals["true_position"][:, [0, 2]]
        at = start + ahead * far[:, None] + left_of * aside[:, None]
        action = np.zeros_like(robots.still)
        action[:, hands_at] = PARALLEL
        action[:, stand_at] = still
        miss, fell = np.zeros(count), np.zeros(count, np.bool_)
        for step in range(int(hold_s * HZ)):
            position, heading = signals["true_position"], signals["true_heading"][:, 0]
            ahead = np.stack([-np.sin(heading), -np.cos(heading)], 1)
            left_of = np.stack([-np.cos(heading), np.sin(heading)], 1)
            off = at - position[:, [0, 2]]
            action[:, kneel_at + 1] = (off * ahead).sum(1)
            action[:, kneel_at + 2] = (off * left_of).sum(1)
            action[:, kneel_at + 3] = high - position[:, 1]
            signals = robots.step(action)
            fell |= signals["mode"][:, 0] == FALLEN
            if step == int(hold_s * HZ) - 1:
                hands = signals["true_hands_m"].reshape(count, 2, 3)[np.arange(count), hand]
                thing = np.stack([at[:, 0], high, at[:, 1]], 1)
                miss = np.linalg.norm(hands - thing, axis=1)
        moved = np.linalg.norm(signals["true_position"][:, [0, 2]] - start, axis=1)
        print(f"  {how}: cm from the hand to the place after {hold_s:.0f} s, left/right (X fell)")
        for h in heights:
            row = ""
            for a in aheads:
                which = (far == a) & (high == h)
                cells = [
                    "X" if f else f"{100 * m:.0f}"
                    for m, f in zip(miss[which], fell[which], strict=True)
                ]
                row += f"{'/'.join(cells):>6}"
            print(f"    at {h:.2f} m high" + " " * 12 + row)
        print(f"    within 2 cm {(miss < 0.02).sum()} of {count}, fell {fell.sum()}", end="")
        print(f", trunk moved at most {100 * moved.max():.0f} cm")
        harm(robots, world)
        records += [
            record(
                robots.seeds[i],
                f"{how} {far[i]:.1f} m ahead {high[i]:.2f} m high"
                f" {'left' if aside[i] > 0 else 'right'}",
                miss[i] < 0.02,
                fell[i],
                value=miss[i],
            )
            for i in range(count)
        ]
    return records


def stairs(robot: Path, steps_m: list[float], each: int) -> list[Record]:
    print("Up 4 steps, over the landing and down again, without falling:")
    records = []
    for rise in steps_m:
        world = WorldConfig(
            robot=robot,
            control_hz=HZ,
            obstacles=0,
            arena_size_m=14.0,
            picture_px=None,
            stairs_m=(rise, rise),
        )
        robots = Robots(world, seeds("humanoid-stairs", each))
        signals = robots.signals
        up, down, fell = np.zeros((3, each), np.bool_)
        took = np.full(each, np.nan)
        for step in range(60 * HZ):
            at, goal = signals["true_position"][:, [0, 2]], signals["goal"]
            off = goal - at
            wanted = np.arctan2(-off[:, 0], -off[:, 1])
            left = wrap(wanted - signals["true_heading"][:, 0])
            action = np.zeros_like(robots.still)
            action[:, 0] = np.where(down, 0.0, 0.8)
            action[:, 1] = np.where(down, 0.0, np.clip(-left, -0.5, 0.5))
            signals = robots.step(action)
            fell |= (signals["true_up"][:, 0] < 0.6) & ~down
            up |= ~fell & (signals["true_ground_m"][:, 0] > 3.5 * rise)
            new = up & ~fell & ~down & (np.linalg.norm(off, axis=1) < 0.4)
            took[new] = step / HZ
            down |= new
        typical = f", typically in {np.median(took[down]):.0f} s" if down.any() else ""
        print(
            f"  {100 * rise:4.0f} cm: up {up.sum():3} of {each}, down again {down.sum():3} of"
            f" {up.sum()}; {fell.sum()} fell{typical}"
        )
        records += [
            record(robots.seeds[i], f"{100 * rise:.0f} cm", down[i], fell[i], time_s=took[i])
            for i in range(each)
        ]
    return records


def agility(robot: Path, levels: list[float], each: int, whole: int) -> list[Record]:
    """Each station of the ninja course alone, then whole courses, steered along the lane by a rule
    that knows where the robot is. A fall ends it."""
    print("Over each station, and whole courses, without a fall:")
    records = []
    # A flight is shorter than a decision at the usual rate.
    hz = 3 * HZ
    for level in levels:
        for name in (*NINJA_STATIONS, "whole course"):
            alone = name != "whole course"
            world = WorldConfig(
                robot=robot,
                control_hz=hz,
                obstacles=0,
                arena_size_m=36.0,
                picture_px=None,
                ninja=(level, level),
                ninja_stations=(name,) if alone else None,
            )
            count = each if alone else whole
            robots = Robots(world, seeds("humanoid-ninja", count))
            rule, signals = LaneRule(full_speeds(robot)), robots.signals
            there, fell = np.zeros((2, count), np.bool_)
            took, fastest, flight = np.full(count, np.nan), np.zeros(count), np.zeros(count)
            fell_at = np.full(count, -1)
            was, along = signals["true_along_m"][:, 0].copy(), []
            for step in range((30 if alone else 120) * hz):
                signals = robots.step(rule(signals))
                live = ~there & ~fell
                now = signals["true_along_m"][:, 0].copy()
                along.append(now)
                # Over a second, so that a sway doesn't count.
                if len(along) > hz:
                    fastest = np.where(live, np.maximum(fastest, now - along[-1 - hz]), fastest)
                flight = np.where(
                    live & (now > was + 0.3),
                    np.maximum(flight, signals["true_airborne_s"][:, 0]),
                    flight,
                )
                down = live & (signals["true_up"][:, 0] < 0.6)
                fell_at[down] = signals["true_station"][down, 0]
                fell |= down
                new = live & ~down & (now >= signals["true_lane_m"][:, 0])
                took[new], there = (step + 1) / hz, there | new
                if (there | fell).all():
                    break
            line = (
                f"  {level:3.1f} {name:12} over {there.sum():3} of {count}, {fell.sum():2} fell,"
                f" fastest {np.median(fastest):.2f} m/s over a second,"
                f" longest in the air {np.median(flight):.2f} s (at most {flight.max():.2f})"
            )
            if there.any():
                line += f", {np.median(took[there]):.0f} s"
            if not alone and fell.any():
                where = np.bincount(fell_at[fell], minlength=len(NINJA_STATIONS))
                places = zip(NINJA_STATIONS, where, strict=True)
                line += "; fell at " + ", ".join(f"{n} {c}" for n, c in places if c)
            print(line, flush=True)
            records += [
                record(s, f"{name} {level}", t, f, time_s=a, value=v)
                for s, t, f, a, v in zip(robots.seeds, there, fell, took, fastest, strict=True)
            ]
    return records


class TurnAway:
    """The simple rule to compare with: walk, and turn to the freer side while something is near."""

    def __call__(self, signals: Signals) -> Array:
        depth = np.nan_to_num(signals["depth_m"], nan=3.0).reshape(-1, 18, 32)[:, ::2, ::2]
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
        action = np.zeros((len(near), 6), np.float32)
        action[:, 0] = np.where(near, 0.0, 0.4)
        action[:, 1] = np.where(near, self._side, 0.0)
        return action


def own_way(signals: Signals) -> Array:
    action = np.zeros((len(signals["mode"]), 6), np.float32)
    action[:, 3] = 1.0
    return action


def rooms(robot: Path, count: int, platform: bool, minutes: float = 2.0) -> list[Record]:
    world = WorldConfig(
        robot=robot,
        control_hz=HZ,
        furnished=True,
        room_size_m=(5.0, 7.0),
        robot_radius_m=0.3,
        picture_px=None,
        stairs_m=(0.05, 0.12) if platform else None,
    )
    pilots: dict[str, Callable[[Signals], Array]] = {"pilot": own_way, "rule": TurnAway()}
    print(f"{count} furnished rooms, {minutes:g} minutes each, on average per room:")
    records = []
    for name, pilot in pilots.items():
        robots = Robots(world, seeds("humanoid-rooms", count))
        signals = robots.signals
        fell, rose, touched = np.zeros((3, count))
        highest = np.zeros(count)
        mode, touching = signals["mode"][:, 0], signals["touching_s"][:, 0]
        was_touching = np.zeros(count, np.bool_)
        for _ in range(int(60 * minutes * HZ)):
            signals = robots.step(pilot(signals))
            now, before = signals["mode"][:, 0], mode
            fell += (now == FALLEN) & ((before == WALKING) | (before == CLIMBING))
            rose += (now == WALKING) & (before == GETTING_UP)
            mode = now
            highest = np.maximum(highest, signals["true_ground_m"][:, 0])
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
        if platform:
            # Four steps of at least 5 cm.
            print(f"         got onto the platform in {(highest >= 0.2).sum()} rooms")
        records += [
            record(s, name, not t, f > 0, value=v)
            for s, t, f, v in zip(robots.seeds, touched, fell, floor, strict=True)
        ]
    return records


def walks(robot: Path, each: int, hands: bool, seconds: float = 10.0) -> list[Record]:
    """How well it follows wishes: of the speed ahead, of turning right and of stepping right."""
    wishes = {
        "half ahead": (0.5, 0.0, 0.0),
        "ahead": (1.0, 0.0, 0.0),
        "back": (-0.5, 0.0, 0.0),
        "turn left on the spot": (0.0, -1.0, 0.0),
        "turn right on the spot": (0.0, 1.0, 0.0),
        "ahead in a curve": (1.0, 0.5, 0.0),
        "step left": (0.0, 0.0, -1.0),
        "step right": (0.0, 0.0, 1.0),
        "ahead, stop, turn, again": (1.0, 0.0, 0.0),
    }
    world = WorldConfig(
        robot=robot,
        control_hz=HZ,
        obstacles=0,
        arena_size_m=40.0,
        picture_px=None,
        hands=hands,
    )
    print(f"{seconds:g} s of each wish, {each} times; speeds after the first 2 s:")
    records = []
    for name, wish in wishes.items():
        robots = Robots(world, seeds("humanoid-walk", each))
        signals, action = robots.signals, np.zeros_like(robots.still)
        went, turned, fell = np.zeros((each, 2)), np.zeros(each), np.zeros(each, np.bool_)
        for step in range(int(seconds * HZ)):
            action[:, :3] = wish
            if "stop" in name:
                action[:, :3] = [(1, 0, 0), (0, 0, 0), (0, 1, 0)][step // HZ % 3]
            at, heading = signals["true_position"][:, [0, 2]], signals["true_heading"][:, 0]
            signals = robots.step(action)
            fell |= signals["true_up"][:, 0] < 0.6
            if step >= 2 * HZ:
                off = signals["true_position"][:, [0, 2]] - at
                sin, cos = np.sin(heading), np.cos(heading)
                went[:, 0] -= off[:, 0] * sin + off[:, 1] * cos
                went[:, 1] += off[:, 0] * cos - off[:, 1] * sin
                turn = signals["true_heading"][:, 0] - heading
                turned -= wrap(turn)
        left = ~fell
        ahead, right = went[left].mean(0) / (seconds - 2) if left.any() else (np.nan, np.nan)
        turn = turned[left].mean() / (seconds - 2) if left.any() else np.nan
        print(
            f"  {name:25} ahead {ahead:+.2f} m/s, right {right:+.2f} m/s, turns right"
            f" {turn:+.2f} rad/s, fell {fell.sum():2} of {each}"
        )
        records += [record(s, name, True, f) for s, f in zip(robots.seeds, fell, strict=True)]
    return records


class Seek:
    """The simple rule to compare with: looks around for the post, then walks at it, and turns to
    the freer side while something is near."""

    def __init__(self) -> None:
        self._away = TurnAway()
        self._step = 0

    def __call__(self, signals: Signals) -> Array:
        self._step += 1
        right, _, ago_s = signals["tag"].T
        known = np.isfinite(right) & (np.nan_to_num(ago_s, nan=99.0) < 10)
        action = self._away(signals)
        near = action[:, 0] == 0
        # A look from one side to the other takes 4 s.
        sweep = np.sin(2 * np.pi * self._step / HZ / 4)
        action[:, 4] = np.where(known, np.clip(right / 1.57, -1, 1), sweep)
        # What is near only counts where it goes.
        near &= np.abs(np.nan_to_num(signals["joint_angles_rad"][:, -2])) < 0.4
        action[:, 5] = 0.3
        towards = np.clip(np.nan_to_num(right), -1, 1)
        action[:, 0] = np.where(near | ~known, 0.0, 0.8)
        action[:, 1] = np.where(near, action[:, 1], np.where(known, towards, 0.5))
        return action


def to_post(signals: Signals) -> Array:
    return -own_way(signals)


THERE_M = 0.6


def course(robot: Path, count: int, limit_s: float = 60.0) -> list[Record]:
    pilots: dict[str, Callable[[], Callable[[Signals], Array]]] = {
        "pilot": lambda: to_post,
        "rule": Seek,
    }
    print(f"To the post within {limit_s:g} s, {count} times each, clean if it touches nothing:")
    records = []
    for place in ("slalom", "furnished"):
        world = WorldConfig(
            robot=robot,
            control_hz=HZ,
            course=True,
            arena_size_m=10.0,
            furnished=place == "furnished",
            room_size_m=(5.0, 7.0),
            robot_radius_m=0.3,
            picture_px=None,
        )
        for name, pilot in pilots.items():
            robots, steer = Robots(world, seeds("humanoid-course", count)), pilot()
            signals = robots.signals
            took, fell = np.full(count, np.nan), np.zeros(count, np.bool_)
            touched, seen = np.zeros(count, np.bool_), np.zeros(count)
            for step in range(int(limit_s * HZ)):
                signals = robots.step(steer(signals))
                going = np.isnan(took)
                fell |= going & (signals["mode"][:, 0] == FALLEN)
                touched |= going & (signals["touching_s"][:, 0] > 0)
                seen += going & (np.nan_to_num(signals["tag"][:, 2], nan=99.0) < 0.5)
                took[going & (signals["true_distance_m"][:, 0] < THERE_M)] = (step + 1) / HZ
                if not going.any():
                    break
            there = np.isfinite(took)
            clean = there & ~fell & ~touched
            lasted = np.where(there, took, limit_s)
            pace = took[clean] / signals["true_way_m"][clean, 0]
            typical = f", {np.median(pace):.1f} s per metre of the way" if clean.any() else ""
            print(
                f"  {place:9} {name:5} clean {clean.sum():2} of {count}{typical}; got there"
                f" {there.sum()}, fell {fell.sum()}, touched {touched.sum()};"
                f" saw the post {(seen / HZ / lasted).mean():.0%} of the time"
            )
            records += [
                record(robots.seeds[i], f"{place} {name}", clean[i], fell[i], time_s=took[i])
                for i in range(count)
            ]
    return records


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def networks(robot: Path) -> dict[str, str]:
    """The hash of every network beside the robot's file and in its downloaded body."""
    folders = [robot.with_suffix(""), bodies_folder() / robot.stem]
    return {str(p): sha256(p) for f in folders if f.is_dir() for p in sorted(f.glob("*.bin"))}


def write(run: Path, name: str, args: dict, records: list[Record]) -> Path:
    robot = Path(args["robot"])
    path = run / "exams" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    found = {
        "exam": args["exam"],
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in args.items()},
        "robot": {"path": str(robot), "sha256": sha256(robot)},
        "networks": networks(robot),
        "records": [asdict(r) for r in records],
    }
    path.write_text(json.dumps(found, indent=1) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "exam",
        choices=[
            "getup",
            "kneel",
            "reach",
            "carry",
            "step",
            "stairs",
            "roam",
            "walk",
            "course",
            "agility",
        ],
    )
    parser.add_argument("--robot", type=Path, default=HUMANOID)
    parser.add_argument("--each", type=int, default=50, help="falls or flights of each kind")
    parser.add_argument("--where", nargs="+", metavar="PLACE", help="fall between things instead")
    parser.add_argument("--steps", nargs="+", type=float, default=[0.04, 0.08, 0.12, 0.15, 0.18])
    parser.add_argument("--rooms", type=int, default=50)
    parser.add_argument("--levels", nargs="+", type=float, default=[0.5], help="agility, 0 to 1")
    parser.add_argument("--platform", action="store_true", help="steps and a platform in each room")
    parser.add_argument("--hands", action="store_true", help="with grippers and knee pads")
    parser.add_argument("--ahead", nargs=2, type=float, default=(-0.05, 0.2), metavar="M")
    parser.add_argument("--aside", nargs=2, type=float, default=(0.15, 0.3), metavar="M")
    parser.add_argument("--high", nargs=2, type=float, default=(0.02, 0.08), metavar="M")
    parser.add_argument("--damage", action="store_true", help="damage changes what it does")
    parser.add_argument("--run", type=Path, help="writes the records to RUN/exams/NAME.json")
    parser.add_argument("--name", help="of the file of records, by default the exam's")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", module="robots_gym")
    if str(args.robot) == OPEN_DUCK_MINI.stem:
        args.robot = OPEN_DUCK_MINI
    records = examine(args)
    if args.run:
        settings = {k: v for k, v in vars(args).items() if k not in ("run", "name")}
        print(f"Wrote {write(args.run, args.name or args.exam, settings, records)}")


def examine(args: argparse.Namespace) -> list[Record]:
    if args.exam == "walk":
        return walks(args.robot, args.each, args.hands)
    if args.exam == "agility":
        return agility(args.robot, args.levels, args.each, min(args.each, 20))
    if args.exam == "course":
        return course(args.robot, args.rooms)
    if args.exam == "kneel":
        return kneel(args.robot, args.each, args.ahead, args.aside, args.high, args.damage)
    if args.exam == "reach":
        return reach(args.robot, args.damage)
    if args.exam == "carry":
        return carry(args.robot, args.each)
    if args.exam == "step":
        return steps(args.robot, args.each)
    if args.exam == "stairs":
        return stairs(args.robot, args.steps, args.each)
    if args.where:
        return falls_between_things(args.robot, args.where, args.each, args.hands)
    if args.exam == "getup":
        return falls(args.robot, args.each, args.hands)
    return rooms(args.robot, args.rooms, args.platform)


if __name__ == "__main__":
    main()
