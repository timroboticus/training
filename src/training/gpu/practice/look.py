"""How human a network's walk looks on level ground, in numbers and in pictures.

    python -m training.gpu.practice.look NETWORK.bin --robot ROBOT.json --config CONFIG.toml \\
        [--pictures DIR]

The network is a teacher of the config's practice (`policy.bin` of its run) or a student with the
robot's own senses (`copy_stairs.py`). Robots walk straight at each of `SPEEDS`; strides are cut at
each foot's own landings and compared with `gait.py` at the speed asked for.
"""

import argparse
import json
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import torch

from training.gpu.copy_stairs import Senses
from training.gpu.practice import gait
from training.gpu.practice.human import DOWN_M, MID_M, Feet
from training.gpu.robots import DECISION_HZ, Network, rotation
from training.gpu.stairs import MOST
from training.gpu.train import make_env

SPEEDS = (0.4, 0.7, 1.0, 1.4, 1.6)
SECONDS, SKIPPED_S = 14.0, 3.0
EACH = 24


def walk(env: Any, network: Network, speeds: torch.Tensor, shots: int) -> dict[str, torch.Tensor]:
    """Everything measured at each step (steps × robots × ...), and `shots` states of each of the
    first robots at a speed, a stride long."""
    r, n = env.robots, env.num_envs
    g, feet = gait.of(r), Feet(r)
    wish = torch.stack([speeds, torch.zeros_like(speeds), torch.zeros_like(speeds)], 1)
    env._wishes = lambda: wish
    env._restart(torch.ones(n, dtype=torch.bool, device=env.device))
    r.forward()
    obs = env.get_observations()
    inputs = network.layers[0][0].shape[1]
    # A student sees pictures: far more than any teacher gets.
    senses = Senses(env) if inputs > obs["policy"].shape[1] else None
    rows: dict[str, list[torch.Tensor]] = {}
    fell = torch.zeros(n, dtype=torch.bool, device=env.device)
    with torch.no_grad():
        for _ in range(int(SECONDS * DECISION_HZ)):
            if senses:
                whole = network(senses.all()).clamp(-MOST, MOST)
            else:
                whole = env.total(network(obs["policy"][:, :inputs]))
            obs, _, done, _ = env.act(whole, torch.zeros_like(whole))
            if senses:
                senses.look(done)
            fell |= env.fell
            clear, toes_up, ahead = feet.soles(lambda points: torch.zeros_like(points[..., 0]))
            forward = torch.nn.functional.normalize(rotation(r.qpos[:, 3:7])[:, :2, 1], dim=1)
            now = {
                "legs": g.leg_sign * (r.angles[:, g.leg_q] - g.leg_zero),
                "shoulder": (g.arm_sign * r.angles[:, g.arm_q])[..., 0],
                "elbow": (g.arm_sign * r.angles[:, g.arm_q])[..., 1],
                "clear": clear,
                "toes_up": toes_up,
                "ahead": ahead,
                "speed": (r.qvel[:, :2] * forward).sum(1),
                "watts": (r.torques * r.speeds).clamp(min=0).sum(1),
                "up": r.up[:, 2],
                "ankle": (r.torques / r.limits)[:, g.leg_q[:, 2]].abs(),
                "fell": fell.clone(),
                "qpos": r.qpos.clone(),
            }
            for name, value in now.items():
                rows.setdefault(name, []).append(value.cpu())
    return {name: torch.stack(values) for name, values in rows.items()} | {"leg_m": g.leg_m}


def strides(landings: np.ndarray, values: np.ndarray) -> np.ndarray:
    """`values` (steps × ...) from each landing to the next, at `gait.POINTS` places."""
    found = []
    for a, b in zip(landings[:-1], landings[1:], strict=True):
        if not 8 <= b - a <= 60:
            continue
        at = np.linspace(a, b, gait.POINTS)
        low = np.floor(at).astype(int).clip(max=len(values) - 2)
        part = (at - low).reshape(-1, *[1] * (values.ndim - 1))
        found.append(values[low] * (1 - part) + values[low + 1] * part)
    return np.array(found)


def measured(seen: dict[str, Any], who: np.ndarray, mps: float, mass_kg: float) -> dict[str, Any]:
    """The measures of the robots `who`, which were asked for `mps`."""
    skip = int(SKIPPED_S * DECISION_HZ)
    stood = who & ~seen["fell"][-1].numpy()
    out: dict[str, Any] = {
        "asked m/s": mps,
        "fell": int((who & ~stood).sum()),
        "of": int(who.sum()),
    }
    if not stood.any():
        return out
    get = {k: v[skip:, stood].numpy() for k, v in seen.items() if k not in ("leg_m", "qpos")}
    down = get["clear"] < DOWN_M
    g = gait.Gait.__new__(gait.Gait)
    g.leg_m = seen["leg_m"]
    g.tables = torch.tensor(np.radians([[t[b] for b in gait.BENDS] for t in (gait.WALK, gait.RUN)]))
    g.tables = g.tables.float()
    g.shift = torch.zeros(1)
    phase = torch.linspace(0, 1, gait.POINTS)
    wanted = g.human(phase, torch.full_like(phase, mps))[:, 0].numpy()

    curves, times, lengths, heel, first, knees = [], [[], []], [[], []], 0, 0, []
    for robot in range(down.shape[1]):
        for leg in range(down.shape[2]):
            d = down[:, robot, leg]
            # Down after at least two steps in the air.
            lands = np.flatnonzero(d[2:] & ~d[1:-1] & ~d[:-2]) + 2
            cut = strides(lands, get["legs"][:, robot, leg])
            if len(cut):
                curves.append(cut)
            times[leg] += list(np.diff(lands) / DECISION_HZ)
            reach = get["ahead"][lands, robot, leg] - get["ahead"][lands, robot, 1 - leg]
            lengths[leg] += list(reach)
            heel += int((get["toes_up"][lands, robot, leg] > 0.005).sum())
            first += len(lands)
            knees += list(get["legs"][lands, robot, leg, 1])
    speed = float(get["speed"].mean())
    out["goes m/s"] = round(speed, 2)
    if curves:
        mean = np.concatenate(curves).mean(0)
        off = np.degrees(np.sqrt(((mean - wanted) ** 2).mean(0)))
        out["off the curves deg (hip, knee, ankle)"] = [round(float(v), 1) for v in off]
        out["swing deg (hip, knee, ankle)"] = [
            round(float(v), 0) for v in np.degrees(mean.max(0) - mean.min(0))
        ]
        out["a human's swing deg"] = [
            round(float(v), 0) for v in np.degrees(wanted.max(0) - wanted.min(0))
        ]
        out["curve"] = np.degrees(mean).round(0).T.tolist()
    carries = down & (np.abs(get["ahead"]) < MID_M)
    out["knee under the trunk deg"] = round(
        float(np.degrees(get["legs"][..., 1][carries].mean())), 1
    )
    out["heel first"] = round(heel / max(first, 1), 2)
    if knees:
        out["knee at landing deg"] = round(float(np.degrees(np.mean(knees))), 1)
    swings = []
    for arm in range(get["shoulder"].shape[2]):
        a, b = get["shoulder"][:, :, arm], get["legs"][:, :, 1 - arm, 0]
        a, b = a - a.mean(0), b - b.mean(0)
        swings.append((a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0)).clip(1e-9))
    out["arm with the other leg"] = round(float(np.mean(swings)), 2)
    out["arm swing deg"] = round(float(np.degrees(np.ptp(get["shoulder"], 0).mean())), 0)
    left, right = (np.array(v) for v in times)
    if len(left) and len(right):
        stride_s = float(np.concatenate([left, right]).mean())
        out["strides/s"] = round(1 / stride_s, 2)
        out["step m"] = round(speed * stride_s / 2, 2)
        out["a human's strides/s"] = round(float(g.rate_hz(torch.tensor(mps))), 2)
        reach = [float(np.mean(v)) for v in lengths]
        out["left to right, time and reach"] = [
            round(float(left.mean() / right.mean()), 2),
            round(reach[0] / reach[1], 2) if abs(reach[1]) > 1e-3 else None,
        ]
    metres = get["speed"].sum(0).clip(0.1) / DECISION_HZ
    joules = get["watts"].sum(0) / DECISION_HZ
    out["J per kg and m"] = round(float((joules / metres).mean() / mass_kg), 2)
    flies = ~down.any(2)
    longest = 0
    run = np.zeros(flies.shape[1], int)
    for row in flies:
        run = np.where(row, run + 1, 0)
        longest = max(longest, int(run.max()))
    out["longest flight s"] = longest / DECISION_HZ
    out["in the air"] = round(float(flies.mean()), 2)
    out["ankle servo, median share of its limit"] = round(float(np.median(get["ankle"])), 2)
    out["leans deg"] = round(float(np.degrees(np.arccos(get["up"].clip(-1, 1))).mean()), 1)
    return out


def hull(points: np.ndarray) -> list[tuple[float, float]]:
    """The outline around some points on a plane."""
    points = sorted(map(tuple, points))

    def half(row: list) -> list:
        out: list = []
        for p in row:
            while (
                len(out) > 1
                and (
                    (out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                    - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])
                )
                <= 0
            ):
                out.pop()
            out.append(p)
        return out[:-1]

    return half(points) + half(points[::-1])


def pictures(env: Any, seen: dict[str, Any], who: int, file: Path, count: int = 10) -> None:
    """One robot from its right side over its last second and a bit, as a strip: every shape of the
    collision body as the outline of its box, the left side's darker."""
    import mujoco as mj
    from PIL import Image, ImageDraw

    host = env.robots.host
    data = mj.MjData(host)
    wide, high, scale = 260, 330, 300
    states = seen["qpos"][-int(1.2 * DECISION_HZ) :, who].numpy()
    states = states[:: max(1, len(states) // count)][:count]
    strip = Image.new("RGB", (wide * len(states), high), "white")
    draw = ImageDraw.Draw(strip)
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    for i, qpos in enumerate(states):
        data.qpos[:] = qpos
        mj.mj_kinematics(host, data)
        turn = data.xmat[1].reshape(3, 3)
        ahead = turn[:, 1] * [1, 1, 0]
        ahead /= np.linalg.norm(ahead)
        aside = np.array([ahead[1], -ahead[0], 0.0])
        shapes = []
        for geom in range(host.ngeom):
            if host.geom_bodyid[geom] == 0:
                continue
            middle, half = host.geom_aabb[geom].reshape(2, 3)
            local = middle + corners * half
            world = data.geom_xpos[geom] + local @ data.geom_xmat[geom].reshape(3, 3).T
            off = world - [qpos[0], qpos[1], 0]
            flat = np.stack([off @ ahead, off[:, 2]], 1)
            shapes.append((float((off @ aside).mean()), flat))
        # The far side first.
        for depth, flat in sorted(shapes, key=lambda shape: shape[0]):
            x = i * wide + wide / 2 + scale * flat[:, 0]
            y = high - 15 - scale * flat[:, 1]
            shade = int(np.clip(150 - 900 * depth, 40, 230))
            draw.polygon(hull(np.stack([x, y], 1)), fill=(shade, shade, 255), outline="black")
        draw.line([i * wide, high - 15, (i + 1) * wide, high - 15], fill="black")
    file.parent.mkdir(parents=True, exist_ok=True)
    strip.save(file)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("network", type=Path)
    parser.add_argument("--robot", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--pictures", type=Path, help="folder for a strip of pictures per speed")
    parser.add_argument("--out", type=Path, help="the measures as JSON")
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text())
    config["env"] = config["env"] | {"flat": 1.0}
    robot = json.loads(args.robot.read_text())
    env = make_env(config, robot, num_envs=EACH * len(SPEEDS), spread=False)
    speeds = torch.tensor(SPEEDS, device=env.device).repeat_interleave(EACH)
    seen = walk(env, Network(args.network, env.device), speeds, 10)
    mass = float(env.robots.host.body_subtreemass[1])
    results = []
    for mps in SPEEDS:
        result = measured(seen, (speeds == mps).cpu().numpy(), mps, mass)
        results.append(result)
        print(json.dumps({k: v for k, v in result.items() if k != "curve"}))
        for name, values in zip(gait.BENDS, result.get("curve", []), strict=False):
            print(f"   {name:<6}" + " ".join(f"{v:4.0f}" for v in values))
        stood = np.flatnonzero((speeds == mps).cpu().numpy() & ~seen["fell"][-1].numpy())
        if args.pictures and len(stood):
            name = f"{args.network.parent.name}-{args.network.stem}-{mps}.png"
            pictures(env, seen, int(stood[0]), args.pictures / name)
    if args.out:
        args.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
