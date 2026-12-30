"""One network that moves any robot of the practice `move`, whatever its joints, and gives a new
one a head start.

Each joint is a token: where it sits, what its drive can do and its part in the simple way, beside
what it senses. All joints share the network, which looks from each to all others, so it has no
order or number of joints. It only sees what `Move` lets a robot see.

    python -m training.gpu.move_any configs/move-any.toml --robots FOLDER --name move-any

copies robots that have each learned alone: `robot.json` and `policy.bin` in a folder of its own
below FOLDER. A new robot's practice then copies the network that comes out of it into its small
one, with `teacher` in its config (`head_start`).
"""

import argparse
import json
import math
import time
import tomllib
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np
import torch
from tensordict import TensorDict
from torch import nn

from training.gpu.move import FRAMES, MOST, Move
from training.gpu.physics import chosen
from training.gpu.robots import Network

JOINTS = 24
"""The most joints of a robot, among them those that it doesn't move here."""
FEW = 12
"""Most robots have no more joints than this."""
MOMENT = 11
"""What a robot senses in each moment that isn't of a joint: wish, gyro, up, rhythm."""
OWN = 10
"""What is always so of a whole robot."""
ABOUT = 29
"""What is always so of a joint. The first says that there is one, the second that it moves here."""
SENSED = 4 * FRAMES
"""Of a joint: its angle, speed, simple way and last answer in each moment."""
WHOLE = FRAMES * (MOMENT + 1) + OWN
POLICY = WHOLE + JOINTS * (ABOUT + SENSED)
FAR_M = 0.3


def _signs(*parts: tuple[int, tuple[float, ...]]) -> list[float]:
    return [sign for times, signs in parts for sign in signs * times]


# In a mirror a robot is another robot: what lies to the left is to the right, while the angles of
# its joints stay as they are, since their axes are mirrored as turns.
ACROSS = (1.0, -1.0, 1.0)
AS_TURN = (-1.0, 1.0, -1.0)
MIRROR_WHOLE = _signs((FRAMES, (1, -1, -1, *AS_TURN, *ACROSS, 1, 1, 1)), (OWN, (1,)))
MIRROR_ABOUT = _signs(
    (2, (1,)), (1, ACROSS), (1, AS_TURN), (1, ACROSS), (6, (1,)), (6, (1,)), (1, (-1,)),
    (1, (1, -1, 1, -1, 1)),
)  # fmt: skip


def about(robot: dict[str, Any], env: Move) -> tuple[np.ndarray, np.ndarray]:
    """What is always so of this robot and of each of its joints, standing: ahead, left and up."""
    host, joints, walk = env.robots.host, robot["joints"], robot["walk"]
    data = mj.MjData(host)
    mj.mj_forward(host, data)
    trunk = int(host.jnt_bodyid[list(host.jnt_type).index(mj.mjtJoint.mjJNT_FREE)])
    middle = data.xipos[trunk]
    mass = float(host.body_subtreemass[trunk])

    def seen(v: np.ndarray) -> list[float]:
        return [float(v[1]), float(-v[0]), float(v[2])]

    def tip(body: int) -> np.ndarray:
        """The lowest of what hangs on a joint: the foot of its leg."""
        below = {body}
        for b in range(body + 1, host.nbody):
            if host.body_parentid[b] in below:
                below.add(b)
        geoms = [g for g in range(host.ngeom) if host.geom_bodyid[g] in below]
        if not geoms:
            return data.xipos[body]
        return data.geom_xpos[min(geoms, key=lambda g: data.geom_xpos[g][2])]

    strides = {s["joint"]: s for s in walk["strides"]}
    wheels = {w["joint"]: w for w in walk["wheels"]}
    rows = np.zeros((JOINTS, ABOUT), np.float32)
    for i, joint in enumerate(joints):
        at = host.joint(joint["name"]).id
        low, high = joint["limits_rad"] or (-math.pi, math.pi)
        start, stride, wheel = joint["start_rad"], strides.get(i), wheels.get(i)
        # As much as would lift the whole robot at arm's length.
        weight_nm = mass * 9.81 * FAR_M
        row = [1.0, float(joint["moves"])]
        row += seen((data.xanchor[at] - middle) / FAR_M)
        row += seen(data.xaxis[at])
        row += seen((tip(int(host.jnt_bodyid[at])) - middle) / FAR_M)
        row += [
            float(joint["by_speed"]),
            math.tanh(start - low),
            math.tanh(high - start),
            math.log(joint["torque_limit_nm"] / weight_nm) / 2,
            math.log(max(joint["stiffness_nm_per_rad"], 1e-3) / weight_nm) / 3,
            joint["fastest_rad_s"] / 10,
        ]
        if stride:
            beat = 2 * math.pi * stride["ahead"]
            row += [1.0, stride["middle"] - start, stride["strides"], stride["lifts"]]
            row += [math.sin(beat), math.cos(beat), stride["side"]]
        else:
            row += [0.0] * 7
        if wheel:
            right, ahead = wheel["at"]
            aside, along = wheel["rolls_m"]
            row += [ahead / FAR_M, -right / FAR_M, 10 * along, -10 * aside, 1.0]
        else:
            row += [0.0] * 5
        rows[i] = row
    halves = host.geom_rbound[host.geom_bodyid == trunk].max(initial=0.0)
    whole = [
        math.log(mass / 8),
        env.robots.stand_m / FAR_M,
        halves / FAR_M,
        walk["beats_per_s"] / 2,
        walk["goes_mps"],
        *robot["fastest"],
        len(strides) / 12,
        len(wheels) / 6,
    ]
    return np.array(whole, np.float32), rows


class Body:
    """Brings what one robot sees into the form that all share, and the answers back."""

    def __init__(self, robot: dict[str, Any], env: Move) -> None:
        r, d = env.robots, env.device
        self.every, self.own = len(r.joints), len(r.moved)
        if self.every > JOINTS:
            raise ValueError(f"{self.every} joints, and {JOINTS} are the most")
        self.steps = env.num_actions > self.own
        self.moved = r.moved
        whole, rows = about(robot, env)
        self.whole = torch.tensor(whole, device=d)
        self.rows = torch.tensor(rows, device=d)

    def sees(self, policy: torch.Tensor) -> torch.Tensor:
        """From the rows of `Move`."""
        n, own, every = len(policy), self.own, self.every
        frames = policy.unflatten(1, (FRAMES, -1))
        sizes = [MOMENT, every, every, own, own, int(self.steps)]
        moment, angles, speeds, simply, last, beat = frames.split(sizes, 2)
        if not self.steps:
            beat = frames.new_zeros(n, FRAMES, 1)
        sensed = frames.new_zeros(n, FRAMES, 4, JOINTS)
        sensed[:, :, 0, :every], sensed[:, :, 1, :every] = angles, speeds
        sensed[:, :, 2, self.moved], sensed[:, :, 3, self.moved] = simply, last
        joints = torch.cat([self.rows.expand(n, -1, -1), sensed.flatten(1, 2).transpose(1, 2)], 2)
        moments = torch.cat([moment, beat], 2).flatten(1)
        return torch.cat([moments, self.whole.expand(n, -1), joints.flatten(1)], 1)

    def answers(self, given: torch.Tensor) -> torch.Tensor:
        """`given` has one for each joint, and the beat."""
        own = given[:, self.moved]
        return torch.cat([own, given[:, JOINTS:]], 1) if self.steps else own

    def spread(self, answers: torch.Tensor) -> torch.Tensor:
        """The other way round: `answers` as all robots share them."""
        given = answers.new_zeros(len(answers), JOINTS + 1)
        given[:, self.moved] = answers[:, : self.own]
        if self.steps:
            given[:, -1] = answers[:, -1]
        return given


class Joints(nn.Module):
    """The network. It has an answer for each joint, and the beat."""

    def __init__(self, width: int = 128, layers: int = 2, heads: int = 4) -> None:
        super().__init__()
        self.whole = nn.Linear(WHOLE, width)
        self.joint = nn.Linear(ABOUT + SENSED, width)
        layer = nn.TransformerEncoderLayer(
            width, heads, 2 * width, dropout=0.0, activation="gelu", batch_first=True,
            norm_first=True,
        )  # fmt: skip
        self.looks = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.says = nn.Linear(width, 1)
        self.beat = nn.Linear(width, 1)
        # Untrained, every robot goes its simple way.
        for last in (self.says, self.beat):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(self, seen: torch.Tensor) -> torch.Tensor:
        whole, joints = seen.split([WHOLE, POLICY - WHOLE], 1)
        joints = joints.unflatten(1, (JOINTS, -1))
        there, moves = joints[..., 0] > 0, joints[..., 1]
        tokens = torch.cat([self.whole(whole)[:, None], self.joint(joints)], 1)
        away = torch.cat([torch.zeros_like(there[:, :1]), ~there], 1)
        looked = torch.zeros_like(tokens)
        few = away[:, 1 + FEW]
        # Most robots have few joints: those go without the empty places.
        for some, most in ((few, 1 + FEW), (~few, 1 + JOINTS)):
            at = some.nonzero()[:, 0]
            if len(at):
                with torch.autocast(seen.device.type, torch.bfloat16, seen.device.type == "cuda"):
                    part = self.looks(tokens[at, :most], src_key_padding_mask=away[at, :most])
                looked[at, :most] = part.float()
        tokens = self.norm(looked)
        steps = (joints[..., 17] * moves).amax(1, keepdim=True)
        return torch.cat(
            [self.says(tokens[:, 1:])[..., 0] * moves, self.beat(tokens[:, 0]) * steps], 1
        )


class Many:
    """Robots that have learned alone, each in a `Move` of its own, in one of some processes: most
    of a step is Python asking the card for one robot after another, not the card."""

    def __init__(self, folders: list[Path], each: int, processes: int, **settings: Any) -> None:
        _, self.device = chosen()
        self.count = each * len(folders)
        sizes = {"seen": POLICY, "told": JOINTS + 1, "does": JOINTS + 1}
        self.shared = {n: torch.zeros(self.count, w, device=self.device) for n, w in sizes.items()}
        spawn, self.pipes, begin = torch.multiprocessing.get_context("spawn"), [], 0
        for i in range(processes):
            own = folders[begin : len(folders) * (i + 1) // processes]
            part = slice(begin * each, (begin + len(own)) * each)
            shared = {name: values[part] for name, values in self.shared.items()}
            pipe, theirs = spawn.Pipe()
            seeded = {**settings, "seed": settings.get("seed", 0) + begin}
            spawn.Process(
                target=_helper, args=(theirs, shared, own, each, seeded), daemon=True
            ).start()
            theirs.close()
            self.pipes.append(pipe)
            begin += len(own)
        self._answers()

    def _answers(self) -> list[float]:
        return [well for pipe in self.pipes for well in pipe.recv()]

    def look(self) -> tuple[torch.Tensor, torch.Tensor]:
        """What each robot sees, and what its own network would do."""
        return self.shared["seen"].clone(), self.shared["told"].clone()

    def step(self, does: torch.Tensor) -> list[float]:
        """Returns the share of each body's tries that go well."""
        self.shared["does"].copy_(does)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        for pipe in self.pipes:
            pipe.send(None)
        return self._answers()


@torch.no_grad()
def _helper(
    pipe: Any, shared: dict[str, torch.Tensor], folders: list[Path], each: int, settings: Any
) -> None:
    _, device = chosen()
    rows = []
    for i, folder in enumerate(folders):
        robot = json.loads((folder / "robot.json").read_text())
        env = Move(robot, each, **{**settings, "seed": settings["seed"] + i})
        part = {name: values[i * each : (i + 1) * each] for name, values in shared.items()}
        rows.append((env, Body(robot, env), Network(folder / "policy.bin", device), part))
    policies = [env.get_observations()["policy"] for env, *_ in rows]
    while True:
        for (_, body, network, part), policy in zip(rows, policies, strict=True):
            part["seen"].copy_(body.sees(policy))
            part["told"].copy_(body.spread(network(policy).clamp(-MOST, MOST)))
        if device.type == "cuda":
            torch.cuda.synchronize()
        pipe.send([float(env.level.went_well) for env, *_ in rows])
        pipe.recv()
        policies = [
            env.step(body.answers(part["does"]))[0]["policy"] for env, body, _, part in rows
        ]


def mirrored(seen: torch.Tensor) -> torch.Tensor:
    """The mirrored robot, whose joints answer as those of this one do."""
    signs = MIRROR_WHOLE + (MIRROR_ABOUT + [1.0] * SENSED) * JOINTS
    return seen * torch.tensor(signs, device=seen.device)


class Teacher:
    """The network from its file, for one robot."""

    def __init__(self, file: Path, robot: dict[str, Any], env: Move) -> None:
        saved = torch.load(file, map_location=env.device, weights_only=True)
        self.network = Joints(**saved["shape"]).to(env.device)
        self.network.load_state_dict(saved["network"])
        self.network.eval()
        self.body = Body(robot, env)

    @torch.no_grad()
    def __call__(self, policy: torch.Tensor) -> torch.Tensor:
        return self.body.answers(self.network(self.body.sees(policy)).clamp(-MOST, MOST))


def head_start(
    env: Move,
    policy: Any,
    teacher: Teacher,
    seconds: float = 40.0,
    clock: Callable[[], float] = time.monotonic,
) -> float:
    """`policy`, a small network of rsl-rl's for this robot alone, learns to answer as the teacher
    does. It moves more and more of the robots itself, so it knows where its own mistakes lead.
    Returns how far off it is in the end."""
    began, rows, answers = clock(), [], []
    learns = [p for name, p in policy.named_parameters() if name.startswith("mlp")]
    optimizer = torch.optim.Adam(learns, 1e-3)
    seen = env.get_observations()
    off = math.inf
    while (share := (clock() - began) / seconds) < 1:
        with torch.no_grad():
            for _ in range(24):
                told = teacher(seen["policy"])
                rows.append(seen["policy"])
                answers.append(told)
                policy.update_normalization(seen)
                leads = torch.rand(env.num_envs, 1, device=env.device) > share
                does = torch.where(leads, told, policy(seen))
                seen, *_ = env.step(does + 0.1 * torch.randn_like(does))
            # The last few seconds of all robots.
            rows, answers = rows[-120:], answers[-120:]
            every, right = torch.cat(rows), torch.cat(answers)
        for group in optimizer.param_groups:
            group["lr"] = 1e-3 * (1 - 0.9 * share)
        for _ in range(16):
            some = torch.randint(len(every), (16384,), device=env.device)
            batch = TensorDict({"policy": every[some]}, batch_size=len(some))
            loss = (policy(batch) - right[some]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        off = float(loss.detach()) ** 0.5
    return off


def save(network: Joints, shape: dict[str, Any], file: Path) -> None:
    new = file.with_name(file.name + ".new")
    torch.save({"shape": shape, "network": network.state_dict()}, new)
    new.replace(file)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument(
        "--robots", type=Path, required=True, help="folders with a robot.json and its policy.bin"
    )
    parser.add_argument("--name", required=True, help="run folder under runs/")
    parser.add_argument("--minutes", type=float, help="instead of the config's")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    config = tomllib.loads(args.config.read_text())
    folders = sorted(file.parent for file in args.robots.glob("*/policy.bin"))
    run = Path("runs") / args.name
    run.mkdir(parents=True)
    (run / "config.toml").write_text(args.config.read_text())
    (run / "robots.txt").write_text("\n".join(folder.name for folder in folders) + "\n")
    many = Many(folders, config["each"], min(config["processes"], len(folders)), **config["env"])
    network = Joints(**config["network"]).to(many.device)
    adam = torch.optim.AdamW(network.parameters(), config["rate"], weight_decay=config["decay"])
    rounds: deque[tuple[torch.Tensor, torch.Tensor]] = deque(maxlen=config["remembers"])
    began, limit_s, count = time.monotonic(), 60 * (args.minutes or config["minutes"]), 0
    while (share := (time.monotonic() - began) / limit_s) < 1:
        seen, told, wells = [], [], []
        with torch.no_grad():
            # Each robot's own network moves it less and less, so that the new one learns what to do
            # after its own mistakes.
            leads = torch.rand(many.count, 1, device=many.device) > min(1.0, 2 * share)
            for _ in range(config["steps"]):
                sees, right = many.look()
                seen.append(sees)
                told.append(right)
                does = torch.where(leads, right, network(sees))
                wells = many.step(does + 0.1 * torch.randn_like(does))
        rounds.append((torch.cat(seen), torch.cat(told)))
        for group in adam.param_groups:
            group["lr"] = config["rate"] * min(1.0, (count + 1) / 20) * (1 - 0.95 * share)
        off = torch.zeros((), device=many.device)
        for _ in range(config["batches"]):
            sees, right = rounds[int(torch.randint(len(rounds), ()))]
            some = torch.randint(len(sees), (config["batch"],), device=many.device)
            x, y = sees[some], right[some]
            mirror = torch.rand(len(x), 1, device=many.device) < 0.5
            loss = (network(torch.where(mirror, mirrored(x), x)) - y).square().sum(1)
            # The mean over the joints that a robot has.
            has = x[:, WHOLE:].unflatten(1, (JOINTS, -1))[..., 1].sum(1) + 1
            loss = (loss / has).mean()
            adam.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            adam.step()
            off = loss.detach()
        count += 1
        if count % 10 == 0:
            mean = sum(wells) / len(wells)
            print(
                f"{100 * share:.0f} %: off by {float(off) ** 0.5:.3f}, went well {mean:.3f}",
                flush=True,
            )
            save(network, config["network"], run / "teacher.pt")
    save(network, config["network"], run / "teacher.pt")


if __name__ == "__main__":
    main()
