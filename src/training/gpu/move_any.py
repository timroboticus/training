"""One network that moves any robot of the practice `move`, whatever its joints, and gives a new
one a head start.

Each joint is a token: where it sits, what its drive can do and its part in the simple way, beside
what it senses. All joints share the network, which looks from each to all others, so it has no
order or number of joints. It only sees what `Move` lets a robot see.

    python -m training.gpu.move_any configs/move-any.toml --robots FOLDER --name move-any

practises on every `robot.json` below the folder, side by side. A robot's own practice then copies
the network that comes out of it into its small one, with `teacher` in its config (`head_start`).
"""

import argparse
import json
import math
import random
import time
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np
import torch
from tensordict import TensorDict
from torch import nn

from training.gpu.move import FRAMES, Move
from training.gpu.physics import chosen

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
TRUTH = 8 + JOINTS
"""What only the critic sees: speeds, height and friction, and each joint's torque."""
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
MIRROR_TRUTH = _signs((2, (1, -1, -1)), (2 + JOINTS, (1,)))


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

    def truth(self, critic: torch.Tensor) -> torch.Tensor:
        end = critic[:, -(8 + self.every) :]
        speeds, torques, rest = end.split([6, self.every, 2], 1)
        padded = end.new_zeros(len(end), JOINTS)
        padded[:, : self.every] = torques
        return torch.cat([speeds, rest, padded], 1)

    def answers(self, given: torch.Tensor) -> torch.Tensor:
        """`given` has one for each joint, and the beat."""
        own = given[:, self.moved]
        return torch.cat([own, given[:, JOINTS:]], 1) if self.steps else own


class Joints(nn.Module):
    """The network. `outputs` is (2, answers): their middles and the logarithm of their spreads."""

    def __init__(
        self,
        inputs: int,
        outputs: Any,
        width: int = 128,
        layers: int = 2,
        heads: int = 4,
        init_std: float = 0.5,
    ) -> None:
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
        # Of legs, wheels and the beat.
        self.log_std = nn.Parameter(torch.full((3,), math.log(init_std)))

    def forward(self, seen: torch.Tensor) -> torch.Tensor:
        whole, joints = seen.split([WHOLE, POLICY - WHOLE], 1)
        joints = joints.unflatten(1, (JOINTS, -1))
        there, moves, by_speed = joints[..., 0] > 0, joints[..., 1], joints[..., 11]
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
        middles = torch.cat(
            [self.says(tokens[:, 1:])[..., 0] * moves, self.beat(tokens[:, 0]) * steps], 1
        )
        # What a robot doesn't have is drawn as well, always the same way, so it weighs nothing.
        legs, wheels, beat = self.log_std
        each = legs + (wheels - legs) * by_speed
        spreads = torch.cat([each * moves, beat * steps], 1)
        return torch.stack([middles, spreads], 1)


def distribution() -> type:
    from rsl_rl.modules.distribution import HeteroscedasticGaussianDistribution

    class Given(HeteroscedasticGaussianDistribution):
        def init_mlp_weights(self, mlp: nn.Module) -> None:
            """The network has set its own."""

    return Given


class Everyone:
    """Many robots, each in a `Move` of its own, as one environment for rsl-rl."""

    def __init__(self, robots: list[dict[str, Any]], each: int, **settings: Any) -> None:
        seed = settings.pop("seed", 0)
        self.envs = [Move(robot, each, seed=seed + i, **settings) for i, robot in enumerate(robots)]
        self.bodies = [Body(robot, env) for robot, env in zip(robots, self.envs, strict=True)]
        self.each, self.device = each, self.envs[0].device
        self.num_envs, self.num_actions, self.cfg = each * len(robots), JOINTS + 1, {}
        self.max_episode_length = self.envs[0].max_episode_length
        self.weights = self.envs[0].weights
        self._length = torch.cat([env.episode_length_buf for env in self.envs])

    @property
    def episode_length_buf(self) -> torch.Tensor:
        return self._length

    @episode_length_buf.setter
    def episode_length_buf(self, values: torch.Tensor) -> None:
        self._length = values
        for env, own in zip(self.envs, values.split(self.each), strict=True):
            env.episode_length_buf = own.clone()

    def _both(self, seen: list[TensorDict]) -> TensorDict:
        policy = [b.sees(s["policy"]) for b, s in zip(self.bodies, seen, strict=True)]
        truth = [b.truth(s["critic"]) for b, s in zip(self.bodies, seen, strict=True)]
        groups = {"policy": torch.cat(policy), "truth": torch.cat(truth)}
        return TensorDict(groups, batch_size=self.num_envs, device=self.device)

    def get_observations(self) -> TensorDict:
        return self._both([env.get_observations() for env in self.envs])

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        parts = zip(self.envs, self.bodies, actions.split(self.each), strict=True)
        results = [env.step(body.answers(own)) for env, body, own in parts]
        self._length = torch.cat([env.episode_length_buf for env in self.envs])
        logs = [result[3]["log"] for result in results]
        names = {name for log in logs for name in log}
        log = {n: torch.stack([it[n].float() for it in logs if n in it]).mean() for n in names}
        late = torch.cat([result[3]["time_outs"] for result in results])
        return (
            self._both([result[0] for result in results]),
            torch.cat([result[1] for result in results]),
            torch.cat([result[2] for result in results]),
            {"time_outs": late, "log": log},
        )

    def went_well(self) -> list[float]:
        return [float(env.level.went_well) for env in self.envs]

    def resumed(self) -> None:
        for env in self.envs:
            env.level.resumed()


def _helper(
    pipe: Any, shared: dict[str, torch.Tensor], robots: list[Any], each: int, settings: Any
) -> None:
    """A process with some of the robots. It writes what they see into its part of `shared`."""
    env = Everyone(robots, each, **settings)
    pipe.send((env.max_episode_length, env.weights))
    while True:
        what = pipe.recv()
        if what == "see":
            seen, answer = env.get_observations(), None
        elif what == "ages":
            env.episode_length_buf = shared["ages"].clone()
            pipe.send(None)
            continue
        elif what == "step":
            seen, reward, done, more = env.step(shared["actions"])
            shared["reward"].copy_(reward)
            shared["done"].copy_(done)
            shared["late"].copy_(more["time_outs"])
            shared["ages"].copy_(env.episode_length_buf)
            names = list(more["log"])
            answer = dict(zip(names, torch.stack(list(more["log"].values())).tolist(), strict=True))
        else:
            pipe.send(getattr(env, what)())
            continue
        shared["policy"].copy_(seen["policy"])
        shared["truth"].copy_(seen["truth"])
        if env.device.type == "cuda":
            torch.cuda.synchronize()
        pipe.send(answer)


class Crowd:
    """`Everyone` in `processes`: most of a step is Python asking the card for one robot after
    another, not the card."""

    def __init__(
        self, robots: list[dict[str, Any]], each: int, processes: int, **settings: Any
    ) -> None:
        _, self.device = chosen()
        self.num_envs, self.num_actions, self.cfg = each * len(robots), JOINTS + 1, {}

        def room(*size: int, kind: torch.dtype = torch.float32) -> torch.Tensor:
            return torch.zeros(self.num_envs, *size, dtype=kind, device=self.device)

        self.shared = {
            "policy": room(POLICY),
            "truth": room(TRUTH),
            "actions": room(JOINTS + 1),
            "reward": room(),
            "done": room(kind=torch.long),
            "late": room(kind=torch.bool),
            "ages": room(kind=torch.long),
        }
        spawn, self.pipes, begin = torch.multiprocessing.get_context("spawn"), [], 0
        for i in range(processes):
            own = robots[begin : len(robots) * (i + 1) // processes]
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
        self.max_episode_length, self.weights = [pipe.recv() for pipe in self.pipes][0]

    def _all(self, what: str) -> list[Any]:
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        for pipe in self.pipes:
            pipe.send(what)
        return [pipe.recv() for pipe in self.pipes]

    @property
    def episode_length_buf(self) -> torch.Tensor:
        return self.shared["ages"].clone()

    @episode_length_buf.setter
    def episode_length_buf(self, values: torch.Tensor) -> None:
        self.shared["ages"].copy_(values)
        self._all("ages")

    def _seen(self) -> TensorDict:
        groups = {name: self.shared[name].clone() for name in ("policy", "truth")}
        return TensorDict(groups, batch_size=self.num_envs, device=self.device)

    def get_observations(self) -> TensorDict:
        self._all("see")
        return self._seen()

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        self.shared["actions"].copy_(actions)
        logs = self._all("step")
        names = {name for log in logs for name in log}
        log = {n: sum(it[n] for it in logs if n in it) / sum(n in it for it in logs) for n in names}
        late, reward, done = (self.shared[n].clone() for n in ("late", "reward", "done"))
        return self._seen(), reward, done, {"time_outs": late, "log": log}

    def went_well(self) -> list[float]:
        return [well for wells in self._all("went_well") for well in wells]

    def resumed(self) -> None:
        self._all("resumed")


def mirrored(
    env: Any, obs: TensorDict | None, actions: torch.Tensor | None
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """Everything again as the mirrored robot has it, for rsl-rl's symmetry."""
    if obs is not None:
        device = obs["policy"].device
        joint = MIRROR_ABOUT + [1.0] * SENSED
        policy = torch.tensor(MIRROR_WHOLE + joint * JOINTS, device=device)
        both = {"policy": obs["policy"] * policy}
        if "truth" in obs.keys():  # noqa: SIM118
            both["truth"] = obs["truth"] * torch.tensor(MIRROR_TRUTH, device=device)
        obs = TensorDict.cat([obs, TensorDict(both, obs.batch_size).to(obs.device)], 0)
    if actions is not None:
        actions = torch.cat([actions, actions], 0)
    return obs, actions


class Teacher:
    """The network from its file, for one robot."""

    def __init__(self, file: Path, robot: dict[str, Any], env: Move) -> None:
        saved = torch.load(file, map_location=env.device, weights_only=True)
        self.network = Joints(POLICY, (2, JOINTS + 1), **saved["shape"]).to(env.device)
        self.network.load_state_dict(saved["network"])
        self.network.eval()
        self.body = Body(robot, env)

    @torch.no_grad()
    def __call__(self, policy: torch.Tensor) -> torch.Tensor:
        return self.body.answers(self.network(self.body.sees(policy))[:, 0])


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


def runner_config(config: dict[str, Any]) -> dict[str, Any]:
    shape = {"class_name": Joints, **config["network"]}
    spread = {
        "class_name": distribution(),
        "std_type": "log",
        "std_range": (0.05, config["init_std"]),
    }
    mirror = {"data_augmentation_func": f"{__name__}:mirrored", "use_data_augmentation": True}
    model = {"class_name": "MLPModel", "obs_normalization": False}
    return {
        "num_steps_per_env": config["steps_per_env"],
        "save_interval": 100,
        "obs_groups": {"actor": ["policy"], "critic": ["policy", "truth"]},
        "actor": {
            **model,
            "network_cfg": {**shape, "init_std": config["init_std"]},
            "distribution_cfg": spread,
        },
        "critic": {
            **model,
            "obs_normalization": True,
            "hidden_dims": config["critic"],
            "activation": "elu",
        },
        "algorithm": {"class_name": "PPO", "symmetry_cfg": mirror, **config["ppo"]},
    }


def save(policy: Any, shape: dict[str, Any], file: Path) -> None:
    new = file.with_name(file.name + ".new")
    torch.save({"shape": shape, "network": policy.mlp.state_dict()}, new)
    new.replace(file)


def main() -> None:
    from rsl_rl.runners import OnPolicyRunner

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--robots", type=Path, required=True, help="a folder of robots")
    parser.add_argument("--name", required=True, help="run folder under runs/")
    parser.add_argument("--minutes", type=float, help="instead of the config's")
    parser.add_argument("--bodies", type=int, help="so many of the robots, instead of the config's")
    parser.add_argument("--draw", type=int, default=0, help="which of them: another number, others")
    parser.add_argument("--resume", type=Path, help="a run's model.pt to go on from")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    config = tomllib.loads(args.config.read_text())
    files = sorted(args.robots.rglob("robot.json"))
    files = random.Random(args.draw).sample(files, min(len(files), args.bodies or config["bodies"]))
    run = Path("runs") / args.name
    run.mkdir(parents=True)
    (run / "config.toml").write_text(args.config.read_text())
    (run / "robots.txt").write_text("\n".join(str(file) for file in files) + "\n")
    robots = [json.loads(file.read_text()) for file in files]
    env = Crowd(robots, config["each"], min(config["processes"], len(files)), **config["env"])
    runner: Any = OnPolicyRunner(env, runner_config(config), str(run), device=str(env.device))
    if args.resume:
        runner.load(str(args.resume), load_optimizer=True)
        env.resumed()
    policy = runner.alg.get_policy()
    limit_s, began = 60 * (args.minutes or config["minutes"]), time.monotonic()

    class OutOfTime(Exception):
        pass

    def after(runner: Any, iteration: int, *_: Any) -> None:
        with torch.no_grad():
            policy.mlp.log_std.clamp_(math.log(0.05), math.log(config["init_std"]))
        if iteration % 20 == 0:
            save(policy, config["network"], run / "teacher.pt")
            wells = sorted(zip(env.went_well(), files, strict=True), key=lambda it: it[0])
            worst = ", ".join(f"{file.parent.name} {well:.2f}" for well, file in wells[:4])
            mean = sum(it[0] for it in wells) / len(wells)
            print(f"{iteration}: went well {mean:.3f}, least {worst}", flush=True)
        if time.monotonic() - began > limit_s:
            raise OutOfTime

    runner.iteration_callbacks.append(after)
    try:
        runner.learn(10**9, init_at_random_ep_len=True)
    except OutOfTime:
        runner.save(str(run / "model.pt"))
        save(policy, config["network"], run / "teacher.pt")


if __name__ == "__main__":
    main()
