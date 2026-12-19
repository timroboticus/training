# training

Trains robots from [robots-gym](https://github.com/timroboticus/robots-gym) with PPO
([Stable-Baselines3](https://stable-baselines3.readthedocs.io), PyTorch), and measures how good they
are on arenas they have never seen.

## Use it

```sh
go-task sync                                 # CUDA PyTorch with an NVIDIA driver, otherwise CPU
go-task train -- configs/goal.toml --check   # finds mistakes in a config in seconds, without training
go-task train -- configs/goal.toml --name goal
go-task eval -- runs/goal                    # 200 unseen arenas, next to a scripted driver
go-task watch -- runs/goal                   # see it drive
go-task tensorboard                          # learning curves
go-task bench                                # simulation and training speed of this computer
```

`go-task train -- --name goal --resume` continues from the last checkpoint. `go-task` is
[go-task](https://taskfile.dev), which some systems call `task`. On Linux x86_64 the simulator is
installed prebuilt; elsewhere it is compiled, which needs a Rust toolchain and
[Bevy's Linux packages](https://github.com/bevyengine/bevy/blob/main/docs/linux_dependencies.md).

## Configs

One TOML file describes a run; see [`configs/goal.toml`](configs/goal.toml).

| Section | Sets |
| --- | --- |
| top level | `seed`, `total_steps`, `num_envs`, `frame_stack` (how many recent observations the policy sees), `device` |
| `[world]` | robots-gym's `WorldConfig`: robot, your parts, arena, temperature, battery |
| `[task]` | arguments of robots-gym's `GoalTask` (rewards, time limit), or of your own task with `type = "package.module:Class"` |
| `[policy]` | the network, such as `net_arch` |
| `[ppo]` | any argument of Stable-Baselines3's `PPO` |

`robot` under `[world]` names a robot that comes with robots-gym (`"ROVER_PI"`, the default, or
`"ROVER_VISION"`) or your own file: `robot = "my_robot.ron"`, with `parts_dirs = ["my-parts"]`. Relative
paths start at the config file's folder.

Training on pictures is not supported yet: tasks that observe them, such as `FindTask` and `ObjectTask`,
are refused. Robots with a camera can be trained on tasks that only observe numbers.

To train on your own task, subclass robots-gym's `Task` in a module or package next to the config
file (or in an installed package):

```toml
[task]
type = "my_task:FollowWall"
distance_m = 0.3      # an argument of FollowWall
```

`go-task eval` adds the scripted driver only for `GoalTask` and a robot with three range sensors, listed
as front, left, right in the robot file.

## The network is part of the robot

The network's multiply-accumulates are counted and given to the robot's onboard computer. A bigger
`net_arch` therefore takes longer to answer, draws more current and heats the computer, until it
throttles or shuts down. To see what a given size would do without training it:

```sh
go-task eval -- runs/goal --macs 1e9 --ambient 40
```

## Results

`configs/goal.toml` (6 million steps), on 1000 arenas not used in training:

| | Trained | Scripted driver |
| --- | --- | --- |
| Reached the goal | 98.3% | 92.8% |
| Collided | 1.7% | 6.8% |
| Median time to the goal | 2.4 s | 4.6 s |

The same policy, pretending its network is larger (200 arenas, 15–35 °C air):

| MACs per decision | Delay | Hottest Pi | Reached the goal |
| --- | --- | --- | --- |
| 7 thousand (the real one) | 0.5 ms | 50 °C | 98.0% |
| 100 million | 18 ms | 55 °C | 98.0% |
| 300 million | 53 ms | 72 °C | 94.0% |
| 1 billion | 176 ms | 72 °C | 77.0% |
| 1 billion, 55 °C air | 251 ms (throttled) | 84 °C | 58.5% |
| 3 billion | 528 ms | 72 °C | 5.5% |

It was trained with the small network's delay; one trained with a longer delay would learn to
allow for it.

A Ryzen 7 7800X3D simulates about 8000 steps/s with 128 environments of which 1 in 50 restarts per
step, and `go-task bench` trains at about the same speed, with or without the GPU (RTX 4070 Ti).
Training `configs/goal.toml` from scratch took 14 minutes; that policy reached the goal in 97.3% of the
1000 arenas. The table above is for the published one, `rover-goal`.

## The humanoid

Its two networks are practised on an NVIDIA card with [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp)
and [rsl-rl](https://github.com/leggedrobotics/rsl_rl), thousands of robots at once. Only the examination counts:
in our own simulator, with its motors, battery, sensor errors and delays. Get its files first with
`uv run python -m robots_gym.get humanoid`.

The pilot takes one run of 15 minutes: `humanoid:train` with `configs/humanoid-roam.toml`.

```sh
go-task humanoid:eval -- getup    # 200 unseen falls
go-task humanoid:eval -- roam     # 50 unseen furnished rooms; needs $ROBOTS_OBJECTS
go-task humanoid:train -- configs/humanoid-roam.toml --name roam
```

| Getting up: standing within 10 s, and still 3 s later | Falls | Typically after |
| --- | --- | --- |
| from its back | 48 of 50 | 2.3 s |
| from its belly | 50 of 50 | 1.3 s |
| from its left side | 50 of 50 | 1.8 s |
| from its right side | 49 of 50 | 1.6 s |

| Roaming: 2 minutes in each of 50 rooms | Pilot | Simple rule (turn away from what is near) |
| --- | --- | --- |
| Visited of the floor it can get to | 80% | 60% |
| Touched something, per room | 28 times, 9 s | 76 times, 45 s |
| Falls in all 50 rooms, and got up again | 20, 17 | 31, 28 |

The pilot was chosen out of two by these rooms. In 50 others it visited 73% (the rule 59%), with 28 touches (76) and
23 falls (28). It knows only its last three pictures, so it doesn't remember where it has been.

To make another network, name your copy of the robot's file in `--robot`, and put `policy.bin` of the run folder
beside it, in a folder named like the file, as `getup.bin` or `pilot.bin`.

Practice alone didn't find a way up from the floor, so getting up takes four steps:

1. Practise with `movements = ""`: it learns to stand up from a crouch (15 minutes).
2. `humanoid:search` tries random movements and keeps the best. This also shows that the motors are strong enough:
   it pushes itself up from its belly, and rolls over from its back (6 minutes).
   `configs/humanoid-movements.json` is what it found.
3. `humanoid:imitate` copies these movements into the network of step 1. It then gets up in about 1 of 4 tries.
4. `humanoid:train` with `--resume` and the result of step 3 makes it reliable (15 minutes).

No outside force ever helps it. The times are for an RTX 4070 Ti.

## Use it in your own project

```sh
uv init --python 3.12 my-project && cd my-project
uv add "training @ git+https://github.com/timroboticus/training@v0.4.0"
uv run train my_config.toml --check
```

This brings the matching robots-gym with it: `import robots_gym` works, and adding robots-gym by its own
URL as well is a conflict. [perception](https://github.com/timroboticus/perception) can be added beside it.

## Run folders

`runs/<name>/` holds `config.toml`, `run.json` (network cost, package versions), `model.zip`,
`checkpoints/`, `tensorboard/` and, after `go-task eval`, `evaluation.json`. If the config names them, it
also holds copies of your robot (`robot.ron`), parts (`parts_dirs/`) and task module, and its
`config.toml` points at those: later changes to your originals don't affect the run. Other files that
your task module imports or reads are not copied, so keep them in the same package.

## Public API

Everything other modules and users may rely on. If it's not listed here, it's internal.

- The commands, config format and run folders above.
- `training.policies.TrainedPolicy(run, frame_stack)`: a trained run as
  `(observations, signals, is_first_step) -> actions`.
- `training.cost.count_macs(policy)`: multiply-accumulates of one decision.
- The `humanoid:*` commands and their configs. Not the Python code in `training.gpu`.

## Development

```sh
go-task check   # ruff, pyright, pytest
```

## License

[MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
