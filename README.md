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

## Development

```sh
go-task check   # ruff, pyright, pytest
```

## License

[MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
