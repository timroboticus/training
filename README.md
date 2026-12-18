# training

Trains robots from [robots-gym](https://github.com/timroboticus/robots-gym) with PPO
([Stable-Baselines3](https://stable-baselines3.readthedocs.io), PyTorch), and measures how good they
are on arenas they have never seen.

## Use it

```sh
task sync                                 # CUDA PyTorch with an NVIDIA driver, otherwise CPU
task train -- configs/goal.toml --name goal
task eval -- runs/goal                    # 200 unseen arenas, next to a scripted driver
task watch -- runs/goal                   # see it drive
task tensorboard                          # learning curves
task bench                                # simulation and training speed of this computer
```

`task train -- --name goal --resume` continues from the last checkpoint. `task` is
[go-task](https://taskfile.dev) (`go-task` on some systems). Building robots-gym needs a Rust
toolchain and
[Bevy's Linux packages](https://github.com/bevyengine/bevy/blob/main/docs/linux_dependencies.md).

## Configs

One TOML file describes a run; see [`configs/goal.toml`](configs/goal.toml).

| Section | Sets |
| --- | --- |
| top level | `seed`, `total_steps`, `num_envs`, `frame_stack` (how many recent observations the policy sees), `device` |
| `[world]` | robots-gym's `WorldConfig`: robot file, your parts, arena, temperature, battery |
| `[task]` | robots-gym's `GoalTask`: rewards, time limit |
| `[policy]` | the network, such as `net_arch` |
| `[ppo]` | any argument of Stable-Baselines3's `PPO` |

To train your own robot, set `robot = "my_robot.ron"` and `parts_dirs = ["my-parts"]` under `[world]`.

## The network is part of the robot

The network's multiply-accumulates are counted and given to the robot's onboard computer. A bigger
`net_arch` therefore takes longer to answer, draws more current and heats the computer, until it
throttles or shuts down. To see what a given size would do without training it:

```sh
task eval -- runs/goal --macs 1e9 --ambient 40
```

## Results

`configs/goal.toml` (6 million steps), on 1000 arenas not used in training:

| | Trained | Scripted driver |
| --- | --- | --- |
| Reached the goal | 97.9% | 92.6% |
| Collided | 2.0% | 7.0% |
| Median time to the goal | 2.4 s | 4.5 s |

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

A Ryzen 7 7800X3D simulates about 8000 steps/s and trains at about 6000 steps/s, with or without
the GPU (RTX 4070 Ti), so this config takes about 17 minutes.

## Run folders

`runs/<name>/` holds `config.toml`, `run.json` (network cost, package versions), `model.zip`,
`checkpoints/`, `tensorboard/` and, after `task eval`, `evaluation.json`.

## Public API

Everything other modules and users may rely on. If it's not listed here, it's internal.

- The commands, config format and run folders above.
- `training.policies.TrainedPolicy(run, frame_stack)`: a trained run as
  `(observations, signals, is_first_step) -> actions`.
- `training.cost.count_macs(policy)`: multiply-accumulates of one decision.

## Development

```sh
task check   # ruff, pyright, pytest
```

## License

[MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
