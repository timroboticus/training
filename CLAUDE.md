# training (Python module)

Trains and evaluates policies on `robots-gym`: the top layer in the root `docs/architecture.md`. Two stacks:
`training.gpu` practises the humanoid, the arm and the duck in batches on MuJoCo Warp or plain MuJoCo with rsl-rl
(behind `training.gpu.physics`, ADR 0036); wheeled robots train in robots-gym's own simulator with Stable-Baselines3.

This module follows the root `CLAUDE.md` (outside-in rule, conventions). Rules here add to it.

## Commands

- `go-task sync`: install deps (CUDA PyTorch if there is an NVIDIA driver; `EXTRA=cpu` to override).
- `go-task check`: must pass before every commit (ruff, pyright, pytest).
- `go-task fmt`: format and autofix.
- `go-task train`, `go-task eval`, `go-task watch`, `go-task bench`: see `README.md`.

## Rules

- Everything about a run is in its config file; a run folder must be enough to repeat it.
- The network's cost is counted (`cost.py`), never typed in, so the simulated computer pays for
  the network that really runs.
- Report results from `go-task eval` (fixed unseen arenas, next to the scripted driver), not from
  training curves.
- A training that is meant to answer a question names its study (`--study`, `studies/NAME.toml`), written
  before the run. Reports are generated (`training.report`); only `reasoning.json` is written, and only
  by the writer.
- Other modules are pinned by git tag, never local paths.
- Training outputs (`runs/`) are gitignored.
