# training (Python module)

Trains and evaluates policies with Stable-Baselines3 on `robots-gym` environments: the top layer in
the root `docs/architecture.md`.

This module follows the root `CLAUDE.md` (outside-in rule, conventions). Rules here add to it.

## Commands

- `task sync`: install deps (CUDA PyTorch if there is an NVIDIA driver; `EXTRA=cpu` or `xpu` to override).
- `task check`: must pass before every commit (ruff, pyright, pytest).
- `task fmt`: format and autofix.
- `task train`, `task eval`, `task watch`, `task bench`: see `README.md`.

## Rules

- Everything about a run is in its config file; a run folder must be enough to repeat it.
- The network's cost is counted (`cost.py`), never typed in, so the simulated computer pays for
  the network that really runs.
- Report results from `task eval` (fixed unseen arenas, next to the scripted driver), not from
  training curves.
- Other modules are pinned by git tag, never local paths.
- Training outputs (`runs/`) are gitignored.
