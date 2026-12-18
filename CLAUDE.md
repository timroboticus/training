# training (Python module)

TODO: what this module is and its place in the architecture (see the root `docs/architecture.md`).

This module follows the root `CLAUDE.md` (outside-in rule, conventions). Rules here add to it.

## Commands

- `task sync` — install deps (`EXTRAS="--extra cuda"` for GPU torch).
- `task check` — must pass before every commit (ruff, pyright, pytest).
- `task fmt` — format and autofix.
- Run anything with `uv run ...`; never `pip install` into the environment.

## Rules

- The public API is what `README.md` documents. Update it in the same change as the code.
- Code lives in `src/training/`, tests in `tests/`. Type-annotate public functions.
- Add dependencies with `uv add`; other modules are pinned by git tag or version, never local paths.
- Environments follow the Gymnasium API (`reset(seed=...)`, `step(action)`), and runs are reproducible from a seed.
- Training outputs (`runs/`, `checkpoints/`) are gitignored.
