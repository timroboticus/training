"""Run settings, read from a TOML file."""

import importlib
import json
import re
import shutil
import sys
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import robots_gym
from robots_gym import GoalTask, Task, WorldConfig

ROBOTS: Mapping[str, Path] = {
    name: value for name, value in vars(robots_gym).items() if isinstance(value, Path)
}
"""Robots that come with robots-gym, such as `ROVER_PI`."""


@dataclass(frozen=True)
class RunConfig:
    seed: int = 0
    total_steps: int = 1_000_000
    num_envs: int = 64
    frame_stack: int = 4
    device: str = "auto"
    world: dict[str, Any] = field(default_factory=dict)
    task: dict[str, Any] = field(default_factory=dict)
    policy: dict[str, Any] = field(default_factory=dict)
    ppo: dict[str, Any] = field(default_factory=dict)
    folder: Path = Path()
    """Where the config file is: its paths and task module are relative to this."""

    @classmethod
    def load(cls, path: Path) -> "RunConfig":
        return cls(**tomllib.loads(path.read_text()), folder=path.parent.resolve())

    def world_config(self) -> WorldConfig:
        settings: dict[str, Any] = {
            k: tuple(v) if isinstance(v, list) else v for k, v in self.world.items()
        }
        if "robot" in settings:
            name = settings["robot"]
            robot = ROBOTS.get(name, self.folder / name)
            if not robot.is_file():
                known = ", ".join(sorted(ROBOTS))
                raise ValueError(f"[world] robot: there is no file {robot}; built in are {known}")
            settings["robot"] = robot
        if "parts_dirs" in settings:
            settings["parts_dirs"] = tuple(str(self.folder / d) for d in settings["parts_dirs"])
        return WorldConfig(**settings)

    def task_module(self) -> Path | None:
        """The module or package of `[task] type`, if it sits next to the config file."""
        name = self.task.get("type", "").partition(":")[0].partition(".")[0]
        candidates = (self.folder / f"{name}.py", self.folder / name) if name else ()
        return next((path for path in candidates if path.exists()), None)

    def make_task(self) -> Task:
        arguments = dict(self.task)
        kind = arguments.pop("type", None)
        if kind is None:
            return GoalTask(**arguments)
        module, _, name = kind.partition(":")
        if not module or not name:
            raise ValueError(f'[task] type must look like "package.module:Class", got "{kind}"')
        if self.task_module() and str(self.folder) not in sys.path:
            sys.path.insert(0, str(self.folder))
        return getattr(importlib.import_module(module), name)(**arguments)


def copy_inputs(config_path: Path, run: Path) -> None:
    """Copies the config and the files it names into the run folder."""
    config = RunConfig.load(config_path)
    world = config.world_config()
    copies: dict[str, Any] = {}
    if "robot" in config.world:
        copies["robot"] = "robot.ron"
    if world.parts_dirs:
        copies["parts_dirs"] = [f"parts_dirs/{i}" for i in range(len(world.parts_dirs))]
    text = _with_world_values(config_path.read_text(), copies)

    run.mkdir(parents=True)
    (run / "config.toml").write_text(text)
    if "robot" in copies:
        shutil.copy(world.robot, run / "robot.ron")
        # The body of an arm, or networks that a robot comes with.
        extras = Path(world.robot).with_suffix("")
        if extras.is_dir():
            shutil.copytree(extras, run / "robot")
    for source, copy in zip(world.parts_dirs, copies.get("parts_dirs", ()), strict=True):
        # Only what the engine loads: the folder may be a whole project, even the one holding runs/.
        for file in (Path(source, "materials.ron"), *Path(source, "parts").glob("*.ron")):
            if file.exists():
                target = run / copy / file.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(file, target)
        (run / copy / "parts").mkdir(parents=True, exist_ok=True)
    if module := config.task_module():
        if module.is_dir():
            shutil.copytree(module, run / module.name, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy(module, run)


def _with_world_values(text: str, values: dict[str, Any]) -> str:
    """Changes settings under `[world]` in the text itself, which keeps comments.

    A match may be a comment or another section's key, so each is tried until the file parses to
    exactly the wanted settings.
    """
    for key, value in values.items():
        wanted = tomllib.loads(text)
        wanted["world"][key] = value
        pattern = rf"""\b{key}["']?\s*=\s*("(?:\\.|[^"\\\n])*"|'[^'\n]*'|\[[^\]]*\])"""
        for match in re.finditer(pattern, text):
            changed = text[: match.start(1)] + json.dumps(value) + text[match.end(1) :]
            try:
                found = tomllib.loads(changed) == wanted
            except tomllib.TOMLDecodeError:
                continue
            if found:
                text = changed
                break
        else:
            raise ValueError(f"can't find a plain `{key} = ...` under [world] in the config")
    return text
