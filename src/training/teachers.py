"""Finds the best teacher of each skill among the runs, publishes it with a release, and fetches it.

    python -m training.teachers pick --release v0.15.0   # examines the runs, writes teachers.json
    python -m training.teachers pack v0.15.0 FOLDER      # the files that this release brings
    python -m training.teachers get stairs               # into runs/teacher-stairs

A teacher knows what no robot senses, such as the ground ahead. A student copies it from the robot's
own senses. `teachers.json` says which are published, and in which release each one's file is.
`configs/teachers.toml` lists the skills and their exams.
"""

import argparse
import hashlib
import io
import json
import math
import shutil
import struct
import sys
import tarfile
import tomllib
import urllib.request
from itertools import batched
from pathlib import Path
from typing import Any

SKILLS = Path("configs/teachers.toml")
RUNS = Path("runs")
"""Where `go-task robots` writes them."""
INDEX = Path("teachers.json")
URL = "https://github.com/timroboticus/training/releases/download"
FIRST, FINAL = 128, 512
"""Tries of every run, and of those that may be the best."""
LEAST = 0.5
ROBOTS = 2048
"""In one practice at a time."""


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def loads(file: Path) -> dict[str, Any]:
    return json.loads(file.read_text()) if file.exists() else {}


class Side:
    """Several networks beside each other in one practice. They take turns through the robots, as
    a practice may give the first robots something else to do than the last."""

    def __init__(self, networks: list[Any]) -> None:
        self.networks = networks

    def __call__(self, seen: Any) -> Any:
        count = len(self.networks)
        parts = [network(seen[i::count]) for i, network in enumerate(self.networks)]
        actions = seen.new_empty(len(seen), parts[0].shape[1])
        for i, part in enumerate(parts):
            actions[i::count] = part
        return actions


def exam(runs: list[Path], skill: dict[str, Any], tries: int) -> list[float | None]:
    """The share of each run's first tries that go well, all runs in one practice at a time. `None`
    for a network that does not fit the practice of today."""
    import torch  # noqa: PLC0415

    from training.gpu.curriculum import Level  # noqa: PLC0415
    from training.gpu.diagnose.rollout import Pilot, rollout  # noqa: PLC0415
    from training.gpu.robots import Network  # noqa: PLC0415
    from training.gpu.train import make_env  # noqa: PLC0415

    torch.manual_seed(5)
    config = tomllib.loads(Path(skill["config"]).read_text())
    robot = loads(today(joints(runs[0])) or runs[0] / "robot.json")
    env = make_env(config, robot, num_envs=tries * len(runs))
    everyone = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    pilot = Pilot(env, runs[0] / "policy.bin", helped=True)
    sees = env.get_observations()["policy"].shape[1]
    networks = [Network(run / "policy.bin", env.device) for run in runs]
    fits = [n.layers[0][0].shape[1] == sees for n in networks]
    if not any(fits):
        return [None] * len(runs)
    fitting = networks[fits.index(True)]
    pilot.network = Side([n if fit else fitting for n, fit in zip(networks, fits, strict=True)])

    # A practice with levels tells them how each try went. They only count here, and stay.
    told: list[Any] = []
    level = getattr(env, "level", None)
    if isinstance(level, Level):

        def count(done: Any, success: Any, counts: Any = None) -> None:
            told.append((success, everyone if counts is None else counts))

        level.update = count
    if "level" in skill:
        env.level.values.fill_(skill["level"])
        env._restart(everyone)

    won, ended = everyone & False, everyone & False

    def measure(env: Any) -> dict[str, Any]:
        return {"won": env.success()} if hasattr(env, "success") else {}

    for moment in rollout(env, pilot, skill.get("start"), measure):
        if "won" in moment.ended:
            success, counts = moment.ended["won"], everyone
        elif isinstance(level, Level):
            if not told:
                continue
            success, counts = told.pop()
        else:
            success, counts = moment.at["won"], everyone
        now = moment.done & moment.first & counts
        won |= now & success
        ended |= now
    shares = zip(won.view(tries, -1).T, ended.view(tries, -1).T, fits, strict=True)
    return [float(w.sum() / e.sum().clamp(min=1)) if fit else None for w, e, fit in shares]


def joints(run: Path) -> int:
    """Robots with other joints need other networks. A run whose robot is lost has a network that
    moves each joint."""
    if (run / "robot.json").exists():
        return len(loads(run / "robot.json")["joints"])
    data, at, rows = (run / "policy.bin").read_bytes(), 4, 0
    for _ in range(struct.unpack_from("<I", data)[0]):
        rows, columns = struct.unpack_from("<II", data, at)
        at += 8 + 4 * rows * (columns + 1)
    return rows


def today(count: int) -> Path | None:
    """The robot with so many joints as `go-task robots` writes it now: those of old runs miss what
    the practices ask for since."""
    robots = [r for r in (RUNS / "robot.json", RUNS / "robot-hands.json") if r.exists()]
    return next((r for r in robots if len(loads(r)["joints"]) == count), None)


def candidates(runs: Path, task: str) -> list[Path]:
    """The runs that practised `task`, newest first, each network once."""
    found = {}
    for file in sorted(
        (f for deep in ("*", "*/*") for f in runs.glob(f"{deep}/policy.bin")),
        key=lambda f: f.stat().st_mtime,
    ):
        run = file.parent
        if not (run / "config.toml").exists():
            continue
        if tomllib.loads((run / "config.toml").read_text()).get("task") == task:
            found[sha(file.read_bytes())] = run
    return list(found.values())[::-1]


def examined(
    group: list[Path], skill: dict[str, Any], tries: int, known: Path
) -> list[tuple[float, Path]]:
    """The best first; of equal ones, in the order they came in. What was examined is remembered."""
    asked = json.dumps(skill, sort_keys=True) + Path(skill["config"]).read_text() + str(tries)
    keys = {run: sha((run / "policy.bin").read_bytes() + asked.encode()) for run in group}
    results = loads(known)
    new = [run for run in group if keys[run] not in results]
    for some in batched(new, ROBOTS // tries):
        for run, score in zip(some, exam(list(some), skill, tries), strict=True):
            print(f"  {run}: {'does not fit' if score is None else f'{100 * score:.0f} %'}")
            results[keys[run]] = score
        known.write_text(json.dumps(results, indent=1))
        sys.stdout.flush()
    found = [(results[keys[run]], run) for run in group if results[keys[run]] is not None]
    return sorted(found, key=lambda f: -f[0])


def noise(a: float, b: float, tries: int) -> float:
    """How far two shares may be apart by chance."""
    return 2 * math.sqrt((a * (1 - a) + b * (1 - b)) / tries)


def equal(found: list[tuple[float, Path]], tries: int) -> list[tuple[float, Path]]:
    """The best, and those that are as good but for chance."""
    best = max((score for score, _ in found), default=0.0)
    return [f for f in found if best - f[0] <= noise(best, f[0], tries)]


def choose(
    finalists: list[tuple[float, Path]], published: str, tries: int = FINAL
) -> tuple[float, Path]:
    """The best. Of equal ones: what is published, else one that can be trained further, else the
    newest, which comes first."""
    return max(
        equal(finalists, tries),
        key=lambda f: (
            sha((f[1] / "policy.bin").read_bytes()) == published,
            (f[1] / "model.pt").exists(),
        ),
    )


def pick(runs: Path, release: str, only: list[str]) -> None:
    index, known = loads(INDEX), runs / "teachers-examined.json"
    for name, skill in skills().items():
        if only and name not in only:
            continue
        task = tomllib.loads(Path(skill["config"]).read_text())["task"]
        named = skill.pop("run", None)
        bodies: dict[int, list[Path]] = {}
        for run in candidates(runs, task):
            bodies.setdefault(joints(run), []).append(run)
        for count, group in bodies.items():
            title = f"{name}-{count}"
            print(f"{title}: {len(group)} runs", flush=True)
            if not today(count):
                print("  no robot has so many joints any more")
                continue
            first = examined(group, skill, FIRST, known)

            def best(
                title: str, some: list[tuple[float, Path]], skill: dict[str, Any] = skill
            ) -> Path | None:
                final = examined([run for _, run in equal(some, FIRST)], skill, FINAL, known)
                final = [f for f in final if f[0] >= skill.get("least", LEAST)]
                if not final:
                    print("  none is good enough")
                    return None
                score, run = choose(final, index.get(title, {}).get("policy", ""))
                print(f"  {title} is {run.name}: {100 * score:.0f} %")
                enter(index, title, run, skill["says"], score, release, runs)
                return run

            chosen = best(title, [f for f in first if named in (None, f[1].name)])
            # The best is worth copying. Who wants to go on training needs one that kept its model.
            if chosen and not (chosen / "model.pt").exists():
                best(f"{title}-further", [f for f in first if (f[1] / "model.pt").exists()])
    for title, student in tomllib.loads(SKILLS.read_text()).get("students", {}).items():
        run = runs / student["run"]
        if (run / "policy.bin").exists() and (not only or title in only):
            enter(index, title, run, student["says"], student["went_well"], release, runs)


def enter(
    index: dict[str, Any],
    title: str,
    run: Path,
    says: str,
    score: float,
    release: str,
    runs: Path,
) -> None:
    policy = sha((run / "policy.bin").read_bytes())
    if policy == index.get(title, {}).get("policy"):
        return
    data = packed(run)
    kept(runs, sha(data)).parent.mkdir(exist_ok=True)
    kept(runs, sha(data)).write_bytes(data)
    index[title] = {
        "says": says,
        "joints": joints(run),
        "went well": round(score, 3),
        "trains further": (run / "model.pt").exists(),
        "run": run.name,
        "release": release,
        "policy": policy,
        "file": sha(data),
    }
    INDEX.write_text(json.dumps(index, indent=2) + "\n")


def packed(run: Path) -> bytes:
    """A run's files as a `.tar`, the same bytes each time. Without your folders' names, and
    without the robot: `go-task robots` writes it."""
    out, home = io.BytesIO(), str(Path.home()).encode()
    with tarfile.open(fileobj=out, mode="w") as tar:
        for name in ("policy.bin", "model.pt", "config.toml"):
            file = run / name
            if file.exists():
                data = file.read_bytes()
                if name == "config.toml":
                    data = data.replace(home + b"/", b"")
                if home in data:
                    raise SystemExit(f"{file} names a folder of yours")
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    return out.getvalue()


def kept(runs: Path, file: str) -> Path:
    return runs / "teachers" / f"{file}.tar"


def pack(runs: Path, release: str, folder: Path) -> None:
    for name, teacher in loads(INDEX).items():
        if teacher["release"] == release:
            shutil.copy(kept(runs, teacher["file"]), folder / f"teacher-{name}.tar")


def get(names: list[str], runs: Path) -> None:
    index = loads(INDEX)
    if not names:
        for name, t in index.items():
            print(f"{name:<18} {100 * t['went well']:>3.0f} %  {t['says']}")
    for name in names:
        if name not in index:
            raise SystemExit(f"no teacher {name}: {', '.join(index)}")
        folder = runs / f"teacher-{name}"
        if folder.exists():
            raise SystemExit(f"{folder} is there already")
        with urllib.request.urlopen(f"{URL}/{index[name]['release']}/teacher-{name}.tar") as file:
            data = file.read()
        if sha(data) != index[name]["file"]:
            raise SystemExit(f"{name}: not the file that was published")
        folder.mkdir(parents=True)
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            tar.extractall(folder, filter="data")
        print(folder)


def skills() -> dict[str, dict[str, Any]]:
    return tomllib.loads(SKILLS.read_text())["skills"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    does = parser.add_subparsers(dest="does", required=True)
    picks = does.add_parser("pick")
    picks.add_argument("--release", required=True)
    picks.add_argument("skills", nargs="*")
    packs = does.add_parser("pack")
    packs.add_argument("release")
    packs.add_argument("folder", type=Path)
    does.add_parser("get").add_argument("names", nargs="*")
    args = parser.parse_args()
    if args.does == "pick":
        pick(args.runs, args.release, args.skills)
    elif args.does == "pack":
        pack(args.runs, args.release, args.folder)
    else:
        get(args.names, args.runs)


if __name__ == "__main__":
    main()
