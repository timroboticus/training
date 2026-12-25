"""Measures a practice or reads the Rust exam. A practice is a run's folder (config.toml,
robot.json, policy.bin); with `--student FILE` a whole-body student moves the robots by its own
senses, and the run is its teacher's. Practices run in plain MuJoCo on the processor unless `--card`
is given.

    funnel RUN [--student F] [--exam E.json]    how far the tries get and how they end
    physics RUN --vary physics_hz=250 --vary physics_hz=500    tries that the physics broke
    hand RUN --student F [--exam E.json]        where the hand is from the thing at touch and grip
    exam E.json [...]                           verdicts, funnel and hand of exams
    dump D.json                                 what it believed against the truth
    inputs RUN --student F --dump D.json        the exam's inputs against those of practice

`--set NAME=VALUE` changes the practice, whether it is made with it (`physics_hz=500`,
`top_m=0.3,0.42`) or has it set later (`roam=1`). `--corner` is the corner of practice that the exam
is: an aisle, low tables, the thing near the edge.
"""

import argparse
import ast
from pathlib import Path
from typing import Any

import torch

from training.gpu.diagnose import exam, inputs, practice
from training.gpu.diagnose.rollout import Pilot, on_processor, open_run

CORNER = {"aisle": 1.0, "top_m": (0.3, 0.42), "in_m": (0.05, 0.07), "roam": 1.0}


def settings(pairs: list[str]) -> dict[str, Any]:
    found = {}
    for pair in pairs:
        name, _, value = pair.partition("=")
        try:
            found[name] = ast.literal_eval(
                value.capitalize() if value in ("true", "false") else value
            )
        except (ValueError, SyntaxError):
            found[name] = value
    return found


def made(args: argparse.Namespace, more: dict[str, Any] | None = None) -> tuple[Any, Pilot]:
    changed = (CORNER if args.corner else {}) | settings(args.set) | (more or {})
    env = open_run(args.run, args.robots, changed)
    file = args.student or args.run / "policy.bin"
    return env, Pilot(env, file, own_senses=bool(args.student), helped=args.helped)


def name(args: argparse.Namespace) -> str:
    who = args.student.name if args.student else f"{args.run.name}{' helped' * args.helped}"
    return f"practice, {who}"


def show(*lines: str) -> None:
    print(*lines, sep="\n", flush=True)


def funnel(args: argparse.Namespace) -> None:
    env, pilot = made(args)
    found = practice.funnel(env, pilot, args.start, level=args.level, seed=args.seed)
    columns = {name(args): (found.count, found.stages())}
    for file in args.exam:
        tries = exam.read(file)
        columns[f"exam, {file.stem}"] = (len(tries), exam.funnel(tries))
    show(*practice.stage_table(columns), *practice.cause_lines(found))


def physics(args: argparse.Namespace) -> None:
    for vary in args.vary or [""]:
        env, pilot = made(args, settings(vary.split()))
        found = practice.funnel(env, pilot, args.start, level=args.level, seed=args.seed)
        show(practice.physics_line(vary or "as it is", found))


def hand(args: argparse.Namespace) -> None:
    env, pilot = made(args)
    found = practice.funnel(env, pilot, args.start, level=args.level, seed=args.seed)
    show(name(args), *practice.hand_lines(found.hand, found.stood))
    for file in args.exam:
        tries = exam.read(file)
        stood = torch.tensor(exam.stood(tries))
        show(f"exam, {file.stem}", *practice.hand_lines(exam.hand(tries), stood))


def exams(args: argparse.Namespace) -> None:
    columns = {}
    for file in args.files:
        tries = exam.read(file)
        columns[file.stem] = (len(tries), exam.funnel(tries))
        stood = torch.tensor(exam.stood(tries))
        show(f"{file}", *exam.report(tries), *practice.hand_lines(exam.hand(tries), stood), "")
    show(*practice.stage_table(columns))


def dump(args: argparse.Namespace) -> None:
    for file in args.files:
        found = inputs.read(file)
        show(f"{file}: {inputs.release(found)}")
        if args.every:
            show(*inputs.trace(found, args.every))


def compare(args: argparse.Namespace) -> None:
    env, pilot = made(args)
    found = inputs.read(args.dump)
    held = None if args.when == "always" else args.when == "held"
    there = inputs.rows(found, args.start_s, args.end_s, held)
    here = inputs.practised(env, pilot, args.when, args.start, level=args.level, seed=args.seed)
    show(f"{len(there)} moments of the exam, {len(here)} of practice ({args.when})")
    if not len(there) or not len(here):
        raise SystemExit("nothing to compare: another --when, or other times")
    show(*inputs.compare(found, there, here), *inputs.answers(found, pilot.network, there, here))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def practising(command: str, run: Any) -> argparse.ArgumentParser:
        p = commands.add_parser(command)
        p.set_defaults(run_it=run)
        p.add_argument("run", type=Path, help="a run's folder")
        p.add_argument("--student", type=Path, help="a whole-body student's network")
        p.add_argument("--helped", action="store_true", help="with the practice's help")
        p.add_argument("--start", default="far", help="the kind of start")
        p.add_argument("--robots", type=int, default=32)
        p.add_argument("--level", type=float, default=0.9, help="difficulty, from 0 to 1")
        p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
        p.add_argument("--corner", action="store_true", help="the exam's corner of practice")
        p.add_argument("--seed", type=int, default=5)
        p.add_argument("--card", action="store_true", help="on the graphics card, if there is one")
        return p

    for command, run in (("funnel", funnel), ("hand", hand)):
        p = practising(command, run)
        p.add_argument("--exam", type=Path, action="append", default=[], help="an exam beside it")
    p = practising("physics", physics)
    p.add_argument("--vary", action="append", metavar="'NAME=VALUE ...'", help="a setting to try")
    p = practising("inputs", compare)
    p.add_argument("--dump", type=Path, required=True)
    p.add_argument("--when", choices=list(inputs.WHEN), default="near")
    p.add_argument("--start-s", type=float, default=0.0, help="of the dump, from this time")
    p.add_argument("--end-s", type=float, default=1e9)
    p = commands.add_parser("exam")
    p.set_defaults(run_it=exams)
    p.add_argument("files", type=Path, nargs="+")
    p = commands.add_parser("dump")
    p.set_defaults(run_it=dump)
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--every", type=int, default=0, help="a line for every so many decisions")
    args = parser.parse_args()
    if not getattr(args, "card", True):
        on_processor()
    args.run_it(args)


if __name__ == "__main__":
    main()
