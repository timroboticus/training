"""Runs, their exams in the Rust simulator, and the best network.

    lab runs [FOLDER]                     the runs on record
    lab status RUN                        where a run is and its latest exams
    lab record RUN [--config F] [--parent F]    put a run that is already there on record
    lab examine NETWORK [--set selection|held-out] [--first N]
    lab add EXAM.json --set NAME [--network F] [--goal G]    an exam made by hand, into the table
    lab table [--set NAME]                every exam, one line each
    lab compare OLD NEW [--stories]       the seeds that only one of two results passed
    lab story RESULT SEED                 what happened in one try
    lab window NETWORK SEED               a window on one try, counted as the exam counts
    lab clip NETWORK SEED [--around WORDS|--from S --to S] [--view side,hand,top] [--frames N]
             [--film]                     pictures of one try, counted as the exam counts
    lab clips [--clear]                   the recordings that are there; delete them all
    lab promote NETWORK                   the best, if it is better on the held-out seeds
    lab best
    lab watch FOLDER|ALIAS:FOLDER [--log FILE] [--every 60] [--once]

A result is named by its id in the table or the start of it, or is an exam's file.
"""

import argparse
import json
import subprocess
from pathlib import Path

from training.lab import clips, exam, registry
from training.lab.registry import Lab
from training.lab.watch import watch


def row(r: dict) -> str:
    return (
        f"{r['id']:38} {r['at']}  {r['network'][-34:]:34} {r['rule']:6} {r['seeds']} "
        f"passed {r['passed']:2}/{r['tries']:<2} {100 * r['low']:3.0f}-{100 * r['high']:3.0f} %  "
        f"lifted {r['lifted']:2}  fell {r['fell']:2}  faults {r['faults']}"
    )


def show_compare(lab: Lab, old: str, new: str, stories: bool) -> None:
    before, after = lab.tries(old), lab.tries(new)
    found = exam.compare(before, after)
    print(
        f"{found['seeds']} seeds that both tried: passed {found['old passed']} -> "
        f"{found['new passed']}; a split this uneven comes by chance {found['by chance']}"
    )
    for title in ("won", "lost"):
        print(f"{title}: {len(found[title])}")
        for flip in found[title]:
            print(f"  {flip['seed']}: {flip['old']}  ->  {flip['new']}")
            if stories:
                for name, tries in (("old", before), ("new", after)):
                    print(f"    {name}:", *exam.story(tries, flip["seed"]), sep="\n      ")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--lab", type=Path, help="the lab's folder ($ROBOTS_LAB, or runs/lab)")
    sub = parser.add_subparsers(dest="what", required=True)
    p = sub.add_parser("runs")
    p.add_argument("folder", type=Path, nargs="?", default=Path("runs"))
    sub.add_parser("status").add_argument("run", type=Path)
    p = sub.add_parser("record")
    p.add_argument("run", type=Path)
    p.add_argument("--config", type=Path)
    p.add_argument("--parent", type=Path)
    p = sub.add_parser("examine")
    p.add_argument("network", type=Path)
    p.add_argument("--set", default="selection")
    p.add_argument("--first", type=int, help="only the first seeds of the set")
    p.add_argument("--goal", help="instead of the settings' rule for telling where things are")
    p.add_argument("--again", action="store_true", help="even if the table has it")
    p = sub.add_parser("add")
    p.add_argument("file", type=Path)
    p.add_argument("--set", required=True)
    p.add_argument("--first", type=int)
    p.add_argument("--network", type=Path)
    p.add_argument("--goal")
    sub.add_parser("table").add_argument("--set")
    p = sub.add_parser("compare")
    p.add_argument("old")
    p.add_argument("new")
    p.add_argument("--stories", action="store_true")
    p = sub.add_parser("story")
    p.add_argument("result")
    p.add_argument("seed", type=int)
    p = sub.add_parser("window")
    p.add_argument("network", type=Path)
    p.add_argument("seed", type=int)
    p = sub.add_parser("clip")
    p.add_argument("network", type=Path)
    p.add_argument("seed", type=int)
    p.add_argument(
        "--around", help="the first line of the story with these words, 2 s before to 3 s after"
    )
    p.add_argument("--from", dest="start", type=float, help="seconds into the try")
    p.add_argument("--to", dest="end", type=float)
    p.add_argument("--view", default="side,hand", help="side, hand, top: a sheet of each")
    p.add_argument("--frames", type=int, default=12, help="moments to show")
    p.add_argument("--film", action="store_true", help="also a small GIF of that time")
    p.add_argument("--goal")
    sub.add_parser("clips").add_argument("--clear", action="store_true")
    sub.add_parser("promote").add_argument("network", type=Path)
    sub.add_parser("best")
    p = sub.add_parser("watch")
    p.add_argument("source")
    p.add_argument("--log")
    p.add_argument("--every", type=float, default=60, help="seconds between looks")
    p.add_argument("--once", action="store_true")
    args = parser.parse_args()
    try:
        act(args, Lab(args.lab))
    except (KeyError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error.args[0])) from None


def act(args: argparse.Namespace, lab: Lab) -> None:
    match args.what:
        case "runs":
            for r in registry.runs(args.folder):
                parent = (r["parent"] or {}).get("run") or (r["parent"] or {}).get("file") or "-"
                code = " ".join(f"{k} {v}" for k, v in r["code"].items())
                print(f"{r['started']}  {r['name']:24} from {parent}  on {r['machine']['host']}")
                print(f"    {code}")
        case "status":
            print(json.dumps(registry.status(args.run, lab), indent=2))
        case "record":
            registry.record_run(args.run, args.config, args.parent)
        case "examine":
            seeds = lab.settings.set(args.set, args.first)
            result = lab.examine(args.network, seeds, args.goal, args.again)
            print(f"{result['id']}: {exam.funnel(result)}\n{result['file']}")
        case "add":
            seeds = lab.settings.set(args.set, args.first)
            goal = args.goal or lab.settings.exam["goal"]
            print(row(lab.record(args.file, args.network, seeds, goal)))
        case "table":
            for r in lab.results():
                if not args.set or r["set"] == args.set:
                    print(row(r))
        case "compare":
            show_compare(lab, args.old, args.new, args.stories)
        case "story":
            print(*exam.story(lab.tries(args.result), args.seed), sep="\n")
        case "window":
            command = lab.settings.window(lab.keep(args.network).resolve(), args.seed)
            subprocess.run(command, cwd=exam.root(), env=exam.environment(), check=True)
        case "clip":
            options = clips.options(
                args.view, args.frames, args.around, args.start, args.end, args.film
            )
            made = clips.clip(lab, args.network, args.seed, options, args.goal)
            print(json.dumps(made, indent=2))
        case "clips":
            home = lab.folder / "clips"
            if args.clear:
                print(f"deleted {clips.clear(home) / 1e6:.1f} MB in {home}")
            for folder in clips.recordings(home):
                print(f"{clips.size(folder) / 1e6:7.2f} MB  {folder}")
        case "promote":
            done, told = lab.promote(args.network)
            print(told)
            raise SystemExit(0 if done else 1)
        case "best":
            print(json.dumps(lab.best(), indent=2) if lab.best() else "no best yet")
        case "watch":
            watch(lab, args.source, args.log, args.every, args.once)


if __name__ == "__main__":
    main()
