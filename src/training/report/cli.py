"""Reports of what was measured.

    report runs/a [runs/b ...]      settings, code and reward terms of runs side by side
    report new NAME                 studies/NAME.toml to fill in, before its runs
    report study NAME               reports/studies/NAME/: report.json, report.md, brief.md
    report release v0.19.0          reports/v0.19.0/: the networks it publishes and the new studies
    report write FOLDER             the reasoning, from the program in $ROBOTS_WRITER
    report check FOLDER             whether its reasoning.json holds to the facts
    report accept FOLDER            its theories and sources into reports/
    report theories                 what is thought so far

`study` and `release` also write, check and accept the reasoning if there is a writer, and keep
reasoning that still holds to the facts.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from training import teachers
from training.lab.registry import STUDIES, Lab
from training.report import brief, compare, release, render, study, theories, write

MADE = ("new", "study", "release", "write", "check", "accept", "theories")


def finish(folder: Path, reports: Path, offline: bool) -> list[str]:
    """The Markdown of a folder's report, with its reasoning if that holds to the facts."""
    report = json.loads((folder / "report.json").read_text())
    file = folder / "reasoning.json"
    reasoning = json.loads(file.read_text()) if file.exists() else None
    refused = write.check(report, reasoning, reports, offline) if reasoning else []
    if refused:
        reasoning = None
    (folder / "report.md").write_text(render.markdown(report, reasoning, refused))
    if report["kind"] == "release":
        home = teachers.URL.rsplit("/", 2)[0]
        link = f"{home}/blob/{report['name']}/{reports.name}/{folder.name}/report.md"
        (folder / "notes.md").write_text(render.notes(report, reasoning, link))
    print(folder / "report.md", *(f"  refused: {why}" for why in refused), sep="\n")
    return refused


def make(report: dict, folder: Path, reports: Path, offline: bool) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    known, read = theories.load(reports), theories.load(reports, "research")
    (folder / "brief.md").write_text(brief.brief(report, known, read))
    file = folder / "reasoning.json"
    # Reasoning that still holds to the facts is kept: `report write` asks for it anew.
    if file.exists() and not write.check(report, json.loads(file.read_text()), reports, True):
        print("  reasoning kept: it holds to these facts")
    else:
        for why in write.write(folder, reports, offline):
            print(f"  reasoning not written: {why}")
        if not os.environ.get("ROBOTS_WRITER") and file.exists():
            print("  the reasoning that is there no longer holds: the report says why")
        elif file.exists():
            reasoning = json.loads(file.read_text())
            print(*theories.accept(reports, folder.name, reasoning), sep="\n")
    finish(folder, reports, offline)


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] not in MADE and not sys.argv[1].startswith("-"):
        compare.main()
        return
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--lab", type=Path, help="the lab's folder ($ROBOTS_LAB, or runs/lab)")
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--offline", action="store_true", help="don't open the sources' pages")
    sub = parser.add_subparsers(dest="what", required=True)
    for name in ("new", "study", "release"):
        sub.add_parser(name).add_argument("name")
    for name in ("write", "check", "accept"):
        sub.add_parser(name).add_argument("folder", type=Path)
    sub.add_parser("theories")
    args = parser.parse_args()
    lab = Lab(args.lab) if args.lab or (args.runs / "lab").exists() else None
    match args.what:
        case "new":
            print(study.new(args.name))
        case "study":
            told = study.report(args.name, args.runs, lab, STUDIES, args.reports)
            report = {k: told[k] for k in ("schema", "kind", "name", "made")}
            report |= {"cards": {}, "studies": {args.name: told}}
            make(report, args.reports / "studies" / args.name, args.reports, args.offline)
        case "release":
            report = release.report(args.name, args.runs, lab, STUDIES, args.reports)
            make(report, args.reports / args.name, args.reports, args.offline)
        case "write":
            if refused := write.write(args.folder, args.reports, args.offline):
                raise SystemExit("\n".join(refused))
            finish(args.folder, args.reports, args.offline)
        case "check":
            if finish(args.folder, args.reports, args.offline):
                raise SystemExit(1)
        case "accept":
            reasoning = json.loads((args.folder / "reasoning.json").read_text())
            report = json.loads((args.folder / "report.json").read_text())
            if refused := write.check(report, reasoning, args.reports, args.offline):
                raise SystemExit("\n".join(refused))
            print(*theories.accept(args.reports, args.folder.name, reasoning), sep="\n")
        case "theories":
            for number, theory in theories.load(args.reports).items():
                print(f"{number} {theory['state']:9} {theory['says']}")
                print(f"     {theory['rests_on']}; to try it: {theory['test']}")


if __name__ == "__main__":
    main()
