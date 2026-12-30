"""What to be careful about in a study's numbers, worked out from them, so that whoever writes its
conclusion does not have to find it."""

from training.lab.registry import Lab

FEW = 50
"""Tries below which an exam says little."""
LOOKS = 20
"""Exams on the held-out seeds after which they have been looked at too often to be held out."""


def cautions(study: dict, lab: Lab | None = None) -> list[dict]:
    found: dict[tuple[str, str], dict] = {}

    def say(about: str, kind: str, says: str) -> None:
        """The same thing about many runs is said once, with their names."""
        told = found.setdefault((kind, says), {"about": [], "kind": kind, "says": says})
        told["about"].append(about)

    runs, baselines, decides = study["runs"], study["baselines"], study["exam"]
    if not study["question"]:
        say("study", "no question", "no question was written down before the runs")
    if not runs:
        say("study", "no runs", "no run of this study was found")
    for baseline in sorted({b for b in baselines.values() if b and b not in runs}):
        say("study", "no baseline", f"the baseline {baseline} was not found")
    if decides and not any(decides in r["exams"] for r in runs.values()):
        say("study", "no exam", f"no run took the exam that decides, {decides}")
    if alone := [arm[0] for arm in study["arms"] if len(arm) == 1]:
        say(
            "study",
            "ran once",
            f"ran once, so how much two equal runs differ is unknown: {', '.join(alone[:12])}",
        )

    for name, run in runs.items():
        if run["missing"]:
            say(name, "not recorded", "not recorded: " + ", ".join(run["missing"]))
        if run["ended"] and run["ended"]["why"] != "time":
            say(name, "stopped early", f"stopped early: {run['ended']['why']}")
        if dirty := [m for m, commit in (run["code"] or {}).items() if commit.endswith("+")]:
            say(name, "unsaved code", "ran on code that was not committed: " + ", ".join(dirty))
        if run["never_moved"]:
            say(name, "never moved", "reward terms never moved: " + ", ".join(run["never_moved"]))
        for exam, told in run["exams"].items():
            if "share" in told and told["tries"] < FEW:
                say(name, "few tries", f"{exam} has only {told['tries']} tries")

    for name, exams in study["compare"].items():
        changed = [k for k in study["differ"][name] if not k.endswith("seed")]
        if other := [k.removeprefix("code/") for k in changed if k.startswith("code/")]:
            say(name, "other code", "ran on other code than the baseline: " + ", ".join(other))
        changed = [k for k in changed if not k.startswith("code/")]
        if len(changed) > 1:
            say(
                name,
                "several changes",
                f"{len(changed)} things differ from the baseline, so a difference can't be put "
                f"down to one of them: {', '.join(changed[:12])}",
            )
        base = runs[baselines[name]]["exams"]
        for exam, told in exams.items():
            if told["beyond_chance"] is None:
                say(name, "chance unknown", f"{exam}: one try each, so chance can't be told")
            elif not told["beyond_chance"]:
                say(
                    name,
                    "within chance",
                    f"{exam}: {told['difference']:+.3f} from the baseline is within what chance "
                    f"gives ({told['chance']:.3f})",
                )
            if told["same_tries"] is None:
                say(name, "tries unknown", f"{exam}: whether both had the same tries is unknown")
            elif told["same_tries"] < min(runs[name]["exams"][exam]["tries"], base[exam]["tries"]):
                say(name, "other tries", f"{exam}: only {told['same_tries']} tries are the same")

    if lab:
        looks = sum(r["set"] == "held-out" for r in lab.results())
        if looks > LOOKS:
            say("study", "held-out worn", f"the held-out seeds were looked at {looks} times")
    return list(found.values())
