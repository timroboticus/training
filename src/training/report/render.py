"""A report as Markdown: the tables come from `report.json`, the prose from `reasoning.json` if a
writer made one. The same files give the same text."""

from typing import Any


def table(head: list[str], rows: list[list[Any]]) -> list[str]:
    def line(cells: list[Any]) -> str:
        return "| " + " | ".join("-" if c is None else str(c) for c in cells) + " |"

    return [line(head), line(["---"] * len(head)), *(line(r) for r in rows), ""]


def percent(share: float | None) -> str | None:
    return None if share is None else f"{100 * share:.0f} %"


def passed(exam: dict) -> str | None:
    return f"{exam['passed']} of {exam['tries']}" if exam.get("tries") else None


def cards(found: dict[str, dict]) -> list[str]:
    rows = []
    for name, card in found.items():
        before = card["before"]
        rows.append(
            [
                f"`{name}`",
                card["says"],
                card["joints"],
                passed(card["exam"]) or percent(card["exam"]["share"]),
                likely(card["exam"]),
                f"{percent(before['went well'])} ({before['release']})" if before else None,
                card["run"]["name"] if card["run"] else None,
            ]
        )
    head = ["Network", "Does", "Joints", "Went well", "Likely (95 %)", "Before", "Run"]
    lines = table(head, rows)
    for name, card in found.items():
        run, size = card["run"] or {}, (card["run"] or {}).get("network") or {}
        lines += [
            f"### `{name}`",
            "",
            f"Fetch it with `{card['fetch']}`. sha256 `{card['policy']}`.",
        ]
        if size:
            lines.append(
                f"{size['inputs']} inputs, {size['outputs']} outputs, {size['parameters']} "
                f"parameters, {size['macs']} multiply-accumulates a decision."
            )
        if run.get("lineage"):
            lines.append("Came from: " + " > ".join([*run["lineage"], run["name"]]) + ".")
        if card["worst"]:
            weak = [f"{w['kind']} ({passed(w)}, {w['exam']})" for w in card["worst"]]
            lines.append("Weakest at: " + "; ".join(weak) + ".")
        if run.get("missing"):
            lines.append("Not recorded: " + ", ".join(run["missing"]) + ".")
        lines.append("")
    return lines


def method(name: str, study: dict) -> list[str]:
    lines = [f"### {name}", "", f"Question: {study['question'] or 'not written down'}", ""]
    if study["expects"]:
        lines += [f"Expected: {study['expects']}", ""]
    if study["known"]:
        lines += [f"Known beforehand: {study['known']}", ""]
    hows = {
        (exam, told["how"])
        for run in study["runs"].values()
        for exam, told in run["exams"].items()
        if told.get("how")
    }
    lines += [f"- `{exam}`: {how}" for exam, how in sorted(hows)] + ([""] if hows else [])
    for number, theory in study["tests"].items():
        lines += [f"Tries {number} ({theory['state']}): {theory['says']}", ""]
    rows = []
    for run in study["runs"].values():
        ended = run["ended"] or {}
        machine = study["same_in_every_run"].get("machine", {}) | (run["machine"] or {})
        rows.append(
            [
                run["name"],
                study["baselines"][run["name"]] or "is a baseline",
                (run["parent"] or {}).get("run"),
                (run["teacher"] or {}).get("run"),
                run["started"],
                ended.get("minutes"),
                ended.get("rounds"),
                ended.get("why"),
                machine.get("gpu") or machine.get("cores"),
                run["note"],
            ]
        )
    head = [
        "Run",
        "Against",
        "From",
        "Teacher",
        "Started",
        "Minutes",
        "Rounds",
        "Ended by",
        "Machine",
        "Note",
    ]
    lines += table(head, rows)
    rows = [
        [run, f"`{key}`", f"`{told['baseline']}`", f"`{told['run']}`"]
        for run, changed in study["differ"].items()
        for key, told in changed.items()
    ]
    if rows:
        lines += ["What differs from the baseline:", ""]
        lines += table(["Run", "What", "Baseline", "Run"], rows)
    return lines


def value(exam: dict) -> str:
    """An exam's number as a reader takes it in: a share in per cent, a measure with its unit."""
    if "share" in exam:
        return f"{passed(exam)}, {percent(exam['share'])}"
    return f"{exam['mean']:g} {exam.get('unit') or ''}".strip()


def likely(exam: dict) -> str | None:
    if exam.get("low") is None:
        return None
    if "share" in exam:
        return f"{100 * exam['low']:.0f}-{100 * exam['high']:.0f} %"
    return f"{exam['low']:g} to {exam['high']:g}"


def results(name: str, study: dict) -> list[str]:
    lines = [f"### {name}", ""]
    exams = sorted({e for run in study["runs"].values() for e in run["exams"]})
    for exam in exams:
        rows = []
        for run in study["runs"].values():
            if told := run["exams"].get(exam):
                held = study["compare"].get(run["name"], {}).get(exam, {})
                chance = held.get("chance")
                rows.append(
                    [
                        run["name"],
                        value(told),
                        told["tries"],
                        likely(told),
                        f"{held['difference']:+g}" if held else None,
                        (f"{chance:g}" if chance is not None else "unknown") if held else None,
                        f"+{held['now_passes']} -{held['no_longer_passes']}, p {held['by_chance']}"
                        if held.get("same_tries")
                        else None,
                        told.get("fell"),
                    ]
                )
        decides = " (the exam that decides)" if exam == study["exam"] else ""
        lines += [f"`{exam}`{decides}:", ""]
        head = ["Run", "Result", "Tries", "Likely (95 %)", "Against baseline", "Chance reaches"]
        lines += table([*head, "Same tries: better, worse", "Fell"], rows)
        if over := study["across"].get(exam):
            lines += [
                f"Of {over['runs']} runs held against a baseline: {over['better']} better, "
                f"{over['worse']} worse, {over['within_chance']} within chance or unknown; "
                f"{over['mean_difference']:+g} on average. The runs of {over['baselines_better']} "
                f"of {over['baselines']} baselines are better on average.",
                "",
            ]
        ends = {r["name"]: r["exams"].get(exam, {}).get("verdicts") for r in study["runs"].values()}
        for run, verdicts in ends.items():
            if verdicts:
                told = ", ".join(f"{count} {verdict}" for verdict, count in verdicts.items())
                lines += [f"How the tries of {run} ended: {told}.", ""]
    if not exams:
        lines += ["No exam was found.", ""]
    hours = "not recorded" if study["hours"] is None else f"{study['hours']} hours"
    lines += [f"Machine time: {hours}.", ""]
    return lines


def prose(reasoning: dict | None, key: str) -> list[str]:
    if not reasoning or not reasoning.get(key):
        return []
    found = reasoning[key]
    return [*(f"- {item}" for item in found), ""] if isinstance(found, list) else [found, ""]


def reasoned(reasoning: dict) -> list[str]:
    lines = ["## Conclusion", "", *prose(reasoning, "conclusion")]
    lines += ["## Limits", "", *prose(reasoning, "limits")]
    theories = reasoning.get("theories", {})
    if theories.get("new") or theories.get("updates"):
        lines += ["## Theories", ""]
        for theory in theories.get("new", []):
            lines.append(f"- New: {theory['says']} Because: {', '.join(theory['because'])}.")
            lines.append(f"  To try it: {theory.get('test') or 'not said'}")
        for update in theories.get("updates", []):
            because = ", ".join(update["because"])
            lines.append(f"- {update['id']} is now {update['state']}. Because: {because}.")
        lines.append("")
    if reasoning.get("research"):
        lines += ["## From other people's work, not measured here", ""]
        for source in reasoning["research"]:
            who = ", ".join(str(source[k]) for k in ("authors", "year") if source.get(k))
            lines.append(f"- [{source['title']}]({source['url']}) ({who}), `{source['key']}`.")
            lines.append(f"  It says: {source['says']}")
            lines.append(f"  For us: {source['use']}")
        lines.append("")
    return [*lines, "## Next", "", *prose(reasoning, "next")]


def markdown(report: dict, reasoning: dict | None = None, refused: list[str] | None = None) -> str:
    title = "what was measured" if report["kind"] == "release" else "a study"
    lines = [f"# {report['name']}: {title}", "", f"Made {report['made']}.", ""]
    if reasoning:
        lines += ["## Summary", "", *prose(reasoning, "summary")]
    else:
        lines += ["The reasoning is not written: the tables below are all there is.", ""]
        lines += [*(f"- {why}" for why in refused or []), *([""] if refused else [])]
    if report["cards"]:
        lines += ["## Published networks", "", *cards(report["cards"])]
    if report["studies"]:
        lines += ["## Method", "", *prose(reasoning, "method")]
        for name, study in report["studies"].items():
            lines += method(name, study)
        lines += ["## Results", "", *prose(reasoning, "results")]
        for name, study in report["studies"].items():
            lines += results(name, study)
        lines += ["## To be careful about", ""]
        for name, study in report["studies"].items():
            for c in study["cautions"]:
                about = ", ".join(c["about"][:6]) + (" and others" if len(c["about"]) > 6 else "")
                lines.append(f"- {c['says']} ({name}: {len(c['about'])}: {about})")
        lines.append("")
    if reasoning:
        lines += reasoned(reasoning)
    return "\n".join(lines).rstrip() + "\n"


def notes(report: dict, reasoning: dict | None, link: str) -> str:
    """What the release's page says."""
    lines = prose(reasoning, "summary") + prose(reasoning, "conclusion")
    if report["cards"]:
        lines += cards(report["cards"])[: len(report["cards"]) + 3]
    return "\n".join([*lines, f"The whole report: {link}"]) + "\n"
