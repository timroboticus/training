"""What a writer gets: the facts, what is already thought and read, and the form of its answer.
The writer reasons and reads what others published. It measures nothing."""

import json

RULES = """You write the reasoning of a report on robot training. Below are the facts, which a
program gathered from the runs. You add what a program cannot: what it means.

Rules:
- Answer with one JSON object in the form at the end, and nothing else.
- Every number in your text must be in the facts. Do not work out new numbers. Shares may be
  given as per cent.
- `because` names where in the facts a claim rests, as a path such as
  `studies/NAME/compare/RUN/EXAM/difference`, or a source of yours as `research/KEY`.
- Heed every line under `cautions`. A difference within chance is not a finding. What was not
  recorded is not known: say so, and do not fill it in.
- `summary`: what this was about and what came out, in a few sentences, for someone who reads
  nothing else. `method`: what was done and why it answers the question. `results`: what the
  numbers show. `conclusion`: the answer to each study's question, or that there is none yet.
  `limits`: what the conclusion does not cover. `next`: what to do next, the most useful first.
- `theories.new`: what could be true and is worth trying next, each with the test that would show
  it. `theories.updates`: a theory under `theories` whose state the facts change, to `supported`,
  `refuted`, `open` or `dropped`.
- `research`: search the web for published work that bears on the questions, the method and the ways
  the tries failed, listed under `look for`. At most five sources that you opened and read. `url` is
  a page that shows the title (the abstract's page, not a PDF). `says` is what the source found,
  `use` is what could be tried here because of it. Leave out what is under `read before` unless it
  matters again. A theory that rests only on a source has not been tried here: its `because` names
  the source.
- Search only for what is in this brief.
"""

FORM = {
    "summary": "...",
    "method": "...",
    "results": "...",
    "conclusion": "...",
    "limits": ["..."],
    "theories": {
        "new": [{"says": "...", "because": ["studies/NAME/..."], "test": "..."}],
        "updates": [{"id": "T001", "state": "refuted", "because": ["studies/NAME/..."]}],
    },
    "research": [
        {
            "key": "short-name-2024",
            "title": "...",
            "authors": "...",
            "year": 2024,
            "url": "https://...",
            "says": "...",
            "use": "...",
        }
    ],
    "next": ["..."],
}


def look_for(report: dict) -> list[str]:
    """What is worth a search, taken from the facts."""
    found: list[str] = [card["says"] for card in report["cards"].values()]
    for study in report["studies"].values():
        found += [study["question"]] if study["question"] else []
        for run in study["runs"].values():
            if task := (run["settings"] or {}).get("task"):
                found.append(f"the practice {task}")
            for exam in run["exams"].values():
                found += list(exam.get("verdicts") or {})[:3]
    return list(dict.fromkeys(found))


def brief(report: dict, theories: dict, read: dict, refused: list[str] | None = None) -> str:
    def block(title: str, found: object) -> str:
        return f"## {title}\n\n```json\n{json.dumps(found, separators=(',', ':'))}\n```\n"

    parts = [
        RULES,
        block("facts", report),
        block("theories", theories),
        block(
            "read before", {k: {"title": v["title"], "says": v["says"]} for k, v in read.items()}
        ),
        block("look for", look_for(report)),
        block("form of the answer", FORM),
    ]
    if refused:
        parts.append(block("your last answer was refused, because", refused))
    return "\n".join(parts)
