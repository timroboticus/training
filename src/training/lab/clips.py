"""Pictures of one try of the Rust exam, for a reader that cannot watch a window: the example draws
the moments, here they become sheets with the time and the story under each, and old recordings go.

Recordings are large, so they live in one folder (`clips` in the lab's), every recording first
deletes those that are too old or too many, and the single pictures go once their sheet is made.
"""

import json
import shutil
import subprocess
import textwrap
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from training.lab import exam
from training.lab.registry import Lab, sha

COLUMNS = 4
# An image reader shrinks a picture that is larger than about this (points).
SHEET_HIGH = 1200
LETTER = 13
LINES = 3
NOTES = {
    "side": "from the right of the lane and above, the whole robot",
    "top": "from above, the lane from left to right",
    "hand": "the thing to carry and 25 cm around it, true to scale: above, from the right of the "
    "lane with what stands before it cut away; below, from above. The bar is 5 cm",
}


def size(folder: Path) -> int:
    return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())


def recordings(folder: Path) -> list[Path]:
    """Oldest first."""
    found = [f for f in folder.glob("*/") if f.is_dir()]
    return sorted(found, key=lambda f: f.stat().st_mtime)


def prune(folder: Path, hours: float, megabytes: float, now: float | None = None) -> list[Path]:
    """Deletes the recordings older than `hours`, then the oldest until the rest is under
    `megabytes`. Returns what went.
    """
    now = time.time() if now is None else now
    kept = recordings(folder)
    gone = [f for f in kept if now - f.stat().st_mtime > hours * 3600]
    kept = [f for f in kept if f not in gone]
    sizes = {f: size(f) for f in kept}
    while kept and sum(sizes[f] for f in kept) > megabytes * 1e6:
        gone.append(kept.pop(0))
    for f in gone:
        shutil.rmtree(f)
    return gone


def clear(folder: Path) -> int:
    """Deletes every recording. Returns how many bytes that were."""
    freed = size(folder) if folder.exists() else 0
    shutil.rmtree(folder, ignore_errors=True)
    return freed


def caption(at: float, story: list) -> str:
    """When a picture is of, and the line of the story nearest to then with its own time."""
    if not story:
        return f"{at:.2f} s"
    told, what = min(story, key=lambda line: abs(line[0] - at))
    apart = round(at - told, 2)
    when = f"{abs(apart):.2f} s {'after' if apart > 0 else 'before'}" if apart else "at"
    return f"{at:.2f} s: {when} {told:.2f} {what}"


def sheets(folder: Path, view: str, frames: list[dict], story: list, title: str) -> list[Path]:
    """The pictures of one view on sheets, each with its caption below. Deletes the pictures."""
    font = ImageFont.load_default(LETTER)
    pictures = [Image.open(folder / f["file"]).convert("RGB") for f in frames]
    wide, high = pictures[0].size
    cell = high + LINES * (LETTER + 3) + 6
    head = 2 * (LETTER + 3) + 8
    letters = int(wide / (0.52 * LETTER))
    rows = max(1, (SHEET_HIGH - head) // cell)
    pages = [
        range(i, min(i + rows * COLUMNS, len(frames)))
        for i in range(0, len(frames), rows * COLUMNS)
    ]
    made = []
    for number, page in enumerate(pages, 1):
        columns = min(COLUMNS, len(page))
        sheet = Image.new("RGB", (wide * columns, head + cell * -(-len(page) // COLUMNS)), "white")
        draw = ImageDraw.Draw(sheet)
        part = f"  [{number} of {len(pages)}]" if len(pages) > 1 else ""
        draw.text((4, 3), f"{title}{part}\n{view}: {NOTES.get(view, '')}", fill="black", font=font)
        for place, i in enumerate(page):
            x, y = wide * (place % COLUMNS), head + cell * (place // COLUMNS)
            sheet.paste(pictures[i], (x, y))
            if bar := frames[i].get("bar_px"):
                draw.line((x + 8, y + 10, x + 8 + bar, y + 10), fill="black", width=3)
            draw.rectangle((x, y, x + wide - 1, y + high - 1), outline="black")
            lines = textwrap.wrap(caption(frames[i]["time"], story), letters)[:LINES]
            draw.text((x + 4, y + high + 3), "\n".join(lines), fill="black", font=font)
        name = f"{view}.png" if len(pages) == 1 else f"{view}-{number}.png"
        sheet.save(folder / name, optimize=True)
        made.append(folder / name)
    for f in frames:
        (folder / f["file"]).unlink()
    return made


def film(folder: Path, count: int, hz: float) -> Path | None:
    """The small pictures as one GIF. Deletes the pictures."""
    if not count:
        return None
    files = [f"film-{i:05}.png" for i in range(count)]
    pictures = [Image.open(folder / f).convert("P", palette=Image.Palette.ADAPTIVE) for f in files]
    out = folder / "clip.gif"
    pictures[0].save(out, save_all=True, append_images=pictures[1:], duration=1000 / hz, loop=0)
    for f in files:
        (folder / f).unlink()
    return out


def examined(lab: Lab, digest: str, goal: str, seed: int) -> tuple[str, list] | None:
    """The newest exam on record of this network with this rule that has the seed: its id and the
    try's story.
    """
    for r in reversed(lab.results()):
        if r["id"].startswith(digest) and r["rule"] == goal and Path(r["file"]).exists():
            for t in lab.tries(r):
                if t["seed"] == seed:
                    return r["id"], t.get("story", [])
    return None


def options(
    views: str = "side,hand",
    frames: int = 12,
    around: str | None = None,
    start: float | None = None,
    end: float | None = None,
    film: bool = False,
) -> list[str]:
    """What the example's `--clip` takes besides the try."""
    named = {"--around": around, "--from": start, "--to": end}
    found = ["--view", views, "--frames", str(frames)]
    found += [str(p) for name, value in named.items() if value is not None for p in (name, value)]
    return found + ["--film"] * film


def clip(
    lab: Lab,
    network: Path,
    seed: int,
    options: list[str],
    goal: str | None = None,
) -> dict:
    """Runs one try again as the exam counts it and returns the sheets' files, its story and
    verdict, and whether the story is that of the exam on record. `options` go to the example:
    `--view side,hand,top`, `--around WORDS` or `--from S --to S`, `--frames N`, `--film`.
    """
    limits = lab.settings.clips
    home = lab.folder / "clips"
    home.mkdir(parents=True, exist_ok=True)
    prune(home, limits["hours"], limits["megabytes"])
    goal = goal or lab.settings.exam["goal"]
    kept = lab.keep(network).resolve()
    folder = (home / f"{kept.stem}-{seed}-{time.strftime('%H%M%S')}").resolve()
    command = lab.settings.clip(folder, kept, seed, goal, options)
    try:
        done = subprocess.run(
            command, cwd=exam.found_root(), env=exam.environment(), capture_output=True, text=True
        )
        if done.returncode:
            raise RuntimeError(f"no clip ({done.returncode}): {done.stderr.strip()[-2000:]}")
        about = json.loads((folder / "clip.json").read_text())
        record = about["record"]
        story = record.get("story", [])
        name = f"seed {seed}, {network.name} ({sha(network)[:10]}), {goal}"
        title = (
            f"{name}: {record.get('verdict') or ('passed' if record['passed'] else 'not passed')}"
        )
        made = []
        for view in dict.fromkeys(f["view"] for f in about["frames"]):
            frames = [f for f in about["frames"] if f["view"] == view]
            made += sheets(folder, view, frames, story, title)
        gif = film(folder, about["film"], about["film_hz"])
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    on_record = examined(lab, kept.stem, goal, seed)
    prune(home, limits["hours"], limits["megabytes"])
    return {
        "sheets": [str(f) for f in made],
        "film": str(gif) if gif else None,
        "from": about["from"],
        "to": about["to"],
        "story": [f"{at:6.2f} s  {what}" for at, what in story],
        "verdict": record.get("verdict"),
        "passed": record["passed"],
        "exam": on_record and {"result": on_record[0], "same story": on_record[1] == story},
        "megabytes": round(size(folder) / 1e6, 2),
        "deleted after hours": limits["hours"],
    }
