from pathlib import Path

from robots_gym.practice import PART_NAMES

SOURCES = Path(__file__).parents[1] / "src" / "training"


def test_no_practice_names_the_parts_of_a_robot() -> None:
    found = []
    for file in SOURCES.rglob("*.py"):
        found += [f"{file.name}: {m.group()}" for m in PART_NAMES.finditer(file.read_text())]
    assert not found
