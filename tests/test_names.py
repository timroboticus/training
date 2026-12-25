"""A name at the top of a file is given once: a second one silently changes the first's uses."""

import ast
from pathlib import Path

import pytest

FILES = sorted(Path(__file__).parents[1].glob("src/training/**/*.py"))


@pytest.mark.parametrize("file", FILES, ids=lambda f: f.name)
def test_no_name_is_given_twice(file: Path) -> None:
    given: list[str] = []
    for node in ast.parse(file.read_text()).body:
        targets = node.targets if isinstance(node, ast.Assign) else []
        targets += [node.target] if isinstance(node, ast.AnnAssign) else []
        for target in targets:
            names = target.elts if isinstance(target, ast.Tuple) else [target]
            given += [name.id for name in names if isinstance(name, ast.Name)]
    assert sorted(given) == sorted(set(given))
