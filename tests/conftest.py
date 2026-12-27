import os
from collections.abc import Iterator
from unittest.mock import patch

import pytest


@pytest.fixture(autouse=True)
def own_environment() -> Iterator[None]:
    """`on_processor()` in one test must not reach the next."""
    with patch.dict(os.environ):
        yield
