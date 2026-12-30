"""MuJoCo is a compiled extension without types: anything of it is `Any`."""

from typing import Any

def __getattr__(name: str) -> Any: ...
