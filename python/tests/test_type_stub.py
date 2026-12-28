"""The type information that is shipped with the compiled module."""

from __future__ import annotations

import ast
from pathlib import Path

import atomiverse
import pytest
from atomiverse._binding import _cpp

STUB = Path(_cpp.__file__).with_name("_atomiverse.pyi")


@pytest.mark.skipif(
    hasattr(_cpp, "_CudaEvaluate") and not STUB.is_file(), reason="a CUDA build writes its stub at installation"
)
def test_stub_declares_every_name_of_the_extension() -> None:
    declared: set[str] = set()
    for node in ast.parse(STUB.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.ClassDef | ast.FunctionDef):
            declared.add(node.name)
        elif isinstance(node, ast.AnnAssign | ast.Assign):
            targets = [node.target] if isinstance(node, ast.AnnAssign) else node.targets
            declared.update(target.id for target in targets if isinstance(target, ast.Name))
    present = {name for name in vars(_cpp) if not name.startswith("__")}
    assert present - declared == set()


def test_package_is_marked_as_typed() -> None:
    assert Path(atomiverse.__file__).with_name("py.typed").is_file()
