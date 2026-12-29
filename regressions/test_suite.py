"""suite.csv names every case, and only cases that there are."""

from importlib import import_module
from pathlib import Path

from catalog import CASES
from suite import SUITE, Covered, read


def test_every_case_has_its_row_in_the_suite():
    for path in Path(__file__).parent.glob("test_*.py"):
        import_module(path.stem)  # a file registers its cases
    planned = {row.case for row in read(SUITE, Covered)}
    assert not CASES - planned, "add these cases to regressions/suite.csv"
    assert not planned - CASES, "no regression has these cases of regressions/suite.csv"
