"""The regression suite: which capability each case covers, and how close it came.

    python3 regressions/suite.py check                 # suite.csv
    python3 regressions/suite.py status [RESULTS.json]  # every case, its margins if given

suite.csv has one row per case. RESULTS.json is what `pytest regressions --results`
writes. regressions/README.md explains both. This file runs no regression.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from benchmarks.suite import CASE, read, roadmap_ids  # noqa: E402 -- one form for both suites

SUITE = HERE / "suite.csv"
SCHEMA = "atomiverse.regression-result/1"


class Covered(NamedTuple):
    """A row of suite.csv."""

    case: str  # AREA.NAME, as pytest prints it
    roadmap: str  # its row of the roadmap, PAGE/ID; empty if there is none


def check():
    """Everything wrong with suite.csv. test_suite.py compares it with the cases."""
    rows, roadmap = read(SUITE, Covered), roadmap_ids()
    wrong = [f"{row.case!r} is not AREA.NAME" for row in rows if not CASE.fullmatch(row.case)]
    wrong += [
        f"{row.case}: the roadmap has no row {row.roadmap!r}"
        for row in rows
        if row.roadmap and row.roadmap not in roadmap
    ]
    wrong += [f"{case} is there twice" for case, count in Counter(row.case for row in rows).items() if count > 1]
    return [f"regressions/suite.csv: {line}" for line in wrong]


def margin(record):
    """The part of its bound that a check used; above 1 it failed."""
    value, bound = record["value"], record["bound"]
    if value is None or not bound:
        return 0.0 if record["pass"] else float("inf")
    return value / bound if bound > 0 else bound / value if value < 0 else float("inf")


def status(path):
    """One line per case: its roadmap row and, from a result file, the tightest check of each principle."""
    results = {}
    if path:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
        if document.get("schema") != SCHEMA:
            raise ValueError(f"{path}: is not {SCHEMA}")
        for result in document["results"]:
            results.setdefault(result["case"], []).append(result)
    for row in sorted(read(SUITE, Covered)):
        cells = []
        for result in results.get(row.case, []):
            worst = max((margin(record) for record in result["checks"]), default=0)
            cells.append(f"{result['principle']} {f'{worst:.0%}' if result['status'] == 'ok' else result['status']}")
        print(f"{row.case:36}{row.roadmap or '-':66}{', '.join(cells)}".rstrip())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("check", help="check suite.csv")
    actions.add_parser("status", help="every case, and its margins").add_argument("results", nargs="?")
    given = parser.parse_args()
    try:
        if given.action == "status":
            status(given.results)
        elif wrong := check():
            sys.exit("\n".join(wrong))
    except (OSError, ValueError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
