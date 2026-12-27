"""Read the DFTB+ 26.1 non-SCC pin excerpts or a fresh pin runner transcript."""

import math
import re
from pathlib import Path

INPUTS = Path(__file__).resolve().parent / "inputs/dftbplus/dftb0-analytic-forces"
ARCHIVE = Path(__file__).resolve().parents[2] / "regressions/semiempirical/dftb0"


def checked_release(data: bytes) -> str:
    """Check the release marker embedded in the library or printed in a pin."""
    versions = re.findall(rb"\brelease (\d+\.\d+)(?=\s|$)", data)
    if versions != [b"26.1"]:
        raise ValueError("expected a single DFTB+ 26.1 release marker")
    return "DFTB+ " + versions[0].decode()


def transcript(text: str, count: int) -> dict:
    """Read indexed gross charges and Cartesian forces in printed atomic units."""
    lines = [line.strip() for line in text.splitlines()]

    def unique(prefix):
        (index,) = (i for i, line in enumerate(lines) if line.startswith(prefix))
        return index

    checked_release(lines[unique("|  DFTB+ release")].encode())
    if (
        lines[unique("Electronic solver:")].split(":")[1].strip()
        != "Relatively robust"
        or lines[unique("Non-SCC calculation")] != "Non-SCC calculation"
    ):
        raise ValueError("expected DFTB+ 26.1 relatively robust non-SCC calculation")

    def table(start, width):
        rows = []
        for line in lines[start : start + count]:
            fields = line.split()
            if len(fields) != width + 1 or fields[0] != str(len(rows) + 1):
                raise ValueError("invalid atom record")
            rows.append([float(x) for x in fields[1:]])
        if len(rows) != count or (
            start + count < len(lines) and re.match(r"\d+\s", lines[start + count])
        ):
            raise ValueError("unexpected atom count")
        return rows

    energy, unit, *_ = (
        lines[unique("Total energy:")].removeprefix("Total energy:").split()
    )
    charges = table(unique("Atomic gross charges (e)") + 2, 1)
    forces = table(unique("Total Forces") + 1, 3)
    if (
        unit != "H"
        or not math.isfinite(float(energy))
        or not all(math.isfinite(x) for row in charges + forces for x in row)
    ):
        raise ValueError("invalid atomic units or nonfinite result")
    return dict(energy=float(energy), charges=[q for (q,) in charges], forces=forces)


def archived(case: str, count: int) -> dict:
    if case == "chno128":
        text = (ARCHIVE / "chno128.txt").read_text()
    else:
        section = (
            (ARCHIVE / "REFERENCE.md")
            .read_text()
            .split("## DFTB+ 26.1 non-SCC pins")[1]
        )
        text = section.split(f"\n{case}\n")[1].split("\n\n")[0]
    return transcript(text, count)
