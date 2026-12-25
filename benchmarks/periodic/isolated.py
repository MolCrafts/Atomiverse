"""Isolated Quickstep cases. No stress tensor is defined for these comparisons."""

import json
import math
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.periodic.adapters import (
    NUMBER,
    TRIPLE,
    _number,
    _required,
    _run,
    check_cp2k_grid_levels,
)
from benchmarks.scf.hf import NotConverged, ScientificFailure


def mt_observables(output: str, deck: str) -> dict:
    """Read one converged MT total and, for ENERGY_FORCE, ordered atomic forces."""
    if (
        "SCF run converged" not in output
        or "NOT converged" in output
        or "PROGRAM ENDED AT" not in output
    ):
        raise NotConverged("Incomplete MT solve")
    version = _required(
        r"CP2K\| version string:\s+CP2K version\s+(\S+)", output, "version"
    )[1]
    periodic = "PSOLVER PERIODIC" in deck
    solver, axes = ("PERIODIC", "XYZ") if periodic else ("Martyna-Tuckerman", "NONE")
    _required(rf"POISSON\| Solver\s+{solver}", output, "Poisson solver")
    _required(rf"POISSON\| Periodicity\s+{axes}", output, "Poisson boundary")
    if deck.count(f"PERIODIC {axes}") != 2 or not all(
        field in deck
        for field in (
            "ABC 10.0 10.0 10.0",
            "XC_FUNCTIONAL PBE",
            "DZVP-MOLOPT-GTH",
            "GTH-PBE-q1",
            "METHOD GPW",
        )
    ):
        raise ScientificFailure("Expected isolated benchmark cell and GPW settings")
    tol = _required(rf"EPS_SCF\s+({NUMBER})", deck, "EPS_SCF")
    printed = _required(rf"eps_scf:\s+({NUMBER})", output, "SCF threshold")
    if _number(tol[1]) != _number(printed[1]):
        raise ScientificFailure("SCF threshold mismatch")
    relative = float(_required(r"REL_CUTOFF\s+(\d+)", deck, "relative cutoff")[1])
    check_cp2k_grid_levels(output, [400 / 3**i for i in range(4)], relative)
    points = re.findall(r"PW_GRID\|\s+Bounds.*Points:\s+(\d+)", output)
    if len(points) != (12 if periodic else 15):
        raise ScientificFailure("Unexpected GPW grid count")
    grids = [list(map(int, points[i : i + 3])) for i in range(0, len(points), 3)]
    energy = _required(
        rf"ENERGY\| Total FORCE_EVAL \( QS \) energy \[hartree\]\s+({NUMBER})",
        output,
        "total energy",
    )
    record = {"version": version, "energy_ha": _number(energy[1]), "grids": grids[-4:]}
    if not periodic:
        record["auxiliary"] = grids[0]
    if "RUN_TYPE ENERGY_FORCE" in deck:
        coords = deck.split("&COORD")[1].split("&END")[0].strip().splitlines()
        header = _required(
            r"FORCES\| Atomic forces \[hartree/bohr\]", output, "atomic forces"
        )
        table = output[header.end() :].split("FORCES| Sum", 1)[0]
        rows = re.findall(
            rf"^\s*FORCES\|\s+(\d+)\s+{TRIPLE}\s+{NUMBER}\s*$", table, re.MULTILINE
        )
        if [int(row[0]) for row in rows] != list(range(1, len(coords) + 1)):
            raise ScientificFailure("Missing or unordered MT force rows")
        record["forces_au"] = [list(map(_number, row[1:])) for row in rows]
    return record


def compare(record: dict, executable: str, boundary: str) -> dict:
    """Drive public Frame publication with the geometry and thresholds of the pin."""
    case = record["case"]
    deck = (
        Path(__file__).resolve().parents[2] / "tools/cp2k_oracle/inputs" / f"{case}.inp"
    ).read_text()
    coords = deck.split("&COORD")[1].split("&END")[0].strip().splitlines()
    settings = [
        _required(rf"^\s*{name}\s+({NUMBER})", deck, name)[1]
        for name in ("REL_CUTOFF", "EPS_DEFAULT", "EPS_SCF")
    ]
    forces = "RUN_TYPE ENERGY_FORCE" in deck
    data = [str(len(coords)), str(int(forces)), *settings, *coords]
    with TemporaryDirectory() as work:
        output = _run(
            Path(executable).resolve(),
            cwd=Path(work),
            args=(boundary,),
            stdin=" ".join(data),
        )
    values = _required(r"^ATV_ISOLATED_RESULT (.+)$", output, case)[1].split()
    if list(map(int, values[1:13])) != list(chain.from_iterable(record["grids"])):
        raise ScientificFailure(f"{case}: physical FFT grid mismatch")
    energy = float(values[0])
    de = abs(energy - record["energy_ha"])
    actual = list(map(float, values[13:]))
    reference = list(chain.from_iterable(record.get("forces_au", [])))
    if len(actual) != len(reference) or len(actual) != 3 * len(coords) * forces:
        raise ScientificFailure(f"{case}: incomplete force comparison")
    errors = [abs(a - b) for a, b in zip(actual, reference)]
    net = math.hypot(*(sum(actual[i::3]) for i in range(3)))
    result = {
        "case": case,
        "boundary": boundary,
        "cp2k": record["version"],
        "energy_ha": energy,
        "forces_au": actual,
        "energy_error_ha": de,
        "force_errors_au": errors,
        "net_au": net,
    }
    if not (
        de <= 1e-3
        and all(e <= 1e-3 for e in errors)
        and (len(coords) != 3 or net <= 5e-4)
    ):
        raise ScientificFailure(f"MT tolerance exceeded: {result}")
    if case == "h2o_forces_mt":
        control = record["periodic"]
        other = list(chain.from_iterable(control["forces_au"]))
        if not (
            de < abs(energy - control["energy_ha"])
            and math.dist(actual, reference) < math.dist(actual, other)
        ):
            raise ScientificFailure(
                f"Water does not distinguish MT from periodic CP2K: {result}"
            )
    return result


if __name__ == "__main__":
    executable, pins, boundary = sys.argv[1:]
    records = [json.loads(line) for line in Path(pins).read_text().splitlines()]
    if not records:
        sys.exit("Missing CP2K pins")
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = [
            pool.submit(compare, record, executable, boundary) for record in records
        ]
        for job in jobs:
            print(json.dumps(job.result(), allow_nan=False))
