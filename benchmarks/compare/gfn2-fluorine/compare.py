"""Time fresh GFN2-xTB energy and gradient evaluations of F(CH2)nF.

Run with Atomiverse and tblite installed. The optional carbon count defaults
to the longest chain within the fluorine archive's 1012-orbital workload.
"""

import json
import os
import sys
from pathlib import Path
from time import perf_counter

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import atomiverse as atv
import numpy as np
from tblite import library

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "regressions/semiempirical/gfn2-xtb"))
sys.path.insert(0, str(ROOT / "tools/tb_oracle"))
from pin_gfn2_tblite import SETTINGS, Z, calculator, record
from public import ANGSTROM_BOHR, check_result, molecule


def chain(n):
    """All-trans zigzag with tetrahedral bonds, distances in angstrom."""
    if n < 2:
        raise ValueError("the chain needs at least two carbons")
    x, y = np.sqrt([2 / 3, 1 / 3])
    i = np.arange(n)
    sign = (-1.0) ** i
    carbon = 1.54 * np.column_stack((x * i, y * (i % 2), np.zeros(n)))
    h = 1.09 * np.column_stack((np.zeros(n), -y * sign, np.full(n, x)))
    fluorine = carbon[[0, -1]] + 1.35 * np.array([[-x, y, 0], [x, y * sign[-1], 0]])
    return "CHH" * n + "FF", np.vstack(
        (
            np.stack((carbon, carbon + h, carbon + h * [1, 1, -1]), axis=1).reshape(
                -1, 3
            ),
            fluorine,
        )
    )


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else (1012 - 8) // 6
    symbols, xyz = chain(n)
    numbers = np.array([Z[s] for s in symbols])
    version = ".".join(map(str, library.get_version()))
    bohr = xyz * ANGSTROM_BOHR
    scc_tol = 1e-8
    print(
        json.dumps(
            {
                "atoms": len(symbols),
                "orbitals": 6 * n + 8,
                "threads": 1,
                "tblite": version,
                "settings": SETTINGS,
                "scc_tol": scc_tol,
                "dispersion": "self-consistent D4",
                "load": os.getloadavg(),
            }
        ),
        flush=True,
    )
    times = []
    for run in range(6):
        frame = molecule(symbols, xyz)
        method = atv.GFN2()
        method.with_forces = True
        method.max_scc = SETTINGS["max-iter"]
        method.scc_tol = scc_tol
        start = perf_counter()
        atv.single_point(frame, method)
        cpu = perf_counter() - start
        messages = []
        start = perf_counter()
        calc = calculator(numbers, bohr, messages)
        result = calc.singlepoint()
        oracle = perf_counter() - start
        pin = record(f"F(CH2){n}F", symbols, numbers, bohr, result, messages)
        check_result(pin, frame, method)
        print(
            json.dumps(
                {
                    "run": run,
                    "cpu_s": cpu,
                    "tblite": version,
                    "oracle_s": oracle,
                    "cpu_iterations": method.last_scc_iterations,
                    "tblite_iterations": pin["iterations"],
                }
            ),
            flush=True,
        )
        if run:
            times.append((cpu, oracle))
    cpu_times, oracle_times = zip(*times)
    print(
        json.dumps(
            {
                "cpu_s": min(cpu_times),
                "tblite": version,
                "oracle_s": min(oracle_times),
                "load": os.getloadavg(),
            }
        )
    )
