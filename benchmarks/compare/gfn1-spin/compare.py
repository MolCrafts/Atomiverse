"""Time bonded alkyl doublets and fragment controls from the GFN1 archive.

Run with Atomiverse installed, xtb on PATH and libxtb.so on the library
path. Set OMP_NUM_THREADS and OPENBLAS_NUM_THREADS to the same value.
For GNU Fortran, set GFORTRAN_UNBUFFERED_ALL=y to print xtb SCC
iterations before each JSON record.
"""

import ctypes
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import atomiverse as av
import numpy as np

root = Path(__file__).resolve().parents[3]
archive = root / "regressions/semiempirical/gfn1-xtb"
sys.path[:0] = [str(archive), str(root / "tools/tb_oracle")]
from check_spin import check, molecule
from pin_gfn1_fermi import pin


def alkyl(n):
    # Two H per carbon and a third on the first carbon leave a terminal radical.
    xyz = []
    for i in range(n):
        sign = (-1) ** i
        carbon = np.array([1.257 * i, sign * 0.444, 0.012 * np.sin(i)])
        xyz.append(carbon)
        for side in (-1, 1):
            xyz.append(carbon + [0.01 * np.cos(i), sign * 0.63, side * 0.89])
    xyz.append([-0.89, -0.19, 0.02])
    return [6, 1, 1] * n + [1], np.array(xyz)


def fragments(translations):
    units = []
    for source, case in (("thermal", "formamide"), ("spin", "nh2")):
        lines = (archive / f"{source}-pins.jsonl").read_text().splitlines()
        units.append(next(p for p in map(json.loads, lines) if p["case"] == case))
    chain = [units[0]] * (len(translations) - 1) + [units[1]]
    z = [a for p in chain for a in p["Z"]]
    xyz = np.vstack(
        [
            np.reshape(p["xyz_A"], (-1, 3)) + t
            for p, t in zip(chain, translations, strict=True)
        ]
    )
    return z, xyz


def compare(name, z, xyz, temperature, library, version, repeats=5):
    symbols = {1: "H", 6: "C", 7: "N", 8: "O"}
    args = SimpleNamespace(charge=0, uhf=1, max_iter=500, accuracy=1e-4)
    frame = molecule(z, xyz)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{name}.xyz"
        path.write_text(
            f"{len(z)}\n\n"
            + "".join(
                f"{symbols[a]} {x} {y} {w}\n"
                for a, (x, y, w) in zip(z, xyz, strict=True)
            )
        )
        for run in range(repeats + 1):
            load = os.getloadavg()
            start = perf_counter()
            reference = pin(library, path, temperature, args)
            oracle = perf_counter() - start
            method = av.GFN1(0, 2, temperature, device="cpu")
            method.scc_tol = 1e-11
            method.max_scc = args.max_iter
            if run == 0:
                method.run(frame)
                energy = frame.meta["energy"]
            start = perf_counter()
            forces = method.forces(frame)
            elapsed = perf_counter() - start
            np.testing.assert_allclose(frame.meta["energy"], energy, rtol=0, atol=1e-10)
            values = [
                frame.meta["energy"],
                *forces.flat,
                *method.last_occupations(),
                *method.last_charges(),
                method.last_electron_count(),
                method.last_entropy(),
                method.last_internal_energy(),
                method.last_scc_residual(),
            ]
            check(reference, "GFN1 " + " ".join(map(str, values)))
            print(
                json.dumps(
                    {
                        "case": name,
                        "temperature_K": temperature,
                        "load_before": load,
                        "energy_error_Eh": abs(
                            energy / 27.211386245988 - reference["free_energy_Eh"]
                        ),
                        "force_error": max(
                            abs(
                                forces.flatten() / 51.4220674763
                                + np.array(reference["gradient_Eh_bohr"])
                            )
                        ),
                        "charge_error": max(
                            abs(np.array(method.last_charges()) - reference["charges"])
                        ),
                        "atoms": len(z),
                        "ao": len(reference["occupations"]),
                        "warmup": run == 0,
                        "program": version,
                        "t_oracle_s": oracle,
                        "t_s": elapsed,
                        "iterations": method.last_scc_iterations(),
                        "load": os.getloadavg(),
                    }
                ),
                flush=True,
            )
            if run == 1 and max(elapsed, oracle) > 3 * min(elapsed, oracle):
                break
        return max(elapsed, oracle)


if __name__ == "__main__":
    version = next(
        line.strip()
        for line in subprocess.check_output(
            ["xtb", "--version"], text=True
        ).splitlines()
        if "xtb version" in line
    )
    library = ctypes.CDLL("libxtb.so")
    print(
        json.dumps(
            {
                "load": os.getloadavg(),
                "threads": os.environ["OMP_NUM_THREADS"],
                "blas": os.environ["OPENBLAS_NUM_THREADS"],
                "uhf": 1,
                "max_iter": 500,
                "xtb_energy_Eh": 1e-10,
                "xtb_charge_e": 2e-9,
                "cpu_max_shell_e": 1e-11,
            }
        ),
        flush=True,
    )
    largest = None
    for n in (64, 128, 256, *range(384, 4097, 128)):
        if compare(f"alkyl{n}", *alkyl(n), 300, library, version, repeats=0) >= 120:
            break
        largest = n
    if largest is None:
        raise RuntimeError("No alkyl size within two minutes")
    compare(f"gate{largest}", *alkyl(largest), 300, library, version)
    for copies in (12, 24, 48, 96):
        compare(
            f"fragments{copies}",
            *fragments(np.arange(copies + 1)[:, None] * [12, 0, 0]),
            0,
            library,
            version,
        )
    compare(
        "cluster",
        *fragments(np.indices((4, 4, 4)).reshape(3, -1)[::-1].T * 9),
        0,
        library,
        version,
    )
