"""Time doublet chains and the compact cluster from the GFN1 archive.

Run with Atomiverse installed, xtb on PATH and libxtb.so on the library
path. Set OMP_NUM_THREADS and OPENBLAS_NUM_THREADS to the same value.
For GNU Fortran, set GFORTRAN_UNBUFFERED_ALL=y to print xtb SCC
iterations before each JSON record.
"""

import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter
from types import SimpleNamespace

import atomiverse as av
import numpy as np

root = Path(__file__).resolve().parents[3]
archive = root / "regressions/semiempirical/gfn1-xtb"
sys.path[:0] = [str(archive), str(root / "tools/tb_oracle")]
from check_spin import check, molecule
from pin_gfn1_fermi import pin


def compare(name, translations, library, version):
    symbols = {1: "H", 6: "C", 7: "N", 8: "O"}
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
        for run in range(6):
            start = perf_counter()
            reference = pin(library, path, 0, args)
            oracle = perf_counter() - start
            method = av.GFN1(0, 2, 0, device="cpu")
            method.scc_tol = 1e-11
            method.max_scc = args.max_iter
            start = perf_counter()
            forces = method.forces(frame)
            elapsed = perf_counter() - start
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
                    dict(
                        case=name,
                        atoms=len(z),
                        ao=len(reference["occupations"]),
                        warmup=run == 0,
                        program=version,
                        t_oracle_s=oracle,
                        t_s=elapsed,
                        iterations=method.last_scc_iterations(),
                        load=os.getloadavg(),
                    )
                ),
                flush=True,
            )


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
            dict(
                load=os.getloadavg(),
                threads=os.environ["OMP_NUM_THREADS"],
                blas=os.environ["OPENBLAS_NUM_THREADS"],
                temperature_K=0,
                uhf=1,
                max_iter=500,
                xtb_energy_Eh=1e-10,
                xtb_charge_e=2e-9,
                cpu_max_shell_e=1e-11,
            )
        ),
        flush=True,
    )
    for copies in (12, 24, 48, 96):
        compare(
            f"chain{copies}",
            np.arange(copies + 1)[:, None] * [12, 0, 0],
            library,
            version,
        )
    compare(
        "cluster", np.indices((4, 4, 4)).reshape(3, -1)[::-1].T * 9, library, version
    )
