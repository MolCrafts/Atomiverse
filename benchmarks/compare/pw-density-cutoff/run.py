"""Compare silicon PBEsol supercells on identical full, unshifted k meshes."""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarks.periodic.adapters import STRESS_AU_IN_EV_ANG3
from benchmarks.periodic.pw_python import ROOT, bulk_silicon, deck_settings, solve
from tools.qe_oracle.pin_pbe_family import one, parse

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, choices=("cpu", "qe"))
    parser.add_argument("--atoms", type=int, choices=(16, 32), default=16)
    parser.add_argument("--mesh", type=int, default=4, help="points per axis")
    args = parser.parse_args()
    n = args.mesh
    if n < 1:
        parser.error("--mesh must be positive")
    row, system = bulk_silicon(args.atoms)
    settings = deck_settings(row, system)
    if args.engine == "cpu":
        start = time.perf_counter()
        result = solve(row, system, ecutrho_ry=72, k_mesh=n)
        elapsed = time.perf_counter() - start
    else:
        source = ROOT / row.model["oracle_input"]
        deck = source.read_text().replace("ecutrho=48.0", "ecutrho=72.0")
        deck = deck.replace("K_POINTS gamma", f"K_POINTS automatic\n{n} {n} {n} 0 0 0")
        with tempfile.TemporaryDirectory() as work:
            shutil.copy(source.parent / "Si_GTH_PBE_q4.gth", work)
            start = time.perf_counter()
            out = subprocess.check_output(["pw.x"], cwd=work, input=deck, text=True)
            elapsed = time.perf_counter() - start
        energy, forces, stress = parse(out, f"si{args.atoms}-rks-pbesol")
        if int(one(r"number of k points=\s*(\d+)", out, "mesh")) != n**3:
            raise ValueError("QE reduced the requested mesh")
        result = dict(
            version="QE 7.6",
            iterations=int(
                one(r"convergence has been achieved in\s+(\d+)", out, "iterations")
            ),
            observables=dict(
                energy_hartree=energy,
                forces_hartree_per_bohr=forces,
                stress=(np.asarray(stress) * STRESS_AU_IN_EV_ANG3).tolist(),
            ),
        )
    print(
        json.dumps(
            dict(
                **vars(args),
                seconds=elapsed,
                bands=settings["bands"],
                ecutwfc_ry=settings["ecutwfc"],
                ecutrho_ry=72,
                density_tol=row.model["tol"],
                qe_conv_thr=settings["conv_thr"],
                **result,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
