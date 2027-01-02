"""One molecular mio-1-1 force evaluation on an alternating formamide cluster.

Use OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1. The dftbplus selection
writes the matching DFTB+ 26.1 input to stdout for external measurement.
Set MIO to the directory of ordered mio-1-1 SKF files.
"""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

TOL = 1e-11  # e
BOHR = 0.529177210903  # angstrom


def cluster(size):
    """Return element numbers and coordinates in angstrom."""
    if size < 6 or size % 6:
        raise ValueError("size must be a positive multiple of six atoms per formamide")
    molecule = np.array(
        [
            [0, 0, 0],
            [1.22, 0.02, 0.01],
            [-0.63, 1.19, 0.04],
            [-0.56, -0.95, -0.02],
            [-1.64, 1.17, 0.03],
            [-0.15, 2.07, -0.04],
        ]
    )
    count = size // 6
    width = int(np.ceil(np.cbrt(count)))
    cells = np.indices((width,) * 3).reshape(3, -1).T[:count]
    # Reverse every other molecular layer. Break lattice symmetry without
    # introducing short intermolecular distances.
    signs = np.where(cells[:, 2] % 2, -1.0, 1.0)
    origins = cells * [5.6, 5.6, 3.6] + 4 + 0.08 * np.sin(cells[:, [1, 2, 0]])
    xyz = origins[:, None, :] + signs[:, None, None] * molecule
    return np.tile(np.array([6, 8, 7, 1, 1, 1], dtype=np.uint32), count), xyz.reshape(size, 3)


def deck(numbers, xyz, mio):
    """Use Bohr directly to avoid the historical GenFormat conversion."""
    types = {6: 1, 8: 2, 7: 3, 1: 4}
    coords = "\n".join(
        f"{types[z]} {x:.17g} {y:.17g} {r:.17g}" for z, (x, y, r) in zip(numbers, xyz / BOHR, strict=True)
    )
    return f'''Geometry = {{
  TypeNames = {{ "C" "O" "N" "H" }}
  TypesAndCoordinates [Bohr] = {{
{coords}
  }}
}}
Hamiltonian = DFTB {{
  SCC = Yes
  SCCTolerance = {TOL}
  MaxSCCIterations = 100
  MaxAngularMomentum = {{ C = "p"; O = "p"; N = "p"; H = "s" }}
  SlaterKosterFiles = Type2FileNames {{
    Prefix = "{Path(mio).resolve()}/"
    Separator = "-"
    Suffix = ".skf"
  }}
}}
Analysis = {{ CalculateForces = Yes }}
Options = {{ WriteResultsTag = Yes }}
ParserOptions = {{ ParserVersion = 12 }}'''


def evaluate(numbers, xyz, device):
    import atomiverse as atv
    import molpy

    se = atv.semiempirical
    atoms = {"atomic_number": numbers, "charge": np.zeros(len(numbers))}
    for k, axis in enumerate("xyz"):
        atoms[axis] = xyz[:, k].copy()
    frame = molpy.Frame({"atoms": atoms})
    frame.box = molpy.Box.cube(2 * float(xyz.max()) + 10)
    frame.meta["units_style"] = "metal"
    method = se.DFTB2(se.DftbSkSet.mio, boundary=se.DftbBoundary.cluster, device=device)
    method.set_convergence(TOL)
    method.set_max_iter(100)
    driver = atv.Evaluate(device=device, units="metal")
    driver.set_neighbor(atv.neighbor.NeighborList(float(np.linalg.norm(np.ptp(xyz, axis=0))) + 0.1, 0.01))
    start = perf_counter()
    driver.set_evaluator(method).run(frame)
    seconds = perf_counter() - start
    forces = np.column_stack([frame["atoms"]["f" + axis] for axis in "xyz"])
    charges = method.last_charges()
    energy = frame.meta["energy"]
    if not np.isfinite(energy) or not np.isfinite(forces).all() or not np.isfinite(charges).all():
        raise ValueError("non-finite result")
    if abs(charges.sum()) > 1e-9 or method.last_scc_residual() > TOL:
        raise ValueError("charge conservation or SCC convergence failed")
    return (
        {
            "device": device,
            "atoms": len(numbers),
            "seconds": seconds,
            "energy_eV": energy,
            "iterations": method.last_scc_iterations(),
            "residual_e": method.last_scc_residual(),
            "force_norm_eV_A": float(np.linalg.norm(forces)),
            "net_charge_e": float(charges.sum()),
        },
        forces,
        charges,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "dftbplus"), required=True)
    args = parser.parse_args()
    geometry = cluster(args.size)
    if args.device == "dftbplus":
        print(deck(*geometry, os.environ["MIO"]))
    else:
        evaluate(*geometry, args.device)
        result, _, _ = evaluate(*geometry, args.device)
        print(json.dumps(result))


if __name__ == "__main__":
    main()
