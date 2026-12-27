"""Run one or more archived Si3 decks through the Python PW interface."""

import argparse
import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse import pw


def replay(method, deck):
    """Read the displaced or strained geometry and use the common Si3 settings."""
    text = deck.read_text()
    cell, sites = text.split("CELL_PARAMETERS angstrom\n")[1].split("ATOMIC_POSITIONS angstrom\n")
    lattice = np.fromstring(cell, sep=" ").reshape(3, 3)
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box(molpy.core.Cell.matrix(lattice.T.tolist()))
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.full(3, 14, dtype=np.uint32))
    atoms.insert("mass", np.full(3, 28.0855))
    xyz = np.loadtxt(sites.split("K_POINTS")[0].splitlines(), usecols=(1, 2, 3))
    for axis, column in zip("xyz", xyz.T, strict=True):
        atoms.insert(axis, column.copy())
    frame["atoms"] = atoms

    si = pw.UpfPseudopotential("regressions/pw/nlcc/Si.upf")
    model = pw.TS() if "vdw_corr='TS'" in text else None
    solver = method(potentials=[si], ecut_ry=12, k_mesh=1, xc="PBE", dispersion=model)
    solver.fft_grid = (48, 48, 48)
    solver.smearing = "fermi_dirac"
    solver.degauss = 0.02
    solver.extra_bands = 4
    solver.mix_beta = 0.25
    solver.tol = 5e-14
    solver.max_iter = 250
    run = solver.run(frame)
    forces = solver.forces(frame).ravel() * (0.529177210903 / 27.211386245988)
    result = solver.last_result
    delta = abs(run.energy_ha - result.energy_ha)
    if not (run.converged and result.converged and delta <= 1e-9):
        raise RuntimeError(f"{deck.stem}: run={run}, forces={result}, difference={delta} Ha")
    return dict(case=deck.stem, energy=result.energy_ha, forces=forces.tolist(),
                stress=solver.stress(frame).tolist(), ts_ha=result.ts_energy_ha,
                volumes=result.ts_volumes, ratios=result.ts_ratios,
                run_iterations=run.iterations, force_iterations=result.iterations,
                energy_difference_ha=delta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("PW", "CudaPW"))
    parser.add_argument("decks", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.decks:
        print(json.dumps(replay(getattr(pw, args.method), path), allow_nan=False), flush=True)
