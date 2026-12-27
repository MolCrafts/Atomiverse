"""Replay one empty-seed QE pin through all three public PW calls."""

import json
import sys
from pathlib import Path

import molpy
import numpy as np
from atomiverse.pw import GthPseudopotential, PW

from check import read_pin


def hydrogen_cell(cell, positions, mesh, bands, cutoff, width, model, kind):
    count = len(positions)
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    for axis, values in zip("xyz", positions.T, strict=True):
        atoms.insert(axis, values.copy())
    atoms.insert("mass", np.full(count, 1.008))
    atoms.insert("atomic_number", np.ones(count, dtype=np.uint32))
    frame["atoms"] = atoms
    frame.box = molpy.Box(molpy.core.Cell.matrix(cell.T.tolist()))
    names = {"lsda": "LSDA", "pbe": "PBE", "pbesol": "PBEsol", "revpbe": "RevPBE", "rpbe": "RPBE"}
    pw = PW(potentials=[GthPseudopotential(1, "GTH-PBE-q1")],
            ecut_ry=cutoff, k_mesh=mesh, xc=names[model])
    pw.spin_polarized = True
    pw.multiplicity = count + 1
    pw.smearing = {"mp": "methfessel_paxton", "fixed": "none", "gaussian": "gaussian",
                   "fermi-dirac": "fermi_dirac"}[kind]
    pw.mp_order = 1
    pw.degauss = width
    pw.extra_bands = bands - (count + 1) // 2
    pw.fft_grid = (72, 72, 72)
    pw.tol = 1e-9
    pw.mix_beta = .35
    pw.max_iter = 250
    return pw, frame


if __name__ == "__main__":
    pin, data, _ = read_pin(Path(sys.argv[1]))
    controls, geometry = data.split("\n", 1)
    _, mesh, bands, cutoff, width, model, kind = controls.split()
    rows = np.fromstring(geometry, sep=" ").reshape(-1, 3)
    pw, frame = hydrogen_cell(rows[:3], rows[3:], int(mesh), int(bands), float(cutoff),
                              float(width), model, kind)
    result = pw.run(frame)
    forces = np.asarray(pw.forces(frame)) / (27.211386245988 * 1.8897261245650618)
    stress = np.asarray(pw.stress(frame))
    alpha, beta = pin["populations"]
    errors = dict(energy_ha=abs(result.energy_ha - pin["energy_ha"]),
                  magnetization=abs(result.magnetization - (alpha - beta)),
                  force_ha_bohr=float(np.max(abs(forces - pin["forces_ha_bohr"]))),
                  stress_ev_ang3=float(np.max(abs(stress - pin["stress_voigt_ev_ang3"]))))
    passed = (result.converged and abs(result.n_elec_occ - len(forces)) <= 1e-7
              and errors["energy_ha"] <= 1e-5 and errors["magnetization"] <= 1e-4
              and errors["force_ha_bohr"] <= 1e-4 and errors["stress_ev_ang3"] <= 2e-3)
    print(json.dumps(dict(case=pin["case"], engine=pin["engine"], **errors,
                          public_observables_passed=passed), allow_nan=False))
    sys.exit(not passed)
