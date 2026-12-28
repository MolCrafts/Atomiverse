"""Replay one empty-seed QE pin through all three public PW calls."""

import json
import sys
from pathlib import Path

import molpy
import numpy as np
from atomiverse.pw import GthPseudopotential, PW

from check import read_pin


def hydrogen_cell(cell, positions, mesh, bands, cutoff, width, model, kind, depth):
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
            ecut_ry=cutoff, k_mesh=mesh, xc=names[model],
            rounded_pw92=kind == "gaussian" and model == "pbe")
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
    pw.pulay_depth = depth
    pw.max_iter = 250
    return pw, frame


def check_occupations(result, pin, bands, kind):
    """Compare public spin-major SCF occupations with QE's k-major XML rows."""
    population_ok = np.sign(result.n_dn) == np.sign(pin['populations'][1])
    occupation_error = 0.
    if kind != "fixed":
        expected = np.array([state["occupations"] for state in pin["states"]])
        expected = expected.reshape(-1, 2, bands).transpose(1, 0, 2)
        actual = np.asarray(result.scf_occupations).reshape(expected.shape)
        occupation_error = float(np.max(abs(actual - expected)))
        population_ok &= np.array_equal(np.sign(actual[1]), np.sign(expected[1]))
    else:
        population_ok &= not result.scf_occupations
    return bool(population_ok), occupation_error


def final_errors(result, pin, bands):
    """Check the derivative fill before any subsequent stress request."""
    if 'eigenvalues_ha' not in pin['states'][0]:
        return {}
    levels = np.array([row['eigenvalues_ha'] for row in pin['states']])
    expected = np.array([row['occupations'] for row in pin['states']])
    shape = (2, len(levels), bands)
    actual = np.asarray(result.final_occupations).reshape(shape)
    eigenvalues = np.asarray(result.final_eigenvalues_ha).reshape(shape)
    weights = np.array([row['weight'] for row in pin['states']])
    beta = float(weights @ actual[1].sum(axis=1))
    delta = eigenvalues[1] - levels[:, bands:]
    occ = actual - expected.reshape(-1, 2, bands).transpose(1, 0, 2)
    signs = np.array_equal(np.sign(actual[1]), np.sign(expected[:, bands:]))
    signs &= np.sign(beta) == np.sign(pin['populations'][1])
    return dict(minority_ha=float(np.max(abs(delta))), final_fill=float(np.max(abs(occ))),
                final_population=abs(beta - pin['populations'][1]), final_signs=bool(signs))


def final_passed(errors):
    return not errors or (errors['minority_ha'] <= 1e-5 and errors['final_fill'] <= 1e-4
                          and errors['final_population'] <= 1e-4 and errors['final_signs'])


if __name__ == "__main__":
    pin, controls, geometry, _ = read_pin(Path(sys.argv[1]))
    rows = np.fromstring(geometry, sep=" ").reshape(-1, 3)
    pw, frame = hydrogen_cell(rows[:3], rows[3:], *controls)
    result = pw.run(frame)
    alpha, beta = pin["populations"]
    population_ok, occupation_error = check_occupations(result, pin, controls[1], controls[5])
    entropy = pin["entropy_energy_ry"] if controls[5] != "fixed" else 0.
    forces = np.asarray(pw.forces(frame)) / (27.211386245988 * 1.8897261245650618)
    final = final_errors(pw.last_result, pin, controls[1])
    stress = np.asarray(pw.stress(frame))
    errors = dict(occupation=occupation_error, population=abs(result.n_dn - beta),
                  entropy_ry=abs(result.e_entropy - entropy),
                  energy_ha=abs(result.energy_ha - pin["energy_ha"]),
                  magnetization=abs(result.magnetization - (alpha - beta)),
                  force_ha_bohr=float(np.max(abs(forces - pin["forces_ha_bohr"]))),
                  stress_ev_ang3=float(np.max(abs(stress - pin["stress_voigt_ev_ang3"]))))
    passed = (final_passed(final) and bool(population_ok) and errors["occupation"] <= 1e-4
              and errors["population"] <= 1e-4 and errors["entropy_ry"] <= 2e-5
              and result.converged and abs(result.n_elec_occ - len(forces)) <= 1e-7
              and errors["energy_ha"] <= 1e-5 and errors["magnetization"] <= 1e-4
              and errors["force_ha_bohr"] <= 1e-4 and errors["stress_ev_ang3"] <= 2e-3)
    print(json.dumps(dict(case=pin["case"], engine=pin["engine"], beta=result.n_dn, **final, **errors,
                          public_observables_passed=passed), allow_nan=False))
    sys.exit(not passed)
