"""Replay the direct_spin1 ensembles through public Python CASSCF."""
import json
from pathlib import Path

import molpy
import numpy as np
from atomiverse import scf


for line in Path(__file__).with_suffix(".jsonl").read_text().splitlines():
    pin = json.loads(line)
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    z, xyz = zip(*pin["atoms"])
    atoms.insert("atomic_number", np.array(z, dtype=np.uint32))
    atoms.insert("mass", np.where(np.array(z) == 8, 15.999, 1.008))
    for key, column in zip("xyz", np.array(xyz).T):
        atoms.insert(key, column.copy())
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(40.0)
    rhf = scf.RHF("STO-3G", tol=1e-12, max_iter=200)
    rhf.init_guess = "hcore"
    rhf.conv_tol_grad = 1e-8
    rhf.damping = 0.0
    rhf.diis_space = 8
    rhf.diis_start_cycle = 1
    rhf.max_memory_mb = 4000.0
    weights = pin["weights"]
    r = scf.CASSCF(rhf, 2, 2, weights=weights).run(frame)
    assert rhf.converged() and r.converged and 1 <= r.iterations <= 500
    assert pin["rhf"]["converged"] and pin["casscf"]["converged"] and all(pin["ci"]["converged"])
    assert max(r.orbital_gradient_norm, pin["gradient"]) < 1e-8
    assert abs(pin["energy_change"]) < 1e-12 and pin["density_change"] < 3e-8
    assert abs(rhf.energy() - pin["e_hf"]) < 1e-8
    assert len(r.root_energies) == len(weights)
    roots = np.max(np.abs(np.array(r.root_energies) - pin["roots"]))
    total = abs(r.e_casscf - pin["energy"])
    assert abs(weights @ np.array(r.root_energies) - r.e_casscf) < 1e-12
    assert abs(weights @ np.array(pin["roots"]) - pin["energy"]) < 1e-12
    assert abs(frame.meta["energy"] - 27.211386245988 * r.e_casscf) < 1e-8
    assert abs(r.e_corr + rhf.energy() - r.e_casscf) < 1e-12
    S = np.array(pin["overlap"])
    native = np.array(pin["native_overlap"])
    d = np.sqrt(native.diagonal() / S.diagonal())
    assert np.max(abs(native - d[:, None] * S * d)) < 1e-12
    P = d[:, None] * r.density * d
    values, U = np.linalg.eigh(S)
    X = (U * np.sqrt(values)) @ U.T
    trace = abs(np.trace(P @ S) - sum(z))
    density = np.linalg.norm(X @ (P - pin["density"]) @ X)
    print("PySCF", pin["pyscf"], len(z), weights, "errors (roots, total, trace, density)",
          roots, total, trace, density)
    assert max(roots, total) < 1e-8 and density < 3e-8
    assert max(trace, abs(pin["trace"] - sum(z))) < 1e-12


for line in Path(__file__).with_name("sa-cas.jsonl").read_text().splitlines():
    pin = json.loads(line)
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.full(2, 7, dtype=np.uint32))
    atoms.insert("mass", np.full(2, 14.0))
    atoms.insert("x", np.zeros(2))
    atoms.insert("y", np.zeros(2))
    atoms.insert("z", np.array([0.0, pin["N2_A"]]))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(20.0)
    rhf = scf.RHF("STO-3G", tol=1e-12, max_iter=200)
    rhf.conv_tol_grad = 1e-8
    r = scf.CASSCF(rhf, *pin["cas"], weights=pin["weights"]).run(frame)
    roots = np.array(r.root_energies)
    assert pin["ok"] and r.converged and rhf.converged()
    assert max(r.orbital_gradient_norm, pin["residual_Ha"]) <= 1e-8
    assert np.all(np.diff(roots) >= 0)
    assert np.max(abs(np.array(pin["roots_Ha"]) - pin["lowest"][:3])) < 1e-10
    assert abs(roots @ pin["weights"] - r.e_casscf) < 1e-12
    error = np.max(abs(roots - pin["roots_Ha"]))
    total = abs(r.e_casscf - pin["total_Ha"])
    print("PySCF", pin["version"], "N2", pin["N2_A"], pin["weights"], error, total)
    assert max(error, total) < 1e-7
