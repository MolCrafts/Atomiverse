"""Replay the restricted CCSD pins through the public Python Frame interface."""
import json
from pathlib import Path

import molpy
import numpy as np

from atomiverse import scf

here = Path(__file__).resolve().parent
systems = json.loads((here.parents[2] / "benchmarks/systems/hf.json").read_text())
for name in ("he", "h2", "water"):
    system = systems[name]
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    for key, column in zip("xyz", np.array(system["positions_angstrom"], dtype=float).T):
        atoms.insert(key, column.copy())
    numbers = system["atomic_numbers"]
    atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    masses = {1: 1.008, 2: 4.003, 8: 15.999}
    atoms.insert("mass", np.array([masses[z] for z in numbers]))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(40.0)
    for diis in (False, True):
        rhf = scf.RHF("STO-3G", tol=1e-12, max_iter=100)
        method = scf.CCSD(rhf, diis=diis)
        result = method.run(frame)
        n = result.iterations
        energies = dict(e_hf_ha=rhf.energy(), e_corr_ha=result.e_corr, e_tot_ccsd_ha=result.e_tot)
        print(json.dumps(dict(system=name, diis=diis, iterations=n, **energies)))
        assert rhf.converged() and method.converged() and result.converged
        assert abs(result.e_tot - (rhf.energy() + result.e_corr)) <= 1e-12
        assert abs(frame.meta["energy"] - result.e_tot * 27.211386245988) <= 1e-8
        if name == "he":
            assert n == 0 and result.e_corr == 0
            continue
        pin = json.loads((here / f"ccsd-{name}.json").read_text())
        assert all(abs(value - pin[key]) <= 1e-6 for key, value in energies.items())
        if diis:
            assert abs(result.e_corr - jacobi) <= 1e-9
        else:
            jacobi = result.e_corr
        assert 1 < n <= method.max_iter
        fresh = scf.RHF("STO-3G", tol=1e-12, max_iter=100)
        exact = scf.CCSD(fresh, diis=diis, max_iter=n).run(frame)
        assert exact.converged and exact.iterations == n
        assert abs(exact.e_tot - result.e_tot) <= 1e-12
        short_ref = scf.RHF("STO-3G", tol=1e-12, max_iter=100)
        short = scf.CCSD(short_ref, diis=diis, max_iter=n - 1)
        try:
            short.run(frame)
        except ValueError as error:
            assert "amplitudes did not converge" in str(error)
            assert short_ref.converged() and not short.converged()
        else:
            raise AssertionError(f"{name} converged early with cap {n - 1}")
    if name == "water":
        # PySCF 2.15.1, see REFERENCE.md. Test the small increment separately.
        for frozen, increment, total in (
            (0, -6.740968415450504e-05, -75.01252911117793),
            (1, -6.748571270198778e-05, -75.01245084814559),
        ):
            mf = scf.RHF("STO-3G", tol=1e-12)
            ct = scf.CCSD(mf, frozen=frozen).ccsd_t(frame)
            print(json.dumps(dict(frozen=frozen, e_t=ct.e_t, e_tot=ct.e_tot)))
            assert ct.converged
            assert abs(ct.e_tot - total) <= 1e-7
            assert abs(ct.e_t - increment) <= 1e-7
            assert abs(ct.e_corr - ct.e_corr_ccsd - ct.e_t) <= 1e-12
            assert abs(ct.e_tot - mf.energy() - ct.e_corr) <= 1e-12
