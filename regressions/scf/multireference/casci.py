"""Replay PySCF 2.15.1 closed-shell CASCI pins from REFERENCE.md."""

from math import isclose

import molpy
import numpy as np

from atomiverse import CASCI, FCI, RHF


def check(numbers, xyz, core, hf, active, total, correlation):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array(numbers, dtype=np.uint32))
    for name, values in zip("xyz", zip(*xyz)):
        atoms.insert(name, np.array(values, dtype=np.float64))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(20.0)
    rhf = RHF("STO-3G", tol=1e-12)
    result = CASCI(rhf).run(frame, ncas=2, nelecas=2)
    assert rhf.converged()
    assert (result.ncore, result.ncas, result.nelecas) == (core, 2, 2)
    for name, actual, expected in (
        ("RHF", rhf.energy(), hf),
        ("active", result.e_cas, active),
        ("CASCI", result.e_casci, total),
        ("correlation", result.e_corr, correlation),
    ):
        print(f"ncore={core} {name}={actual:.15f} Ha, PySCF 2.15.1={expected} Ha")
        assert isclose(actual, expected, rel_tol=0, abs_tol=1e-8), name
    if core == 0 and len(numbers) == 2:
        full = FCI(rhf).run(frame)
        assert isclose(result.e_casci, full.e_fci, rel_tol=0, abs_tol=1e-12)


if __name__ == "__main__":
    check(
        [1, 1], [(0, 0, 0), (0, 0, 0.74)], 0,
        -1.1167593073964253, -1.852388173569584, -1.1372838344885028, -0.020524527092077527,
    )
    check(
        [8, 1, 1], [(0, 0, 0.1173), (0, 0.7572, -0.4692), (0, -0.7572, -0.4692)], 4,
        -74.96302313846287, -1.6638811684638029, -74.96427167302302, -0.0012485345601476183,
    )
