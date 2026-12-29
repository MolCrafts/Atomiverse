"""Molecular M06-2X energy and analytic force pins."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from atomiverse._binding import _cpp, extension_available

pytestmark = pytest.mark.skipif(not extension_available() or not hasattr(_cpp, "RKS"), reason="requires HF")

_BOHR_PER_ANGSTROM = 1.8897261245650618


# PySCF 2.15.1, Libxc 7.2.2 (450,236), neutral spherical def2-SVP.
# Bohr inputs below, RKS (5,5) or UKS as indicated. Level 3, alignment 1,
# unsorted, small_rho_cutoff=0, minao, DIIS 8, damp=0, 200 cycles,
# conv_tol=1e-11, conv_tol_grad=1e-8. kernel() and -grad.kernel() with
# grid_response=True in Ha and Ha/Bohr.
@pytest.mark.parametrize(
    "numbers,xyz,spin,energy,forces",
    [
        (
            [8, 1, 1],
            [[0, 0, 0], [1.41, 1.09, -0.22], [-1.28, 1.13, 0.62]],
            (),
            -76.32302226692106,
            [
                [-0.009562977950922008, -0.006844350421356005, 0.0016460729177306677],
                [0.012149972138964404, 0.007083702792098467, -0.002371713525306851],
                [-0.002586994188041425, -0.00023935237073047233, 0.0007256406075764055],
            ],
        ),
        (
            [8, 1],
            [[0, 0, 0], [0, 0, 1.83]],
            (5, 4),
            -75.63321559655468,
            [[0, 0, -0.007623366577762969], [0, 0, 0.007623366577765633]],
        ),
        ([1], [[0, 0, 0]], (1, 0), -0.49741164511284497, [[0, 0, 0]]),
    ],
    ids=["water", "OH", "H"],
)
@pytest.mark.parametrize("observable", ["energy", "forces"])
def test_m06_2x(numbers, xyz, spin, energy, forces, observable):
    frame = molpy.Frame()
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(40.0)
    atoms = molpy.Block()
    for axis, column in zip("xyz", np.transpose(xyz), strict=True):
        atoms.insert(axis, column / _BOHR_PER_ANGSTROM)
    atoms.insert("atomic_number", np.asarray(numbers, dtype=np.uint32))
    frame["atoms"] = atoms
    method = atv.scf.UKS if spin else atv.scf.RKS
    mf = method("def2-SVP", *spin, xc="M06-2X", tol=1e-11, max_iter=200)
    mf.set_grid("Fine")
    mf.set_init_guess("minao")
    mf.set_damping(0.0)
    mf.set_diis(8)
    mf.set_convergence(1e-11, residual=1e-8)
    if observable == "energy":
        assert mf.calc_energy(frame).energy_ha == pytest.approx(energy, rel=0, abs=1e-8)
    else:
        actual = mf.calc_forces(frame) / (27.211386245988 * _BOHR_PER_ANGSTROM)
        np.testing.assert_allclose(actual, forces, rtol=0, atol=1e-6)
    assert mf.converged()
