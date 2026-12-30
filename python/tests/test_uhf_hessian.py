"""Spherical HF nuclear Hessians from the two public response drivers."""

import gc
from pathlib import Path

import atomiverse as atv
import numpy as np
import pytest
from test_hf_bindings import water_frame

# PySCF 2.15.1 RHF / UHF, def2-SVP, cart=False, MINAO, max_cycle=200,
# conv_tol=1e-11, conv_tol_grad=1e-8, conv_tol_cpscf=1e-12/3.
# O H H coordinates below in Å times 1.8897261245650618 for input in Bohr.
# e_tot and Hessian().kernel().transpose(0,2,1,3).reshape(9,9) in atomic units.
_DATA = Path(__file__).resolve().parents[2] / "tests/data/reference/hf_water_svp_hessian.npy"


@pytest.mark.parametrize("charge, energy", [(0, -75.95979397295355), (1, -75.56302475608027)])
def test_spherical_hessian_run(charge, energy):
    frame = water_frame()
    atoms = frame["atoms"]
    for axis, coord in zip("xyz", [[0.05, 0.03, -0.06], [0.02, 0.80, -0.72], [0.11, -0.47, -0.51]], strict=True):
        np.asarray(atoms[axis])[:] = coord
        atoms.insert("f" + axis, np.array([1.0, 2.0, 3.0]))
    ref = atv.scf.UHF("def2-SVP", 5, 4, charge=1, max_iter=200) if charge else atv.scf.RHF("def2-SVP", max_iter=200)
    ref.set_convergence(1e-11, 1e-8)
    ref.set_init_guess("minao")
    driver = (atv.scf.UHFHessian if charge else atv.scf.RHFHessian)(ref)
    del ref
    gc.collect()
    matrix = driver.run(frame)
    del driver
    gc.collect()
    assert matrix.shape == (9, 9) and matrix.dtype == np.float64
    assert np.isfinite(matrix).all()
    h = matrix / (27.211386245988 * 1.8897261245650618**2)
    np.testing.assert_allclose(h, h.T, atol=1e-10, rtol=0)
    np.testing.assert_allclose(h, np.load(_DATA)[charge], atol=2e-6, rtol=0)
    assert frame.meta["energy"] / 27.211386245988 == pytest.approx(energy, abs=1e-8, rel=0)
    for axis in "xyz":
        np.testing.assert_array_equal(frame["atoms"]["f" + axis], [1.0, 2.0, 3.0])
