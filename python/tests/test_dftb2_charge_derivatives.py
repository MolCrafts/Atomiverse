"""Molecular gross-charge derivatives through the Python interface."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv

se = atv.semiempirical


@pytest.mark.parametrize("sk", [se.DftbSkSet.mio, se.DftbSkSet.threeob])
def test_charge_derivatives(sk):
    method = se.DFTB2(sk, boundary=se.DftbBoundary.cluster)
    with pytest.raises(RuntimeError, match="converged"):
        method.charge_derivatives()
    atoms = {
        "atomic_number": np.array([6, 8], dtype=np.uint32),
        "x": np.array([0.0, 1.13]),
        "y": np.zeros(2),
        "z": np.zeros(2),
    }
    frame = molpy.Frame({"atoms": atoms})
    frame.meta["units_style"] = "metal"
    frame.box = molpy.Box.cube(20.0)
    method.calc_energy(frame)
    saved = method.last_charges()
    response = method.charge_derivatives(atoms=[1])
    assert response.shape == (1, 3, 2)
    assert response.dtype == np.float64
    full = method.charge_derivatives()
    assert full.shape == (2, 3, 2)
    np.testing.assert_array_equal(response[0], full[1])
    assert not np.shares_memory(response, full)
    for rows in ([], [-1], [2], [0, 0]):
        with pytest.raises(ValueError, match="charge derivatives"):
            method.charge_derivatives(rows)
    np.testing.assert_array_equal(method.last_charges(), saved)
    np.testing.assert_array_equal(frame["atoms"]["charge"], saved)
    method.set_convergence(1e-10)
    with pytest.raises(RuntimeError, match="converged"):
        method.charge_derivatives()
