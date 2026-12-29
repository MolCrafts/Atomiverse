"""Analytic Hessian binding, including lifetime across calls."""

import gc

import numpy as np
import pytest
from test_hf_bindings import h2_frame, scf


def test_rhf_hessian_retains_reference_and_returns_independent_matrix():
    import atomiverse

    assert atomiverse.scf.RHFHessian is scf.RHFHessian
    driver = atomiverse.scf.RHFHessian(scf.RHF("STO-3G"))
    gc.collect()
    frame = h2_frame()
    forces = np.asarray(frame["atoms"]["fx"]).copy()
    matrix = driver.run(frame)
    assert -32 < frame.meta["energy"] < -29
    np.testing.assert_array_equal(frame["atoms"]["fx"], forces)
    other = driver.run(frame)
    del driver
    gc.collect()
    assert not np.shares_memory(matrix, other)
    assert matrix.shape == (6, 6) and matrix.dtype == np.float64
    assert np.isfinite(matrix).all() and matrix[2, 2] > 0
    np.testing.assert_allclose(matrix, matrix.T, atol=1e-9, rtol=0)
    np.testing.assert_allclose(matrix @ np.tile(np.eye(3), (2, 1)), 0, atol=1e-9)


@pytest.mark.parametrize("fit", ["J", "JK"])
def test_rhf_hessian_rejects_density_fitting(fit):
    rhf = scf.RHF("STO-3G")
    rhf.set_density_fitting(fit)
    with pytest.raises(RuntimeError, match="density fitting"):
        scf.RHFHessian(rhf).run(h2_frame())
