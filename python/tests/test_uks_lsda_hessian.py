"""Python interface to analytic UKS LSDA Hessians."""

import re

import atomiverse as atv
import numpy as np
import pytest
from _domains import skip_module_unless
from test_scf import _make_frame

skip_module_unless("ATV_BUILD_HF")


def test_grid_response_is_read_only():
    ks = atv.scf.UKS("STO-3G", 5, 4, "LSDA")
    assert atv.scf.Hessian(ks).grid_response is True
    fixed = atv.scf.Hessian(ks, grid_response=False)
    assert fixed.grid_response is False
    with pytest.raises(AttributeError):
        fixed.grid_response = True


def test_fixed_grid_result_and_reference_state(capfd):
    xyz = np.array([np.zeros(3), np.array([2.0, -3.0, 6.0]) * (1.2075 / 7)])
    frame = _make_frame([8, 8], [15.999, 15.999], xyz)
    frame["atoms"].insert("fx", np.full(2, 3.0))
    ks = atv.scf.UKS("STO-3G", 9, 7, "LSDA", max_iter=200)
    ks.set_init_guess("minao")
    ks.set_convergence(1e-11, 1e-9)
    h = atv.scf.Hessian(ks, grid_response=False).run(frame)
    assert h.shape == (6, 6) and h.dtype == np.float64
    # One fixed-grid entry from the C++ Hessian test, converted from eV/Å² to Ha/Bohr².
    assert h[2, 2] / (27.211386245988 * 1.8897261245650618**2) == pytest.approx(0.95300803227, abs=2e-5, rel=0)
    log = capfd.readouterr()
    assert len(re.findall("level_shift_ha=", log.out + log.err)) == 1
    assert ks.converged()
    assert np.isfinite(ks.spin_square())
    assert frame.meta["energy"] == pytest.approx(ks.energy() * 27.211386245988)
    for key, values in zip("xyz", xyz.T, strict=True):
        np.testing.assert_array_equal(frame["atoms"][key], values)
    np.testing.assert_array_equal(frame["atoms"]["fx"], 3.0)


def test_small_gap_requires_dense_workspace():
    axis = np.array([1.0, 1.0, 0.0])
    frame = _make_frame([8, 1], [15.999, 1.008], [np.zeros(3), axis * (0.96966 / np.sqrt(2))])
    ks = atv.scf.UKS("STO-3G", 5, 4, "LSDA", max_iter=300)
    ks.set_init_guess("minao")
    ks.set_grid("Fine")
    ks.set_convergence(1e-11, 1e-9)
    ks.set_level_shift(0.2)
    ks.set_max_memory_mb(0)
    # Five alpha and eight beta rotations need three 13 x 13 double matrices.
    with pytest.raises(RuntimeError, match=r"requires 4056(?:\.0+)? bytes"):
        atv.scf.Hessian(ks).run(frame)


def test_fixed_grid_requires_analytic_response():
    frame = _make_frame([8, 8], [15.999, 15.999], [(0, 0, 0), (0, 0, 1.2075)])
    with pytest.raises(ValueError, match="analytic UKS LSDA"):
        atv.scf.Hessian(atv.scf.UKS("STO-3G", 9, 7, "PBE"), grid_response=False).run(frame)
