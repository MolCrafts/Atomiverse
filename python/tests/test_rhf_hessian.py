"""Analytic Hessian binding, including lifetime across calls."""

import gc

import atomiverse as atv
import numpy as np
import pytest
from _domains import built
from test_hf_bindings import h2_frame, scf, water_frame
from test_scf import _make_frame


def test_rhf_hessian_retains_reference_and_returns_independent_matrix():
    assert atv.scf.RHFHessian is scf.RHFHessian
    driver = atv.scf.RHFHessian(scf.RHF("STO-3G"))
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


def test_rhf_hessian_returns_water_dipole_derivatives(capfd):
    # PySCF 2.15.1 Cartesian STO-3G RHF, neutral singlet water_frame() in Å.
    # scf.hf.dip_moment (AU, origin zero), central differences at ±1e-4 bohr,
    # energy tolerance 1e-12 Ha, gradient tolerance 1e-11. Rows in e.
    expected = [
        [-0.6124445871262844, 0.0, 0.0],
        [-3.988168010848125e-13, -0.05805674620634749, -1.2878587085651816e-10],
        [2.6211063251827813e-12, -3.108624468950438e-11, 0.038811172972108565],
        [0.30622229409333956, 0.0, 0.0],
        [-4.1096106694082454e-13, 0.029028372083295118, 0.157471190804781],
        [-1.2968172642197991e-12, 0.2147044850153712, -0.01940558763069422],
        [0.3062222940920431, 0.0, 0.0],
        [2.7808089851220375e-12, 0.029028372088568677, -0.15747119084585925],
        [-1.1754116088315113e-13, -0.21470448476113013, -0.019405586571541455],
    ]
    rhf = scf.RHF("STO-3G", tol=1e-12)
    rhf.set_convergence(1e-12, residual=1e-10)
    driver = scf.RHFHessian(rhf)
    frame = water_frame()
    h, d = driver.run(frame, return_dipole_derivatives=True)
    if built("ATV_BUILD_VIB"):
        modes = atv.vibration.Hessian().run_from_cartesian(frame, h)
        values = atv.vibration.ir_intensities(frame, modes.normal_modes, d)
        assert values.shape == (3,) and np.isfinite(values).all()
        # PySCF 2.15.1 RHF Hessian at the same geometry and settings, projected by
        # hessian.thermo.harmonic_analysis with masses [15.999, 1.008, 1.008] u.
        # In increasing frequency order, K |norm_mode @ expected|² in km/mol
        # with K = 974.880126308883 (CODATA 2014) and the dipole differences above.
        assert np.all(np.diff(modes.frequencies) > 0)
        bands = [11.364290177626795, 37.42073149479901, 20.00824459475315]
        np.testing.assert_allclose(values, bands, atol=1e-5, rtol=0)
    log = capfd.readouterr()
    assert (log.out + log.err).count("[scf] iterations=") == 1
    snapshot = h.copy()
    other_h, other_d = driver.run(h2_frame(), return_dipole_derivatives=True)
    del driver, rhf
    gc.collect()
    assert h.shape == (9, 9) and d.shape == (9, 3)
    assert h.dtype == d.dtype == np.float64
    assert not np.shares_memory(h, other_h) and not np.shares_memory(d, other_d)
    np.testing.assert_array_equal(h, snapshot)
    np.testing.assert_allclose(d, expected, atol=1e-6, rtol=0)


def test_rhf_dipole_derivatives_require_success_and_keyword():
    frame = h2_frame()
    rhf = scf.RHF("STO-3G")
    driver = scf.RHFHessian(rhf)
    with pytest.raises(TypeError):
        driver.run(frame, True)
    driver.run(frame, return_dipole_derivatives=True)
    rhf.mulliken()
    frame.meta["energy"] = -314.15
    rhf.set_density_fitting("J")
    with pytest.raises(RuntimeError, match="density fitting"):
        driver.run(frame, return_dipole_derivatives=True)
    assert frame.meta["energy"] == -314.15
    with pytest.raises(RuntimeError):
        rhf.mulliken()


def test_rhf_x2c_hessian_run():
    # PySCF 2.15.1 HCl pins from CphfPack.HessianMatchesRelaxedX2cResponse.
    frame = _make_frame([17, 1], [35.45, 1.008], [(0, 0, 0), (0.36, -0.48, 1.20)])
    rhf = atv.scf.RHF("6-31G", max_iter=200, x2c=True)
    rhf.set_convergence(1e-11, 1e-8)
    driver = atv.scf.RHFHessian(rhf)
    h = driver.run(frame)
    assert rhf.x2c and rhf.converged()
    assert h.dtype == np.float64 and h.shape == (6, 6)
    assert frame.meta["units_style"] == "electronic"
    assert h[5, 5] / (27.211386245988 * 1.8897261245650618**2) == pytest.approx(0.19614237236219956, abs=2e-6, rel=0)
    assert frame.meta["energy"] / 27.211386245988 == pytest.approx(-461.4930752506518, abs=1e-8, rel=0)
    rhf.set_density_fitting("J")
    with pytest.raises(RuntimeError, match="density fitting"):
        driver.run(frame)
