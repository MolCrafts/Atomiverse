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


# PySCF 2.15.1, neutral singlets in Å, RHF.sfx2c1e(), Cartesian 6-31G, 1E,
# xuncontract=False, c=137.03599967994, conv_tol=1e-11, conv_tol_grad=1e-8,
# conv_tol_cpscf=1e-12/natm. e_tot and hessian.rhf.Hessian.kernel() in a.u.
# For water, transpose the two spatial indices of int1e_ippnucpip and
# int1e_ipprinvpip to bra,ket order. Fourth-order differences of PySCF
# gradients at step 0.002 bohr agree to 2.5e-8, versus 4.8e-6 without it.
@pytest.mark.parametrize(
    "numbers,masses,xyz,energy,expected",
    [
        (
            [17, 1],
            [35.45, 1.008],
            [(0, 0, 0), (0.36, -0.48, 1.20)],
            -461.4930752506518,
            [
                [
                    0.026538504260125828,
                    -0.022365345253778646,
                    0.05591336313734019,
                    -0.026538504177958777,
                    0.022365345253778646,
                    -0.05591336313733841,
                ],
                [
                    -0.022365345253776203,
                    0.039584955543985445,
                    -0.07455115084906994,
                    0.02236534525377809,
                    -0.039584955577962044,
                    0.07455115084903918,
                ],
                [
                    0.05591336313734796,
                    -0.07455115084908215,
                    0.19614237241903942,
                    -0.05591336313734985,
                    0.07455115084903874,
                    -0.19614237236219578,
                ],
                [
                    -0.026538504177958777,
                    0.02236534525377809,
                    -0.05591336313734985,
                    0.02653850417794712,
                    -0.022365345253776703,
                    0.05591336313734485,
                ],
                [
                    0.022365345253778646,
                    -0.039584955577962044,
                    0.07455115084903874,
                    -0.022365345253777758,
                    0.03958495557796349,
                    -0.07455115084904684,
                ],
                [
                    -0.05591336313733841,
                    0.07455115084903918,
                    -0.19614237236219578,
                    0.055913363137338856,
                    -0.07455115084903985,
                    0.19614237236219956,
                ],
            ],
        ),
        (
            [8, 1, 1],
            [15.999, 1.008, 1.008],
            [(0, 0, 0), (0.12, 0.76, 0.56), (-0.18, -0.72, 0.62)],
            -76.03843258939887,
            [
                [
                    0.05085962881967587,
                    0.1309182738837319,
                    -0.019474247530419153,
                    -0.017409195345783557,
                    -0.0627146475473982,
                    -0.04282769729216296,
                    -0.03345043347054011,
                    -0.06820362637250665,
                    0.0623019473506396,
                ],
                [
                    0.1309182739199054,
                    0.6854866997993108,
                    0.029844330243383732,
                    -0.058514528417144496,
                    -0.37896837386798155,
                    -0.27676812471482237,
                    -0.07240374546659079,
                    -0.306518325932142,
                    0.24692379510642937,
                ],
                [
                    -0.019474250058475945,
                    0.029844329608391264,
                    0.4651129018629455,
                    -0.028227282667979636,
                    -0.203899388467353,
                    -0.22638404296292405,
                    0.04770153019840029,
                    0.1740550582239746,
                    -0.23872885891029486,
                ],
                [
                    -0.017409195345783557,
                    -0.05851452841714444,
                    -0.028227282667979636,
                    0.0120689384083692,
                    0.07047340143341507,
                    0.035388004727820166,
                    0.0053402578211481574,
                    -0.0119588730162711,
                    -0.007160722072244042,
                ],
                [
                    -0.06271464754739825,
                    -0.37896837386798155,
                    -0.203899388467353,
                    0.07047340143341502,
                    0.42013573518045777,
                    0.23785522431726802,
                    -0.007758753692328833,
                    -0.04116736131247444,
                    -0.033955836461713386,
                ],
                [
                    -0.04282769729216296,
                    -0.27676812471482237,
                    -0.22638404296292405,
                    0.035388004727819944,
                    0.23785522431726736,
                    0.21286448404574526,
                    0.007439692703982892,
                    0.038912900397555926,
                    0.013519558029339664,
                ],
                [
                    -0.03345043347054011,
                    -0.07240374546659079,
                    0.04770153019840023,
                    0.0053402578211481574,
                    -0.007758753692328837,
                    0.007439692703982892,
                    0.028110174688621203,
                    0.08016249915892104,
                    -0.05514122269156729,
                ],
                [
                    -0.06820362637250665,
                    -0.306518325932142,
                    0.17405505822397438,
                    -0.011958873016271097,
                    -0.04116736131247444,
                    0.038912900397555926,
                    0.08016249915892154,
                    0.34768568724462035,
                    -0.21296795911449218,
                ],
                [
                    0.06230194735063965,
                    0.2469237951064296,
                    -0.23872885891029486,
                    -0.007160722072244042,
                    -0.033955836461713386,
                    0.013519558029339664,
                    -0.055141223548238916,
                    -0.21296795864472085,
                    0.2252093006479488,
                ],
            ],
        ),
    ],
    ids=["hcl", "water"],
)
def test_rhf_x2c_hessian_run(numbers, masses, xyz, energy, expected):
    frame = _make_frame(numbers, masses, xyz)
    rhf = atv.scf.RHF("6-31G", max_iter=200, x2c=True)
    rhf.set_convergence(1e-11, 1e-8)
    h = atv.scf.RHFHessian(rhf).run(frame)
    assert h.dtype == np.float64 and h.shape == (3 * len(numbers),) * 2
    np.testing.assert_allclose(h / (27.211386245988 * 1.8897261245650618**2), expected, atol=2e-6, rtol=0)
    assert frame.meta["energy"] / 27.211386245988 == pytest.approx(energy, abs=1e-8, rel=0)
