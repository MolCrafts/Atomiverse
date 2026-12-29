"""Public point and grid contracts for spin functionals."""

import atomiverse as atv
import numpy as np
import pytest
from atomiverse._binding import _cpp, extension_available

if extension_available() and hasattr(_cpp, "evaluate_xc"):
    from atomiverse import xc

    analytic = xc.PbeEndpoint.LowDensity

    # PySCF 2.15.1 / LibXC 7.2.2
    @pytest.mark.parametrize(
        "a, b, energy, va, vb",
        [
            (
                0.4,
                0.1,
                -0.028582306367624582,
                -0.051945158062609645,
                -0.11333145053042877,
            ),
            (
                0.5,
                0.0,
                -0.017276963266600064,
                -0.03863420339027736,
                -0.28238763638495806,
            ),
            (
                1e-15,
                0.0,
                -8.674368527038774e-21,
                -1.154434230228021e-05,
                -1.154434230228021e-05,
            ),
        ],
    )
    def test_evaluate_xc_pw92(a, b, energy, va, vb):
        assert xc.evaluate_xc("PW92", a, b) == pytest.approx((energy, va, vb, 0, 0, 0), abs=1e-12)

    def test_point_names_include_semilocal_wb97m():
        with pytest.raises(ValueError, match="unknown exchange-correlation") as error:
            xc.evaluate_xc("WB97M-V", 0.4, 0.1)
        supported = str(error.value).split("supported: ")[1].split(", ")
        assert "WB97M-V" not in supported
        assert {"WB97M", "WB97X", "PW92", "PW86PBE"} <= set(supported)

    # LibXC 7.2.2 GGA_C_PBE
    @pytest.mark.parametrize(
        "point, mixed",
        [
            ((5e-11, 5e-11, 2e-20, 2e-20, 2e-20), 2.4657830099155542e-05),
            ((2e-10, 2e-10, 5e-21, 5e-21, 5e-21), 15.254559202138108),
            ((5e-11, 8e-11, 2e-20, 1e-20, 4e-20), 0.0001358259174144533),
            ((2e-10, 3e-10, 5e-21, 2e-21, 3e-21), 301.0503565848576),
        ],
    )
    def test_evaluate_xc_dilute_mixed_derivative(point, mixed):
        expected = pytest.approx(mixed, abs=1e-12, rel=0)
        assert xc.evaluate_xc("PBE", *point)[4] == expected
        assert xc.evaluate_xc("PBE", *point, endpoint=xc.PbeEndpoint.Native)[4] == expected
        assert xc.evaluate_xc("PW86PBE", *point)[4] == expected

    def test_evaluate_xc_pw86pbe_exchange():
        # PySCF 2.15.1 / LibXC 7.2.2
        point = (0.2, 0.3, 0.0625, 0.03125, 0.015625)
        energy = xc.evaluate_xc("PW86PBE", *point)[0]
        assert energy == pytest.approx(-0.327927993160438, abs=1e-12, rel=0)

    def test_evaluate_xc_endpoint():
        point = ("PBE", 0.2, 0.0)
        assert xc.evaluate_xc(*point) == xc.evaluate_xc(*point, endpoint=xc.PbeEndpoint.Native)
        assert xc.evaluate_xc(*point, endpoint=analytic)[2] == pytest.approx(-0.24797588864295025, rel=1e-12)
        assert xc.evaluate_xc(*point, 0.02, endpoint=analytic)[2] == pytest.approx(118.17896142791409, rel=1e-12)
        dilute = xc.evaluate_xc("PBE", 0.0, 6e-7, endpoint=analytic)
        assert dilute[5] == pytest.approx(0.9314616895280778, abs=1e-12)
        with pytest.raises(ValueError, match="requires PBE"):
            xc.evaluate_xc("PBEsol", 0.2, 0.0, endpoint=analytic)

    # PySCF 2.15.1 / LibXC 7.2.2 eval_xc(531, spin=1, deriv=1).
    # Spin rows (rho, gx, gy, gz, tau) are paired as (a,b), (c,c), (b,a).
    # a=(.375,.25,-.125,.0625,.25), b=(.125,-.0625,.125,.125,.09375),
    # c=(.25,.125,.0625,-.0625,.1875). The three sigma values are dot products.
    _points = np.array(
        [
            [0.375, 0.125, 0.08203125, -0.0234375, 0.03515625, 0.25, 0.09375],
            [0.25, 0.25, 0.0234375, 0.0234375, 0.0234375, 0.1875, 0.1875],
            [0.125, 0.375, 0.03515625, -0.0234375, 0.08203125, 0.09375, 0.25],
        ]
    )
    # Total density times exc, vrho, vsigma and vtau.
    _wb97m = np.array(
        [
            [
                -0.21702519242548646,
                -0.6284660181523158,
                -0.5737244233366698,
                -0.009896801812571712,
                0,
                0.013848645590763323,
                -0.018030674467207818,
                0.0068396063180904895,
            ],
            [
                -0.21128947996298086,
                -0.6033594197119547,
                -0.6033594197119546,
                -0.013930684418781843,
                0,
                -0.013930684418781843,
                0.00132731400605543,
                0.00132731400605543,
            ],
            [
                -0.21702519242548646,
                -0.5737244233366698,
                -0.6284660181523157,
                0.013848645590763323,
                0,
                -0.009896801812571712,
                0.006839606318090462,
                -0.018030674467207845,
            ],
        ]
    )

    @pytest.mark.parametrize("point, expected", list(zip(_points, _wb97m, strict=True)))
    def test_wb97m_point(point, expected):
        result = atv.xc.evaluate_xc("WB97M", *point[:5], tau_a=point[5], tau_b=point[6])
        assert isinstance(result, tuple)
        assert np.isfinite(result).all()
        np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)

    def test_wb97m_grid():
        grid = _points.T.copy()
        original = grid.copy()
        grid.setflags(write=False)
        result = atv.xc.evaluate_xc("WB97M", grid)
        np.testing.assert_array_equal(grid, original)
        assert result.shape == (8, 3)
        assert result.dtype == np.float64 and result.flags.c_contiguous
        assert not np.shares_memory(grid, result)
        assert np.isfinite(result).all()
        np.testing.assert_allclose(result, _wb97m.T, rtol=0, atol=1e-12)

    @pytest.mark.parametrize("kwargs", [{}, {"tau_a": 0.0}, {"tau_b": 0.0}])
    def test_wb97m_missing_tau(kwargs):
        with pytest.raises(ValueError, match="tau_a and tau_b"):
            atv.xc.evaluate_xc("WB97M", 0.25, 0.25, **kwargs)

    def test_wb97m_screened_partials():
        # Binary128 analytic partial for the collinear (.2, .3) zero-gradient,
        # zero-tau point in tests/cpu/xc/oracle/wb97m_xc_exact.h.
        point = atv.xc.evaluate_xc("WB97M", 0.2, 0.3, tau_a=0.0, tau_b=0.0)
        assert point[6] == pytest.approx(-0.34495295470197018, rel=0, abs=1e-12)
        grid = np.zeros((7, 2))
        grid[0] = [0.2, 9e-14]
        grid[1, 0] = 0.3
        grid[5, 0] = 1e-21
        values = atv.xc.evaluate_xc("WB97M", grid)
        np.testing.assert_array_equal(values[:, 0], point)
        np.testing.assert_array_equal(values[:, 1], 0.0)

    def test_wb97m_tau_scope():
        tau = {"tau_a": 0.0, "tau_b": 0.0}
        result = atv.xc.evaluate_xc("WB97M", 0.25, 0.25, **tau)
        assert len(result) == 8 and np.isfinite(result).all()
        with pytest.raises(TypeError):
            atv.xc.evaluate_xc("WB97M", 0.25, 0.25, 0.0, 0.0, 0.0, xc.PbeEndpoint.Native, 0.0, 0.0)
        with pytest.raises(ValueError, match="requires PBE"):
            atv.xc.evaluate_xc("WB97M", 0.25, 0.25, endpoint=analytic, **tau)
        with pytest.raises(ValueError, match="WB97M"):
            atv.xc.evaluate_xc("PBE", 0.25, 0.25, **tau)
        with pytest.raises(ValueError, match="WB97M"):
            atv.xc.evaluate_xc("PW92", 0.25, 0.25, tau_b=0.0)
        point = ("PBE", 0.2, 0.0, 0.02, 0.0, 0.0)
        assert len(atv.xc.evaluate_xc(*point, analytic)) == 6
        assert atv.xc.evaluate_xc(*point, analytic) == atv.xc.evaluate_xc(*point, endpoint=analytic)

    def test_wb97m_invalid_grid():
        for grid in (np.zeros((6, 3)), np.zeros((7, 3), "f"), np.zeros((7, 6))[:, ::2], np.zeros((3, 7)).T):
            with pytest.raises(TypeError):
                atv.xc.evaluate_xc("WB97M", grid)
        with pytest.raises(ValueError, match="grid requires"):
            atv.xc.evaluate_xc("WB97M", np.empty((7, 0)))
        with pytest.raises(ValueError, match="WB97M"):
            atv.xc.evaluate_xc("PBE", np.zeros((7, 1)))

    def test_wb97m_nonfinite_sample():
        with pytest.raises(ValueError, match="nonfinite"):
            atv.xc.evaluate_xc("WB97M", 0.25, 0.25, tau_a=np.nan, tau_b=0.125)
        grid = np.ones((7, 3))
        grid[3, -1] = np.inf
        with pytest.raises(ValueError, match="nonfinite"):
            atv.xc.evaluate_xc("WB97M", grid)


if extension_available() and hasattr(_cpp, "xc_pbe_spin_grid"):

    def test_spin_grid_inputs():
        for bad in (np.zeros((7, 3)), np.zeros((8, 3), "f"), np.zeros((8, 6))[:, ::2]):
            with pytest.raises(TypeError):
                xc.xc_pbe_spin_grid("PBE", bad)
        with pytest.raises(ValueError, match="grid requires"):
            xc.xc_pbe_spin_grid("PBE", np.empty((8, 0)))
        with pytest.raises(ValueError, match="requires PBE"):
            xc.xc_pbe_spin_grid("PBEsol", np.zeros((8, 1)), endpoint=analytic)

    def test_spin_grid_channels():
        grid = np.array([[0.2, 0.3], [-0.01, 0.1]] + [[0.001, 0.002]] * 6)
        original = grid.copy()
        out = xc.xc_pbe_spin_grid("PBE", grid, endpoint=analytic)
        np.testing.assert_array_equal(original, grid)
        assert out.shape == (9, 2)
        for i, column in enumerate(grid.T):
            a, b = np.maximum(column[:2], 0)
            ga, gb = column[2:5], column[5:]
            f, va, vb, aa, ab, bb = xc.evaluate_xc("PBE", a, b, ga @ ga, ga @ gb, gb @ gb, analytic)
            expected = np.r_[
                2 * aa * ga + ab * gb,
                2 * bb * gb + ab * ga,
                va,
                vb if b else 0,
                f / (a + b),
            ]
            np.testing.assert_allclose(out[:, i], expected, rtol=1e-9, atol=0)
        grid[1, 0] = 0
        raw = xc.xc_pbe_spin_grid("PBE", grid, xc.SpinDensityPolicy.RawFunctional, analytic)
        assert raw[7, 0] != 0
        np.testing.assert_array_equal(raw[:6], out[:6])

    def test_spin_grid_raw_minority_potential():
        grid = np.zeros((8, 2))
        grid[0] = [2.4, 0.5]
        raw = xc.xc_pbe_spin_grid("PBE", grid, xc.SpinDensityPolicy.RawFunctional, analytic)
        assert raw[7, 0] == pytest.approx(-0.345873482951379, abs=1e-12)
        assert raw[7, 1] == pytest.approx(-0.28238133842994895, abs=1e-12)
