"""Public point and grid contracts for spin functionals."""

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

    def test_point_names_exclude_kinetic_energy_density_functionals():
        with pytest.raises(ValueError, match="unknown exchange-correlation") as error:
            xc.evaluate_xc("WB97M", 0.4, 0.1)
        supported = str(error.value).split("supported: ")[1].split(", ")
        assert "WB97M" not in supported
        assert {"WB97X", "PW92", "PW86PBE"} <= set(supported)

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
