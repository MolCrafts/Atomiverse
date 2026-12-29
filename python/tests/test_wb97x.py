"""Original ωB97X in the molecular and spin-point interfaces."""

import atomiverse as atv
import numpy as np
import pytest
from atomiverse._binding import _cpp, extension_available
from test_vv10 import _frame

if extension_available() and hasattr(_cpp, "evaluate_xc"):
    # PySCF 2.15.1 / LibXC 7.2.2, HYB_GGA_XC_WB97X, spin=1, deriv=1.
    # Gradients (0.2,-0.3,0.1) and ±(-0.1,0.07,0.21). The mixed Gram
    # component drops out even for nonparallel gradients.
    @pytest.mark.parametrize("mixed", [-0.02, 0.02])
    def test_wb97x_point(mixed):
        expected = (
            -0.4677818634627085,
            -0.8483198740006631,
            -0.47478061037784913,
            0.02221830113432309,
            0,
            -0.036284331429034984,
        )
        result = atv.xc.evaluate_xc("WB97X", 0.7, 0.12, 0.14, mixed, 0.059)
        assert result == pytest.approx(expected, abs=1e-12, rel=1e-12)

    # Same spin-polarized eval_xc call. Gradients are (0.15, 0.04, 0) and
    # zero for both beta limits, then (1e-6, 0, 0) and (0, 2e-6, 0).
    @pytest.mark.parametrize(
        "point,expected",
        [
            (
                (0.4, 0, 0.0241, 0, 0),
                (
                    -0.19017231005721252,
                    -0.6780661094967013,
                    -0.2712864729499108,
                    0.06729686755623739,
                    0,
                    -1.8615469551477714e22,
                ),
            ),
            (
                (0.4, 1e-14, 0.0241, 0, 0),
                (
                    -0.19017231005721547,
                    -0.6780661094967022,
                    -0.27434579611849197,
                    0.06729686755623719,
                    0,
                    -4.133358241340001e20,
                ),
            ),
            (
                (1e-5, 2e-5, 1e-12, 0, 4e-12),
                (
                    -1.9833666657661825e-7,
                    -0.012908136141144267,
                    -0.011161827989701634,
                    928.3363487023526,
                    0,
                    8957.674395605698,
                ),
            ),
        ],
        ids=["empty-beta", "minority-beta", "dilute"],
    )
    def test_wb97x_spin_limits(point, expected):
        # One ULP in the empty-spin sigma derivative exceeds a million.
        # pytest takes the larger of the absolute and reference-relative bounds.
        assert atv.xc.evaluate_xc("WB97X", *point) == pytest.approx(expected, abs=1e-12, rel=1e-12)


if extension_available() and hasattr(_cpp, "RKS"):

    def test_unpruned_grid():
        mf = atv.scf.RKS("def2-SVP", xc="WB97X")
        mf.set_grid(99, 1454)
        assert (mf.grid, mf.n_radial, mf.n_angular) == ("SG0", 99, 1454)
        with pytest.raises(ValueError, match="at least 1"):
            mf.set_grid(0, 770)
        mf.set_grid("Fine")
        assert mf.grid == "Fine"
        with pytest.raises(ValueError, match=r"Lebedev.*974"):
            mf.set_grid(75, 974)
        assert (mf.grid, mf.n_radial, mf.n_angular) == ("Fine", 99, 1454)

    @pytest.mark.parametrize("name", ["WB97X-D", "WB97X-V", "WB97X-D3"])
    def test_wb97x_variants_rejected(name):
        with pytest.raises(ValueError, match="unknown exchange-correlation"):
            atv.scf.RKS("def2-SVP", xc=name)

    # PySCF 2.15.1 / LibXC 7.2.2, HYB_GGA_XC_WB97X, spherical def2-SVP,
    # neutral atoms in Bohr, level 3, alignment 1, unsorted grid, small_rho_cutoff=0,
    # MINAO, no damping, conv_tol=1e-11, conv_tol_grad=1e-8. OH lies in the xz plane
    # to lift the grid degeneracy of the pi orbitals. kernel() [Ha] and
    # -nuc_grad_method().kernel() [Ha/Bohr] with grid_response=True.
    @pytest.mark.parametrize(
        "numbers,bohr,spin,energy,forces",
        [
            (
                [8, 1, 1],
                [[0, 0, 0], [1.41, 1.09, -0.22], [-1.28, 1.13, 0.62]],
                (),
                -76.33756731335018,
                [
                    [-0.009534335517261933, -0.006125389271733894, 0.0017313711503754714],
                    [0.011501356626167247, 0.006746433531133134, -0.002222282746071391],
                    [-0.001967021108908007, -0.0006210442593967969, 0.0004909115956976962],
                ],
            ),
            (
                [8, 1],
                [[0, 0, 0], [1, 0, 1.5373860933415524]],
                (5, 4),
                -75.64631891317997,
                [[-0.002883240049452951, 0, -0.004414574865786447], [0.002883240049453617, 0, 0.0044145748657893336]],
            ),
            ([1], [[0, 0, 0]], (1, 0), -0.50060359240397, [[0, 0, 0]]),
        ],
        ids=["water", "OH", "H"],
    )
    def test_wb97x_molecular(numbers, bohr, spin, energy, forces):
        frame = _frame(numbers, np.asarray(bohr) / 1.8897261245650618)
        method = atv.scf.UKS if spin else atv.scf.RKS
        mf = method("def2-SVP", *spin, xc="WB97X", tol=1e-11, max_iter=200)
        assert mf.xc == "WB97X"
        mf.set_diis(8)
        mf.set_grid("Fine")
        mf.set_init_guess("minao")
        mf.set_damping(0)
        mf.set_convergence(1e-11, residual=1e-8)
        assert mf.calc_energy(frame).energy_ha == pytest.approx(energy, abs=1e-8, rel=0)
        assert mf.converged()
        result = mf.calc_forces(frame) / (27.211386245988 * 1.8897261245650618)
        assert mf.converged()
        np.testing.assert_allclose(result, forces, rtol=0, atol=1e-6)
