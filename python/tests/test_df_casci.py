"""Fixed-orbital CASCI with Coulomb-metric density fitting."""

import atomiverse as atv
import numpy as np
import pytest
from _domains import skip_module_unless
from test_scf import _make_frame

skip_module_unless("ATV_BUILD_HF")

_WATER = [(0.05, 0.02, 0.11), (0.03, 0.80, -0.47), (-0.06, -0.72, -0.51)]
_LIH = [(0, 0, 0), (0, 0, 1.60)]


# PySCF 2.15.1 neutral singlets in Å, spherical basis, symmetry off, RHF.density_fit
# (only_dfj for J), 1e guess, DIIS 8 from cycle 1, zero damping. DFCASCI
# shares def2-universal-jkfit, equal alpha/beta, canonicalization and natorb off.
# Both solvers use 1e-12 energy, 1e-10 residual, 200 cycles. Pins in Ha from
# mf.e_tot, get_h1eff, kernel (total and active), et[0]-mf.e_tot and spin_square.
@pytest.mark.parametrize(
    "basis,mode,ncore,scf,core,roots,active,correlation",
    [
        (
            "STO-3G",
            "JK",
            1,
            -7.861950402927831,
            -6.804087601923508,
            [-7.882179188888699, -7.766079889586225, -7.748791452116081],
            -1.0780915869651908,
            -0.0202287859608683,
        ),
        (
            "STO-3G",
            "JK",
            3,
            -74.96498213308513,
            -68.832069786968,
            [-74.97291361139388, -74.58255981164191, -74.50561193071339],
            -6.140843824425872,
            -0.007931478308748297,
        ),
        (
            "def2-SVP",
            "JK",
            3,
            -75.95973765615945,
            -69.77358622102616,
            [-75.96032048965795, -75.63126225150724, -75.61070358722417],
            -6.186734268631781,
            -0.000582833498498303,
        ),
        (
            "STO-3G",
            "J",
            3,
            -74.96533403379355,
            -68.83207676416652,
            [-74.97291357031764, -74.5825612767674, -74.50561366618241],
            -6.140836806151128,
            -0.007579536524090713,
        ),
    ],
)
def test_calc_energy_fitted_roots(basis, mode, ncore, scf, core, roots, active, correlation):
    if ncore == 1:
        frame = _make_frame([3, 1], [6.94, 1.008], _LIH)
        space = (5, 2)
    else:
        frame = _make_frame([8, 1, 1], [15.999, 1.008, 1.008], _WATER)
        space = (4, 4)
    rhf = atv.scf.RHF(basis, tol=1e-12, max_iter=200)
    rhf.set_convergence(1e-12, residual=1e-10)
    rhf.set_init_guess("hcore")
    rhf.set_diis(8, start=1)
    rhf.set_damping(0)
    rhf.set_density_fitting(mode, aux_basis="def2-universal-jkfit")
    result = atv.scf.CASCI(rhf).calc_energy(frame, *space, n_states=3)
    assert result.ncore == ncore
    assert result.multiplicities == [1, 3, 1]
    np.testing.assert_allclose(result.root_energies, roots, atol=1e-8, rtol=0)
    np.testing.assert_allclose(
        [rhf.energy(), result.e_casci, result.e_cas, result.e_casci - result.e_cas, result.e_corr],
        [scf, roots[0], active, core, correlation],
        atol=1e-8,
        rtol=0,
    )
    if ncore == 3 and mode == "JK" and basis == "STO-3G":
        # PySCF 2.15.1 mcscf.casci.CASCI on the same fitted orbitals, exact ERIs.
        assert abs(result.e_casci - (-74.97292708689034)) > 1e-5
