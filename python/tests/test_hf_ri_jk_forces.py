"""Molecular RI-JK energy and analytic nuclear forces."""

import atomiverse as atv
import numpy as np
import pytest
from test_hf_bindings import h2_frame
from test_scf import _make_frame


# PySCF 2.15.1, spherical def2-SVP with density_fit(only_dfj=False),
# def2-universal-jkfit, MINAO, conv_tol=1e-11, conv_tol_grad=1e-8.
# Input in Bohr = xyz * 1.8897261245650618. kernel() in Ha and negative
# nuc_grad_method().kernel() with auxbasis_response=True in Ha/Bohr.
@pytest.mark.parametrize(
    "charge,energy,expected",
    [
        pytest.param(
            0,
            -75.95973765615949,
            [
                [-0.0040603931772678625, 0.0016860423686015508, -0.03770367266355601],
                [0.000799222732415665, -0.021948189514560568, 0.018465879236554184],
                [0.0032611704448505807, 0.020262147145959863, 0.01923779342701004],
            ],
            id="water",
        ),
        pytest.param(
            1,
            -75.56298064409486,
            [
                [0.00006096976691838396, 0.0004364506759114706, 0.00033021509446706787],
                [0.0011476755724872528, 0.01935083244910052, 0.0005264957721944352],
                [-0.0012086453394082874, -0.019787283125011657, -0.000856710866661059],
            ],
            id="cation",
        ),
    ],
)
def test_calc_forces_ri_jk(charge, energy, expected):
    xyz = [[0.05, 0.02, 0.11], [0.03, 0.8, -0.47], [-0.06, -0.72, -0.51]]
    frame = _make_frame([8, 1, 1], [15.999, 1.008, 1.008], xyz)
    method = (
        atv.scf.UHF("def2-SVP", 5, 4, charge=charge, max_iter=200) if charge else atv.scf.RHF("def2-SVP", max_iter=200)
    )
    method.set_init_guess("minao")
    method.set_density_fitting("JK", aux_basis="def2-universal-jkfit")
    method.set_convergence(1e-11, residual=1e-8)
    forces = method.calc_forces(frame)
    assert method.converged()
    assert method.energy() == pytest.approx(energy, abs=1e-8, rel=0)
    assert frame.meta["energy"] / 27.211386245988 == pytest.approx(energy, abs=1e-8, rel=0)
    np.testing.assert_allclose(forces / (27.211386245988 * 1.8897261245650618), expected, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(np.column_stack([frame["atoms"][k] for k in ("fx", "fy", "fz")]), forces)


def test_uhf_fit_selector_and_unsupported_j_forces():
    method = atv.scf.UHF("STO-3G", 1, 1)
    assert method.density_fitting == "none"
    method.set_init_guess("minao")
    exact = method.calc_forces(h2_frame())
    # PySCF 2.15.1 UHF/STO-3G H2 at 0.74 Å, conv_tol=1e-12,
    # conv_tol_grad=1e-10, -nuc_grad_method().kernel()[0,2], Ha/Bohr.
    assert exact[0, 2] / (27.211386245988 * 1.8897261245650618) == pytest.approx(0.027679600706794982, abs=1e-8, rel=0)
    method.set_density_fitting("J")
    assert method.aux_basis == "def2-universal-jkfit"
    with pytest.raises(RuntimeError, match="RI::JK"):
        method.calc_forces(h2_frame())
    method.set_density_fitting("none")
    np.testing.assert_allclose(method.calc_forces(h2_frame()), exact, rtol=0, atol=1e-10)
