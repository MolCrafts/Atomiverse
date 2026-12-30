"""Signed neutral roots on unrestricted doublets."""

import gc

import atomiverse as atv
import numpy as np
import pytest
from test_hf_bindings import water_frame
from test_npa import oh as oh


# PySCF 2.15.1, all-electron Cartesian STO-3G, UHF MINAO (5,4),
# conv_tol=1e-11, conv_tol_grad=1e-10. UADC adc(3), ee, exact ERIs,
# no symmetry or properties. Diagonalize UADCEE.gen_matvec on unit
# columns and multiply the four lowest eigenvalues by 27.211386245988.
# OH along z, 0.96966 A. H2O+ O(0,0,.1173), H(0,+/-.7572,-.4692) A.
@pytest.mark.parametrize(
    "charge,energy,s2,roots",
    [
        (0, -74.3626332768421, 0.75325503195175, [-0.0165563504234, 6.027507276713, 10.734291945896, 12.581991198541]),
        (1, -74.65589871362084, 0.75520204033044, [2.380196453597, 8.010134454501, 15.337223567329, 16.966313455180]),
    ],
)
def test_solve_signed_roots(oh, charge, energy, s2, roots):
    frame = water_frame() if charge else oh
    mf = atv.scf.UHF("STO-3G", 5, 4, charge, max_iter=200)
    mf.set_init_guess("minao")
    mf.set_convergence(1e-11, 1e-10)
    solver = atv.scf.UADC3(mf)
    mf.calc_energy(frame)
    assert (mf.n_alpha, mf.n_beta) == (5, 4)
    assert mf.energy() == pytest.approx(energy, abs=1e-8)
    assert mf.spin_square() == pytest.approx(s2, abs=1e-7)
    before = frame.meta["energy"]
    coords = np.array(frame["atoms"]["z"], copy=True)
    del mf
    gc.collect()
    result = solver.solve(4)
    np.testing.assert_allclose(result.energy_ev, roots, rtol=0, atol=1e-5)
    assert len(result.residual_norm_ha) == 4
    assert all(0 <= r <= 1e-9 for r in result.residual_norm_ha)
    assert frame.meta["energy"] == before
    np.testing.assert_array_equal(frame["atoms"]["z"], coords)
    with pytest.raises(AttributeError):
        result.energy_ev = []
    with pytest.raises(ValueError, match="positive root count"):
        solver.solve(0)
    with pytest.raises(ValueError, match="exceeds"):
        solver.solve(171 if charge else 60)
