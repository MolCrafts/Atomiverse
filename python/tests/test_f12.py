"""Occupied operators on the latest molecular RHF determinant."""

import gc
from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_HF")


def water(dx=0.0):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
    atoms.insert("mass", np.array([15.999, 1.008, 1.008]))
    atoms.insert("x", np.array([0.0, 0.11 + dx, -0.07]))
    atoms.insert("y", np.array([0.0, 0.76, -0.73]))
    atoms.insert("z", np.array([0.0, 0.59, 0.63]))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(20.0)
    return frame


def direct_exchange(w):
    assert w.shape == (5, 5, 5, 5)
    assert not w.flags["W"]
    np.testing.assert_allclose(w, w.transpose(2, 3, 0, 1), atol=1e-12, rtol=0)
    np.testing.assert_allclose(w, w.swapaxes(0, 1), atol=1e-12, rtol=0)
    return np.stack([np.einsum("iijj->ij", w), np.einsum("ijji->ij", w)])


# PySCF 2.15.1, water() in Angstrom, spherical def2-SVP, neutral singlet.
# RHF guess 1e, conv_tol=1e-12, conv_tol_grad=1e-11, direct_scf_tol=1e-14.
# mp2f12_slow.trans(mol.intor(op, aosym="s1"), [C_occ]*4), direct/exchange
# for yp, stg at 0.5 and 1, then stg at 2. Last two records are independent
# ordered pair contractions with t_minj=-(3 delta_mi delta_nj + delta_mj delta_ni)/(8 zeta)
# in energy_f12, before projector subtractions. Totals below in Hartree.
@pytest.mark.parametrize(
    "index,zeta,y_total,tau_total",
    [
        (0, 0.5, -33.36774189588068, 1.4537238882494576),
        (1, 1.0, -11.571999300406144, 0.5965588712490516),
    ],
)
def test_run_occupied_operators_and_pair_terms(index, zeta, y_total, tau_total):
    data = Path(__file__).resolve().parents[2] / "tests/data/reference/f12_occupied.npy"
    ref = np.load(data).reshape(7, 2, 5, 5)
    frame = water()
    hf = atv.scf.RHF("def2-SVP", tol=1e-12, max_iter=200)
    hf.set_init_guess("hcore")
    hf.set_convergence(1e-12, residual=1e-11)
    hf.calc_energy(frame)
    assert hf.converged()
    energy = frame.meta["energy"]
    obs = atv.scf.F12Pairs(hf, zeta)
    assert obs.zeta == zeta
    result = obs.run()
    y = direct_exchange(result.yukawa)
    r = direct_exchange(result.slater)
    r2 = direct_exchange(atv.scf.F12Pairs(hf, 2 * zeta).run().slater)
    np.testing.assert_allclose([y, r], ref[2 * index : 2 * index + 2], rtol=0, atol=1e-10)
    np.testing.assert_allclose(r2, ref[3 + index], rtol=0, atol=1e-10)
    v = -(5 * y[0] - y[1]) / (4 * zeta)
    b = (7 * r2[0] + r2[1]) / 32
    np.testing.assert_allclose([v, b], ref[5 + index], rtol=0, atol=1e-9)
    np.testing.assert_allclose([v.sum(), b.sum()], [y_total, tau_total], rtol=0, atol=1e-9)
    assert frame.meta["energy"] == energy


def test_run_retains_reference_and_refreshes_geometry():
    hf = atv.scf.RHF("STO-3G")
    obs = atv.scf.F12Pairs(hf, 1.0)
    with pytest.raises(RuntimeError, match="converged"):
        obs.run()
    hf.calc_energy(water())
    first = obs.run()
    snapshot = first.slater
    hf.calc_energy(water(0.4))
    del hf
    gc.collect()
    second = obs.run().slater
    assert not np.allclose(snapshot, second)
    np.testing.assert_array_equal(first.slater, snapshot)


@pytest.mark.parametrize("zeta", [0.0, -1.0, np.nan, np.inf])
def test_constructor_rejects_invalid_exponent(zeta):
    with pytest.raises(ValueError, match="zeta"):
        atv.scf.F12Pairs(atv.scf.RHF("STO-3G"), zeta)


def test_run_rejects_stale_reference_after_failed_frame_borrow():
    hf = atv.scf.RHF("STO-3G")
    hf.calc_energy(water())
    obs = atv.scf.F12Pairs(hf, 1.0)
    with pytest.raises(RuntimeError, match="expected a molpy"):
        hf.calc_energy(object())
    with pytest.raises(RuntimeError, match="completed"):
        obs.run()


# PySCF 2.15.1, water() in Angstrom, Cartesian 6-31G RHF, hcore, DIIS(8,1),
# conv_tol=1e-12, conv_tol_grad=1e-10, direct_scf_tol=1e-14. Project STO-3G
# with mp2f12_slow.find_cabs (1e-8). int2e_yp_sph and int2e_stg_sph coincide
# with Cartesian s/p. Contract Y, tau, -R_pq v_pq and both -R_lc v_lc terms
# separately with the explicit energy_f12 amplitude tensor, in Hartree.
@pytest.mark.parametrize(
    "zeta,expected",
    [
        (0.5, [-33.28889639717748, 1.4473786623624796, 31.841805721790696, 0.1455337153384714]),
        (1.0, [-11.554186704170123, 0.5950904178440448, 10.532449503208575, 0.15179191902969846]),
    ],
)
def test_pair_terms_with_complementary_projection(zeta, expected):
    hf = atv.scf.RHF("6-31G", tol=1e-12, max_iter=200)
    hf.set_init_guess("hcore")
    hf.set_diis(8, 1)
    hf.set_convergence(1e-12, residual=1e-10)
    hf.calc_energy(water())
    terms = atv.scf.F12Pairs(hf, zeta).pair_terms("STO-3G")
    np.testing.assert_allclose(
        [terms.yukawa, terms.kinetic, terms.orbital, terms.complement, terms.total],
        [*expected, sum(expected)],
        atol=1e-9,
        rtol=0,
    )


def test_pair_terms_rejects_empty_complement():
    hf = atv.scf.RHF("6-31G")
    hf.calc_energy(water())
    with pytest.raises(ValueError, match="independent complement"):
        atv.scf.F12Pairs(hf, 1.0).pair_terms("6-31G")
