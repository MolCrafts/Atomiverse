"""Canonical MP2 AO energy densities."""

from pathlib import Path

import atomiverse as atv
import numpy as np
import pytest
from test_hf_bindings import diatomic_frame, h2_frame, water_frame

# PySCF 2.15.1, neutral Cartesian STO-3G, symmetry off. In Å, water_frame
# (O 0 0 .1173, H 0 ±.7572 -.4692), OH (O at origin, H 0 0 .9697).
# RHF water, UHF water (5,5), UHF OH (5,4), MINAO, init_guess_breaksym=0,
# DIIS(12,1), damp=0, 200 cycles, conv_tol=1e-12, conv_tol_grad=1e-10.
# MP2(frozen=None).kernel(with_t2=True), zero singles, e_tot/e_corr,
# get_ovlp, get_hcore, int2e(s1), HF make_rdm1, MP2 make_rdm1 and make_rdm2
# (ao_repr=True), concatenated in C order.
_TABLE = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/mp2_density.npy")


def _reference(case):
    offset = 0
    for name, n, spins in (("rhf", 7, 1), ("uhf", 7, 2), ("oh", 6, 2)):
        matrices = (spins, n, n)
        pairs = (2 * spins - 1, n, n, n, n)
        arrays = []
        for shape in ((2,), (n, n), (n, n), (n,) * 4, matrices, matrices, pairs):
            end = offset + np.prod(shape)
            arrays.append(_TABLE[offset:end].reshape(shape))
            offset = end
        if name == case:
            return arrays
    raise ValueError(case)


def _norms():
    # Same-centre overlap of two normalized Gaussian primitives of
    # angular momentum l. RHF retains the printed contraction coefficients.
    def norm(exponents, coefficients, angular=0):
        a = np.array(exponents)
        overlap = (2 * np.sqrt(np.outer(a, a)) / np.add.outer(a, a)) ** (1.5 + angular)
        return np.sqrt(coefficients @ overlap @ coefficients)

    core = [0.15432897, 0.53532814, 0.44463454]
    valence = [5.0331513, 1.1695961, 0.380389]
    s1 = norm([130.70932, 23.808861, 6.4436083], core)
    s2 = norm(valence, [-0.09996723, 0.39951283, 0.70011547])
    p = norm(valence, [0.15591627, 0.60768372, 0.39195739], 1)
    h = norm([3.42525091, 0.62391373, 0.1688554], core)
    return np.array([s1, s2, p, p, p, h, h])


def _axes(d):
    # The OH beta hole selects an arbitrary axis in O (2px, 2py).
    occ, axes = np.linalg.eigh(d[1, 2:4, 2:4])
    assert occ[1] - occ[0] > 0.9
    rotation = np.eye(6)
    rotation[2:4, 2:4] = axes
    return rotation


def _rotate(g, axes):
    return np.einsum("...pqrs,pi,qj,rk,sl->...ijkl", g, axes, axes, axes, axes, optimize=True)


def _densities(case):
    frame = water_frame()
    if case == "oh":
        frame = diatomic_frame(0.9697, element=8, mass=15.999)
        frame["atoms"]["atomic_number"] = np.array([8, 1], dtype=np.uint32)
        frame["atoms"]["mass"] = np.array([15.999, 1.008])
    mf = (
        atv.scf.RHF("STO-3G", max_iter=200)
        if case == "rhf"
        else atv.scf.UHF("STO-3G", 5, 4 if case == "oh" else 5, max_iter=200)
    )
    mf.set_init_guess("minao")
    mf.set_convergence(1e-12, 1e-10)
    mf.set_diis(12, 1)
    mf.set_damping(0)
    mf.set_threads(1)
    if case != "rhf":
        _, _, overlap = mf.initial_density(frame, with_overlap=True)
        np.testing.assert_allclose(overlap, _reference(case)[1], atol=1e-10, rtol=0)
    method = atv.scf.MP2(mf)
    first = method.calc_density(frame)
    assert first.rdm2 is None
    result = method.calc_density(frame, order=2)
    assert isinstance(result, atv.scf.MP2DensityResult)
    one, pair = result.rdm1, result.rdm2
    np.testing.assert_allclose(first.rdm1, one, atol=1e-10, rtol=0)
    assert mf.converged()
    energy = result.energy
    assert abs(energy.e_tot - mf.energy() - energy.e_corr) < 1e-12
    assert abs(frame.meta["energy"] / 27.211386245988 - energy.e_tot) < 1e-12
    if case == "rhf":
        norms = _norms()
        scale = np.outer(norms, norms)
        d = (one * scale)[None]
        g = (pair * np.multiply.outer(scale, scale))[None]
    else:
        assert isinstance(one, tuple) and isinstance(pair, tuple)
        d, g = np.asarray(one), np.asarray(pair)
    return np.array([energy.e_tot, energy.e_corr]), d, g


@pytest.mark.parametrize("case", ["rhf", "uhf", "oh"])
def test_calc_density_matches_energy_and_all_spin_blocks(case):
    expected, s, _, _, _, one, pair = _reference(case)
    energies, d, g = _densities(case)
    np.testing.assert_allclose(energies, expected, atol=1e-8, rtol=0)
    # Oxygen 1s, 2s, 2px, 2py, 2pz, then H 1s. Resolve the OH degeneracy
    # only after checking the native spin traces and the transverse metric.
    counts = {"rhf": [10], "uhf": [5, 5], "oh": [5, 4]}[case]
    np.testing.assert_allclose(np.einsum("ipq,qp->i", d, s), counts, atol=1e-8, rtol=0)
    if case == "oh":
        np.testing.assert_allclose(s[2:4], np.eye(6)[2:4], atol=1e-12, rtol=0)
        a, b = _axes(d), _axes(one)
        d, g = a.T @ d @ a, _rotate(g, a)
        one, pair = b.T @ one @ b, _rotate(pair, b)
    np.testing.assert_allclose(d, one, atol=1e-6, rtol=0)
    np.testing.assert_allclose(g, pair, atol=1e-6, rtol=0)


def test_calc_density_order_and_snapshot_lifetime():
    method = atv.scf.MP2(atv.scf.RHF("STO-3G", tol=1e-12))
    first = method.calc_density(h2_frame(), 2)
    d, g = first.rdm1, first.rdm2
    second = method.calc_density(h2_frame(0.90))
    assert second.rdm2 is None
    assert not np.allclose(second.rdm1, d)
    np.testing.assert_array_equal(first.rdm1, d)
    np.testing.assert_array_equal(first.rdm2, g)
    d.fill(0)
    g.fill(0)
    assert np.any(first.rdm1) and np.any(first.rdm2)
    with pytest.raises(AttributeError):
        first.rdm1 = d
    with pytest.raises(AttributeError):
        first.rdm2 = g
    del method
    assert np.any(second.rdm1)


def test_calc_density_refuses_unsupported_references():
    assert not hasattr(atv.scf.MP2(atv.scf.ROHF("STO-3G", 1, 1)), "calc_density")
    mf = atv.scf.RHF("STO-3G")
    method = atv.scf.MP2(mf)
    frame = h2_frame()
    for order in (0, 3):
        with pytest.raises(ValueError, match="order"):
            method.calc_density(frame, order)
    method.set_frozen(1)
    with pytest.raises(ValueError, match="all-electron"):
        method.calc_density(frame)
    method.set_frozen(0)
    method.set_spin_scaling(1.2, 1 / 3)
    with pytest.raises(ValueError, match="scaling"):
        method.calc_density(frame)
    method.set_spin_scaling(1, 1)
    mf.set_density_fitting("JK")
    with pytest.raises(ValueError, match="RI"):
        method.calc_density(frame)
    assert frame.meta["energy"] == -314.15


def test_calc_density_refuses_failed_scf():
    mf = atv.scf.RHF("STO-3G", max_iter=1, tol=1e-12)
    with pytest.raises(ValueError, match="did not converge"):
        atv.scf.MP2(mf).calc_density(water_frame(), 2)
