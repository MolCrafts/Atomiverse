"""Public Gaussian cross-overlap, projection and occupied column readout."""

from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import needs
from test_scf import _make_frame

pytestmark = needs("ATV_BUILD_HF")


def water(positions):
    return _make_frame([8, 1, 1], [15.999, 1.008, 1.008], positions)


def test_project_matches_occupied_space_after_independent_rhf():
    # PySCF 2.15.1, neutral water RHF, 6-31G Cartesian (NORMALIZE_GTO=False),
    # conv_tol=1e-11 and conv_tol_grad=1e-8, project_mo_nr2nr into normalized
    # def2-SVP. P_ao = X Q Q.T X.T for retained canonical X and Q from the
    # SVD of X.T S Y with singular values > 1e-10. Positions below in Å.
    path = Path(__file__).resolve().parents[2] / "tests/data/reference/hf_ao_cross_overlap.npy"
    data = np.load(path)
    source = water([[0, 0, 0], [0.9572, 0, 0], [-0.239, 0.927, 0]])
    rhf = atv.scf.RHF("6-31G", tol=1e-11, max_iter=200)
    rhf.set_convergence(1e-11, residual=1e-8)
    rhf.calc_energy(source)
    assert rhf.converged()
    occupied = rhf.occupied_coefficients()
    assert occupied.shape == (13, 5)
    transfer = atv.scf.OrbitalProjection("6-31G", "def2-SVP")
    for hydrogen, expected_rank in (([-0.211, 0.946, 0.059], 24), ([0.97301, 0.031, -0.022], 19)):
        target = water([[0.012, -0.018, 0.033], [0.973, 0.031, -0.022], hydrogen])
        matrices = []
        for _ in range(5):
            rows, cols = data[:2].astype(int)
            end = 2 + rows * cols
            matrices.append(data[2:end].reshape(rows, cols))
            data = data[end:]
        c, t, metric, y, projector = matrices
        np.testing.assert_allclose(transfer.cross_overlap(source, target), t, atol=1e-9, rtol=0)
        square = atv.scf.OrbitalProjection("def2-SVP", "def2-SVP")
        np.testing.assert_allclose(square.cross_overlap(target, target), metric, atol=1e-9, rtol=0)
        fixed, rank, columns = transfer.project(source, target, np.asfortranarray(c))
        assert (rank, columns) == (expected_rank, 5)
        np.testing.assert_allclose(fixed, y, atol=1e-8, rtol=0)
        result, rank, columns = transfer.project(source, target, occupied)
        assert (rank, columns) == (expected_rank, 5)
        values, vectors = np.linalg.eigh(metric)
        keep = values > transfer.threshold
        root = np.sqrt(values[keep])[:, None] * vectors[:, keep].T
        q, singular, _ = np.linalg.svd(root @ result, full_matrices=False)
        assert np.count_nonzero(singular > 1e-10) == columns
        reference = root @ projector @ root.T
        assert np.trace(reference) == pytest.approx(columns, abs=1e-10, rel=0)
        assert np.linalg.norm(q @ q.T - reference, ord=2) < 1e-7
    assert not data.size
    occupied.fill(0)
    assert np.any(rhf.occupied_coefficients())


@pytest.mark.parametrize("spins", [(1, 0), (0, 1)])
def test_occupied_coefficients_spin_blocks_use_raw_sto3g_coordinates(spins):
    atom = _make_frame([1], [1.008], [(0, 0, 0)])
    uhf = atv.scf.UHF("STO-3G", *spins)
    with pytest.raises(RuntimeError, match="converged"):
        uhf.occupied_coefficients()
    uhf.calc_energy(atom)
    channels = uhf.occupied_coefficients()
    alpha, beta = channels if spins[0] else channels[::-1]
    assert alpha.shape == (1, 1) and beta.shape == (1, 0)
    transfer = atv.scf.OrbitalProjection("STO-3G", "STO-3G")
    metric = transfer.cross_overlap(atom, atom)
    np.testing.assert_allclose(alpha.T @ metric @ alpha, [[1.0]], atol=1e-13, rtol=0)
    a, b = transfer.project(atom, atom, (alpha, beta))
    np.testing.assert_allclose(a[0], alpha, atol=1e-13, rtol=0)
    assert a[1:] == (1, 1) and b[1:] == (1, 0)
    assert b[0].shape == beta.shape


@pytest.mark.parametrize("source_wrapped,target_wrapped", [(True, False), (False, True), (True, True)])
def test_project_restores_molecular_centers_from_images(source_wrapped, target_wrapped):
    whole = _make_frame([1, 1], [1, 1], [(9.7, 0, 0), (10.4, 0, 0)])
    wrapped = _make_frame([1, 1], [1, 1], [(9.7, 0, 0), (0.4, 0, 0)])
    wrapped.box = molpy.Box.cube(10.0)
    for axis in "xyz":
        wrapped["atoms"].insert("i" + axis, np.array([0, int(axis == "x")], np.int32))
    source = wrapped if source_wrapped else whole
    target = wrapped if target_wrapped else whole
    transfer = atv.scf.OrbitalProjection("STO-3G", "STO-3G")
    metric = transfer.cross_overlap(whole, whole)
    np.testing.assert_allclose(transfer.cross_overlap(source, target), metric, atol=1e-13, rtol=0)
    # Identical full-rank AO spaces map each basis vector to itself.
    y, rank, columns = transfer.project(source, target, np.eye(2))
    np.testing.assert_allclose(y, np.eye(2), atol=1e-13, rtol=0)
    assert (rank, columns) == (2, 2)
    np.testing.assert_array_equal(wrapped["atoms"]["x"], [9.7, 0.4])
    np.testing.assert_array_equal(wrapped["atoms"]["ix"], [0, 1])


def test_occupied_coefficients_include_ghost_basis_in_raw_metric():
    pair = _make_frame([1, 1], [1.008, 1.008], [(0, 0, 0), (0, 0, 0.74)])
    uhf = atv.scf.UHF("STO-3G", 1, 0)
    uhf.set_ghost_atoms([1])
    uhf.calc_energy(pair)
    assert uhf.converged()
    alpha, beta = uhf.occupied_coefficients()
    assert alpha.shape == (2, 1) and beta.shape == (2, 0)
    metric = atv.scf.OrbitalProjection("STO-3G", "STO-3G").cross_overlap(pair, pair)
    # A single occupied spin orbital carries one electron, including its ghost-center amplitude.
    np.testing.assert_allclose(alpha.T @ metric @ alpha, [[1.0]], atol=1e-13, rtol=0)


def test_project_preserves_dependent_and_zero_columns_at_coincident_centers():
    source = _make_frame([1], [1], [(0, 0, 0)])
    target = _make_frame([1, 1], [1, 1], [(0, 0, 0)] * 2)
    transfer = atv.scf.OrbitalProjection("STO-3G", "STO-3G")
    # Two identical basis functions share the minimum-norm solution equally.
    result, rank, columns = transfer.project(source, target, np.array([[2.0, 0.0, 2.0]]))
    np.testing.assert_allclose(result, [[1, 0, 1], [1, 0, 1]], atol=1e-13, rtol=0)
    assert (rank, columns) == (1, 1)
    assert transfer.project(source, target, np.zeros((1, 2)))[2] == 0


def test_project_rejects_invalid_inputs_and_exact_threshold():
    atom = _make_frame([1], [1], [(0, 0, 0)])
    name = "STO-3G"
    for bad in (-1, np.inf, np.nan):
        with pytest.raises(ValueError, match="threshold"):
            atv.scf.OrbitalProjection(name, name, threshold=bad)
    transfer = atv.scf.OrbitalProjection(name, name)
    assert transfer.source_basis == transfer.target_basis == name
    with pytest.raises(ValueError, match="source AO"):
        transfer.project(atom, atom, np.eye(2))
    with pytest.raises(ValueError, match="finite"):
        transfer.project(atom, atom, np.array([[np.nan]]))
    with pytest.raises(TypeError):
        transfer.project(atom, atom, np.ones(1))
    with pytest.raises(RuntimeError, match="converged"):
        atv.scf.RHF(name).occupied_coefficients()
    incomplete = atv.scf.RHF("6-31G", max_iter=1)
    incomplete.calc_energy(water([[0, 0, 0], [0.9572, 0, 0], [-0.239, 0.927, 0]]))
    assert not incomplete.converged()
    with pytest.raises(RuntimeError, match="converged"):
        incomplete.occupied_coefficients()
    value = transfer.cross_overlap(atom, atom)[0, 0]
    with pytest.raises(RuntimeError, match="no basis"):
        atv.scf.OrbitalProjection(name, name, value).project(atom, atom, np.eye(1))
    bad_frame = _make_frame([1], [1], [(np.inf, 0, 0)])
    with pytest.raises(ValueError, match="finite"):
        transfer.cross_overlap(atom, bad_frame)


def test_project_spherical_d_shell_identity_and_transpose():
    a = water([[0, 0, 0], [0.9572, 0, 0], [-0.239, 0.927, 0]])
    b = water([[0.012, -0.018, 0.033], [0.973, 0.031, -0.022], [-0.211, 0.946, 0.059]])
    transfer = atv.scf.OrbitalProjection("def2-SVP", "def2-SVP")
    np.testing.assert_allclose(transfer.cross_overlap(a, b), transfer.cross_overlap(b, a).T, atol=1e-13, rtol=0)
    y, rank, columns = transfer.project(a, a, np.eye(24)[:, ::-1])
    assert rank == columns == 24
    np.testing.assert_allclose(y, np.eye(24)[:, ::-1], atol=1e-12, rtol=0)


def test_cross_overlap_cartesian_and_spherical_through_g_shells():
    # At one center different spherical harmonics are orthogonal. The last
    # def2-TZVPPD shell on Sc is g, with nine normalized real harmonics.
    a = _make_frame([21], [44.956], [(0, 0, 0)])
    b = _make_frame([21], [44.956], [(0.11, -0.22, 0.33)])
    sph, cart = "def2-TZVPPD", "def2-TZVPPD-Cartesian"
    metric = atv.scf.OrbitalProjection(sph, sph).cross_overlap(a, a)
    np.testing.assert_allclose(metric[-9:, -9:], np.eye(9), atol=1e-13, rtol=0)
    ab = atv.scf.OrbitalProjection(cart, sph).cross_overlap(a, b)
    ba = atv.scf.OrbitalProjection(sph, cart).cross_overlap(b, a)
    np.testing.assert_allclose(ab, ba.T, atol=1e-13, rtol=0)
