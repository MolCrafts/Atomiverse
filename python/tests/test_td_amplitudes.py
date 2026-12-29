"""Spin-resolved response in the reference MO basis."""

from itertools import product
from pathlib import Path

import atomiverse as atv
import numpy as np
import pytest
from _domains import skip_module_unless
from test_scf import _HARTREE_IN_EV, _h2o_pyscf_frame, _make_frame

skip_module_unless("ATV_BUILD_HF")

# PySCF 2.15.1 tdscf kernel e and xy, Cartesian STO-3G, symmetry off.
# Rows follow CASES, three lowest roots each. Columns are Ha, then flattened
# Xα, Xβ, Yα, Yβ and right padding. Restricted β = ±α, scalar TDA Y = 0.
# Water coordinates from _h2o_pyscf_frame (Å), atoms at the origin.
# LDA,VWN5, level 3 Treutler radial and radii adjustment, original Becke,
# NWChem pruning, small_rho_cutoff=0. SCF 1e-11 Ha, gradient 1e-9.
# TD residual 1e-9 (Ha² for Casida). Li used all ten unit guesses and
# all ten roots to converge and isolate its lowest p multiplet.
PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/td_amplitudes.npy")
CASES = [
    ("water", "TDA", False, 1),
    ("water", "TDA", False, -1),
    ("water", "TDHF", False, 1),
    ("water", "TDHF", False, -1),
    ("water", "RKSTDA", True, 1),
    ("water", "RKSTDA", True, -1),
    ("water", "TDDFT", True, 1),
    ("water", "TDDFT", True, -1),
    ("cation", "UHFTDA", False, 0),
    ("cation", "UKSTDA", True, 0),
    ("cation", "TDDFT", True, 0),
    ("Be", "TDA", False, 1),
    ("Be", "TDHF", False, 1),
    ("Be", "RKSTDA", True, 1),
    ("Be", "TDDFT", True, 1),
    ("Li", "UHFTDA", False, 0),
    ("Li", "UKSTDA", True, 0),
    ("Li", "TDDFT", True, 0),
]


def _reference(case, ks):
    kwargs = {"basis": "STO-3G", "charge": int(case == "cation"), "tol": 1e-11, "max_iter": 200}
    if ks:
        kwargs["xc"] = "LSDA"
    if case in ("Li", "cation"):
        kwargs["n_alpha"], kwargs["n_beta"] = (2, 1) if case == "Li" else (5, 4)
        method = atv.scf.UKS if ks else atv.scf.UHF
    else:
        method = atv.scf.RKS if ks else atv.scf.RHF
    mf = method(**kwargs)
    mf.set_convergence(mf.tol, residual=1e-9)
    if ks:
        mf.set_grid("Fine")
    if case in ("water", "cation"):
        frame = _h2o_pyscf_frame()
    else:
        z, mass = (3, 6.94) if case == "Li" else (4, 9.012)
        frame = _make_frame([z], [mass], [(0.0, 0.0, 0.0)])
    mf.calc_energy(frame)
    assert mf.converged()
    return mf


def _water_error(actual, expected, shapes):
    # One phase per root shared between spins and directions. For each such
    # choice minimize over orbital signs shared by *all* roots and X and Y.
    phases = np.array(list(product((-1, 1), repeat=3)))
    error = np.zeros(len(phases))
    offset = 0
    for no, nv in shapes:
        signs = np.array(list(product((-1, 1), repeat=no + nv)))
        gauge = (signs[:, :no, None] * signs[:, None, no:]).reshape(len(signs), -1)
        cols = slice(offset, offset + no * nv)
        trial = actual.reshape(3, 2, -1)[:, :, cols] * gauge[:, None, None, :]
        pin = expected.reshape(3, 2, -1)[:, :, cols]
        delta = trial[None] - pin * phases[:, None, :, None, None]
        error = np.maximum(error, np.abs(delta).max(axis=(2, 3, 4)).min(axis=1))
        offset += no * nv
    return error.min()


def _multiplet_projector(rows, lithium):
    # The three roots span the entire p shell. Fix the relative 1s/2s
    # sign and, for Li, align the independent beta p frame to alpha 2s→p
    # with one orthogonal polar factor for both X and Y.
    blocks = rows.copy().reshape(3, 2, -1)
    valence = blocks[:, 0, 3:6]
    if np.vdot(blocks[:, 0, :3], valence) < 0:
        blocks[:, :, :3] *= -1
        if not lithium:
            blocks[:, :, 6:9] *= -1
    if lithium:
        u, _, vt = np.linalg.svd(blocks[:, 0, 7:10].T @ valence)
        blocks[:, :, 7:10] = blocks[:, :, 7:10] @ (u @ vt)
    vectors = blocks.reshape(3, -1).T
    assert np.linalg.matrix_rank(vectors) == 3
    q, _ = np.linalg.qr(vectors)
    return q @ q.T


@pytest.mark.parametrize("index", range(len(CASES)), ids=["-".join(map(str, row)) for row in CASES])
def test_spin_amplitudes(index):
    case, solver, ks, sign = CASES[index]
    mf = _reference(case, ks)
    td = getattr(atv.scf, solver)(mf)
    channel = atv.scf.ExcitationChannel.triplet if sign < 0 else atv.scf.ExcitationChannel.singlet
    result = td.solve(3, channel) if sign else td.solve(3)
    assert result.channel == channel
    assert result.tda == solver.endswith("TDA")
    pin = PINS[3 * index : 3 * index + 3]
    assert result.energy_ev.shape == (3,)
    np.testing.assert_allclose(result.energy_ev / _HARTREE_IN_EV, pin[:, 0], atol=2e-6, rtol=0)
    shapes = {"water": ((5, 2), (5, 2)), "cation": ((5, 2), (4, 3)), "Be": ((2, 3), (2, 3)), "Li": ((2, 3), (1, 4))}[
        case
    ]
    assert isinstance(result.x, tuple) and isinstance(result.y, tuple)
    x, y = result.x, result.y
    for block, shape in zip((*x, *y), shapes * 2, strict=True):
        assert block.shape == (3, *shape)
        assert block.flags.c_contiguous and block.dtype == np.float64
    if sign:
        np.testing.assert_array_equal(x[1], sign * x[0])
        np.testing.assert_array_equal(y[1], sign * y[0])
    if sign < 0:
        assert not result.transition_dipole_au.any() and not result.oscillator_strength.any()
    forward, backward = (np.hstack([block.reshape(3, -1) for block in pair]) for pair in (x, y))
    assert backward.any() != result.tda
    np.testing.assert_allclose(forward @ forward.T - backward @ backward.T, np.eye(3), atol=1e-9, rtol=0)
    actual = np.hstack((forward, backward))
    expected = pin[:, 1 : 1 + actual.shape[1]]
    if case in ("water", "cation"):
        error = _water_error(actual, expected, shapes)
    else:
        error = np.max(abs(_multiplet_projector(actual, case == "Li") - _multiplet_projector(expected, case == "Li")))
    assert error <= 2e-6


def test_result_owns_both_directions():
    td = atv.scf.TDHF(_reference("water", False))
    first = td.solve(2)
    saved = first.x, first.y
    td.solve(1)
    del td
    for name, blocks in zip(("x", "y"), saved, strict=True):
        with pytest.raises(AttributeError):
            setattr(first, name, blocks)
        for block in getattr(first, name):
            block[:] = np.nan
        np.testing.assert_array_equal(getattr(first, name), blocks)
    del first
    assert np.isfinite(saved).all()


def test_selected_tddft_keeps_full_indices():
    td = atv.scf.TDDFT(_reference("water", True))
    for roots in (td.cvs(2, 1), td.rew(2, 400.0, 600.0)):
        for block in (*roots.x, *roots.y):
            assert block.shape == (2, 5, 2)
            assert block[:, 0].any()
            assert not block[:, 1:].any()
