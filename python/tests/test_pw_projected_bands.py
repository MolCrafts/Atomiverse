"""PW orbital weights and site populations from the public integration-mesh call."""

from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest
from atomiverse._binding import has_domain

pytestmark = pytest.mark.skipif(not has_domain("pw"), reason="requires PW")
DATA = Path(__file__).resolve().parents[2] / "tests/data"


def cell(case, *, translated_swap=False):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    half = 2.18 if case == "sic" else 2.715
    frame.box = molpy.Box(molpy.core.Cell.matrix(((1 - np.eye(3)) * half).tolist()))
    atoms = molpy.Block()
    second = [half / 2] * 3 if case in ("si", "sic") else [1.4375, 1.3575, 1.3075]
    positions = np.array([[0.0] * 3, second])
    numbers = np.array([14, {"spin": 13, "sic": 6}.get(case, 14)], dtype=np.uint32)
    if translated_swap:
        # An exact FFT-grid translation avoids aliasing the sampled XC potential.
        positions = positions[::-1] + np.array([1, 2, 3]) * half / 16
        numbers = numbers[::-1].copy()
    for axis, column in zip("xyz", positions.T, strict=True):
        atoms.insert(axis, column.copy())
    atoms.insert("atomic_number", numbers)
    frame["atoms"] = atoms
    return frame


# Quantum ESPRESSO 7.6 pw.x + projwfc.x, primitive cell and PP files below.
# PZ, 15/60 Ry, 32³ grids, nosym, noinv, conv_thr=1d-12 Ry, diago_full_acc,
# mixing_beta=0.4. Gamma, fixed nbnd=4 for Si and SiAl (tot_magnetization=1).
# FD uses two equally weighted crystal points at ±(1/4,0,0), nbnd=8.
# data-file-schema.xml output/total_energy/etot [Ha] includes -TS.
# Reference rows are spin/k/band major within each case. First two columns
# are eigenvalues [Ha] and f including spin. The rest are |ATOMIC_WFC|² from
# atomic_proj.xml (lsym=false, diag_basis=false), checked against projwfc_up/down.
# Site totals sum these weights with the XML k weights and occupations.
@pytest.mark.parametrize(
    "case,offset,energy,populations",
    [
        ("si", 0, -7.301848570787628, [[3.8826108529, 3.8826057071]]),
        ("fd", 4, -7.669716870750909, [[3.9426033234, 3.9426033041]]),
        ("spin", 20, -5.493519580503685, [[2.8242480962, 1.0327804063], [1.9824747270, 0.9264833165]]),
    ],
)
def test_compute(case, offset, energy, populations):
    names = ["Si_lda_nc.upf"]
    if case == "spin":
        names.append("Al_pz_nc.upf")
    providers = [atv.pw.UpfPseudopotential(str(DATA / "pw" / name)) for name in names]
    pw = atv.pw.PW(potentials=providers, ecut_ry=15, xc="PZ81")
    pw.set_grid([32] * 3)
    pw.set_mixing(0.4)
    pw.set_convergence(1e-9)
    pw.set_max_iter(200)
    if case == "spin":
        pw.set_spin(True, multiplicity=2)
    if case == "fd":
        pw.set_k_points(atv.pw.MonkhorstPack((2, 1, 1), gamma_centered=False, time_reversal=False))
        pw.set_smearing("fermi_dirac", width_ry=0.04)
        pw.set_extra_bands(4)
    result = atv.pw.ProjectedBands().compute(pw, cell(case))
    assert isinstance(result, atv.pw.ProjectedBandsResult)
    assert result.scf_converged
    assert result.energy_ha == pytest.approx(energy, abs=1e-5)
    entropy = -0.07462193 / 2 if case == "fd" else 0  # pw.x smearing contrib. [Ry]
    assert result.e_entropy_ha == pytest.approx(entropy, abs=1e-5)
    assert result.spins == (["up", "down"] if case == "spin" else ["restricted"])
    assert result.kfrac == ([[-0.25, 0, 0], [0.25, 0, 0]] if case == "fd" else [[0, 0, 0]])
    assert result.k_weights == ([0.5, 0.5] if case == "fd" else [1.0])
    assert result.atom_indices == [0] * 4 + [1] * 4
    assert result.atomic_numbers == [14] * 4 + [13 if case == "spin" else 14] * 4
    assert result.radial_ordinals == [1, 2, 2, 2] * 2
    assert result.angular_momenta == [0, 1, 1, 1] * 2
    assert result.harmonics == ["s", "pz", "px", "py"] * 2
    ns, nk, nb = len(populations), len(result.kfrac), 8 if case == "fd" else 4
    assert result.band_counts == [nb] * ns
    reference = np.load(DATA / "reference/pw_projected_bands.npy")[offset : offset + ns * nk * nb].reshape(
        ns, nk, nb, 10
    )
    np.testing.assert_allclose(result.eigenvalues_ha, reference[..., 0], atol=1e-5, rtol=0)
    np.testing.assert_allclose(result.occupations, reference[..., 1], atol=1e-4, rtol=0)
    weights = result.weights
    assert weights.shape == (ns, nk, nb, 8)
    # Complete groups with a spread <= 1e-6 Ry. Only Si Gamma bands 2–4
    # are degenerate. Reduce the band axis alone to preserve spin, k and m.
    groups = [0, 1] if case == "si" else np.arange(nb)
    np.testing.assert_allclose(
        np.add.reduceat(weights, groups, axis=2), np.add.reduceat(reference[..., 2:], groups, axis=2), atol=1e-4, rtol=0
    )
    np.testing.assert_allclose(result.populations, populations, atol=1e-4, rtol=0)
    totals = np.einsum("skba,skb,k->sa", weights, result.occupations, result.k_weights)
    np.testing.assert_allclose(result.populations, totals.reshape(ns, 2, 4).sum(axis=-1), atol=1e-12, rtol=0)


def test_compute_translated_atom_permutation():
    providers = [atv.pw.UpfPseudopotential(str(DATA / "pw" / name)) for name in ("Si_no_f.upf", "C.pbe-hgh.UPF")]
    pw = atv.pw.PW(potentials=providers, ecut_ry=20, xc="PBE", rounded_pw92=True)
    pw.set_grid([32] * 3)
    pw.set_mixing(0.4)
    pw.set_convergence(1e-9)
    pw.set_max_iter(100)
    projection = atv.pw.ProjectedBands()
    original = projection.compute(pw, cell("sic"))
    moved = projection.compute(pw, cell("sic", translated_swap=True))
    assert moved.atomic_numbers == [6] * 4 + [14] * 4
    np.testing.assert_allclose(moved.populations, original.populations[:, ::-1], atol=1e-4, rtol=0)
    # The Gamma valence triplet can rotate. Sum its weights at fixed site and harmonic.
    for result in (original, moved):
        assert np.ptp(result.eigenvalues_ha[0, 0, 1:]) < 5e-7
    expected = np.add.reduceat(original.weights[0, 0], [0, 1], axis=0).reshape(2, 2, 4)
    actual = np.add.reduceat(moved.weights[0, 0], [0, 1], axis=0).reshape(2, 2, 4)
    np.testing.assert_allclose(actual, expected[:, ::-1], atol=1e-4, rtol=0)


def test_compute_requires_atomic_orbitals():
    pw = atv.pw.PW(potentials=[atv.pw.GthPseudopotential(14, "GTH-PBE-q4")], ecut_ry=15, xc="PBE")
    with pytest.raises(ValueError, match=r"atom 0 .*Z=14.*PP_CHI"):
        atv.pw.ProjectedBands().compute(pw, cell("si"))


def test_compute_empty_spin():
    si = atv.pw.UpfPseudopotential(str(DATA / "pw/Si_lda_nc.upf"))
    pw = atv.pw.PW(potentials=[si], ecut_ry=15, xc="PZ81")
    pw.set_spin(True, multiplicity=9)
    pw.set_max_iter(200)
    pw.set_mixing(0.4)
    result = atv.pw.ProjectedBands().compute(pw, cell("fd"))
    assert result.band_counts == [8, 0]
    assert np.isnan(result.eigenvalues_ha[1]).all()
    assert not result.occupations[1].any()
    assert not result.weights[1].any()
    assert not result.populations[1].any()
