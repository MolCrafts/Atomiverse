"""PW orbital weights and site populations from the public integration-mesh call."""

from pathlib import Path

import atomiverse as atv
import molpy
import numpy as np
import pytest
from atomiverse._binding import has_domain

pytestmark = pytest.mark.skipif(not has_domain("pw"), reason="requires PW")
DATA = Path(__file__).resolve().parents[2] / "tests/data"


def cell():
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box(molpy.core.Cell.matrix(((1 - np.eye(3)) * 2.715).tolist()))
    atoms = molpy.Block()
    for axis in "xyz":
        atoms.insert(axis, np.array([0.0, 1.3575]))
    atoms.insert("atomic_number", np.array([14, 14], dtype=np.uint32))
    frame["atoms"] = atoms
    return frame


def test_compute():
    si = atv.pw.UpfPseudopotential(str(DATA / "pw/Si_lda_nc.upf"))
    pw = atv.pw.PW(potentials=[si], ecut_ry=15, xc="PZ81")
    pw.set_grid([32] * 3)
    pw.set_mixing(0.4)
    pw.set_convergence(1e-9)
    pw.set_max_iter(200)
    frame = cell()
    result = atv.pw.ProjectedBands().compute(pw, frame)
    assert isinstance(result, atv.pw.ProjectedBandsResult)
    assert result.scf_converged
    assert result.spins == ["restricted"]
    assert result.kfrac == [[0, 0, 0]]
    assert result.k_weights == [1.0]
    assert result.atom_indices == [0] * 4 + [1] * 4
    assert result.atomic_numbers == [14] * 8
    assert result.radial_ordinals == [1, 2, 2, 2] * 2
    assert result.angular_momenta == [0, 1, 1, 1] * 2
    assert result.harmonics == ["s", "pz", "px", "py"] * 2
    assert result.band_counts == [4]
    assert result.eigenvalues_ha.shape == result.occupations.shape == (1, 1, 4)
    assert result.weights.shape == (1, 1, 4, 8)
    assert result.populations.shape == (1, 2)
    # Same Si Gamma population pinned by ProjectedBands in C++.
    assert result.populations[0, 0] == pytest.approx(3.8826108529, abs=1e-4)
    assert "projected_electrons" not in frame["atoms"]
    frame["atoms"].insert("projected_electrons", result.populations.sum(axis=0))
    np.testing.assert_array_equal(frame["atoms"]["projected_electrons"], result.populations[0])


def test_compute_requires_atomic_orbitals():
    pw = atv.pw.PW(potentials=[atv.pw.GthPseudopotential(14, "GTH-PBE-q4")], ecut_ry=15, xc="PBE")
    with pytest.raises(ValueError, match=r"atom 0 .*Z=14.*PP_CHI"):
        atv.pw.ProjectedBands().compute(pw, cell())


def test_compute_empty_spin():
    si = atv.pw.UpfPseudopotential(str(DATA / "pw/Si_lda_nc.upf"))
    pw = atv.pw.PW(potentials=[si], ecut_ry=15, xc="PZ81")
    pw.set_spin(True, multiplicity=9)
    pw.set_max_iter(200)
    pw.set_mixing(0.4)
    result = atv.pw.ProjectedBands().compute(pw, cell())
    assert result.band_counts == [8, 0]
    assert np.isnan(result.eigenvalues_ha[1]).all()
    assert not result.occupations[1].any()
    assert not result.weights[1].any()
    assert not result.populations[1].any()
