"""Spinor AO ordering, fixed-density LSDA and the Python ownership contract."""

from pathlib import Path

import atomiverse as atv
import numpy as np
import pytest
from _domains import skip_module_unless
from test_scf import _ANGSTROM_IN_BOHR, _make_frame

skip_module_unless("ATV_BUILD_HF")

# PySCF 2.15.1 / LibXC 7.2.2, GKS collinear='ncol', STO-3G, LDA_X,LDA_C_VWN,
# level 3, small_rho_cutoff=0. Each record is energy_tot, nr_vxc energy,
# dm, nr_vxc potential, get_veff (Ha, row-major real then imaginary).
# The second record is the HeH neutral UKS doublet (conv_tol=1e-11,
# conv_tol_grad=1e-8), the third is H3 with 120-degree xy spins
# in the three symmetric Lowdin orbitals. Coordinates below are in Bohr.
_REFERENCE = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/gks.npy")
_HEH = [(0, 0, 0), (0, 0, 1.6)]
_H3 = [(0, 0, 0), (4, 0, 0), (2, np.sqrt(12.0), 0)]


def test_lsda_keyword_reaches_calc_energy():
    frame = _make_frame([2, 1], [4.003, 1.008], np.asarray(_HEH) / _ANGSTROM_IN_BOHR)
    result = atv.scf.GKS("STO-3G", xc="LSDA").calc_energy(frame)
    assert result.converged
    assert abs(result.energy_ha - _REFERENCE[98]) < 1e-8


@pytest.mark.parametrize("xc", ["PBE0", "unknown"])
def test_constructor_rejects_unsupported_xc(xc):
    with pytest.raises(ValueError, match=r"LSDA.*PBE") as error:
        atv.scf.GKS("STO-3G", xc=xc)
    if xc == "unknown":
        assert str(error.value) == "GKS: unknown functional 'unknown'. Choose LSDA or PBE."


def test_calc_fixed_energy_and_complex_potentials():
    frame = _make_frame([1, 1, 1], [1, 1, 1], np.asarray(_H3) / _ANGSTROM_IN_BOHR)
    energy, exc = _REFERENCE[196:198]
    values = _REFERENCE[198:414].reshape(3, 2, 6, 6)
    p, xc, eff = values[:, 0] + 1j * values[:, 1]
    method = atv.scf.GKS("STO-3G")
    method.set_initial_density(p.copy(order="F"))
    assert abs(method.calc_fixed_energy(frame) - energy) < 1e-8
    assert abs(method.exc_ha - exc) < 1e-8
    np.testing.assert_array_equal(method.density, p)
    for actual, expected in [(method.vxc, xc), (method.veff, eff)]:
        assert actual.dtype == np.complex128
        assert np.max(abs(actual - expected)) < 1e-7


def test_polarized_hydrogen_potentials_rotate_with_spin():
    # PySCF 2.15.1, same GKS settings as above. H at the origin with spin +z,
    # dm=diag(1,0). Rotate the diagonals of get_veff - vj and get_veff (Ha).
    vxc = np.diag([-0.4705086539439917, -0.1941118528336514])
    veff = np.diag([0.30409728997590607, 0.5804940910862464])
    a, b = np.cos(0.55), np.sin(0.55) * np.exp(0.7j)
    rotation = np.array([[a, -b.conjugate()], [b, a]])
    frame = _make_frame([1], [1.008], [(0, 0, 0)])
    method = atv.scf.GKS("STO-3G")
    method.set_initial_density(np.outer(rotation[:, 0], rotation[:, 0].conj()))
    assert method.calc_energy(frame).converged
    for actual, reference in [(method.vxc, vxc), (method.veff, veff)]:
        assert np.max(abs(actual - rotation @ reference @ rotation.conj().T)) < 1e-7


def test_set_initial_density_copies_and_invalidates():
    frame = _make_frame([2], [4.0], [(0, 0, 0)])
    method = atv.scf.GKS("STO-3G")
    p = np.eye(2, dtype=complex)
    method.set_initial_density(p)
    p.fill(0)
    method.calc_fixed_energy(frame)
    saved = method.density
    method.set_initial_density(p)
    with pytest.raises(RuntimeError, match="evaluate"):
        _ = method.vxc
    with pytest.raises(ValueError, match="trace"):
        method.calc_fixed_energy(frame)
    np.testing.assert_array_equal(saved, np.eye(2))


def test_initial_density_shape_and_metric_require_geometry():
    frame = _make_frame([2], [4.0], [(0, 0, 0)])
    method = atv.scf.GKS("STO-3G")
    with pytest.raises(ValueError, match="set_initial_density"):
        method.calc_fixed_energy(frame)
    with pytest.raises(ValueError, match="square"):
        method.set_initial_density(np.eye(3, dtype=complex))
    method.set_initial_density(np.eye(4, dtype=complex))
    with pytest.raises(ValueError, match="spatial"):
        method.calc_fixed_energy(frame)
