"""Multi-collinear PBE in the molecular spinor basis."""

from pathlib import Path

import atomiverse as atv
import numpy as np
import pytest
from _domains import skip_module_unless
from test_scf import _ANGSTROM_IN_BOHR, _make_frame

skip_module_unless("ATV_BUILD_HF")

# PySCF 2.15.1, LibXC 7.2.2, mcfun 0.3.0. GKS, GGA_X_PBE,GGA_C_PBE,
# STO-3G, level 3, small_rho_cutoff=0, hermi=1. Each row contains
# energy_tot, get_veff.exc, dm, get_veff - vj, get_veff in Hartree,
# with each complex matrix stored as real then imaginary rows.
# The 3 Lowdin orbitals have xy spins at 0.23 + 2 pi i/3 or collinear
# occupations (2/3,1/3). Rotate by theta=1.1, phi=0.7 radians. The last
# reference uses collinear='col' (nr_uks) for the unrotated z density.
_REFERENCE = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/gks_multicollinear_pbe.npy")


@pytest.mark.parametrize(
    "row,samples",
    [(0, 770), (1, 770), (2, 770), (3, 770), (4, 50), (5, 770)],
    ids=["texture", "rotated-texture", "z", "rotated-z", "coarse", "uks-limit"],
)
def test_calc_fixed_energy_and_potentials(row, samples):
    positions = np.array([[0, 0, 0], [4, 0, 0], [2, np.sqrt(12.0), 0]])
    frame = _make_frame([1] * 3, [1.008] * 3, positions / _ANGSTROM_IN_BOHR)
    energy, exc = _REFERENCE[row, :2]
    values = _REFERENCE[row, 2:].reshape(3, 2, 6, 6)
    density, vxc, veff = values[:, 0] + 1j * values[:, 1]
    method = atv.scf.GKS("STO-3G", xc="PBE", spin_samples=samples)
    method.set_initial_density(density)
    assert abs(method.calc_fixed_energy(frame) - energy) <= 1e-7
    assert abs(method.exc_ha - exc) <= 1e-7
    for actual, expected in [(method.vxc, vxc), (method.veff, veff)]:
        assert np.max(abs(actual - expected)) <= 1e-6
        np.testing.assert_array_equal(actual, actual.conj().T)


def test_constructor_resolves_spin_rule():
    lsda = atv.scf.GKS("STO-3G")
    assert lsda.xc == "LSDA"
    assert lsda.spin_samples is None
    pbe = atv.scf.GKS("STO-3G", xc="PBE")
    assert pbe.xc == "PBE"
    assert pbe.spin_samples == 770
    with pytest.raises(AttributeError):
        pbe.spin_samples = 50
    with pytest.raises(ValueError, match="spin_samples"):
        atv.scf.GKS("STO-3G", spin_samples=50)
    with pytest.raises(ValueError, match="Lebedev"):
        atv.scf.GKS("STO-3G", xc="PBE", spin_samples=771)


def test_calc_energy_open_shell():
    # Same reference versions, grid and functional. Neutral HeH at 1.6 bohr.
    # Fill both spins of the first Lowdin orbital and spin (1,1,1)/sqrt(3)
    # of the second. GKS.kernel with 6 directions, conv_tol=1e-11,
    # conv_tol_grad=1e-8 gave the same energy as energy_tot at make_rdm1().
    frame = _make_frame([2, 1], [4.003, 1.008], np.array([[0, 0, 0], [0, 0, 1.6]]) / _ANGSTROM_IN_BOHR)
    method = atv.scf.GKS("STO-3G", xc="PBE", spin_samples=6)
    a, b, c = (1 - 1j) * np.array([0.02403105654024392, -0.0923204228849498, 0.35466857095453563])
    seed = np.array(
        [
            [1.2942620369097126, -0.5720314119238822, a, b],
            [-0.5720314119238822, 1.0522185774701642, b, c],
            [a.conjugate(), b.conjugate(), 1.246199923829225, -0.3873905661539827],
            [b.conjugate(), c.conjugate(), -0.3873905661539827, 0.34288143556109313],
        ]
    )
    method.set_initial_density(seed)
    result = method.calc_energy(frame)
    assert result.converged
    assert abs(result.energy_ha - (-3.112617161023233)) <= 1e-7
    method.set_initial_density(method.density)
    assert abs(method.calc_fixed_energy(frame) - result.energy_ha) <= 1e-11
    assert abs(method.exc_ha - (-1.4984935397748513)) <= 1e-7
