"""Multi-collinear PBE in the molecular spinor basis."""

import atomiverse as atv
import numpy as np
import pytest
from _domains import skip_module_unless
from test_scf import _ANGSTROM_IN_BOHR, _make_frame

skip_module_unless("ATV_BUILD_HF")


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
    # HeH input and energy pinned in GksCycle.FockMatchesConvergedPbeDoublet.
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
    for matrix in (method.density, method.vxc, method.veff):
        assert matrix.shape == (4, 4)
        assert matrix.dtype == np.complex128
