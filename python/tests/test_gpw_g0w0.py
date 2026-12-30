"""Spectral G0W0 on a fixed-occupation GPW reference."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_GPW")

_POINTS = [(0, 0, 0), (0, 1 / 3, 0), (0, -1 / 3, 0)]
_EV = 27.211386245988


@pytest.fixture
def dimer():
    bohr = 1 / 1.8897261245650618
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box.cube(6 * bohr)
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.ones(2, dtype=np.uint32))
    atoms.insert("mass", np.full(2, 1.008))
    for axis, pos in zip("xyz", ([2.3, 3.7], [3, 3], [3, 3]), strict=True):
        atoms.insert(axis, np.array(pos) * bohr)
    frame["atoms"] = atoms
    shell = atv.gpw.GaussianBasisSet(1, 0, [1], [0.32], [[1.0]])
    kind = atv.gpw.Kind(1, atv.gpw.GaussianBasis(1, "H-s", [shell]), "GTH-PBE-q1")
    method = atv.gpw.GpwDft([kind], 550, "PBE")
    method.set_convergence(1e-11, 1e-10)
    method.set_eps_default(1e-11)
    method.set_max_iter(200)
    return method, frame


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 0, 1)])
def test_g0w0_periodic_shifts_and_edges(dimer, order):
    # PySCF 2.15.1 KRKS PBE, exxdiv=None, H2 above in Bohr, 45^3, precision
    # 1e-11, SCF energy/gradient 1e-11/1e-10. GDF uncontracted s–g for
    # each exponent 0.16, 0.32, 0.64, 1.28. KRGWAC diagonal, fc=False,
    # 192 frequencies, 20 Pade points, nonlinear qpe_tol=1e-10.
    # (gw.mo_energy - mf.mo_energy) * eV/Ha in _POINTS order, all bands.
    expected = np.array(
        [
            [-2.746211938053, 6.910050740797],
            [-2.711997434972, 6.942539011862],
            [-2.711997434972, 6.942539011862],
        ]
    )
    method, frame = dimer
    method.set_k_points(atv.gpw.KPointList([_POINTS[i] for i in order], [1, 1, 1]))
    method.build(frame)
    mf = method.calc_energy(frame)
    assert mf.converged
    gw = method.g0w0(exchange=atv.gpw.G0W0Exchange.periodic)
    assert gw.converged
    assert (gw.n_occ, gw.n_virt, gw.n_kpts, gw.ri) == (1, 1, 3, True)
    assert gw.k_indices == [0, 1, 2]
    assert gw.k_frac == mf.k_frac
    assert gw.mf_energy_k_ha == mf.eps_k
    delta = np.array(gw.k_frac)[:, None] - _POINTS
    match = np.max(abs(delta - np.rint(delta)), axis=2) < 1e-10
    assert (match.sum(axis=0) == 1).all() and (match.sum(axis=1) == 1).all()
    rows = match.argmax(axis=1)
    np.testing.assert_array_equal(rows, order)
    shifts = (np.array(gw.qp_energy_k_ha) - gw.mf_energy_k_ha) * _EV
    np.testing.assert_allclose(shifts, expected[rows], atol=0.01, rtol=0)
    assert gw.indirect_gap_ev == pytest.approx(26.689733467989, abs=0.01)
    assert gw.gap_ev == pytest.approx(27.045260749099, abs=0.01)
    assert rows[gw.vbm_k] in (1, 2)
    assert rows[gw.cbm_k] == rows[gw.direct_k] == 0
    assert (gw.vbm_band, gw.cbm_band) == (0, 1)
    assert gw.qp_energy_ha == gw.qp_energy_k_ha[gw.direct_k]
    assert gw.mf_energy_ha == gw.mf_energy_k_ha[gw.direct_k]
    assert gw.sigma_x_ha == gw.sigma_x_k_ha[gw.direct_k]
    assert gw.vxc_ha == gw.vxc_k_ha[gw.direct_k]
    assert gw.ip_ev == pytest.approx(-gw.qp_energy_ha[0] * _EV)
    assert gw.ea_ev == pytest.approx(gw.qp_energy_ha[1] * _EV)


def test_g0w0_gamma_snapshot(dimer):
    method, frame = dimer
    with pytest.raises(RuntimeError, match="build"):
        method.g0w0()
    method.build(frame)
    assert method.calc_energy(frame).converged
    first = method.g0w0()
    assert first.converged
    assert first.n_kpts == 0 and first.k_indices == [0]
    np.testing.assert_array_equal(first.k_frac, [[0, 0, 0]])
    assert first.indirect_gap_ev == first.gap_ev
    saved = first.qp_energy_ha
    second = method.g0w0(exchange=atv.gpw.G0W0Exchange.periodic)
    assert second.converged and second.qp_energy_ha != saved
    assert first.qp_energy_k_ha == [saved]
    with pytest.raises(AttributeError):
        first.direct_k = 1
    method.set_eps_default(1e-10)
    with pytest.raises(RuntimeError, match="converged"):
        method.g0w0()


def test_g0w0_rejects_smearing(dimer):
    method, frame = dimer
    method.set_k_points(atv.gpw.KPointList([_POINTS[0]], [1]))
    method.set_smearing("fermi_dirac", width_ry=0.5)
    method.build(frame)
    assert method.calc_energy(frame).converged
    with pytest.raises(ValueError, match="fixed occupations"):
        method.g0w0()


def test_g0w0_rejects_failed_reference(dimer):
    method, frame = dimer
    method.build(frame)
    assert method.calc_energy(frame).converged
    frame["atoms"]["atomic_number"][0] = 8
    with pytest.raises(ValueError, match="Atomic numbers changed"):
        method.calc_energy(frame)
    with pytest.raises(RuntimeError, match="converged"):
        method.g0w0()
