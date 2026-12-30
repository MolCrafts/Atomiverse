"""libMBD 0.16.0 cmbd_mbd_scs_energy, rsscs, nfreq=15, beta=.83, steepness=6.

OHH atoms and ratios from the molecular-ts dimer at b8e7e3a61c, PySCF
2.15.1 RHF/STO-3G level 3 and HORTON 2.3.5. Coordinates in Bohr.
"""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless
from test_scf import _ANGSTROM_IN_BOHR, _HARTREE_IN_EV, _HARTREE_PER_BOHR_IN_EV_PER_ANGSTROM, _make_frame
from test_tkatchenko_scheffler import _PINS, _frame, _rhf

skip_module_unless("ATV_BUILD_HF")

_DIMER = _PINS[0]
_OHH = _DIMER["xyz"][:3] - _DIMER["xyz"][0]
_VOLUME = _DIMER["volume"][:3]
_ALPHA = [1.594630167998858, 1.7642694051678784, 1.560991047314949]


def _water(xyz, volume, order=None):
    z = np.tile([8, 1, 1], len(xyz) // 3)
    if order is not None:
        xyz, volume, z = xyz[order], volume[order], z[order]
    frame = _make_frame(z.tolist(), np.where(z == 8, 15.999, 1.008).tolist(), (xyz / _ANGSTROM_IN_BOHR).tolist())
    frame.box = None
    frame["atoms"].insert("hirshfeld_ratio", np.array(volume))
    return frame


def test_reference_constructor():
    frame = _frame(_DIMER)
    reference = _rhf()
    model = atv.scf.MBD(reference, 0.83)
    assert model.calc_energy(frame) == pytest.approx(-0.0007683719707394232, abs=1e-8, rel=0)
    assert model.screened_alpha.shape == reference.mulliken()[0].shape == (6,)
    assert reference.converged()
    assert "hirshfeld_ratio" not in frame["atoms"]
    assert "energy" not in frame.meta


def test_retained_reference_overrides_fixed_ratios():
    frame = _frame(_DIMER)
    frame["atoms"].insert("hirshfeld_ratio", np.ones(6))
    model = atv.scf.MBD(reference=_rhf(), beta=0.83, damping=6.0)
    assert model.calc_energy(frame) == pytest.approx(-0.0007683719707394232, abs=1e-8, rel=0)
    np.testing.assert_array_equal(frame["atoms"]["hirshfeld_ratio"], np.ones(6))


def test_reference_requires_convergence():
    reference = atv.scf.RHF("STO-3G", charge=0, max_iter=1)
    with pytest.raises(RuntimeError, match="converged"):
        atv.scf.MBD(reference, 0.83).calc_energy(_frame(_DIMER))


def test_permuted_rotated_bohr_input():
    order = [2, 0, 1]
    xyz = _OHH[:, [2, 0, 1]].copy()
    frame = _water(xyz, _VOLUME, order)
    frame.meta["units_style"] = "electron"
    for axis, coord in zip("xyz", xyz[order].T, strict=True):
        frame["atoms"][axis] = coord.copy()
    method = atv.scf.MBD()
    assert method.calc_energy(frame) == pytest.approx(-0.00020826906952864377, abs=1e-8, rel=0)
    np.testing.assert_allclose(method.screened_alpha, np.array(_ALPHA)[order], atol=0, rtol=1e-6)


def test_snapshot_and_single_site():
    method = atv.scf.MBD()
    assert (method.beta, method.damping) == (0.83, 6.0)
    assert method.screened_alpha.size == 0
    with pytest.raises(AttributeError):
        method.screened_alpha = np.zeros(1)
    frame = _make_frame([8], [15.999], [(0, 0, 0)])
    frame.box = None
    frame["atoms"].insert("hirshfeld_ratio", np.array([0.5]))
    # Isolated oscillator has no coupling. Free O alpha=5.4 Bohr^3.
    assert method.calc_energy(frame) == pytest.approx(0, abs=1e-14)
    old = method.screened_alpha
    old[0] = 0
    with pytest.raises(ValueError, match="hirshfeld_ratio"):
        method.calc_energy(_frame(_DIMER))
    np.testing.assert_allclose(method.screened_alpha, [2.7], rtol=1e-6, atol=0)


@pytest.mark.parametrize("ratio", [0.0, -1.0, np.inf, np.nan])
def test_invalid_volume(ratio):
    with pytest.raises(RuntimeError, match="volume ratio"):
        atv.scf.MBD().calc_energy(_water(_OHH, [ratio, 1.0, 1.0]))


def test_invalid_geometry():
    frame = _water(_OHH, _VOLUME)
    method = atv.scf.MBD()
    frame.box = molpy.Box.cube(10.0)
    with pytest.raises(ValueError, match="unboxed"):
        method.calc_energy(frame)
    with pytest.raises(ValueError, match="distinct"):
        method.calc_energy(_water(np.zeros_like(_OHH), _VOLUME))
    with pytest.raises(RuntimeError, match="finite"):
        method.calc_energy(_water(np.full_like(_OHH, np.nan), _VOLUME))


def test_unstable_hamiltonian():
    # libMBD 0.16.0 finds three negative eigenvalues at half scale, beta=0.05.
    with pytest.raises(RuntimeError, match="unstable coupled mode"):
        atv.scf.MBD(beta=0.05).calc_energy(_water(0.5 * _OHH, _VOLUME))


def test_concurrent_snapshot():
    method = atv.scf.MBD()
    start = Barrier(2)

    def evaluate(order):
        frame = _water(_OHH, _VOLUME, order)
        start.wait()
        energy = method.calc_energy(frame)
        return energy, method.screened_alpha

    orders = [[0, 1, 2], [2, 0, 1]]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for energy, snapshot in pool.map(evaluate, orders):
            assert energy == pytest.approx(-0.00020826906952864377, abs=1e-8, rel=0)
            # Another call may have finished before this reader acquired the GIL.
            assert any(np.allclose(snapshot, np.array(_ALPHA)[order], rtol=1e-6, atol=0) for order in orders)


def test_relaxed_forces_write_frame_units_and_own_snapshots():
    frame = _make_frame([1, 1], [1.008, 1.008], [(0.0, 0.0, 0.0), (0.0, 0.0, 1.4)])
    frame.box = None
    frame.meta["units_style"] = "electron"
    reference = _rhf()
    model = atv.scf.MBD(reference, beta=0.83)
    with pytest.raises(RuntimeError, match="calc_forces"):
        _ = model.adjoint
    total = model.calc_forces(frame)
    assert reference.mulliken()[0].shape == model.adjoint.shape == (2,)
    assert total.shape == model.fixed_forces.shape == model.correction_forces.shape == (2, 3)
    assert frame.meta["energy"] == pytest.approx(reference.energy() + model.correction_energy / _HARTREE_IN_EV)
    columns = np.column_stack([frame["atoms"]["f" + k] for k in "xyz"])
    np.testing.assert_allclose(total, columns * _HARTREE_PER_BOHR_IN_EV_PER_ANGSTROM, atol=1e-12)
    snapshot = model.correction_forces
    snapshot.fill(np.nan)
    assert np.isfinite(model.correction_forces).all()
    with pytest.raises(AttributeError):
        model.adjoint = None
    model.calc_energy(frame)
    with pytest.raises(RuntimeError, match="calc_forces"):
        _ = model.fixed_forces
    with pytest.raises(ValueError, match="RHF"):
        atv.scf.MBD().calc_forces(frame)
