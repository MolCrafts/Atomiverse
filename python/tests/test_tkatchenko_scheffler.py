"""Isolated molecular TS on neutral RHF/STO-3G singlets, sr=0.94 and damping=20.

Archive b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7, tools/pyscf_oracle/mol_ts/inputs
and regressions/scf/dispersion/molecular-ts/pins.jsonl, cases dimer, methanol, shift.
PySCF 2.15.1 conventional RHF (1e-13 Ha, 150 cycles) and signed level-3 grid,
HORTON 2.3.5 (ddb4463) neutral fine proatoms, libMBD 0.0.0-89a3cc1.
Rows store Z, xyz (Bohr), energy (Ha), volume ratio, scaled alpha/C6/radius
(Bohr³, Ha Bohr⁶, Bohr), adjoint (Ha), fixed_force and force (Ha/Bohr).
The relaxed force uses a four-point stencil at 0.0005 Bohr, checked against 0.001.
"""

import gc
from pathlib import Path

import atomiverse as atv
import numpy as np
import pytest
from _domains import skip_module_unless
from test_scf import (
    _ANGSTROM_IN_BOHR,
    _HARTREE_IN_EV,
    _HARTREE_PER_BOHR_IN_EV_PER_ANGSTROM,
    _h2o_libretexts_frame,
    _make_frame,
    _n2_frame,
)

skip_module_unless("ATV_BUILD_HF")

_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/molecular_ts.npy")


def _frame(pin):
    z = pin["z"].tolist()
    mass = {1: 1.008, 6: 12.011, 8: 15.999}
    frame = _make_frame(z, [mass[i] for i in z], (pin["xyz"] / _ANGSTROM_IN_BOHR).tolist())
    frame.box = None
    return frame


def _rhf():
    reference = atv.scf.RHF("STO-3G", charge=0, max_iter=200)
    reference.set_convergence(1e-13, residual=1e-12)
    return reference


def test_constructor_parameters_are_read_only():
    ts = atv.scf.TkatchenkoScheffler(_rhf(), sr=0.87, damping=18.5)
    assert (ts.sr, ts.damping) == (0.87, 18.5)
    with pytest.raises(AttributeError):
        ts.sr = 0.94
    with pytest.raises(AttributeError):
        ts.damping = 20


@pytest.mark.parametrize("pin", _PINS, ids=["dimer", "methanol", "shift"])
def test_calc_volumes_from_bare_density(pin):
    frame = _frame(pin)
    reference = _rhf()
    ts = atv.scf.TkatchenkoScheffler(reference, sr=0.94, damping=20)
    ratios = ts.calc_volumes(frame)
    np.testing.assert_allclose(ratios, pin["volume"], atol=1e-7, rtol=0)
    assert reference.energy() == pytest.approx(frame.meta["energy"] / _HARTREE_IN_EV, abs=1e-12, rel=0)
    assert reference.mulliken()[0].shape == ratios.shape
    with pytest.raises(RuntimeError, match="calc_forces"):
        _ = ts.correction


def test_calc_volumes_rejects_unconverged_density():
    reference = atv.scf.RHF("STO-3G", charge=0, max_iter=1)
    ts = atv.scf.TkatchenkoScheffler(reference, sr=0.94, damping=20)
    with pytest.raises(RuntimeError, match="converged"):
        ts.calc_volumes(_frame(_PINS[0]))


@pytest.mark.parametrize("pin", _PINS, ids=["dimer", "methanol", "shift"])
def test_calc_forces_and_correction(pin):
    frame = _frame(pin)
    reference = _rhf()
    ts = atv.scf.TkatchenkoScheffler(reference, sr=0.94, damping=20)
    total = ts.calc_forces(frame)
    correction = ts.correction
    assert correction.grid_points > 0
    atoms = correction.atoms
    np.testing.assert_allclose([a.volume for a in atoms], pin["volume"], atol=1e-7, rtol=0)
    scaled = [[a.alpha, a.c6, a.radius] for a in atoms]
    np.testing.assert_allclose(scaled, pin["scaled"], atol=0, rtol=1e-7)
    np.testing.assert_allclose([a.adjoint for a in atoms], pin["adjoint"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(correction.fixed_forces, pin["fixed_force"], atol=1e-8, rtol=0)

    bare = _frame(pin)
    bare_forces = _rhf().calc_forces(bare)
    energy = frame.meta["energy"]
    assert energy == frame.meta["energy_electronic"]
    assert reference.energy() == pytest.approx(bare.meta["energy"] / _HARTREE_IN_EV, abs=1e-12, rel=0)
    np.testing.assert_array_equal(total, np.column_stack([frame["atoms"]["f" + k] for k in "xyz"]))
    for delta in (correction.energy, energy - bare.meta["energy"]):
        assert delta / _HARTREE_IN_EV == pytest.approx(pin["energy"], abs=1e-8, rel=0)
    for forces in (correction.forces, total - bare_forces):
        np.testing.assert_allclose(forces / _HARTREE_PER_BOHR_IN_EV_PER_ANGSTROM, pin["force"], atol=1e-6, rtol=0)


def test_correction_retains_temporary_reference_and_returns_snapshots():
    ts = atv.scf.TkatchenkoScheffler(_rhf(), 0.94, 20)
    gc.collect()
    with pytest.raises(RuntimeError, match="calc_forces"):
        _ = ts.correction
    ts.calc_forces(_frame(_PINS[0]))
    first = ts.correction
    with pytest.raises(AttributeError):
        first.atoms[0].volume = 0
    first.forces.fill(0)
    first.fixed_forces.fill(0)
    ts.calc_forces(_frame(_PINS[2]))
    for snapshot, pin in ((first, _PINS[0]), (ts.correction, _PINS[2])):
        assert snapshot.energy / _HARTREE_IN_EV == pytest.approx(pin["energy"], abs=1e-8, rel=0)
        np.testing.assert_allclose(snapshot.fixed_forces, pin["fixed_force"], atol=1e-8, rtol=0)
        np.testing.assert_allclose(
            snapshot.forces / _HARTREE_PER_BOHR_IN_EV_PER_ANGSTROM, pin["force"], atol=1e-6, rtol=0
        )


def test_calc_forces_refreshes_reference_and_invalidates_observers_on_failure():
    reference = _rhf()
    ts = atv.scf.TkatchenkoScheffler(reference, 0.94, 20)
    water = _h2o_libretexts_frame()
    water.box = None
    ts.calc_forces(water)
    assert reference.mulliken()[0].shape == (3,)
    ts.calc_forces(_frame(_PINS[0]))
    assert reference.mulliken()[0].shape == (6,)
    energy = ts.correction.energy
    with pytest.raises(ValueError, match="isolated"):
        ts.calc_forces(_h2o_libretexts_frame())
    with pytest.raises(RuntimeError, match="converged"):
        reference.mulliken()
    assert ts.correction.energy == energy


def test_calc_forces_rejects_unsupported_species():
    frame = _n2_frame()
    frame.box = None
    with pytest.raises(ValueError, match="H, C or O"):
        atv.scf.TkatchenkoScheffler(_rhf(), 0.94, 20).calc_forces(frame)
