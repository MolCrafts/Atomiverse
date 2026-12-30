"""Relaxed molecular TS forces on two six-atom water dimers.

ts_rks_forces.npy stores the dimer and shift geometries (Bohr) from
b8e7e3a61, tools/pyscf_oracle/mol_ts/inputs, and forces (Ha/Bohr).
PySCF 2.15.1 PBE/STO-3G neutral singlets, conventional ERIs, level 3,
small_rho_cutoff=0, 1e-11/1e-10 tolerances, grid_response=True.
HORTON 2.3.5 neutral fine proatoms on the signed grid, seed 0,
HirshfeldWPart(local=False, lmax=3). libMBD 0.16.0 get_ts_energy,
Fermi damping 0.94/20, gives fixed_force at fixed volume ratios.
Four-point TS energy derivatives at 0.0005 Bohr give force (relaxed)
and frozen_force (central AO density matrix). The relaxed derivative
agrees with the 0.001 Bohr stencil within 1e-8. total_force adds
the moving-grid PBE bare_force to the relaxed TS force.
"""

from pathlib import Path

import atomiverse as atv
import numpy as np
import pytest
from _domains import needs
from test_molecular_ts_rks import WATER, _frame, _reference
from test_scf import _HARTREE_PER_BOHR_IN_EV_PER_ANGSTROM

pytestmark = needs("ATV_BUILD_HF")
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/ts_rks_forces.npy")


@pytest.mark.parametrize("pin", _PINS, ids=["dimer", "shift"])
def test_calc_forces_relaxes_density_and_volumes(pin):
    frame = _frame(WATER[0], pin["xyz_bohr"])
    ks = _reference()
    ts = atv.scf.TkatchenkoScheffler(ks, 0.94, 20.0)
    total = ts.calc_forces(frame)
    np.testing.assert_array_equal(total, np.column_stack([frame["atoms"]["f" + k] for k in "xyz"]))
    assert frame.meta["energy"] == frame.meta["energy_electronic"]
    assert frame.meta["energy"] == pytest.approx((ks.energy() + ts.correction_ha) * 27.211386245988, abs=1e-9, rel=0)
    correction = ts.correction
    np.testing.assert_allclose(correction.fixed_forces, pin["fixed_force"], atol=1e-8, rtol=0)
    for observed, field in (
        (total, "total_force"),
        (total - correction.forces, "bare_force"),
        (correction.forces, "force"),
    ):
        np.testing.assert_allclose(observed / _HARTREE_PER_BOHR_IN_EV_PER_ANGSTROM, pin[field], atol=2e-6, rtol=0)
    for field in ("fixed_force", "frozen_force"):
        assert np.max(abs(pin["force"] - pin[field])) > 2e-6


def test_calc_forces_refreshes_geometry_and_converts_frame_units():
    ts = atv.scf.TkatchenkoScheffler(_reference(), 0.94, 20.0)
    ts.calc_forces(_frame(WATER[0], _PINS[0]["xyz_bohr"]))
    saved = ts.correction
    frame = _frame(WATER[0], _PINS[1]["xyz_bohr"], "real")
    total = ts.calc_forces(frame)
    columns = np.column_stack([frame["atoms"]["f" + k] for k in "xyz"])
    np.testing.assert_allclose(columns, total * 23.060547830619, atol=1e-9, rtol=0)
    for correction, pin in zip((saved, ts.correction), _PINS, strict=True):
        np.testing.assert_allclose(
            correction.forces / _HARTREE_PER_BOHR_IN_EV_PER_ANGSTROM, pin["force"], atol=2e-6, rtol=0
        )
    ts.calc_energy(frame)
    assert ts.correction.forces.size == ts.correction.fixed_forces.size == 0


def test_calc_forces_preserves_frame_on_response_failure():
    frame = _frame([1, 1], [[0, 0, 0], [0, 0, 1.4]])
    frame.meta["energy"] = 11.0
    frame.meta["energy_electronic"] = 12.0
    forces = np.column_stack([frame["atoms"]["f" + k] for k in "xyz"])
    # Extreme finite damping overflows the TS adjoint after the bare PBE solve.
    ts = atv.scf.TkatchenkoScheffler(_reference(), 0.01, np.finfo(float).max)
    with pytest.raises(ValueError, match="finite RHS"):
        ts.calc_forces(frame)
    assert frame.meta["energy"] == 11.0
    assert frame.meta["energy_electronic"] == 12.0
    np.testing.assert_array_equal(np.column_stack([frame["atoms"]["f" + k] for k in "xyz"]), forces)
    with pytest.raises(RuntimeError, match="successful"):
        _ = ts.correction


def test_calc_forces_rechecks_reference_settings():
    ks = _reference()
    ts = atv.scf.TkatchenkoScheffler(ks, 0.94, 20.0)
    frame = _frame(WATER[0], _PINS[0]["xyz_bohr"])
    ts.calc_energy(frame)
    ks.set_grid("SG1")
    with pytest.raises(ValueError, match="Fine"):
        ts.calc_forces(frame)
    with pytest.raises(RuntimeError, match="successful"):
        _ = ts.correction
