"""Evaluate owns the observer and keeps its borrowed RHF alive."""

import gc

import atomiverse as atv
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_HF")

from test_counterpoise import dimer as dimer
from test_hf_bindings import h2_frame

KEYS = ("dipole", "quadrupole", "multipole_origin")


def test_set_evaluator_rejects_unsupported_and_duplicate_sources():
    driver = atv.Evaluate(units="metal")
    with pytest.raises(ValueError, match="CPU RHF"):
        driver.set_evaluator(atv.scf.UHF("STO-3G", 1, 1), multipoles=True)
    with pytest.raises(ValueError, match="ECP"):
        driver.set_evaluator(atv.scf.RHF("def2-TZVPPD"), multipoles=True)
    driver.set_evaluator(atv.scf.RHF("STO-3G"), multipoles=True)
    with pytest.raises(ValueError, match="one multipole"):
        driver.set_evaluator(atv.scf.RHF("STO-3G"), multipoles=True)


def test_run_refreshes_opt_in_metadata_and_clears_it_on_nonconvergence():
    frame = h2_frame()
    frame.meta["units_style"] = "metal"
    atv.Evaluate(units="metal").set_evaluator(atv.scf.RHF("STO-3G")).run(frame)
    assert all(key not in frame.meta for key in KEYS)
    driver = atv.Evaluate(units="metal").set_evaluator(atv.scf.RHF("STO-3G"), multipoles=True)
    gc.collect()
    for shift in (0.0, 1.0):
        np.asarray(frame["atoms"]["z"])[:] += shift
        driver.run(frame)
        np.testing.assert_allclose(frame.meta["multipole_origin"], [0, 0, 0.37 + shift])
        np.testing.assert_allclose(frame.meta["dipole"], np.zeros(3), atol=1e-12)
        xx, xy, xz, yy, yz, zz = frame.meta["quadrupole"]
        np.testing.assert_allclose([xy, xz, yz, xx - yy, xx + yy + zz], 0, atol=1e-12)
        assert zz > 0
    # Wrap the second nucleus into the next cell and count its image, as an MD
    # run does. RHF still sees the same molecule.
    np.asarray(frame["atoms"]["z"])[1] += 20.0
    for key, image in (("ix", [0, 0]), ("iy", [0, 0]), ("iz", [0, -1])):
        frame["atoms"][key] = np.array(image, dtype=np.int32)
    previous = {key: frame.meta[key] for key in KEYS}
    driver.run(frame)
    for key in KEYS:
        np.testing.assert_allclose(frame.meta[key], previous[key], rtol=0, atol=1e-12)
    method = atv.scf.RHF("STO-3G", max_iter=1)
    with pytest.raises(RuntimeError, match="did not converge"):
        atv.Evaluate(units="metal").set_evaluator(method, multipoles=True).run(frame)
    assert not method.converged()
    assert all(key not in frame.meta for key in KEYS)


def test_run_rejects_ecp_added_after_registration_and_removes_old_moments():
    frame = h2_frame()
    frame.meta["units_style"] = "metal"
    method = atv.scf.RHF("STO-3G")
    driver = atv.Evaluate(units="metal").set_evaluator(method, multipoles=True)
    driver.run(frame)
    assert all(key in frame.meta for key in KEYS)
    method.set_ecp("def2-ECP")
    with pytest.raises(ValueError, match="ECP"):
        driver.run(frame)
    assert all(key not in frame.meta for key in KEYS)


@pytest.mark.parametrize("run_first", [False, True])
def test_run_rechecks_ghost_atoms_after_registration(dimer, run_first):
    dimer.meta["units_style"] = "metal"
    method = atv.scf.RHF("STO-3G")
    driver = atv.Evaluate(units="metal").set_evaluator(method, multipoles=True)
    if run_first:
        driver.run(dimer)
        assert all(key in dimer.meta for key in KEYS)

    method.set_ghost_atoms([1])
    with pytest.raises(ValueError, match="ghost atoms"):
        driver.run(dimer)
    assert all(key not in dimer.meta for key in KEYS)

    method.set_ghost_atoms([])
    driver.run(dimer)
    assert all(key in dimer.meta for key in KEYS)
