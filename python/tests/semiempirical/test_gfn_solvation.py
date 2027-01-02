"""Solvation models for GFN1-xTB and GFN2-xTB."""

from __future__ import annotations

import math

import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv
from _semiempirical import _BOX_FORCE, _GFN2_WATER, _assert_gfn1_empty, _gfn_frame, _make_h2_frame, _make_water_frame


def test_gfn1_bromine_iodine():
    frame = _gfn_frame([35, 53], np.array([[0.0, 0.0, 0.0], [2.45, 0.08, -0.06]]))
    method = atv.semiempirical.GFN1(electronic_temperature=300)
    forces = method.calc_forces(frame)
    assert forces.shape == (2, 3)
    assert np.isfinite(forces).all()
    assert frame.meta["units_style"] == "electronic"
    assert frame.meta["energy"] == method.last_energy()
    np.testing.assert_array_equal(frame["atoms"]["charge"], method.last_charges())
    np.testing.assert_array_equal(forces, np.column_stack([frame["atoms"]["f" + k] for k in "xyz"]))
    lattice = atv.semiempirical.GFN1(boundary=atv.semiempirical.DftbBoundary.lattice)
    with pytest.raises(ValueError, match="cluster boundary"):
        lattice.calc_forces(frame)


@pytest.mark.parametrize("z, distance", [(9, 0.96), (17, 1.28), (35, 1.41), (53, 1.61)], ids=["HF", "HCl", "HBr", "HI"])
@pytest.mark.parametrize("model", [atv.semiempirical.ALPB, atv.semiempirical.GBSA])
def test_gfn1_halogen_solvent_retry(z, distance, model):
    frame = _gfn_frame([1, z], np.array([[0, 0, 0], [distance, 0, 0]]))
    method = atv.semiempirical.GFN1(electronic_temperature=300)
    method.set_solvation(model("water"))
    frame.meta["energy"] = 42.0
    for key in ("charge", "fx", "fy", "fz"):
        frame["atoms"][key] = np.array([1.0, -1.0])
    columns = {key: frame["atoms"][key].copy() for key in frame["atoms"]}
    with pytest.raises(ValueError, match="no solvent parameters for this element"):
        method.calc_forces(frame)
    _assert_gfn1_empty(method)
    assert np.isnan(method.last_solvation_energy())
    assert frame.meta["energy"] == 42.0
    for key, values in columns.items():
        np.testing.assert_array_equal(frame["atoms"][key], values)
    method.set_solvation(None)
    assert method.calc_energy(frame).converged
    assert method.last_solvation_energy() == 0.0


def test_gfn2_alpb():
    frame = _make_h2_frame(0.78)
    method = atv.semiempirical.GFN2()
    solvent = atv.semiempirical.ALPB("acetone")
    assert method.solvation is None
    method.set_solvation(solvent)
    assert method.solvation.solvent == "acetone"
    assert np.isnan(method.last_energy())
    assert method.calc_energy(frame).converged
    forces = method.calc_forces(frame)
    np.testing.assert_array_equal(forces, np.column_stack([frame["atoms"]["f" + k] for k in "xyz"]))
    np.testing.assert_array_equal(method.last_charges(), frame["atoms"]["charge"])
    assert np.isfinite(method.last_solvation_energy())
    method.set_solvation(None)
    assert np.isnan(method.last_solvation_energy())
    assert method.solvation is None
    lattice = atv.semiempirical.GFN2(boundary=atv.semiempirical.DftbBoundary.lattice)
    with pytest.raises(ValueError, match="cluster"):
        lattice.set_solvation(solvent)


def test_gfn1_solvation_is_a_value():
    method = atv.semiempirical.GFN1()
    assert method.solvation is None
    method.set_solvation(atv.semiempirical.ALPB("water"))
    saved = method.solvation
    method.set_solvation(atv.semiempirical.ALPB("acetone"))
    assert saved.solvent == "water"
    method.set_solvation(None)
    assert method.solvation is None
    assert saved.solvent == "water"
    method.set_solvation(saved)
    assert method.solvation.solvent == "water"


def test_gbsa_rejects_wrong_parameter_form():
    with pytest.raises(ValueError, match="fitted"):
        atv.semiempirical.GFN2().set_solvation(atv.semiempirical.GBSA(78.4, {1: 1.2}, 0.002))
    with pytest.raises(ValueError, match="explicit"):
        atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio).set_solvation(atv.semiempirical.GBSA("water"))


def test_gfn2_gbsa():
    frame = _make_h2_frame(0.78)
    method = atv.semiempirical.GFN2()
    assert method.solvation is None
    method.set_solvation(atv.semiempirical.GBSA("water"))
    assert method.solvation.solvent == "water"
    forces = method.calc_forces(frame)
    assert forces.shape == (2, 3)
    np.testing.assert_array_equal(forces, np.column_stack([frame["atoms"]["f" + k] for k in "xyz"]))
    np.testing.assert_array_equal(method.last_charges(), frame["atoms"]["charge"])
    assert method.last_energy() == frame.meta["energy"]
    assert np.isfinite(method.last_solvation_energy())
    with pytest.raises(ValueError, match="solvent"):
        atv.semiempirical.GBSA("missing")
    method.set_solvation(atv.semiempirical.GBSA("acetone"))
    assert np.isnan(method.last_energy())
    assert method.calc_energy(frame).converged
    method.set_solvation(None)
    assert np.isnan(method.last_solvation_energy())
    assert method.calc_energy(frame).converged
    assert method.last_solvation_energy() == 0.0


def test_gfn1_gbsa():
    frame = _make_h2_frame(0.78)
    method = atv.semiempirical.GFN1()
    method.set_solvation(atv.semiempirical.GBSA("water"))
    assert method.solvation.solvent == "water"
    forces = method.calc_forces(frame)
    assert forces.shape == (2, 3)
    np.testing.assert_array_equal(forces, np.column_stack([frame["atoms"]["f" + k] for k in "xyz"]))
    np.testing.assert_array_equal(method.last_charges(), frame["atoms"]["charge"])
    assert method.last_energy() == frame.meta["energy"]
    assert np.isfinite(method.last_solvation_energy())
    with pytest.raises(ValueError, match="fitted"):
        method.set_solvation(atv.semiempirical.GBSA(78.4, {1: 1.2}, 0.002))
    with pytest.raises(ValueError, match="solvent"):
        method.set_solvation(atv.semiempirical.GBSA("dmf"))
    assert method.solvation.solvent == "water"
    saved = method.solvation
    method.set_solvation(atv.semiempirical.ALPB("water"))
    assert isinstance(method.solvation, atv.semiempirical.ALPB)
    assert saved.solvent == "water"
    assert np.isnan(method.last_energy())
    method.set_solvation(atv.semiempirical.GBSA("acetone"))
    assert method.calc_energy(frame).converged
    method.set_solvation(None)
    assert method.solvation is None
    assert np.isnan(method.last_solvation_energy())
    lattice = atv.semiempirical.GFN1(boundary=atv.semiempirical.DftbBoundary.lattice)
    with pytest.raises(ValueError, match="cluster"):
        lattice.set_solvation(atv.semiempirical.GBSA("water"))


def test_gfn1_alpb():
    frame = _make_h2_frame(0.78)
    method = atv.semiempirical.GFN1(electronic_temperature=300)
    assert method.solvation is None
    method.set_solvation(atv.semiempirical.ALPB("water"))
    assert method.solvation.solvent == "water"
    forces = method.calc_forces(frame)
    assert forces.shape == (2, 3)
    np.testing.assert_array_equal(forces, np.column_stack([frame["atoms"]["f" + k] for k in "xyz"]))
    np.testing.assert_array_equal(method.last_charges(), frame["atoms"]["charge"])
    assert np.isfinite(method.last_solvation_energy())
    with pytest.raises(ValueError, match="solvent"):
        atv.semiempirical.ALPB("missing")
    method.set_solvation(None)
    assert np.isnan(method.last_solvation_energy())
    assert np.isnan(method.last_energy())
    assert method.calc_energy(frame).converged


@needs("ATV_BUILD_MD")
def test_gfn1_alpb_md_keeps_basis_order():
    frame = _make_water_frame(np.array([[0, 0, -0.1], [0.96, 0, 0.1], [-0.24, 0.93, 0.1]]), 20.0)
    frame.meta["units_style"] = "metal"
    for axis in "xyz":
        frame["atoms"]["v" + axis] = np.zeros(3)
    method = atv.semiempirical.GFN1()
    method.set_solvation(atv.semiempirical.ALPB("water"))
    sim = atv.md.MD(units="metal")
    sim.set_integrator(atv.md.integrator.VelocityVerlet(0.0001))
    sim.set_neighbor(atv.neighbor.NeighborList(3.0, 0.5))
    sim.set_evaluator(method)
    sim.run(frame, 1)
    assert np.isfinite(method.last_solvation_energy())
    np.testing.assert_array_equal(frame["atoms"]["atomic_number"], [8, 1, 1])


def test_gfn2_cpcmx():
    model = atv.semiempirical.CPCMX("water")
    assert model.solvent == "water"
    method = atv.semiempirical.GFN2()
    frame = _make_water_frame(_GFN2_WATER, _BOX_FORCE)
    method.set_solvation(model)
    assert isinstance(method.solvation, atv.semiempirical.CPCMX)
    result = method.calc_energy(frame)
    assert result.converged
    assert result.energy_ha * 27.211386245988 == pytest.approx(frame.meta["energy"])
    assert method.last_gas_energy() + method.last_solvation_energy() == pytest.approx(method.last_energy())
    assert math.isfinite(method.last_screened_energy())
    np.testing.assert_array_equal(method.last_charges(), frame["atoms"]["charge"])
    with pytest.raises(ValueError, match="CPCM-X"):
        method.calc_forces(frame)
    assert math.isnan(method.last_gas_energy())
    method.set_solvation(None)
    assert method.calc_forces(frame).shape == (3, 3)
    with pytest.raises(ValueError, match="solvent"):
        atv.semiempirical.CPCMX("unavailable")


def test_gfn2_switch_solvation_model():
    frame = _make_h2_frame(0.78)
    method = atv.semiempirical.GFN2()
    method.set_solvation(atv.semiempirical.CPCMX("water"))
    assert method.calc_energy(frame).converged
    method.set_solvation(atv.semiempirical.ALPB("water"))
    assert isinstance(method.solvation, atv.semiempirical.ALPB)
    assert math.isnan(method.last_solvation_energy())
    assert method.calc_forces(frame).shape == (2, 3)
    assert math.isnan(method.last_gas_energy())
    assert math.isnan(method.last_screened_energy())
    method.set_solvation(atv.semiempirical.CPCMX("water"))
    with pytest.raises(ValueError, match="CPCM-X"):
        method.calc_forces(frame)
