"""Standalone DFTB0 publication on a reused molpy Frame."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as atv
from atomiverse._binding import _cpp

DEVICES = ["cpu", "cuda"] if hasattr(_cpp, "_CudaEvaluate") else ["cpu"]


def test_dftb0_is_a_public_method_type():
    se = atv.semiempirical
    assert isinstance(se.DFTB0(), se.DFTB0)
    assert isinstance(se.DFTB0(se.DftbBoundary.lattice), se.DFTB0)
    assert not isinstance(se.DFTB2(se.DftbSkSet.mio), se.DFTB0)


@pytest.mark.parametrize("device", DEVICES)
def test_forces_overwrites_and_publishes_one_result(device):
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([6, 8], dtype=np.uint32))
    atoms.insert("x", np.array([0.0, 1.2]))
    atoms.insert("y", np.array([0.0, 0.15]))
    atoms.insert("z", np.zeros(2))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(30.0)
    method = atv.semiempirical.DFTB0(device=device)
    assert isinstance(method, atv.semiempirical.DFTB0)
    assert method.device == device
    forces = method.calc_forces(frame)
    assert forces.shape == (2, 3)
    energy, charges = method.last_energy(), method.last_charges()
    assert frame.meta["energy"] == energy < 0
    assert charges[0] > 0 > charges[1]
    np.testing.assert_array_equal(frame["atoms"]["charge"], charges)
    for key, column in zip(("fx", "fy", "fz"), forces.T, strict=True):
        np.testing.assert_array_equal(frame["atoms"][key], column)
    frame.meta["energy"] = 42.0
    for key in ("fx", "fy", "fz", "charge"):
        frame["atoms"][key] = np.full(2, 42.0)
    np.testing.assert_allclose(method.calc_forces(frame), forces, atol=1e-12, rtol=0)
    assert abs(frame.meta["energy"] - energy) < 1e-12
    np.testing.assert_allclose(frame["atoms"]["charge"], charges, atol=1e-12, rtol=0)
    if device == "cuda":
        frame["atoms"]["fx"] = np.full(2, 42.0)
        result = method.calc_energy(frame)
        assert result.energy_ha * 27.211386245988 == pytest.approx(frame.meta["energy"])
        np.testing.assert_array_equal(frame["atoms"]["fx"], [42.0, 42.0])
        with pytest.raises(TypeError, match=r"molpy\.Frame"):
            method.calc_forces(None)
        assert np.isnan(method.last_energy())
        assert method.last_charges().size == 0

        frame.meta["units_style"] = "metal"
        driver = atv.Evaluate(device=device, units="metal")
        driver.set_neighbor(atv.neighbor.NeighborList(method.neighbor_cutoff, 0.3))
        driver.set_evaluator(method).run(frame)
        assert frame.meta["energy"] == method.last_energy()
        np.testing.assert_array_equal(frame["atoms"]["charge"], method.last_charges())


def test_charge_selects_hydroxide_and_rejects_invalid_counts():
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.array([8, 1], dtype=np.uint32))
    atoms.insert("x", np.array([0.0, 1.0]))
    atoms.insert("y", np.zeros(2))
    atoms.insert("z", np.zeros(2))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(30.0)
    method = atv.semiempirical.DFTB0(charge=-1)
    assert method.charge == -1
    assert method.calc_forces(frame).shape == (2, 3)
    assert method.last_energy() == frame.meta["energy"]
    np.testing.assert_array_equal(frame["atoms"]["charge"], method.last_charges())
    with pytest.raises(AttributeError):
        method.charge = 1
    with pytest.raises(ValueError, match="odd"):
        atv.semiempirical.DFTB0().calc_forces(frame)
    with pytest.raises(TypeError):
        atv.semiempirical.DFTB0(charge=0.5)


@pytest.mark.parametrize("tables", ["mio", "threeob"])
def test_thermal_cluster_results(tables):
    se = atv.semiempirical
    method = se.DFTB0(sk_set=getattr(se.DftbSkSet, tables), electronic_temperature=3000.0)
    assert method.electronic_temperature == 3000.0
    assert method.last_occupations().size == 0
    assert np.isnan(method.last_internal_energy())
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    atoms = molpy.Block()
    atoms.insert("atomic_number", np.ones(2, dtype=np.uint32))
    atoms.insert("x", np.array([0.0, 2.7]))
    atoms.insert("y", np.zeros(2))
    atoms.insert("z", np.zeros(2))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(30.0)
    assert method.calc_forces(frame).shape == (2, 3)
    assert frame.meta["energy"] == method.last_energy() < method.last_internal_energy()
    assert method.last_occupations().shape == (2,)
    assert method.last_entropy() > 0
    assert method.last_electron_count() == pytest.approx(2)
    np.testing.assert_array_equal(method.last_charges(), frame["atoms"]["charge"])
    converted = atv.units.convert(frame, "electron")
    method.calc_energy(converted)
    assert converted.meta["energy"] == method.last_energy() < method.last_internal_energy()
    frame["atoms"]["x"][1] = 0.0
    with pytest.raises(ValueError, match="coincident"):
        method.calc_forces(frame)
    assert method.last_occupations().size == 0
    assert np.isnan(method.last_internal_energy())
    assert method.last_entropy() == 0


def test_invalid_electronic_temperature():
    se = atv.semiempirical
    for temperature in (-1.0, np.inf, np.nan):
        with pytest.raises(ValueError, match="electronic_temperature"):
            se.DFTB0(electronic_temperature=temperature)
    lattice = se.DftbBoundary.lattice
    assert se.DFTB0(lattice, electronic_temperature=300.0).electronic_temperature == 300.0
    with pytest.raises(ValueError, match="boundary=cluster"):
        se.DFTB0(lattice, charge=1, electronic_temperature=300.0)
    with pytest.raises(ValueError, match="boundary=cluster"):
        se.DFTB0(lattice, se.DftbSkSet.threeob, charge=1, electronic_temperature=300.0)


def test_device_and_unsupported_options():
    se = atv.semiempirical
    assert se.DFTB0().device == "cpu"
    with pytest.raises(ValueError, match="Unknown device"):
        se.DFTB0(device="unknown")
    if "cuda" not in DEVICES:
        with pytest.raises(ValueError, match="unavailable"):
            se.DFTB0(device="cuda")
        return
    for options in (
        {"boundary": se.DftbBoundary.lattice},
        {"sk_set": se.DftbSkSet.threeob},
        {"charge": 1},
        {"electronic_temperature": 300.0},
    ):
        with pytest.raises(ValueError, match="neutral mio cluster"):
            se.DFTB0(device="cuda", **options)
