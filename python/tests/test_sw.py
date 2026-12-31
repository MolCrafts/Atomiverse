"""Stillinger-Weber construction and public Evaluate contracts."""

import gc
from itertools import product

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse.potentials import StillingerWeber


def _trimer(numbers=None):
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(12)
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    for key, col in zip("xyz", ([4.0, 6.3, 4.0], [4.0, 4.0, 6.3], [4.0] * 3), strict=True):
        atoms.insert(key, np.array(col))
    atoms.insert("tag", np.arange(3, dtype=np.int32))
    atoms.insert("type_id", np.zeros(3, dtype=np.uint64))
    if numbers is not None:
        atoms.insert("atomic_number", np.array(numbers, dtype=np.uint64))
    frame["atoms"] = atoms
    return frame


def test_constructor_selects_table():
    assert atv.potentials.StillingerWeber is StillingerWeber
    assert StillingerWeber("Si").device == "cpu"
    assert StillingerWeber("Si").neighbor_cutoff == pytest.approx(2.0951 * 1.8)
    assert StillingerWeber("GaN").neighbor_cutoff == pytest.approx(2.1 * 1.6)
    with pytest.raises(IndexError, match="StillingerWeber"):
        StillingerWeber("Ge")


def test_set_evaluator_retains_temporary_and_defaults_to_angles():
    energies = []
    for options in ({}, {"threebody": True}, {"threebody": False}):
        driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(4, 0.3))
        driver.set_evaluator(StillingerWeber("Si", **options))
        gc.collect()
        frame = _trimer()
        driver.run(frame)
        energies.append(frame.meta["energy"])
        driver.run(frame)
        assert frame.meta["energy"] == pytest.approx(energies[-1])
    assert energies[0] == pytest.approx(energies[1])
    assert energies[0] > energies[2]


@pytest.mark.parametrize("numbers", [None, [31, 14, 7]])
def test_run_requires_gan_species(numbers):
    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(4, 0.3))
    with pytest.raises((ValueError, RuntimeError, IndexError), match="atomic_number"):
        driver.set_evaluator(StillingerWeber("GaN")).run(_trimer(numbers))


def test_run_rejects_nonmetal_units():
    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(4, 0.3))
    driver.set_evaluator(StillingerWeber("GaN"))
    driver.set_units("real")
    frame = _trimer([31, 7, 31])
    frame.meta["units_style"] = "real"
    with pytest.raises(ValueError, match="units to metal"):
        driver.run(frame)


def test_run_rejects_cutoff_consuming_skin():
    sw = StillingerWeber("Si")
    driver = atv.Evaluate(units="metal").set_evaluator(sw)
    with pytest.raises(RuntimeError, match="interaction cutoff"):
        driver.set_neighbor(atv.neighbor.NeighborList(sw.neighbor_cutoff - 0.01, 0.3)).run(_trimer())


def test_run_preserves_gan_atom_identity():
    frame = _trimer([31, 7, 31])
    frame["atoms"].insert("x", np.array([6.3, 4.0, 6.3]))
    sw = StillingerWeber("GaN")
    driver = atv.Evaluate(units="metal").set_evaluator(sw)
    driver.set_neighbor(atv.neighbor.NeighborList(sw.neighbor_cutoff, 0.3))
    driver.run(frame)
    np.testing.assert_array_equal(frame["atoms"]["tag"], [0, 1, 2])
    forces = np.array(frame["atoms"]["fx"])
    driver.run(frame)
    np.testing.assert_allclose(frame["atoms"]["fx"], forces, rtol=1e-12)


def _md():
    md = atv.md.MD(device="cpu", units="metal")
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
    md.set_neighbor(atv.neighbor.NeighborList(4, 0.3))
    md.set_evaluator(StillingerWeber("Si"))
    gc.collect()
    return md


def _at_rest():
    frame = _trimer()
    for key in ("vx", "vy", "vz"):
        frame["atoms"].insert(key, np.zeros(3))
    frame["atoms"].insert("mass", np.full(3, 28.085))
    return frame


def test_md_set_evaluator_runs_the_same_potential_as_evaluate():
    reference = _trimer()
    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(4, 0.3))
    driver.set_evaluator(StillingerWeber("Si")).run(reference)
    frame = _at_rest()
    md = _md()
    md.run(frame, 0)
    assert frame.meta["energy"] == pytest.approx(reference.meta["energy"])
    for key in ("fx", "fy", "fz"):
        np.testing.assert_allclose(frame["atoms"][key], reference["atoms"][key], atol=1e-12)


def _tables():
    row = ([0, 31, 88, 134, 180], [1.7, 0.91, 0.18, 0.44, 1.31], [0, 0.023, 0.004, -0.012, 0], 12, "linear", None)
    return dict.fromkeys(product(("Ga", "N"), repeat=3), row)


@pytest.mark.parametrize("mode", ["linear", "spline"])
def test_angle_tables_reach_the_potential(mode):
    # The numbers are pinned in tests/cpu/potentials/test_sw.cpp.
    row = ([0, 90, 180], [10, 0.1, 6.4], [0.2, 0.02, -0.16], 129, mode, (-0.002, -0.002))
    energies = []
    for tables in (None, {("Si",) * 3: row}):
        frame = _trimer()
        sw = StillingerWeber("Si", angle_tables=tables)
        driver = atv.Evaluate(units="metal").set_evaluator(sw)
        driver.set_neighbor(atv.neighbor.NeighborList(sw.neighbor_cutoff, 0.3))
        driver.run(frame)
        energies.append(frame.meta["energy_pair"])
    assert np.isfinite(energies).all()
    assert energies[0] != energies[1]


def test_constructor_requires_complete_angle_tables():
    tables = _tables()
    with pytest.raises(ValueError, match="threebody"):
        StillingerWeber("GaN", threebody=False, angle_tables=tables)
    row = tables.pop(("Ga", "N", "Ga"))
    with pytest.raises(ValueError, match="ordered triple"):
        StillingerWeber("GaN", angle_tables=tables)
    tables["Si", "N", "Ga"] = row
    with pytest.raises(ValueError, match="missing angle table"):
        StillingerWeber("GaN", angle_tables=tables)


def test_run_rejects_overlapping_atoms():
    frame = _trimer()
    for axis in "xyz":
        col = np.array(frame["atoms"][axis])
        col[1] = col[0]
        frame["atoms"].insert(axis, col)
    sw = StillingerWeber("Si")
    driver = atv.Evaluate(units="metal").set_evaluator(sw)
    driver.set_neighbor(atv.neighbor.NeighborList(sw.neighbor_cutoff, 0.3))
    with pytest.raises(ValueError, match="overlap"):
        driver.run(frame)
