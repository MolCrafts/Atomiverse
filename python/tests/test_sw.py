"""Stillinger-Weber construction and public Evaluate contracts."""

import gc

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


@pytest.mark.parametrize("style", ["real", "lj"])
def test_run_rejects_nonmetal_units(style):
    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(4, 0.3))
    driver.set_evaluator(StillingerWeber("GaN"))
    driver.set_units(style)
    frame = _trimer([31, 7, 31])
    frame.meta["units_style"] = style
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


def _md(units="metal"):
    md = atv.md.MD(device="cpu", units=units)
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
    md.set_neighbor(atv.neighbor.NeighborList(4, 0.3))
    md.set_evaluator(StillingerWeber("Si"))
    gc.collect()
    return md


def _at_rest(style="metal"):
    frame = _trimer()
    frame.meta["units_style"] = style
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
    md.run(frame, 200)
    assert frame.meta["kinetic"] > 1e-3
    assert frame.meta["energy"] + frame.meta["kinetic"] == pytest.approx(reference.meta["energy"], abs=1e-4)


def test_md_run_rejects_nonmetal_units():
    with pytest.raises(ValueError, match="units to metal"):
        _md("real").run(_at_rest("real"), 0)
