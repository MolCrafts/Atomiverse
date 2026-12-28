"""Original Tersoff through public Evaluate and MD."""

import gc

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
from atomiverse.potentials import Tersoff

TEXT = "Si Si Si 3 1 0.6 2 1 -0.4 1 1 1 5 3 0.25 2 30"


def _dimer(numbers=(14, 14), style="metal"):
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(12)
    frame.meta["units_style"] = style
    atoms = molpy.Block()
    for key, col in zip("xyz", ([4.0, 6.0], [4.0, 4.0], [4.0, 4.0])):
        atoms.insert(key, np.array(col))
    atoms.insert("tag", np.arange(2, dtype=np.int32))
    atoms.insert("type_id", np.zeros(2, dtype=np.uint64))
    if numbers is not None:
        atoms.insert("atomic_number", np.array(numbers, dtype=np.uint64))
    frame["atoms"] = atoms
    return frame


def test_constructor_checks_declared_units():
    header = "# DATE: 2025-07-22 UNITS: "
    assert Tersoff(header + "metal\n" + TEXT, {14: "Si"}).neighbor_cutoff == 3.25
    with pytest.raises(ValueError, match="UNITS: metal"):
        Tersoff(header + "real\n" + TEXT, {14: "Si"})


def test_set_evaluator_retains_term():
    assert atv.potentials.Tersoff is Tersoff
    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(3.25, 0.3))
    driver.set_evaluator(Tersoff(TEXT, {14: "Si"}))
    gc.collect()
    f = _dimer()
    driver.run(f)
    assert f.meta["energy"] == pytest.approx(30 * np.exp(-4) - 5 * np.exp(-2))


@pytest.mark.parametrize("numbers", [None, (14, 6)])
def test_run_requires_mapped_atomic_numbers(numbers):
    driver = atv.Evaluate(units="metal").set_neighbor(atv.neighbor.NeighborList(3.25, 0.3))
    with pytest.raises((ValueError, RuntimeError, IndexError), match="atomic_number"):
        driver.set_evaluator(Tersoff(TEXT, {14: "Si"})).run(_dimer(numbers))


def test_run_requires_metal_units():
    driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(3.25, 0.3))
    with pytest.raises(ValueError, match="metal"):
        driver.set_evaluator(Tersoff(TEXT, {14: "Si"})).run(_dimer(style="real"))


def test_run_requires_positive_shifted_distance():
    term = Tersoff(TEXT, {14: "Si"}, shift=-2)
    driver = atv.Evaluate(units="metal").set_neighbor(
        atv.neighbor.NeighborList(term.neighbor_cutoff, 0.3)
    )
    with pytest.raises(ValueError, match="positive"):
        driver.set_evaluator(term).run(_dimer())


def test_md_set_evaluator_retains_tersoff():
    frame = _dimer()
    for key in ("vx", "vy", "vz"):
        frame["atoms"].insert(key, np.zeros(2))
    frame["atoms"].insert("mass", np.full(2, 28.085))
    md = atv.md.MD(device="cpu", units="metal")
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
    md.set_neighbor(atv.neighbor.NeighborList(3.25, 0.3))
    md.set_evaluator(atv.potentials.Tersoff(TEXT, {14: "Si"}))
    gc.collect()
    md.run(frame, 0)
    repulsion, attraction = 30 * np.exp(-4), 5 * np.exp(-2)
    force = 2 * repulsion - attraction
    assert frame.meta["energy"] == pytest.approx(repulsion - attraction)
    np.testing.assert_allclose(frame["atoms"]["fx"], [-force, force])
    np.testing.assert_allclose(frame.meta["stress"], [2 * force, 0, 0, 0, 0, 0])
