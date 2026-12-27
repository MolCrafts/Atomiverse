"""Original Tersoff through public Evaluate."""

import gc

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as av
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
    assert av.Tersoff is Tersoff
    driver = av.Evaluate(units="metal").set_neighbor(av.NeighborList(3.25, 0.3))
    driver.set_evaluator(Tersoff(TEXT, {14: "Si"}))
    gc.collect()
    f = _dimer()
    driver.run(f)
    assert f.meta["energy"] == pytest.approx(30 * np.exp(-4) - 5 * np.exp(-2))


@pytest.mark.parametrize("numbers", [None, (14, 6)])
def test_run_requires_mapped_atomic_numbers(numbers):
    driver = av.Evaluate(units="metal").set_neighbor(av.NeighborList(3.25, 0.3))
    with pytest.raises((ValueError, RuntimeError, IndexError), match="atomic_number"):
        driver.set_evaluator(Tersoff(TEXT, {14: "Si"})).run(_dimer(numbers))


def test_run_requires_metal_units():
    driver = av.Evaluate(units="real").set_neighbor(av.NeighborList(3.25, 0.3))
    with pytest.raises(ValueError, match="metal"):
        driver.set_evaluator(Tersoff(TEXT, {14: "Si"})).run(_dimer(style="real"))


def test_run_requires_positive_shifted_distance():
    term = Tersoff(TEXT, {14: "Si"}, shift=-2)
    driver = av.Evaluate(units="metal").set_neighbor(
        av.NeighborList(term.neighbor_cutoff, 0.3)
    )
    with pytest.raises(ValueError, match="positive"):
        driver.set_evaluator(term).run(_dimer())
