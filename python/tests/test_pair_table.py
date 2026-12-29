"""Public table constructors and lifetime in local drivers."""

import gc

import atomiverse as atv
import molpy
import numpy as np
import pytest
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.neighbor import NeighborList
from atomiverse.potentials.pair import Table


def test_table_columns():
    assert atv.potentials.pair.Table is Table
    pair = Table([1, 2], [1, 2], [3, 4], 7, cutoff=1.8, fprime=(0, 1))
    assert pair.cutoff == 1.8
    with pytest.raises(AttributeError):
        pair.cutoff = 2
    with pytest.raises(ValueError, match="equal columns"):
        Table([1, 2], [1], [3, 4], 2)


@pytest.mark.parametrize("driver", [atv.md.MD, atv.Evaluate])
def test_table_retained_by_driver(driver):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(12.0)
    atoms = molpy.Block()
    atoms.insert("tag", np.array([1, 2], dtype=np.int32))
    atoms.insert("mass", np.ones(2))
    atoms.insert("type_id", np.array([1, 0], dtype=np.uint64))
    atoms.insert("x", np.array([4.0, 6.0]))
    atoms.insert("y", np.full(2, 4.0))
    atoms.insert("z", np.full(2, 4.0))
    frame["atoms"] = atoms
    diag = ([1, 2], [1, 2], [1, 2], None, None, True)
    cross = ([1, 3], [1, 9], [2, 12], None, None, True)
    sim = driver(device="cpu", units="lj")
    sim.set_neighbor(NeighborList(3, 0.3))
    sim.set_evaluator(Table({(0, 0): diag, (0, 1): cross, (1, 1): diag}, 2))
    gc.collect()
    if driver is atv.md.MD:
        sim.set_integrator(VelocityVerlet(1e-5))
        sim.run(frame, 0)
    else:
        sim.run(frame)
    assert frame.meta["energy"] == 4
    rows = np.argsort(frame["atoms"]["tag"])
    np.testing.assert_array_equal(frame["atoms"]["fx"][rows], [-5.5, 5.5])
