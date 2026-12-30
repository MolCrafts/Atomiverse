"""Expanded LJ through Evaluate."""

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS", "ATV_BUILD_MD")

import atomiverse as atv
from atomiverse.potentials.pair import LJExpand
from test_pair_mirrors import _frame


def test_run_truncates_at_physical_radius():
    assert atv.potentials.pair.LJExpand is LJExpand
    sim = atv.Evaluate(device="cpu", units="lj")
    sim.set_evaluator(LJExpand(0.5, 1, 0.25, cutoff=1.5, energy_shift=False))
    sim.set_neighbor(atv.neighbor.NeighborList(1.75, 0.3))
    for s in (1, 1.625):
        frame = _frame([(0, 0, 0), (s + 0.25, 0, 0)], [0, 0], None)
        sim.run(frame)
        assert frame.meta["energy"] == 0
        np.testing.assert_array_equal(frame["atoms"]["fx"], [-12, 12] if s == 1 else [0, 0])


def test_run_rejects_singular_neighbors():
    frame = _frame([(0, 0, 0), (0.5, 0, 0)], [0, 0], None)
    sim = atv.Evaluate(device="cpu", units="lj")
    sim.set_neighbor(atv.neighbor.NeighborList(3, 0.3))
    sim.set_evaluator(LJExpand(1, 1, 0.5, 2.5))
    with pytest.raises(RuntimeError, match="singular"):
        sim.run(frame)
