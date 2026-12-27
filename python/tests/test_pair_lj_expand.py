"""Expanded LJ through public local drivers."""

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS", "ATV_BUILD_MD", "ATV_BUILD_EVALUATE")

import atomiverse as av
from atomiverse.potentials.pair import LJExpand
from test_pair_mirrors import _frame


@pytest.mark.parametrize("driver", [av.MD, av.Evaluate])
@pytest.mark.parametrize("delta", [-0.25, 0, 0.25])
def test_run_truncates_at_physical_radius(driver, delta):
    assert av.PairLJExpand is LJExpand
    sim = driver(device="cpu", units="lj")
    sim.set_evaluator(LJExpand(1, 1, delta, cutoff=1.5, energy_shift=False))
    if driver is av.MD:
        sim.set_integrator(av.VelocityVerlet(0.001))
        sim.set_neighbor(av.NeighborList(1.5 + delta, 0.3))
    for s in (1, 1.5, 1.625):
        frame = _frame([(0, 0, 0), (s + delta, 0, 0)], [0, 0], None)
        if driver is av.MD:
            sim.run(frame, 0)
        else:
            sim.run(frame)
        assert frame.meta["energy"] == 0
        np.testing.assert_array_equal(frame["atoms"]["fx"], [-24, 24] if s == 1 else [0, 0])


@pytest.mark.parametrize("r", [0, 0.5])
def test_run_rejects_singular_neighbors(r):
    frame = _frame([(0, 0, 0), (r, 0, 0)], [0, 0], None)
    sim = av.MD(device="cpu", units="lj")
    sim.set_integrator(av.VelocityVerlet(0.001))
    sim.set_neighbor(av.NeighborList(3, 0.3))
    sim.set_evaluator(LJExpand(1, 1, 0.5, 2.5))
    with pytest.raises(RuntimeError, match="singular"):
        sim.run(frame, 0)
