"""Python ownership and slot semantics for displacement-limited Verlet."""

import gc

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

from atomiverse.md.integrator import NVELimit


@pytest.mark.parametrize("bad", [0.0, -1.0, np.inf, np.nan])
def test_constructor_rejects_invalid_parameters(bad):
    assert atv.md.integrator.NVELimit is NVELimit
    with pytest.raises(ValueError, match="dt"):
        NVELimit(dt=bad, xmax=0.002)
    with pytest.raises(ValueError, match="xmax"):
        NVELimit(dt=0.01, xmax=bad)


def test_set_integrator_rejects_competing_style():
    sim = atv.md.MD(device="cpu", units="lj")
    sim.set_integrator(atv.md.integrator.NVELimit(0.01, 0.002))
    with pytest.raises(ValueError, match="already configured"):
        sim.set_integrator(atv.md.integrator.VelocityVerlet(0.01))


def test_run_keeps_temporary_alive_across_continuation():
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    for name, value in zip(
        ("x", "y", "z", "vx", "vy", "vz", "mass"), (2, 2, 2, 3, 4, 0, 1)
    ):
        atoms.insert(name, np.array([value], dtype=float))
    atoms.insert("type_id", np.ones(1, dtype=np.uint32))
    frame["atoms"] = atoms
    frame.box = molpy.Box.cube(10.0)
    sim = atv.md.MD(device="cpu", units="lj")
    sim.set_integrator(atv.md.integrator.NVELimit(dt=0.01, xmax=0.002))
    sim.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    sim.set_evaluator(atv.potentials.pair.LJCut(1.0, 1.0, 2.5))
    gc.collect()
    for step in (1, 2):
        sim.run(frame, 1)
        assert frame["atoms"]["x"][0] == pytest.approx(2 + step * 0.0012)
        assert frame["atoms"]["vy"][0] == pytest.approx(0.16)
