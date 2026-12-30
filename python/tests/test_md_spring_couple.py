"""Two mobile centers of mass through the public Verlet driver."""

import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

import atomiverse as atv
import molpy
import numpy as np


def test_run_refreshes_group_before_next_half_kick():
    # Same three atoms as FixSpringCouple.InitializeForcesRefreshesGroupsBeforeNextHalfKick.
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(10)
    atoms = molpy.Block()
    atoms.insert("type_id", np.ones(3, dtype=np.uint64))
    atoms.insert("mass", np.ones(3))
    atoms.insert("x", np.array([1.0, 3.0, 5.0]))
    atoms.insert("y", np.zeros(3))
    atoms.insert("z", np.zeros(3))
    atoms.insert("group_mask", np.array([1, 2, 0], dtype=np.uint64))
    frame["atoms"] = atoms
    sim = atv.md.MD(units="lj")
    sim.set_integrator(atv.md.integrator.VelocityVerlet(0.25))
    spring = atv.md.FixSpringCouple(1, 1, 2, (0, None, None), r0=2)
    sim.set_evaluator(spring)
    sim.run(frame, 1)

    frame["atoms"]["group_mask"][1:3] = [0, 2]
    sim.run(frame, 1)
    atoms = frame["atoms"]
    np.testing.assert_array_equal(atoms["x"], [1.0625, 3, 4.9375])
    np.testing.assert_array_equal(atoms["vx"], [0.484375, 0, -0.484375])
    assert frame.meta["energy"] == spring.last_energy == 1.7578125
    assert spring.signed_force == 1.875
    assert tuple(spring.force) == (1.875, 0, 0)
    assert tuple(spring.reaction) == (-1.875, 0, 0)
    assert tuple(spring.com_a) == (1.0625, 0, 0)
    assert tuple(spring.com_b) == (4.9375, 0, 0)


def test_set_evaluator_attaches_exclusively():
    spring = atv.md.FixSpringCouple(K=2.5, group_a=1, group_b=2, offset=(0.5, None, -1))
    assert (spring.device, spring.K, spring.group_a, spring.group_b, tuple(spring.offset), spring.r0) == (
        "cpu",
        2.5,
        1,
        2,
        (0.5, None, -1),
        0.0,
    )
    for name in (
        "device",
        "K",
        "group_a",
        "group_b",
        "offset",
        "r0",
        "com_a",
        "com_b",
        "force",
        "reaction",
        "signed_force",
        "last_energy",
    ):
        with pytest.raises(AttributeError):
            setattr(spring, name, getattr(spring, name))
    first, second = atv.md.MD(units="lj"), atv.md.MD(units="lj")
    first.set_evaluator(spring)
    for driver in (first, second):
        with pytest.raises(ValueError, match="already attached"):
            driver.set_evaluator(spring)
