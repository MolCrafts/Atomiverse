"""Public two-group spring with spatial sorting and split Verlet calls."""

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

from atomiverse.md import FixSpringCouple, MD
from atomiverse.md.integrator import VelocityVerlet
from atomiverse.neighbor import NeighborList


def test_set_evaluator_rejects_duplicate():
    sim = MD(device="cpu", units="lj")
    spring = FixSpringCouple(1, 1, 2, (0, None, 0))
    sim.set_evaluator(spring)
    with pytest.raises(ValueError, match="already attached"):
        sim.set_evaluator(spring)


def test_run_tracks_sorted_groups_across_split_steps():
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(16)
    atoms = molpy.Block()
    atoms.insert("tag", np.array([1, 2], dtype=np.int32))
    atoms.insert("type_id", np.ones(2, dtype=np.uint64))
    atoms.insert("group_mask", np.array([1, 2], dtype=np.uint64))
    atoms.insert("mass", np.array([1.0, 2.0]))
    atoms.insert("x", np.array([7.0, 2.0]))
    for key in ("y", "z", "vx", "vy", "vz"):
        atoms.insert(key, np.zeros(2))
    frame["atoms"] = atoms
    sim = MD(device="cpu", units="lj")
    sim.set_integrator(VelocityVerlet(0.002))
    spring = FixSpringCouple(2, 1, 2, (0, None, 0), r0=1)
    sim.set_neighbor(NeighborList(2.5, 0.3))
    sim.set_evaluator(spring)
    sim.run(frame, 0)
    assert spring.last_energy == 16
    assert spring.force[0] == -8
    for _ in range(2):
        sim.run(frame, 1)
        atoms = frame["atoms"]
        order = np.argsort(atoms["tag"])
        distance = atoms["x"][order[0]] - atoms["x"][order[1]]
        assert distance < 5
        np.testing.assert_allclose(
            atoms["fx"][order], [-2 * (distance - 1), 2 * (distance - 1)]
        )
