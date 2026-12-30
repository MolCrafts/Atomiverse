"""Fixed COM restraint through the public Verlet driver."""

import gc

import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_MD")

import atomiverse as atv
import molpy
import numpy as np


def _trajectory(anchor, r0):
    atoms = molpy.Block()
    atoms.insert("tag", np.arange(1, 4, dtype=np.int32))
    atoms.insert("type_id", np.array([1, 2, 1], dtype=np.uint64))
    atoms.insert("mass", np.array([1.0, 3.0, 1.0]))
    atoms.insert("group_mask", np.array([2, 3, 1], dtype=np.uint64))
    for axis, pos in zip("xyz", ([9.96875, 0.03125, 5.0], [1.0, 3.0, 7.0], [2.0, 4.0, 5.0]), strict=True):
        atoms.insert(axis, np.array(pos))
        atoms.insert("v" + axis, np.array([2.0, -2.0, 0.0]) if axis == "x" else np.zeros(3))
        atoms.insert("i" + axis, np.array([0, int(axis == "x"), 0], dtype=np.int32))
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(10.0)
    frame["atoms"] = atoms
    driver = atv.md.MD(units="lj")
    driver.enable_profiling("off")
    driver.set_integrator(atv.md.integrator.VelocityVerlet(0.02))
    driver.set_neighbor(atv.neighbor.NeighborList(2.5, 0.01))
    spring = atv.md.FixSpringTether(K=2.0, anchor=anchor, r0=r0, group_mask=2)
    driver.set_evaluator(spring)
    return driver, frame, spring


def test_run_matches_periodic_crossings():
    # LAMMPS 22 Jul 2025, _trajectory inputs in LJ units, pair zero 2.5, neighbor
    # 0.01, nve dt 0.02, group solute id 1 2, spring tether 2 4.015625 NULL 1.5 8.
    # fix_modify energy yes, thermo_modify norm no, step 4. PE, f_t[1:4], compute com,
    # then x and fx by tag.
    driver, frame, spring = _trajectory((4.015625, None, 1.5), 8)
    driver.run(frame, 4)
    energy = 3.0574976503949896
    assert frame.meta["energy"] == pytest.approx(energy, rel=1e-8)
    assert spring.last_energy == pytest.approx(energy, rel=1e-8)
    force = np.array([3.3131755385939323, 0, 1.1193115973859837])
    np.testing.assert_allclose(spring.com, [9.938202401167338, 2.5, 3.5008627657428892], rtol=1e-8)
    np.testing.assert_allclose(spring.force, force, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(spring.reaction, -force, rtol=1e-8, atol=1e-10)
    assert spring.signed_force == pytest.approx(-3.4971403462800796, rel=1e-8)
    atoms = frame["atoms"]
    order = np.argsort(atoms["tag"])
    np.testing.assert_array_equal(atoms["ix"][order], [1, 0, 0])
    np.testing.assert_allclose(atoms["x"][order], [0.13132740116733843, 9.873827401167338, 5], rtol=1e-8)
    np.testing.assert_allclose(atoms["fx"][order], [0.8282938846484831, 2.4848816539454495, 0], rtol=1e-8, atol=1e-10)


def test_set_evaluator_borrows_exclusively():
    spring = atv.md.FixSpringTether(2.0, (1.0, None, 2.0))
    assert (spring.device, spring.K, tuple(spring.anchor), spring.r0, spring.group_mask) == (
        "cpu",
        2.0,
        (1.0, None, 2.0),
        0.0,
        None,
    )
    with pytest.raises(AttributeError):
        spring.K = 4
    first, second = atv.md.MD(units="lj"), atv.md.MD(units="lj")
    first.set_evaluator(spring)
    for driver in (first, second):
        with pytest.raises(ValueError, match="already attached"):
            driver.set_evaluator(spring)
    del first
    gc.collect()
    second.set_evaluator(spring)


def test_run_requires_mask(argon_frame):
    driver = atv.md.MD(units="lj")
    driver.set_integrator(atv.md.integrator.VelocityVerlet(0.01))
    driver.set_evaluator(atv.md.FixSpringTether(1, (0, 0, 0), group_mask=2))
    with pytest.raises(ValueError, match=r"atoms\.group_mask"):
        driver.run(argon_frame, 0)
