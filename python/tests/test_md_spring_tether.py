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


# LAMMPS 22 Jul 2025, _trajectory inputs in LJ units, pair zero 2.5, neighbor
# 0.01, nve dt 0.02, group solute id 1 2, spring tether 2 4.015625 NULL 1.5 r0.
# fix_modify energy yes, thermo_modify norm no, run 0, 1, 3. Each row gives
# PE, f_t[1:4], compute com, then x,z of position, velocity and force by tag.
_PINS = {
    (2, 0): (
        18.701778718652967,
        [-8.205266807797944, 0, -2.7350889359326485, 8.649110640673516],
        [10.015625, 2.5, 3.5],
        [9.96875, 2, 0.03125, 4],
        [2, 0, -2, 0],
        [-2.051316701949486, -0.6837722339831621, -6.153950105848458, -2.0513167019494865],
    ),
    (2, 1): (
        18.534336936265547,
        [-8.165716993775575, 0, -2.731009652605967, 8.610304741707008],
        [9.995214736659612, 2.5, 3.4998632455532035],
        [0.008339736659610963, 1.9998632455532033, 9.990839736659611, 3.9998632455532035],
        [1.959072540496066, -0.013665246471346539, -2.040927459503934, -0.01366524647134654],
        [-2.041429248443894, -0.6827524131514917, -6.1242877453316815, -2.0482572394544754],
    ),
    (2, 4): (
        17.993140995354292,
        [-8.03737519911619, 0, -2.715357046513251, 8.483664537298559],
        [9.929101146130098, 2.5, 3.497816292630967],
        [0.12222614613009722, 1.997816292630966, 9.864726146130097, 3.997816292630967],
        [1.8375332690441748, -0.05451869032328596, -2.162466730955826, -0.05451869032328596],
        [-2.0093437997790473, -0.6788392616283128, -6.0280313993371415, -2.0365177848849383],
    ),
    (8, 0): (
        2.80711487461186,
        [3.17893276880822, 0, 1.0596442562694066, -3.3508893593264815],
        [10.015625, 2.5, 3.5],
        [9.96875, 2, 0.03125, 4],
        [2, 0, -2, 0],
        [0.794733192202055, 0.26491106406735165, 2.3841995766061648, 0.794733192202055],
    ),
    (8, 1): (
        2.870475029891249,
        [3.2135325092634144, 0, 1.074759941322795, -3.388495258896638],
        [9.99578394663844, 2.5, 3.5000529822128135],
        [0.00890894663844044, 2.0000529822128135, 9.99140894663844, 4.0000529822128135],
        [2.015981163195179, 0.0053360104939805045, -1.984018836804821, 0.0053360104939805045],
        [0.8033831273158536, 0.26868998533069877, 2.410149381947561, 0.8060699559920963],
    ),
    (8, 4): (
        3.0574976503949896,
        [3.3131755385939323, 0, 1.1193115973859837, -3.4971403462800796],
        [9.938202401167338, 2.5, 3.5008627657428892],
        [0.13132740116733843, 2.0008627657428897, 9.873827401167338, 4.000862765742889],
        [2.0649384562400908, 0.021792906140372784, -1.935061543759909, 0.021792906140372784],
        [0.8282938846484831, 0.27982789934649593, 2.4848816539454495, 0.8394836980394877],
    ),
}


@pytest.mark.parametrize("r0", [2, 8])
@pytest.mark.parametrize("chunks", [(0, 1, 3), (4,)])
def test_run_matches_periodic_crossings(r0, chunks):
    driver, frame, spring = _trajectory((4.015625, None, 1.5), r0)
    step = 0
    for steps in chunks:
        driver.run(frame, steps)
        step += steps
        energy, group, com, pos, vel, force = _PINS[r0, step]
        assert frame.meta["energy"] == pytest.approx(energy, rel=1e-8)
        assert spring.last_energy == pytest.approx(energy, rel=1e-8)
        np.testing.assert_allclose(spring.com, com, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose([*spring.force, spring.signed_force], group, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(spring.reaction, -np.array(group[:3]), rtol=1e-8, atol=1e-10)
        atoms = frame["atoms"]
        order = np.argsort(atoms["tag"])
        np.testing.assert_array_equal(atoms["tag"][order], [1, 2, 3])
        images = [1, 0, 0] if step else [0, 1, 0]
        for axis in "xyz":
            np.testing.assert_array_equal(atoms["i" + axis][order], images if axis == "x" else [0, 0, 0])
        for prefix, values, y, spectator in (
            ("", pos, [1, 3], [5, 7, 5]),
            ("v", vel, [0, 0], [0, 0, 0]),
            ("f", force, [0, 0], [0, 0, 0]),
        ):
            actual = np.column_stack([atoms[prefix + k][order] for k in "xyz"])
            expected = np.array([[values[0], y[0], values[1]], [values[2], y[1], values[3]], spectator])
            np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-10)
            if prefix == "":
                np.testing.assert_allclose(
                    actual[:, 0] + 10 * atoms["ix"][order], expected[:, 0] + 10 * np.array(images), rtol=1e-8
                )


def test_run_equilibrium():
    # Same input with anchor (7.015625, NULL, -0.5). COM displacement (3,0,4) has length 5.
    driver, frame, spring = _trajectory((7.015625, None, -0.5), 5.0)
    driver.run(frame, 0)
    assert spring.last_energy == pytest.approx(0, abs=1e-10)
    np.testing.assert_allclose(spring.force, 0, atol=1e-10)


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
