"""Smooth coordination through the public Frame and neighbor interfaces."""

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import needs
from atomiverse._binding import _cpp

pytestmark = [
    needs("ATV_BUILD_PATH"),
    pytest.mark.skipif(not getattr(_cpp, "_has_evaluate", False), reason="needs ATV_BUILD_EVALUATE"),
]

# OpenMM 8.6.1.dev-b399af4 Reference, 30 A cube. CustomNonbondedForce("1")
# with one interaction group (bits 1,2), CutoffPeriodic, 2.5 to 7.5 A switch,
# no exclusions or tail. CustomCVForce("0.5*k*(C-c0)^2"), k=2.5 kcal/mol,
# c0=1.25. getCollectiveVariableValues and getState energy and forces.
# The gradient is minus the inner force, W = lifted_xyz.T @ forces with
# negative images of rows 1 and 3 along x, all separations below half a box.
XYZ = np.array([[1.25, 5, 5], [27.5, 6.25, 6.875], [3.75, 8.125, 6.25], [26.25, 7.5, 3.75], [0, 5, 5.625]])
PINS = [
    (
        [1, 3, 3, 2, 0],
        2.7262081295832354,
        2.7239880523095428,
        [
            [-0.3772459820787883, 0.4554826014114598, 0.16241681457172047],
            [0.35616307245388384, 0.006886727808511617, -0.3065345533186528],
            [-0.3137909198257545, -0.2645639502772558, -0.0762588075939695],
            [0.334873829450659, -0.19780537894271552, 0.2203765463409018],
            [0, 0, 0],
        ],
        [
            [1.3922339639932972, -1.6809677977182935, -0.5994025551294666],
            [-1.3144270575344157, -0.025415608942879468, 1.1312719990179025],
            [1.1580517670904502, 0.9763786354848498, 0.28143467930635385],
            [-1.235858673549332, 0.730004771176323, -0.8133041231947897],
            [0, 0, 0],
        ],
        [
            14.003524251226844,
            4.844425652652363,
            3.4895585012849972,
            -1.1137687336336928,
            0.5278373179226992,
            0.26031306361775985,
        ],
    ),
    (
        [3, 3, 3],
        1.5569764329928786,
        0.11779316301628909,
        [
            [-0.10310908106290131, 0.3184141509035162, 0.2309510398256922],
            [0.41690000088865586, -0.053850200626260405, -0.15469223223172274],
            [-0.3137909198257545, -0.2645639502772558, -0.0762588075939695],
        ],
        [
            [0.07913014478465753, -0.244364100647044, -0.1772413160042181],
            [-0.31994618796881874, 0.04132685626050074, 0.11871717415550065],
            [0.2408160431841612, 0.20303724438654322, 0.0585241418487175],
        ],
        [
            1.8018383128434732,
            0.6861499590335732,
            0.2957498788524608,
            0.3526173999894802,
            -0.2988790484613337,
            0.3312844109716182,
        ],
    ),
]


def geometry(xyz, mask, tags=None):
    frame = molpy.Frame()
    frame.meta["units_style"] = "real"
    frame.box = molpy.Box.cube(30.0)
    atoms = molpy.Block()
    n = len(xyz)
    for axis, v in zip("xyz", np.asarray(xyz, dtype=float).T, strict=True):
        atoms.insert(axis, v.copy())
        atoms.insert("v" + axis, np.zeros(n))
    atoms.insert("mass", np.full(n, 39.948))
    atoms.insert("type_id", np.ones(n, dtype=np.uint32))
    atoms.insert("tag", np.arange(1, n + 1, dtype=np.int32) if tags is None else tags)
    if mask is not None:
        atoms.insert("group_mask", np.asarray(mask, dtype=np.uint64))
    frame["atoms"] = atoms
    return frame


def check(actual, expected):
    ref = np.asarray(expected)
    assert np.all(np.abs(np.asarray(actual) - ref) <= np.where(ref == 0, 1e-10, 1e-8 * np.abs(ref)))


def forces(frame):
    atoms = frame["atoms"]
    return np.column_stack([atoms["f" + axis] for axis in "xyz"])[np.argsort(atoms["tag"])]


def test_owned_window_parameters():
    window = atv.bias.HarmonicBias(atv.bias.CoordinationCV(2.0, 7.5), k=2.5, center=1.25)
    assert (window.cv.switch_distance, window.cv.cutoff) == (2.0, 7.5)
    assert (window.k, window.center) == (2.5, 1.25)
    assert window.lower == window.upper == window.center
    assert not window.periodic
    for name in ("cv", "k", "center"):
        with pytest.raises(AttributeError):
            setattr(window, name, getattr(window, name))


def test_coordination_requires_an_individual_point_window():
    cv = atv.bias.CoordinationCV(2.0, 7.5)
    with pytest.raises(TypeError):
        atv.bias.HarmonicBias(cv, k=2.5, upper=1.25)
    window = atv.bias.HarmonicBias(cv, k=2.5, center=1.25)
    with pytest.raises(ValueError, match="distance, angle or dihedral"):
        atv.bias.HarmonicWindows([window])


@pytest.mark.parametrize("mask,count,energy,gradient,force,virial", PINS)
def test_periodic_contacts(mask, count, energy, gradient, force, virial):
    cv = atv.bias.CoordinationCV(switch_distance=2.5, cutoff=7.5)
    assert (cv.switch_distance, cv.cutoff) == (2.5, 7.5)
    w = atv.bias.HarmonicBias(cv, k=2.5, center=1.25)
    driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(7.5, 0.6)).set_evaluator(w)
    for image in (0, 1):
        xyz = XYZ[: len(mask)].copy()
        xyz[0, 0] += image * 30
        order = np.arange(len(mask))[:: 1 - 2 * image]
        frame = geometry(xyz[order], np.asarray(mask, dtype=np.int32)[order] | 8, (order + 1).astype(np.int32))
        driver.run(frame)
        check([w.last_cv(), w.last_bias_energy(), frame.meta["energy"]], [count, energy, energy])
        check(forces(frame), force)
        check(forces(frame) / (-2.5 * (count - 1.25)), gradient)
        check(frame.meta["stress"], virial)


@pytest.mark.parametrize(
    "r,count,energy,fx",
    [
        (0.0, 1.0, 0.078125, 0.0),
        (1.25, 1, 0.078125, 0),
        (2.5, 1, 0.078125, 0),
        (3.75, 0.896484375, 0.1562166213989258, -0.18642425537109378),
        (5, 0.5, 0.7031250000000001, -0.703125),
        (6.25, 0.103515625, 1.6430330276489258, -0.6045913696289062),
        (7.5, 0, 1.953125, 0),
        (9.375, 0, 1.953125, 0),
    ],
)
def test_reversed_groups_and_switch(r, count, energy, fx):
    frame = geometry([[1.25, 5, 5], [(1.25 - r) % 30, 5, 5]], [2, 1])
    cv = atv.bias.CoordinationCV(2.5, 7.5)
    w = atv.bias.HarmonicBias(cv, 2.5, 1.25)
    other = atv.bias.HarmonicBias(cv, 2.5, 1.25)
    driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(7.5, 0.6))
    driver.set_evaluator(w).set_evaluator(other).run(frame)
    check([w.last_cv(), other.last_cv(), frame.meta["energy"]], [count, count, 2 * energy])
    check(forces(frame), [[2 * fx, 0, 0], [-2 * fx, 0, 0]])
    check(frame.meta["stress"], [2 * r * fx, 0, 0, 0, 0, 0])


@pytest.mark.parametrize("mask", [None, [1, 0], [0, 2], [1, -1], [1.0, 2.0], [1, 2**32]])
def test_invalid_groups(mask):
    frame = geometry(XYZ[:2], None)
    if mask is not None:
        frame["atoms"].insert(
            "group_mask", np.array(mask, dtype=np.uint64 if min(mask) >= 0 and isinstance(mask[0], int) else None)
        )
    w = atv.bias.HarmonicBias(atv.bias.CoordinationCV(2.5, 7.5), 2.5, 1.25)
    driver = atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(7.5, 0.6)).set_evaluator(w)
    with pytest.raises((RuntimeError, ValueError), match="group_mask"):
        driver.run(frame)


@pytest.mark.parametrize("cutoff", [None, 7.49])
def test_skin_cannot_supply_coverage(cutoff):
    frame = geometry(XYZ[:2], [1, 2])
    w = atv.bias.HarmonicBias(atv.bias.CoordinationCV(2.5, 7.5), 2.5, 1.25)
    driver = atv.Evaluate(units="real").set_evaluator(w)
    if cutoff:
        driver.set_neighbor(atv.neighbor.NeighborList(cutoff, 2.0))
    with pytest.raises((RuntimeError, ValueError), match=r"(?i)neighbor|cutoff"):
        driver.run(frame)


@pytest.mark.parametrize("mask,center,count", [([3, 0], 1.25, 0.0), ([1, 2], 0.5, 0.5)])
def test_zero_gradient_or_zero_displacement(mask, center, count):
    frame = geometry([[1.25, 5, 5], [26.25, 5, 5]], mask)
    w = atv.bias.HarmonicBias(atv.bias.CoordinationCV(2.5, 7.5), 2.5, center)
    atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(7.5, 0.6)).set_evaluator(w).run(frame)
    check([w.last_cv(), w.last_bias_energy()], [count, 1.25 * (count - center) ** 2])
    check(forces(frame), np.zeros((2, 3)))
    check(frame.meta["stress"], np.zeros(6))


@needs("ATV_BUILD_MD")
def test_md_rebuilds_after_coordinates_change():
    frame = geometry([[6.25, 5, 5], [1.25, 5, 5]], [1, 2])
    cv = atv.bias.CoordinationCV(2.5, 7.5)
    window = atv.bias.HarmonicBias(cv, 2.5, 1.25)
    md = atv.md.MD(units="real")
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.0))
    md.set_neighbor(atv.neighbor.NeighborList(7.5, 0.6))
    md.set_evaluator(window)
    for x0, x1, count, energy, fx in (
        (6.25, 1.25, 0.5, 0.703125, -0.703125),
        (1.25, 26.25, 0.5, 0.703125, -0.703125),
        (1.25, 21.875, 0.0, 1.953125, 0.0),
        (1.25, 26.25, 0.5, 0.703125, -0.703125),
        (1.25, 21.875, 0.0, 1.953125, 0.0),
    ):
        frame["atoms"]["x"][:] = [x0, x1]
        md.run(frame, 1)
        fresh = geometry([[x0, 5, 5], [x1, 5, 5]], [1, 2])
        other = atv.bias.HarmonicBias(cv, 2.5, 1.25)
        atv.Evaluate(units="real").set_neighbor(atv.neighbor.NeighborList(7.5, 0.6)).set_evaluator(other).run(fresh)
        for driver_frame, w in ((frame, window), (fresh, other)):
            check([w.last_cv(), driver_frame.meta["energy"]], [count, energy])
            check(forces(driver_frame), [[fx, 0, 0], [-fx, 0, 0]])
            check(driver_frame.meta["stress"], [5 * fx, 0, 0, 0, 0, 0])


@needs("ATV_BUILD_MD")
def test_continued_md_enters_and_leaves_switch():
    # From r=10 move through 5, 0, 5 (across the face), 10 A.
    # At 5 A the window is centered, elsewhere the gradient vanishes.
    frame = geometry([[11.25, 5, 5], [1.25, 5, 5]], [1, 2])
    frame["atoms"]["vx"][0] = -5.0
    window = atv.bias.HarmonicBias(atv.bias.CoordinationCV(2.5, 7.5), 2.5, 0.5)
    md = atv.md.MD(units="real")
    md.set_integrator(atv.md.integrator.VelocityVerlet(1.0))
    md.set_neighbor(atv.neighbor.NeighborList(7.5, 0.6))
    md.set_evaluator(window)
    for count in (0.5, 1.0, 0.5, 0.0):
        md.run(frame, 1)
        check([window.last_cv(), frame.meta["energy"]], [count, 1.25 * (count - 0.5) ** 2])
        check(forces(frame), np.zeros((2, 3)))
        check(frame.meta["stress"], np.zeros(6))
