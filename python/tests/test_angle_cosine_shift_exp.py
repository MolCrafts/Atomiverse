"""Periodic cosine/shift/exp energy, forces, virial and bending stiffness."""

import math
from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, molecular, periodic
# cube 10, pair_style zero 3.5, angle_style cosine/shift/exp, run 0, norm no.
# Rows contain pe, eangle, gather_atoms f (tag order, zero-pad the fourth atom),
# volume * compute pressure NULL angle in xx yy zz xy xz yz order.
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/angle_cosine_shift_exp.npy")
_LEFT = (9.125, 0.25, 1.25)
_CENTER = (0.25, 9.75, 0.5)
_RIGHT = (0.125, 1, 9.875)
_OTHER = (1.5, 0.125, 9.75)
_AXIS = (9.25, 9.75, 0.5)
_STEP = 0.0005
_EPS = np.finfo(float).eps


def _bend(md, points, shape, degrees, row):
    # Angle 1 2 3, and 1 2 4 of type 2 for the mixed case. Keep raw ids.
    n = len(points)
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(10.0)
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    for key, column in zip("xyz", np.array(points).T, strict=True):
        atoms.insert(key, column.copy())
    atoms.insert("tag", np.arange(1, n + 1, dtype=np.int32))
    atoms.insert("mass", np.ones(n))
    atoms.insert("type_id", np.ones(n, dtype=np.uint64))
    frame["atoms"] = atoms
    angles = molpy.Block()
    angles.insert("atomi", np.zeros(n - 2, dtype=np.uint64))
    angles.insert("atomj", np.ones(n - 2, dtype=np.uint64))
    angles.insert("atomk", np.arange(2, n, dtype=np.uint64))
    angles.insert("type_id", np.arange(1, n - 1, dtype=np.uint64))
    frame["angles"] = angles
    driver = (atv.md.MD if md else atv.Evaluate)(device="cpu", units="lj")
    term = atv.potentials.angle.CosineShiftExp(
        Umin=[0, 5, 3.25], theta0=[0, math.radians(degrees), math.radians(119)], a=[0, shape, 8]
    )
    driver.set_evaluator(term)
    if md:
        driver.set_integrator(atv.md.integrator.VelocityVerlet(1e-5))
        driver.set_thermo(1, keywords=["pe", "press"])
        driver.run(frame, 0)
    else:
        driver.run(frame)
    forces = np.column_stack([frame["atoms"]["f" + key] for key in "xyz"])
    forces = forces[np.argsort(frame["atoms"]["tag"])]
    stress = frame.meta["stress"]
    actual = np.r_[frame.meta["energy"], frame.meta["energy_angle"], forces.ravel(), stress]
    expected = np.r_[_PINS[row, : 2 + 3 * n], _PINS[row, -6:]]
    # The axial left arm has zero longitudinal force. At a straight bend or
    # the minimum all derivatives vanish. Bound cancellation in the projection
    # by roundoff at the force scale Umin/h, including the sine floor.
    axial = points[0] == _AXIS
    straight = axial and points[2][1] == _CENTER[1]
    minimum = degrees == 90 and points[2][1] == 1.25
    bound = 32 * _EPS * 5 / (0.001 if axial and degrees == 107 else 1)
    zeros = expected == 0
    if axial:
        zeros[2] = True
    if straight or minimum:
        zeros[2:] = True
    np.testing.assert_allclose(expected[zeros], 0, atol=bound)
    np.testing.assert_allclose(actual[zeros], 0, atol=bound)
    np.testing.assert_allclose(actual[~zeros], expected[~zeros], rtol=1e-8, atol=0)
    np.testing.assert_allclose(forces.sum(axis=0), 0, atol=bound)
    assert abs(sum(stress[:3])) <= bound
    return frame.meta["energy_angle"], forces[2]


@pytest.mark.parametrize("md", [False, pytest.param(True, marks=needs("ATV_BUILD_MD"))])
@pytest.mark.parametrize("index,shape", list(enumerate([0.0, 0.0009, -0.0009, 0.001, -0.001, 0.005, 8.0, -4.0])))
def test_run_on_either_side_of_minimum(md, index, shape):
    # Rows 0–15 alternate between angles below and above 107 degrees.
    for offset, end in enumerate((_RIGHT, _OTHER)):
        _bend(md, [_LEFT, _CENTER, end], shape, 107, 2 * index + offset)


@pytest.mark.parametrize("md", [False, pytest.param(True, marks=needs("ATV_BUILD_MD"))])
def test_run_shared_vertex(md):
    _bend(md, [_LEFT, _CENTER, _RIGHT, _OTHER], 0.0009, 107, 16)


@pytest.mark.parametrize("md", [False, pytest.param(True, marks=needs("ATV_BUILD_MD"))])
@pytest.mark.parametrize("row,shape", [(17, 0.0009), (24, 8.0), (31, -4.0)])
def test_run_regularized_bend(md, row, shape):
    for offset, y in enumerate((9.75, 9.7505)):
        _bend(md, [_AXIS, _CENTER, (1.5, y, 0.5)], shape, 107, row + offset)


@pytest.mark.parametrize("md", [False, pytest.param(True, marks=needs("ATV_BUILD_MD"))])
@pytest.mark.parametrize("row,shape", [(19, 0.0009), (26, 8.0), (33, -4.0)])
def test_run_equilibrium_curvature(md, row, shape):
    # Five offsets around 90 degrees. dE/dtheta is minus the right-arm
    # torque. Differentiate the torque with the fourth-order centered stencil.
    torques = []
    for i in range(-2, 3):
        t = math.pi / 2 + i * _STEP
        tangent = 1.5 * np.array([math.sin(t), math.cos(t), 0])
        end = ((0.25 - 1.5 * math.cos(t)) % 10, (9.75 + 1.5 * math.sin(t)) % 10, 0.5)
        pin = row + i + 2
        energy, force = _bend(md, [_AXIS, _CENTER, end], shape, 90, pin)
        torques.append([tangent @ force, tangent @ _PINS[pin, 8:11]])
        if i == 0:
            assert energy == pytest.approx(-5, abs=1e-12)
            assert abs(torques[-1][0]) <= 32 * _EPS * 5
    curvature = -np.array([1, -8, 0, 8, -1]) @ torques / (12 * _STEP)
    exact = 5 * (2 + shape) / 4 if abs(shape) < 0.001 else 2.5 * shape * math.exp(shape) / math.expm1(shape)
    np.testing.assert_allclose(curvature, exact, rtol=1e-8, atol=0)
    np.testing.assert_allclose(curvature[0], curvature[1], rtol=1e-8, atol=0)


@pytest.mark.parametrize("name", ["Umin", "theta0", "a"])
def test_coefficient_tables_are_read_only(name):
    tables = {"Umin": [5, 3.25], "theta0": [1.8, 2.1], "a": [-4, 0.0]}
    term = atv.potentials.angle.CosineShiftExp(**tables)
    assert getattr(term, name) == tables[name]
    with pytest.raises(AttributeError):
        setattr(term, name, [0, 1])
