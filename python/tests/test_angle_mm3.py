"""MM3 energies, forces and extensive virials for periodic bends."""

from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units metal, periodic 20 Å cube,
# pair_style zero 6, angle_style mm3, angle_coeff 1 2.75 90 and 2 4.125 107.5.
# run 0, thermo_modify norm no. Each row contains pe, eangle, gather_atoms f
# in tag order (fourth triple padded with zeros for three atoms), then
# compute pressure NULL angle * volume / 1602176.5 in xx yy zz xy xz yz order.
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/angle_mm3.npy")
_U = (-1.25, 0.5, 0.75)
_V = (1.25, 0.75, -1.125)


@pytest.mark.parametrize("md", [False, pytest.param(True, marks=needs("ATV_BUILD_MD"))])
@pytest.mark.parametrize(
    "row, legs, types",
    [
        (0, [_U, _V], [1]),
        (1, [_U, (-1.25, -0.75, 1.125)], [1]),
        (2, [_U, _V, (-0.5, 1.25, 0.375)], [1, 2]),
        (3, [(1, 0, 0), (0.75, 1, 0)], [2]),
        (4, [(1, 0, 0), (0, 1, 0)], [1]),
        (5, [(1, 0, 0), (-1, 0.000244140625, 0)], [2]),
    ],
    ids=["positive", "negative", "shared-center", "planar", "equilibrium", "sine-floor"],
)
def test_run_periodic_angles(row, legs, types, md):
    xyz = (np.array([legs[0], (0, 0, 0), *legs[1:]]) + np.array([0.25, 19.75, 0.5])) % 20
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(20.0)
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    for key, values in zip("xyz", xyz.T, strict=True):
        atoms.insert(key, values.copy())
    atoms.insert("tag", np.arange(1, len(xyz) + 1, dtype=np.int32))
    atoms.insert("mass", np.full(len(xyz), 12.0))
    atoms.insert("type_id", np.ones(len(xyz), dtype=np.uint64))
    frame["atoms"] = atoms
    angles = molpy.Block()
    angles.insert("atomi", np.zeros(len(types), dtype=np.uint64))
    angles.insert("atomj", np.ones(len(types), dtype=np.uint64))
    angles.insert("atomk", np.arange(2, len(xyz), dtype=np.uint64))
    angles.insert("type_id", np.array(types, dtype=np.uint64))
    frame["angles"] = angles

    driver = (atv.md.MD if md else atv.Evaluate)(units="metal")
    driver.set_evaluator(atv.potentials.angle.MM3(K=[0, 2.75, 4.125], theta0=[0, np.pi / 2, 107.5 / 180 * np.pi]))
    if md:
        driver.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
        driver.set_thermo(1, keywords=["pe", "press"])
    pin = _PINS[row]
    expected = np.r_[pin[: 2 + 3 * len(xyz)], pin[-6:]]
    for _ in range(2):
        if md:
            driver.run(frame, 0)
        else:
            driver.run(frame)
        forces = np.column_stack([frame["atoms"]["f" + key] for key in "xyz"])
        forces = forces[np.argsort(frame["atoms"]["tag"])]
        actual = np.r_[frame.meta["energy"], frame.meta["energy_angle"], forces.ravel(), frame.meta["stress"]]
        np.testing.assert_array_equal(actual[expected == 0], 0.0)
        np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=0.0)


def test_constructor_rejects_missing_equilibrium_angle():
    with pytest.raises(ValueError, match=r"AngleMM3.*equal length"):
        atv.potentials.angle.MM3(K=[1.0, 2.0], theta0=[np.pi / 2])


@pytest.mark.parametrize("name", ["K", "theta0"])
def test_coefficient_tables_are_read_only(name):
    tables = {"K": [4.125, 0.0, 2.75], "theta0": [1.875, 0.0, 1.5]}
    term = atv.potentials.angle.MM3(**tables)
    values = getattr(term, name)
    assert values == tables[name]
    values[2] = -1.0
    with pytest.raises(AttributeError):
        setattr(term, name, values)
    assert getattr(term, name) == tables[name]
