"""MM3 energies, forces and extensive virials for periodic bends."""

from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units metal, periodic 20 Å cube,
# pair_style zero 6, angle_style mm3, angle_coeff 1 2.75 90 and 2 4.125 107.5.
# run 0, thermo_modify norm no. pe, eangle, gather_atoms f in tag order, then
# compute pressure NULL angle * volume / 1602176.5 in xx yy zz xy xz yz order.
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/angle_mm3.npy")[2]


def test_run_periodic_angles():
    # Two bends of types 1 and 2 share the centre and the first leg.
    legs = [(-1.25, 0.5, 0.75), (0, 0, 0), (1.25, 0.75, -1.125), (-0.5, 1.25, 0.375)]
    xyz = (np.array(legs) + np.array([0.25, 19.75, 0.5])) % 20
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(20.0)
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    for key, values in zip("xyz", xyz.T, strict=True):
        atoms.insert(key, values.copy())
    atoms.insert("tag", np.arange(1, 5, dtype=np.int32))
    atoms.insert("mass", np.full(4, 12.0))
    atoms.insert("type_id", np.ones(4, dtype=np.uint64))
    frame["atoms"] = atoms
    angles = molpy.Block()
    angles.insert("atomi", np.zeros(2, dtype=np.uint64))
    angles.insert("atomj", np.ones(2, dtype=np.uint64))
    angles.insert("atomk", np.arange(2, 4, dtype=np.uint64))
    angles.insert("type_id", np.array([1, 2], dtype=np.uint64))
    frame["angles"] = angles

    driver = atv.Evaluate(units="metal")
    driver.set_evaluator(atv.potentials.angle.MM3(K=[0, 2.75, 4.125], theta0=[0, np.pi / 2, 107.5 / 180 * np.pi]))
    driver.run(frame)
    forces = np.column_stack([frame["atoms"]["f" + key] for key in "xyz"])
    forces = forces[np.argsort(frame["atoms"]["tag"])]
    actual = np.r_[frame.meta["energy"], frame.meta["energy_angle"], forces.ravel(), frame.meta["stress"]]
    np.testing.assert_allclose(actual, _PINS, rtol=1e-8, atol=0.0)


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
