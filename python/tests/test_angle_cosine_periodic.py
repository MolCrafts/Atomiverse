"""Periodic cosine bending through the local Evaluate entry point."""

from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, molecular, periodic cube 10.
# Type 1 angle 1 2 3, pair_style zero 3.5, cosine/periodic 5 -1 7.
# run 0, thermo_modify norm no: pe, eangle, V * compute pressure NULL angle,
# gather_atoms f by ID.
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/angle_cosine_periodic.npy")[6]


def test_run_periodic_angle():
    xyz = [(9.125, 0.25, 1.25), (0.25, 9.75, 0.5), (0.125, 1, 9.875)]
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(10.0)
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    for key, column in zip("xyz", np.array(xyz).T, strict=True):
        atoms.insert(key, column.copy())
    atoms.insert("mass", np.ones(3))
    atoms.insert("type_id", np.zeros(3, dtype=np.uint64))
    frame["atoms"] = atoms
    angles = molpy.Block()
    for key, value in (("atomi", 0), ("atomj", 1), ("atomk", 2), ("type_id", 0)):
        angles.insert(key, np.array([value], dtype=np.uint64))
    frame["angles"] = angles

    run = atv.Evaluate(device="cpu", units="lj")
    run.set_evaluator(atv.potentials.angle.CosinePeriodic([5.0], [-1], [7]))
    run.run(frame)
    forces = np.column_stack([frame["atoms"]["f" + key] for key in "xyz"])
    actual = np.r_[frame.meta["energy"], frame.meta["energy_angle"], frame.meta["stress"], forces.ravel()]
    np.testing.assert_allclose(actual, _PINS[: actual.size], rtol=1e-8, atol=0)


def test_constructor_keeps_raw_tables_read_only():
    term = atv.potentials.angle.CosinePeriodic(C=[0, 5], B=[1, -1], n=[1, 7])
    assert term.C == [0, 5]
    assert term.B == [1, -1]
    assert term.n == [1, 7]
    for field in ("C", "B", "n"):
        with pytest.raises(AttributeError):
            setattr(term, field, [1])
    with pytest.raises(ValueError, match="positive"):
        atv.potentials.angle.CosinePeriodic([1], [1], [0])
    with pytest.raises(TypeError):
        atv.potentials.angle.CosinePeriodic([1], [1], [1.5])
