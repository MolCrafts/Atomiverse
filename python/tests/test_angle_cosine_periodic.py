"""Periodic cosine bending through the local Evaluate and MD entry points."""

from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, molecular, periodic cube 10.
# Type 1 angle 1 2 3, pair_style zero 3.5, cosine/periodic 5 B n, in the order
# geometry, B = -1,+1, n = 1..7. Last row adds angle 2 3 4 and shifted lj/cut
# (epsilon = sigma = 1, cutoff 2.5, special_bonds lj 1 1 1), coefficients below.
# run 0, thermo_modify norm no: pe, eangle, V * compute pressure NULL angle
# (plus pair for the chain), gather_atoms f by ID, padded to four atoms.
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/angle_cosine_periodic.npy")
_CENTER = (0.25, 9.75, 0.5)
_SKEW = [(9.125, 0.25, 1.25), _CENTER, (0.125, 1, 9.875)]
_NEAR = [(9.25, 0.25, 1.25), _CENTER, (1.5, 9.12548828125, 9.562744140625)]
_LINEAR = [(9.25, 9.75, 0.5), _CENTER, (1.5, 9.75, 0.5)]
_CASES = [
    pytest.param(14 * i + 7 * j + n - 1, xyz, [(5.0, sign, n)], id=f"{label}-{sign:+d}-{n}")
    for i, (label, xyz) in enumerate((("skew", _SKEW), ("near", _NEAR), ("linear", _LINEAR)))
    for j, sign in enumerate((-1, 1))
    for n in range(1, 8)
]
_CASES.append(pytest.param(-1, [*_SKEW, (1.25, 1.75, 9.25)], [(5.0, 1, 3), (2.7, -1, 4)], id="mixed-lj"))


@pytest.mark.parametrize("index,xyz,coeff", _CASES)
@pytest.mark.parametrize("md", [False, pytest.param(True, marks=needs("ATV_BUILD_MD"))])
def test_run_periodic_angle(index, xyz, coeff, md):
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(10.0)
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    for key, column in zip("xyz", np.array(xyz).T, strict=True):
        atoms.insert(key, column.copy())
    atoms.insert("mass", np.ones(len(xyz)))
    atoms.insert("type_id", np.zeros(len(xyz), dtype=np.uint64))
    frame["atoms"] = atoms
    angles = molpy.Block()
    types = np.arange(len(coeff), dtype=np.uint64)
    for offset, key in enumerate(("atomi", "atomj", "atomk")):
        angles.insert(key, types + offset)
    angles.insert("type_id", types)
    frame["angles"] = angles

    run = (atv.md.MD if md else atv.Evaluate)(device="cpu", units="lj")
    if len(coeff) == 2:
        run.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
        run.set_evaluator(atv.potentials.pair.LJCut(1, 1, 2.5, energy_shift=True))
    run.set_evaluator(atv.potentials.angle.CosinePeriodic(*zip(*coeff, strict=True)))
    if md:
        run.set_integrator(atv.md.integrator.VelocityVerlet(1e-5))
        run.run(frame, 0)
    else:
        run.run(frame)

    forces = np.column_stack([frame["atoms"]["f" + key] for key in "xyz"])
    stress = frame.meta["stress"]
    actual = np.r_[frame.meta["energy"], frame.meta["energy_angle"], stress, forces.ravel()]
    np.testing.assert_allclose(actual, _PINS[index, : actual.size], rtol=1e-8, atol=0)
    # Cancellation in three Cartesian projections of scale 2 C and the final sum.
    roundoff = 32 * np.finfo(float).eps * 2 * sum(row[0] for row in coeff)
    np.testing.assert_allclose(forces.sum(axis=0), 0, atol=roundoff)
    if len(coeff) == 1:
        assert abs(sum(stress[:3])) <= roundoff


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
