"""Ordered cosine-squared impropers through the public Frame interface."""

import math

import atomiverse as atv
import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

_XYZ = np.array([(11.5, 1, 2), (0.375, 1.5, 1.625), (0.5, 2, 2.75), (11.875, 2.875, 3.25)])
_MINIMUM = [(11.5, 1, 2), (0.5, 1, 2), (0.75, 1.5, 3), (11.75, 2.5, 3)]


def _frame(xyz, tuples):
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box(molpy.core.Cell.matrix(np.diag([12.0, 13.0, 14.0]).tolist()))
    rows = np.roll(np.arange(len(xyz)), 2)
    atoms = molpy.Block()
    for key, values in zip("xyz", np.asarray(xyz)[rows].T, strict=True):
        atoms.insert(key, values.copy())
    atoms.insert("mass", np.ones(len(rows)))
    atoms.insert("tag", (7 + 3 * rows).astype(np.int32))
    frame["atoms"] = atoms
    block = molpy.Block()
    index = np.argsort(rows).astype(np.uint32)
    for col, values in zip(
        ("atomi", "atomj", "atomk", "atoml", "type_id"), np.array(tuples, dtype=np.uint32).T, strict=True
    ):
        block.insert(col, values.copy() if col == "type_id" else index[values])
    frame["impropers"] = block
    return frame


def _forces(frame):
    atoms = frame["atoms"]
    return np.column_stack([np.asarray(atoms[k]) for k in ("fx", "fy", "fz")])[np.argsort(np.asarray(atoms["tag"]))]


# LAMMPS 22 Jul 2025 Update 4 (wheel 2025.7.22.4.0), units lj, periodic box
# and coordinates above, pair_style zero 4, improper_style cossq, K=3.25.
# run 0, thermo_modify norm no. pe=eimp, gather_atoms f (sites 1 and 3,
# sites 2 and 4 are their exact negatives), vol * compute pressure NULL improper.
_PINS = {
    27: (
        0.08903377174001974,
        [-0.23883807540190602, 0.5986068218933847, 0.24085358658673225],
        [0.44330048781816506, 0.4084993280268324, -0.16074821427425048],
        [
            0.4860461208630209,
            -0.6567403229701707,
            0.1706942021071498,
            -0.2684688891399413,
            -0.3112145221847973,
            0.020227894196603036,
        ],
    ),
    -27: (
        0.6843615967760243,
        [0.6621692248172365, -1.6596140065039597, -0.6677571507650614],
        [-1.229033268191017, -1.1325484134919093, 0.4456681383720697],
        [
            -1.3475438643344675,
            1.8207868650574004,
            -0.47324300072293285,
            0.7443194972585215,
            0.8628300934019723,
            -0.056081045693030296,
        ],
    ),
    0: (
        0.08808183183183187,
        [0.2375578280983687, -0.5953981008035063, -0.23956253550848153],
        [-0.4409242575909244, -0.4063096429763098, 0.1598865532198866],
        [
            -0.4834407605804003,
            0.6532199880060242,
            -0.1697792274256239,
            0.2670298113428744,
            0.30954631433235047,
            -0.02011946631316,
        ],
    ),
}


@pytest.mark.parametrize(
    "phase,order,mirror,pin",
    [
        (27, (0, 1, 2, 3), False, 27),
        (27, (0, 1, 2, 3), True, 27),
        (27, (3, 2, 1, 0), False, 27),
        (27, (1, 0, 2, 3), False, -27),
        (-27, (0, 1, 2, 3), False, -27),
        (0, (0, 1, 2, 3), False, 0),
    ],
)
def test_evaluate_ordered_outer_bonds(phase, order, mirror, pin):
    xyz = _XYZ.copy()
    if mirror:
        xyz[:, 2] = 14 - xyz[:, 2]
    frame = _frame(xyz, [(*order, 0)])
    driver = atv.Evaluate(units="lj").set_evaluator(
        atv.potentials.improper.CosineSquared(K=[3.25], chi0=[math.radians(phase)])
    )
    driver.run(frame)
    energy, fi, fk, virial = _PINS[pin]
    forces = _forces(frame)
    for key in ("energy", "energy_improper"):
        assert frame.meta[key] == pytest.approx(energy, rel=1e-8, abs=0)
    sign = -1 if mirror else 1
    np.testing.assert_allclose(forces[::2], np.array([fi, fk]) * [1, 1, sign], rtol=1e-8, atol=0)
    np.testing.assert_array_equal(forces[1::2], -forces[::2])
    np.testing.assert_allclose(frame.meta["stress"], np.array(virial) * [1, 1, 1, 1, sign, sign], rtol=1e-8, atol=0)


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("a,energy", [((1, 1, 1), 0.9980010000000005), ((1, 0, 0), 1.0)])
def test_evaluate_collinear_outer_bonds(a, energy, sign):
    # LAMMPS 22 Jul 2025 Update 4, units lj, periodic 12 × 13 × 14, pair_style zero 5.9,
    # improper_style cossq, improper_coeff 1 2 0, run 0, thermo_modify norm no, eimp and gather_atoms f.
    # Only the diagonal rounds beyond |cos θ| = 1 in double precision.
    i = np.array([2.0, 2.0, 2.0])
    k = np.array([5.0, 4.0, 4.0])
    frame = _frame([i, i + a, k, k + sign * np.array(a)], [(0, 1, 2, 3, 0)])
    atv.Evaluate(units="lj").set_evaluator(atv.potentials.improper.CosineSquared([2], [0])).run(frame)
    assert frame.meta["energy_improper"] == pytest.approx(energy, rel=1e-14, abs=0)
    np.testing.assert_array_equal(_forces(frame), 0)


@needs("ATV_BUILD_MD")
def test_md_mixed_types_and_phase_minimum():
    # Two disjoint copies. The second has θ=135° and δ=45° so q=0.
    frame = _frame(np.vstack((_XYZ, _MINIMUM)), [(0, 1, 2, 3, 0), (4, 5, 6, 7, 1)])
    md = atv.md.MD(units="lj")
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.002))
    md.set_evaluator(atv.potentials.improper.CosineSquared([3.25, 3.25], [math.radians(27), math.pi / 4]))
    md.run(frame, 0)
    energy, fi, fk, virial = _PINS[27]
    forces = _forces(frame)
    for key in ("energy", "energy_improper"):
        assert frame.meta[key] == pytest.approx(energy, rel=1e-8, abs=0)
    np.testing.assert_allclose(forces[:4:2], [fi, fk], rtol=1e-8, atol=0)
    np.testing.assert_array_equal(forces[1::2], -forces[::2])
    np.testing.assert_allclose(forces[4:], 0, atol=1e-15)
    np.testing.assert_allclose(frame.meta["stress"], virial, rtol=1e-8, atol=0)


def test_evaluate_minimum():
    frame = _frame(_MINIMUM, [(0, 1, 2, 3, 0)])
    atv.Evaluate(units="lj").set_evaluator(atv.potentials.improper.CosineSquared([3.25], [math.pi / 4])).run(frame)
    for key in ("energy", "energy_improper"):
        assert abs(frame.meta[key]) < 1e-30
    np.testing.assert_allclose(_forces(frame), 0, atol=1e-15)
    np.testing.assert_allclose(frame.meta["stress"], 0, atol=1e-15)


def test_coefficients_are_read_only():
    term = atv.potentials.improper.CosineSquared([2], [0.4])
    assert term.K == [2]
    assert term.chi0 == [0.4]
    with pytest.raises(AttributeError):
        term.K = [1]
    with pytest.raises(AttributeError):
        term.chi0 = [0]
