"""Ordered umbrella energy, forces and extensive virial through the Frame API."""

import math

import atomiverse as atv
import molpy
import numpy as np
import pytest

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), metal, full, periodic [0,40)^3,
# newton on, mass 12, pair_style zero 8, improper_style umbrella. Coefficients
# (1.5,0 deg), (2.25,37 deg). create_bonds single/improper with the row below
# (type 2). run 0, norm no. pe = eimp, gather_atoms f by ID,
# compute pressure NULL improper times volume / nktv2p in xx yy zz xy xz yz.
_TILTED = (
    9.972901941271171,
    [
        -0.41688889481613534,
        0.521412347984159,
        0.36993514847127096,
        0.5024607591028901,
        -0.5604370005378391,
        -0.3865082762329922,
        0.1779006141901423,
        -0.1984276081351588,
        -0.1368466263001093,
        -0.26347247847689714,
        0.2374522606888389,
        0.15341975406183053,
    ],
    [
        -0.02421758057020068,
        0.03627436913730701,
        -0.012056788567106182,
        -0.10839821532587236,
        -0.09957441161649283,
        0.009506167716227809,
    ],
)


def test_run_ordered_umbrella():
    xyz = np.array(
        [((x - 4.5) % 40, y, z) for x, y, z in [(4, 4, 4), (4.75, 4.5, 4.25), (5.3, 4.2, 5.4), (6.4, 5.5, 5.8)]]
    )
    order = np.array([2, 0, 3, 1])
    tags = np.arange(4, dtype=np.int32)[::-1] * 7 + 3
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(40.0)
    frame.meta["units_style"] = "metal"
    atoms = molpy.Block()
    for axis, values in zip("xyz", xyz[order].T, strict=True):
        atoms.insert(axis, values.copy())
    atoms.insert("tag", tags[order])
    atoms.insert("mass", np.full(4, 12.0))
    frame["atoms"] = atoms
    block = molpy.Block()
    block.insert("type_id", np.array([1], dtype=np.uint32))
    for name, row in zip(("atomi", "atomj", "atomk", "atoml"), np.argsort(order), strict=True):
        block.insert(name, np.array([row], dtype=np.uint32))
    frame["impropers"] = block
    driver = atv.Evaluate(units="metal")
    driver.set_evaluator(atv.potentials.improper.Umbrella(K=[1.5, 2.25], w0=[0.0, math.radians(37)]))
    driver.run(frame)
    energy, forces, stress = _TILTED
    for key in ("energy", "energy_improper"):
        assert frame.meta[key] == pytest.approx(energy, rel=1e-8, abs=0)
    actual = np.column_stack([np.asarray(frame["atoms"][k]) for k in ("fx", "fy", "fz")])
    by_tag = np.argsort(np.asarray(frame["atoms"]["tag"]))
    np.testing.assert_allclose(actual[by_tag], np.reshape(forces, (4, 3))[np.argsort(tags)], rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame.meta["stress"], stress, rtol=1e-8, atol=0)


def test_read_only_coefficients():
    term = atv.potentials.improper.Umbrella([2.0], [0.2])
    for name, expected in (("K", 2.0), ("w0", 0.2)):
        getattr(term, name)[0] = 9.0
        assert getattr(term, name) == [expected]
        with pytest.raises(AttributeError):
            setattr(term, name, [9.0])
