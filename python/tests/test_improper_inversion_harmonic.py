"""Unsigned harmonic inversion with the first atom at the centre."""

from itertools import permutations, product
from pathlib import Path

import molpy
import numpy as np
import pytest
from _domains import needs, skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv

# LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, atom_style molecular,
# pair_style zero 4, improper_style inversion/harmonic, periodic 12-cube.
# Rows follow _CASES, with atom IDs and types one above the indices below.
# Run 0, thermo_modify norm no. Columns are pe, eimp, gather_atoms("f") in ID
# order, then compute pressure NULL improper times volume (xx yy zz xy xz yz).
_PINS = np.load(Path(__file__).resolve().parents[2] / "tests/data/reference/improper_inversion_harmonic.npy")
_CASES = list(product((1, -1), permutations((1, 2, 3)), ("flat_target", "offset", "mixed")))


# Repeat the same mixed pair five times to exercise shared atoms within a
# vector batch and across its tail. All observables add linearly.
@pytest.mark.parametrize("index, copies", [(i, 1) for i in range(len(_CASES))] + [(2, 5)])
@pytest.mark.parametrize("driver", ["evaluate", pytest.param("md", marks=needs("ATV_BUILD_MD"))])
def test_inversion(index, copies, driver):
    mirror, outer, mode = _CASES[index]
    legs = np.array([[0, 0, 0], [1.25, 0.375, -0.25], [-0.5, 1.125, 0.5], [0.25, -0.875, 0.75]])
    legs[:, 2] *= mirror
    xyz = (legs + np.array([11.75, 0.25, 11.625])) % 12
    # Reorder the MD input and use explicit nonconsecutive tags in both drivers.
    order = np.array([2, 0, 3, 1]) if driver == "md" else np.arange(4)
    tags = np.array([11, 23, 37, 41], dtype=np.int32)
    frame = molpy.Frame()
    frame.box = molpy.Box.cube(12.0)
    frame.meta["units_style"] = "lj"
    atoms = molpy.Block()
    for key, values in zip("xyz", xyz[order].T, strict=True):
        atoms.insert(key, values.copy())
    atoms.insert("type_id", np.zeros(4, dtype=np.uint64))
    atoms.insert("tag", tags[order])
    atoms.insert("mass", np.ones(4))
    frame["atoms"] = atoms
    tuples = [(0, *outer)]
    if mode == "mixed":
        tuples.append((1, 0, 2, 3))
    impropers = molpy.Block()
    for key, values in zip("ijkl", np.argsort(order)[tuples * copies].astype(np.uint64).T, strict=True):
        impropers.insert("atom" + key, values.copy())
    impropers.insert("type_id", np.tile(np.arange(len(tuples), dtype=np.uint64), copies))
    frame["impropers"] = impropers
    term = atv.potentials.improper.InversionHarmonic(
        K=[3.75, 1.625], omega0=np.deg2rad([0 if mode == "flat_target" else 17, 41])
    )
    if driver == "evaluate":
        atv.Evaluate(units="lj").set_evaluator(term).run(frame)
    else:
        md = atv.md.MD(units="lj")
        md.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
        md.set_neighbor(atv.neighbor.NeighborList(4.0, 0.3))
        md.set_evaluator(term)
        md.run(frame, 0)
    forces = np.column_stack([frame["atoms"]["f" + key] for key in "xyz"])
    by_id = np.argsort(frame["atoms"]["tag"])
    np.testing.assert_array_equal(np.asarray(frame["atoms"]["tag"])[by_id], tags)
    forces = forces[by_id]
    stress = frame.meta["stress"]
    actual = np.r_[frame.meta["energy"], frame.meta["energy_improper"], forces.ravel(), stress]
    np.testing.assert_allclose(actual, copies * _PINS[index], rtol=1e-8, atol=0)
    np.testing.assert_allclose(forces.sum(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(np.cross(legs, forces).sum(axis=0), 0, atol=1e-12)
    assert abs(sum(stress[:3])) < 1e-12


# LAMMPS 22 Jul 2025 Update 4, same deck as above, IDs 1 2 3 4, K=4.125.
# Each row gives the wrapped fourth site and pe = eimp for targets 0, 23, 46 degrees.
# At exact planarity E(0) must vanish. Where rounding gives a residual elevation,
# [E(2t) - 2E(t) + E(0)] / 2 isolates K t², cancelling the constant and linear terms.
@pytest.mark.parametrize(
    "x4, y4, e0, e23, e46",
    [
        (10.875, 10.875, 6.106226635438362e-16, 0.6647132638886817, 2.6588531020815056),
        (11.125, 10.875, 1.2212453270876724e-15, 0.6647132406252919, 2.6588530555547254),
        (10.875, 10.625, 0.0, 0.6647132871520713, 2.6588531486082854),
    ],
)
def test_planar_inversion(bonded_frame, x4, y4, e0, e23, e46):
    frame = bonded_frame
    frame.box = molpy.Box.cube(12.0)
    atoms = frame["atoms"]
    atoms["x"][:] = [11.875, 0.875, 11.875, x4]
    atoms["y"][:] = [0.125, 0.125, 1.125, y4]
    atoms["z"][:] = 11.5
    target = np.deg2rad(23)
    term = atv.potentials.improper.InversionHarmonic([4.125], [target])
    atv.Evaluate(units="lj").set_evaluator(term).run(frame)

    energies = [frame.meta["energy"], frame.meta["energy_improper"]]
    np.testing.assert_allclose(energies, 4.125 * target**2, rtol=1e-12, atol=0)
    np.testing.assert_allclose(energies, (e46 - 2 * e23 + e0) / 2, rtol=1e-12, atol=0)
    if e0 == 0:
        np.testing.assert_allclose(energies, e23, rtol=1e-12, atol=0)
    for key in ("fx", "fy", "fz"):
        np.testing.assert_array_equal(frame["atoms"][key], 0)
    np.testing.assert_array_equal(frame.meta["stress"], 0)


def test_coefficients_are_read_only():
    term = atv.potentials.improper.InversionHarmonic([3.75], [0.2])
    assert term.K == [3.75]
    assert term.omega0 == [0.2]
    with pytest.raises(AttributeError):
        term.K = [2.0]
    with pytest.raises(AttributeError):
        term.omega0 = [0.0]
