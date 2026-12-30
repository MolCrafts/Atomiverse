"""Uniform force-smoothed LJ through Evaluate."""

import numpy as np
import pytest
from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_POTENTIALS")

import atomiverse as atv
import molpy


def test_run_asymmetric_cluster():
    # LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, periodic cube of side 12,
    # lj/smooth inner 1.5 outer 2.5, pair_coeff 1 1 1.25 0.9375, shift yes, neighbor 0.3 bin,
    # run 0, thermo_modify norm no. pe = epair, tag-ordered forces and volume times
    # pair pressure in xx, yy, zz, xy, xz, yz order.
    xyz = [[0.25, 3.25, 4.5], [11.125, 3.75, 4.875], [1.5, 4.375, 5.125], [0.875, 2.125, 5.75]]
    energy = -0.5190629836545453
    forces = [
        [-1.9299533248979508, 0.9488878840764893, 0.9167103273315169],
        [2.1339402944988857, -0.9491661589904933, -0.7117772230229685],
        [-0.13387917833716112, -0.11641362222988053, -0.06999648129817213],
        [-0.07010779126377371, 0.11669189714388449, -0.1349366230103762],
    ]
    virial = [
        -2.611849173772557,
        -0.7368267887907325,
        -0.47933503820794093,
        0.9952273367918822,
        0.6289183848966395,
        -0.28283095208525477,
    ]
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box.cube(12.0)
    atoms = molpy.Block()
    for axis, column in zip("xyz", np.array(xyz).T, strict=True):
        atoms.insert(axis, column.copy())
    atoms.insert("tag", np.arange(1, 5, dtype=np.int32))
    atoms.insert("mass", np.ones(4))
    atoms.insert("type_id", np.zeros(4, dtype=np.uint64))
    frame["atoms"] = atoms
    sim = atv.Evaluate(units="lj")
    sim.set_neighbor(atv.neighbor.NeighborList(2.5, 0.3))
    sim.set_evaluator(atv.potentials.pair.LJSmooth(1.25, 0.9375, 1.5, 2.5, energy_shift=True))
    sim.run(frame)
    atoms = frame["atoms"]
    actual = np.column_stack([atoms["f" + axis] for axis in "xyz"])[np.argsort(atoms["tag"])]
    for key in ("energy", "energy_pair"):
        assert frame.meta[key] == pytest.approx(energy, rel=1e-8, abs=0)
    np.testing.assert_allclose(actual, forces, rtol=1e-8, atol=0)
    np.testing.assert_allclose(frame.meta["stress"], virial, rtol=1e-8, atol=0)


def test_constructor_exposes_read_only_parameters():
    pair = atv.potentials.pair.LJSmooth(1.25, 0.9375, 1.5, 2.5)
    assert (pair.epsilon, pair.sigma, pair.inner, pair.cutoff, pair.energy_shift) == (1.25, 0.9375, 1.5, 2.5, False)
    with pytest.raises(AttributeError):
        pair.inner = 1.75
