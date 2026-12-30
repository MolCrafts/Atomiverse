"""Initial-distance harmonic bonds through the public Frame interface."""

import atomiverse as atv
import molpy
import numpy as np
import pytest


def _chain(xyz, types, order=None):
    n = len(xyz)
    rows = np.arange(n) if order is None else np.asarray(order)
    frame = molpy.Frame()
    frame.meta["units_style"] = "lj"
    frame.box = molpy.Box(molpy.core.Cell.matrix(np.diag([12.0, 13.0, 14.0]).tolist()))
    atoms = molpy.Block()
    for axis, values in zip("xyz", np.array(xyz, dtype=float)[rows].T, strict=True):
        atoms.insert(axis, values.copy())
    atoms.insert("mass", np.ones(n))
    atoms.insert("tag", (7 + 3 * rows).astype(np.int32))
    frame["atoms"] = atoms
    bonds = molpy.Block()
    index = np.argsort(rows).astype(np.uint32)
    bonds.insert("atomi", index[:-1])
    bonds.insert("atomj", index[1:])
    bonds.insert("type_id", np.array(types, dtype=np.uint32))
    frame["bonds"] = bonds
    return frame


def test_run_images_reference_by_tag():
    # LAMMPS 22 Jul 2025 Update 4 (2025.7.22.4.0), units lj, pair_style zero 3,
    # bond_style harmonic/restrain, types 1,1,2 with K=2,3.5. run 0 on each
    # geometry, thermo_modify norm no. pe, ebond, gather_atoms f by tag and
    # compute pressure NULL bond times volume in xx,yy,zz,xy,xz,yz order.
    reference = [(0.25, 1.125, 2.25), (11.5, 1.625, 1.875), (10.875, 1.375, 2.375), (10.125, 2, 2.875)]
    displaced = [(0.5, 1, 2.375), (11.5, 1.625, 1.875), (11, 1.5, 2.25), (10, 2.25, 2.625)]
    driver = atv.Evaluate(device="cpu", units="lj")
    driver.set_evaluator(atv.potentials.bond.HarmonicRestrain(K=[2, 3.5]))
    frame = _chain(reference, [0, 0, 1])
    driver.run(frame)
    assert frame.meta["energy"] == frame.meta["energy_bond"] == 0
    for order in ([0, 1, 2, 3], [2, 0, 3, 1]):
        frame = _chain(displaced, [0, 0, 1], order)
        driver.run(frame)
        for key in ("energy", "energy_bond"):
            assert frame.meta[key] == pytest.approx(0.41813669888431415, rel=1e-8, abs=0)
        forces = np.column_stack([np.asarray(frame["atoms"][k]) for k in ("fx", "fy", "fz")])
        np.testing.assert_allclose(
            forces[np.argsort(order)],
            [
                [-0.9511907086145753, 0.5944941928841095, -0.47559535430728767],
                [1.5823647665356633, -0.43670067840383753, 0.002214810866471739],
                [-1.747749978434503, 0.6796384259047892, 0.8920965136333465],
                [1.116575920513415, -0.8374319403850612, -0.4187159701925306],
            ],
            rtol=1e-8,
            atol=0,
        )
        np.testing.assert_allclose(
            frame.meta["stress"],
            [
                -1.7521796001674463,
                -0.9799086365313304,
                -0.21729846218553683,
                1.5108228905093068,
                -0.29356965583516503,
                -0.07596244913244521,
            ],
            rtol=1e-8,
            atol=0,
        )


def test_k_is_read_only():
    bond = atv.potentials.bond.HarmonicRestrain([2.0, 3.5])
    table = bond.K
    table[0] = 99
    assert bond.K == [2.0, 3.5]
    with pytest.raises(AttributeError):
        bond.K = table


def test_run_uncapped_radial_response():
    # Same LAMMPS deck as above. A single type 1 bond from (3,4,5) along x.
    # Columns are r, pe=ebond, fx on atom 2, and volume * bond pressure_xx.
    driver = atv.Evaluate(device="cpu", units="lj")
    driver.set_evaluator(atv.potentials.bond.HarmonicRestrain([2]))
    for r, energy, force, xx in [
        (1.25, 0, 0, 0),
        (0.25, 2, 4, 1),
        (1.125, 0.03125, 0.5, 0.5625),
        (1.25, 0, 0, 0),
        (1.375, 0.03125, -0.5, -0.6875),
        (2.25, 2, -4, -9),
        (0, 3.125, 0, 0),
    ]:
        frame = _chain([(3, 4, 5), (3 + r, 4, 5)], [0])
        driver.run(frame)
        for key in ("energy", "energy_bond"):
            assert frame.meta[key] == pytest.approx(energy, rel=1e-8, abs=0)
        np.testing.assert_allclose(frame["atoms"]["fx"], [-force, force], rtol=1e-8, atol=0)
        for axis in ("fy", "fz"):
            np.testing.assert_array_equal(frame["atoms"][axis], [0, 0])
        np.testing.assert_allclose(frame.meta["stress"], [xx, 0, 0, 0, 0, 0], rtol=1e-8, atol=0)


def test_md_retains_reference_after_drift():
    frame = _chain([(3, 4, 5), (4, 4, 5)], [0])
    frame["atoms"].insert("vx", np.array([0.0, 1.0]))
    for key in ("vy", "vz"):
        frame["atoms"].insert(key, np.zeros(2))
    md = atv.md.MD(device="cpu", units="lj")
    md.set_integrator(atv.md.integrator.VelocityVerlet(0.125))
    md.set_evaluator(atv.potentials.bond.HarmonicRestrain([2]))
    md.run(frame, 1)
    # Initial force is zero, so the first Verlet drift adds exactly 1/8 to r.
    assert frame.meta["energy_bond"] == pytest.approx(0.03125, rel=1e-8, abs=0)
    md.run(frame, 0)
    assert frame.meta["energy_bond"] == pytest.approx(0.03125, rel=1e-8, abs=0)
